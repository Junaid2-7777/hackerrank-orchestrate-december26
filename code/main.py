"""Generate campaign plans.

    python code/main.py                      # all 500 scored requests -> output.csv, traces in code/traces/
    python code/main.py --samples            # the 37 worked samples   -> output.samples.csv, traces in code/traces-dev/
    python code/main.py --cases case_36,case_54   # chosen cases -> output.dev.csv, traces in code/traces-cases/
    python code/main.py --offline            # deterministic baseline, no model calls
    python code/main.py --resume             # keep finished traces from the same provider, model, effort and prompt;
                                             # run the rest

A case that fails in an unexpected way is booked from the deterministic baseline and marked
agent_fallback, so one bad reply never stops the run. Ctrl+C stops the queued cases; the cases
already running finish and save their traces, and --resume picks up from there.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import os
import sys
import threading
import time
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Callable, Iterable

CODE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE_DIR))

from adplan.data import REPO_ROOT, DatasetError, Request, Store  # noqa: E402
from adplan.verify import OUTPUT_COLUMNS  # noqa: E402

USAGE_KEYS = ("calls", "input_tokens", "output_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")


def parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--samples", action="store_true", help="run the sample requests instead of the scored ones")
    p.add_argument("--cases", help="comma-separated case IDs to run")
    p.add_argument("--limit", type=int, help="run only the first N selected cases")
    p.add_argument("--offline", action="store_true", help="deterministic baseline without model calls")
    p.add_argument("--resume", action="store_true",
                   help="reuse traces that hold a finished row from the same provider, model, effort and prompt")
    p.add_argument("--workers", type=int, default=4, help="concurrent cases (default 4)")
    p.add_argument("--output", type=Path, help="CSV to write")
    p.add_argument("--traces", type=Path, help="directory for per-case traces")
    return p.parse_args(argv)


def select_cases(store: Store, args: argparse.Namespace) -> list[Request]:
    pool = store.samples if args.samples else store.scored
    if args.cases:
        wanted = [c.strip() for c in args.cases.split(",") if c.strip()]
        missing = [c for c in wanted if c not in store.requests]
        if missing:
            raise SystemExit(f"unknown case IDs: {missing}")
        pool = [store.requests[c] for c in wanted]
    return pool[: args.limit] if args.limit else pool


def default_paths(args: argparse.Namespace) -> tuple[Path, Path]:
    """(traces directory, output CSV). Only a full scored run writes code/traces and output.csv;
    --cases and --limit runs get their own traces directory so they never mix with a full run."""
    if not args.samples and not args.cases and not args.limit:
        traces, output = CODE_DIR / "traces", REPO_ROOT / "output.csv"
    else:
        traces = CODE_DIR / ("traces-cases" if args.cases or args.limit else "traces-dev")
        output = REPO_ROOT / ("output.samples.csv" if args.samples else "output.dev.csv")
    return args.traces or traces, args.output or output


# ---- files ---------------------------------------------------------------------


def atomic_write_text(path: Path, text: str) -> None:
    """Write UTF-8 with LF endings to a temporary file, then rename it over `path`, so a reader never sees half a file."""
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
        for attempt in range(5):
            try:
                os.replace(tmp, path)
                break
            except PermissionError:      # Windows: another process has the target open for a moment
                if attempt == 4:
                    raise
                time.sleep(0.2 * (attempt + 1))
    finally:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass


def write_csv(path: Path, rows: list[dict]) -> None:
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=OUTPUT_COLUMNS, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: row[k] for k in OUTPUT_COLUMNS})
    atomic_write_text(path, buf.getvalue())


def read_trace(path: Path) -> dict | None:
    try:
        trace = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    return trace if isinstance(trace, dict) else None


# ---- resume and usage ----------------------------------------------------------


def resume_status(trace: dict | None, offline: bool, identity: dict | None) -> str:
    """'reuse' a finished trace, 'mismatch' when it is finished but came from another provider, model, effort
    or prompt, or 'rerun' (no trace, unreadable, no row, or a fallback that deserves another try)."""
    if not isinstance(trace, dict) or not trace.get("row"):
        return "rerun"
    if offline:
        return "reuse" if trace.get("mode") == "offline" else "rerun"
    if trace.get("mode") != "agent":
        return "rerun"
    if any(trace.get(key) != value for key, value in (identity or {}).items()):
        return "mismatch"
    return "reuse"


def attempts_from(old: dict) -> list[dict]:
    """The paid usage of a trace that a rerun is about to overwrite, one entry per served model. Carried into the
    new trace as previous_attempts so the usage report still counts every call behind the output."""
    out = [a for a in old.get("previous_attempts") or [] if isinstance(a, dict)]
    per_model: dict[str, dict] = {}
    # Tokens of the calls the provider did not price, so the evaluator can price exactly those from its table.
    unreported: dict[str, dict] = {}
    for step in old.get("steps") or []:
        if not isinstance(step, dict) or step.get("type") != "model":
            continue
        usage = step.get("usage") or {}
        served_by = step.get("served_by") or old.get("model") or "unknown"
        total = per_model.setdefault(served_by, {k: 0 for k in USAGE_KEYS})
        split = unreported.setdefault(served_by, {k: 0 for k in USAGE_KEYS[1:]})
        for k in USAGE_KEYS:
            total[k] += int(usage.get(k, 0) or 0)
        if "reported_cost_usd" not in usage:
            for k in USAGE_KEYS[1:]:
                split[k] += int(usage.get(k, 0) or 0)
        for k in ("reported_cost_usd", "rate_limit_retries"):
            if usage.get(k):
                total[k] = total.get(k, 0) + usage[k]
    for served_by, usage in per_model.items():
        out.append({"mode": old.get("mode"), "stop": old.get("stop") or old.get("fallback_reason"), "provider": old.get("provider"),
                    "model": old.get("model"), "served_by": served_by, "usage": usage, "unreported_usage": unreported[served_by]})
    return out


def summarize_usage(traces: list[dict]) -> dict:
    """Token totals per model, taken from the traces that produced the output, including earlier attempts
    at the same case that a --resume rerun replaced."""
    by_model: dict[str, dict[str, int]] = {}

    def add(model: str, usage: dict) -> None:
        total = by_model.setdefault(model, {k: 0 for k in USAGE_KEYS})
        for k in USAGE_KEYS:
            total[k] += int(usage.get(k, 0) or 0)
        if usage.get("rate_limit_retries"):
            total["rate_limit_retries"] = total.get("rate_limit_retries", 0) + int(usage["rate_limit_retries"])

    previous = 0
    for t in traces:
        for step in t.get("steps", []):
            if step.get("type") == "model":
                add(step.get("served_by") or t.get("model") or "unknown", step.get("usage") or {})
        for attempt in t.get("previous_attempts") or []:
            previous += 1
            add(attempt.get("served_by") or attempt.get("model") or "unknown", attempt.get("usage") or {})
    modes: dict[str, int] = {}
    for t in traces:
        modes[t.get("mode", "unknown")] = modes.get(t.get("mode", "unknown"), 0) + 1
    return {"requests": len(traces), "modes": modes, "by_model": by_model, "previous_attempts": previous}


# ---- running cases -------------------------------------------------------------


def run_pool(items: Iterable, work: Callable, workers: int, on_result: Callable[[object, Future], None]) -> None:
    """Run work(item) on a thread pool and pass each finished future to on_result in completion order.

    If on_result raises, or Ctrl+C arrives, the queued items are cancelled before the exception propagates.
    The items already running finish (each writes its own trace); nothing new starts. The wait is timed so
    Ctrl+C is noticed within a second on Windows too.
    """
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = {pool.submit(work, item): item for item in items}
        pending = set(futures)
        try:
            while pending:
                finished, pending = wait(pending, timeout=0.5, return_when=FIRST_COMPLETED)
                for fut in finished:
                    on_result(futures[fut], fut)
        except BaseException:
            pool.shutdown(wait=False, cancel_futures=True)
            raise


def failed_trace(req: Request, exc: BaseException, tb: str, first_error: str | None = None) -> dict:
    return {"case_id": req.case_id, "mode": "failed", "error": first_error or f"{type(exc).__name__}: {exc}",
            "fallback_error": f"{type(exc).__name__}: {exc}" if first_error else None, "traceback": tb[-4000:], "row": None}


def fallback_trace(agent_mod, store: Store, req: Request, exc: BaseException, tb: str, identity: dict | None) -> dict:
    """Last resort for an unexpected error in a case: book the deterministic baseline and say why in the trace.
    If even that fails, return a 'failed' record with no row."""
    error = f"{type(exc).__name__}: {str(exc)[:500]}"
    if identity is None:          # offline run: the baseline itself failed, there is nothing to fall back to
        return failed_trace(req, exc, tb)
    try:
        trace = agent_mod.offline_case(store, req, note=f"internal error: {error}")
    except Exception as exc2:  # noqa: BLE001
        return failed_trace(req, exc2, tb + "\n" + agent_mod.short_traceback(4000), first_error=error)
    trace.update(identity)
    trace["mode"] = "agent_fallback"
    trace["fallback_reason"] = f"internal_error: {type(exc).__name__}"
    trace["traceback"] = tb[-4000:]
    return trace


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    try:
        from dotenv import load_dotenv
        load_dotenv(REPO_ROOT / ".env")
    except ImportError:
        pass

    try:
        store = Store()
    except DatasetError as exc:
        print(exc, file=sys.stderr)
        return 2
    cases = select_cases(store, args)
    traces_dir, output = default_paths(args)
    traces_dir.mkdir(parents=True, exist_ok=True)

    from adplan import agent as agent_mod
    planner = None
    identity = None
    if not args.offline:
        try:
            planner = agent_mod.Planner(store)
        except RuntimeError as exc:
            print(f"Cannot start the model run: {exc}", file=sys.stderr)
            return 2
        identity = planner.run_identity()
        print(f"provider={planner.config.provider} model={planner.config.model} "
              f"effort={planner.config.effort or 'not sent'} workers={args.workers}", flush=True)
    from adplan.backends import error_classes
    fatal_errors, soft_errors = error_classes()

    # Decide up front which traces --resume keeps, and remember the ones a rerun will overwrite.
    reused: dict[str, dict] = {}
    replaced: dict[str, dict] = {}
    if args.resume:
        counts = {"reuse": 0, "rerun": 0, "mismatch": 0}
        for req in cases:
            old = read_trace(traces_dir / f"{req.case_id}.json")
            status = resume_status(old, args.offline, identity)
            counts[status] += 1
            if status == "reuse":
                reused[req.case_id] = old
            elif old is not None:
                replaced[req.case_id] = old
        print(f"resume: reusing {counts['reuse']} finished trace(s), running {counts['rerun'] + counts['mismatch']} case(s) "
              f"({counts['mismatch']} finished with a different provider, model, effort or prompt)", flush=True)

    lock = threading.Lock()
    done: dict[str, dict] = {}
    fatal: list[BaseException] = []

    def produce(req: Request) -> dict:
        if args.offline:
            return agent_mod.offline_case(store, req)
        try:
            return planner.run_case(req)
        except fatal_errors:
            raise
        except soft_errors as exc:       # rate limit after retries, server or connection error: keep the run going
            trace = agent_mod.offline_case(store, req, note=f"{type(exc).__name__}: {exc}")
            trace.update(identity)
            trace["mode"] = "agent_fallback"
            return trace

    def work(req: Request) -> dict:
        if req.case_id in reused:
            return reused[req.case_id]
        if fatal:
            raise fatal[0]
        try:
            trace = produce(req)
        except fatal_errors as exc:      # bad key, no access, unknown model: every case would fail the same way
            fatal.append(exc)
            raise
        except Exception as exc:  # noqa: BLE001 - last resort: one case must never stop the run
            trace = fallback_trace(agent_mod, store, req, exc, agent_mod.short_traceback(4000), identity)
        if not args.offline and req.case_id in replaced:
            attempts = attempts_from(replaced[req.case_id])
            if attempts:
                trace["previous_attempts"] = attempts
        try:
            atomic_write_text(traces_dir / f"{req.case_id}.json", json.dumps(trace, ensure_ascii=False, indent=1))
        except OSError as exc:
            print(f"{req.case_id}: could not write its trace: {exc}", file=sys.stderr, flush=True)
        return trace

    def collect(req: Request, fut: Future) -> None:
        trace = fut.result()             # raises only for a fatal provider error
        with lock:
            done[req.case_id] = trace
            n = len(done)
        if n % 10 == 0 or n == len(cases):
            print(f"{n}/{len(cases)} cases done", flush=True)

    try:
        run_pool(cases, work, args.workers, collect)
    except BaseException as exc:
        if fatal:
            print(f"\nStopped: {type(fatal[0]).__name__}: {fatal[0]}\n"
                  "Check the API key, ADPLAN_PROVIDER, ADPLAN_MODEL and ADPLAN_EFFORT in .env at the repo root.", file=sys.stderr)
            return 2
        print(f"\nStopped ({type(exc).__name__}): {len(done)} of {len(cases)} cases finished and their traces are saved in "
              f"{traces_dir}. Rerun with --resume to continue.", file=sys.stderr, flush=True)
        raise

    ordered = [done[r.case_id] for r in cases]
    usage = summarize_usage(ordered)
    usage_path = traces_dir / "usage.json"
    atomic_write_text(usage_path, json.dumps(usage, indent=1))
    failed = [t["case_id"] for t in ordered if not t.get("row")]
    if failed:
        partial = output.with_name(f"{output.stem}.partial{output.suffix}")
        write_csv(partial, [t["row"] for t in ordered if t.get("row")])
        print(f"{len(failed)} case(s) have no row: {', '.join(failed[:20])}. Their traces hold the error.\n"
              f"Wrote the other {len(ordered) - len(failed)} rows to {partial}; {output} was not written. "
              "Fix the error and rerun with --resume.", file=sys.stderr)
        return 1
    write_csv(output, [t["row"] for t in ordered])
    fallbacks = [t["case_id"] for t in ordered if t.get("mode") == "agent_fallback"]
    print(f"wrote {output} ({len(ordered)} rows), traces in {traces_dir}, usage in {usage_path}")
    if fallbacks:
        print(f"{len(fallbacks)} case(s) fell back to the deterministic baseline: {', '.join(fallbacks[:20])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
