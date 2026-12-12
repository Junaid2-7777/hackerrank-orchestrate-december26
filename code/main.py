"""Generate campaign plans.

    python code/main.py                      # all 500 scored requests -> output.csv, traces in code/traces/
    python code/main.py --samples            # the 37 worked samples   -> output.samples.csv, traces in code/traces-dev/
    python code/main.py --cases case_36,case_54
    python code/main.py --offline            # deterministic baseline, no model calls
    python code/main.py --resume             # keep finished traces, run only the missing cases
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE_DIR))

from adplan.data import REPO_ROOT, Request, Store  # noqa: E402
from adplan.verify import OUTPUT_COLUMNS  # noqa: E402


def parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--samples", action="store_true", help="run the sample requests instead of the scored ones")
    p.add_argument("--cases", help="comma-separated case IDs to run")
    p.add_argument("--limit", type=int, help="run only the first N selected cases")
    p.add_argument("--offline", action="store_true", help="deterministic baseline without model calls")
    p.add_argument("--resume", action="store_true", help="reuse traces that already hold a finished row")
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


def write_csv(path: Path, rows: list[dict]) -> None:
    with open(path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=OUTPUT_COLUMNS, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row[k] for k in OUTPUT_COLUMNS})


def summarize_usage(traces: list[dict]) -> dict:
    """Token totals per model, taken from the traces that produced the output."""
    keys = ("calls", "input_tokens", "output_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")
    by_model: dict[str, dict[str, int]] = {}
    for t in traces:
        for step in t.get("steps", []):
            if step.get("type") != "model":
                continue
            model = step.get("served_by") or t.get("model") or "unknown"
            total = by_model.setdefault(model, {k: 0 for k in keys})
            for k in keys:
                total[k] += int(step["usage"].get(k, 0))
    modes: dict[str, int] = {}
    for t in traces:
        modes[t.get("mode", "unknown")] = modes.get(t.get("mode", "unknown"), 0) + 1
    return {"requests": len(traces), "modes": modes, "by_model": by_model}


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    try:
        from dotenv import load_dotenv
        load_dotenv(REPO_ROOT / ".env")
    except ImportError:
        pass

    store = Store()
    cases = select_cases(store, args)
    full_scored_run = not args.samples and not args.cases and not args.limit
    traces_dir = args.traces or (CODE_DIR / ("traces" if full_scored_run else "traces-dev"))
    output = args.output or (REPO_ROOT / ("output.csv" if full_scored_run else ("output.samples.csv" if args.samples else "output.dev.csv")))
    traces_dir.mkdir(parents=True, exist_ok=True)

    from adplan import agent as agent_mod
    planner = None
    if not args.offline:
        planner = agent_mod.Planner(store)
        print(f"model={planner.config.model} effort={planner.config.effort} workers={args.workers}", flush=True)

    lock = threading.Lock()
    done: dict[str, dict] = {}
    fatal: list[BaseException] = []

    def load_existing(req: Request) -> dict | None:
        path = traces_dir / f"{req.case_id}.json"
        if not (args.resume and path.exists()):
            return None
        try:
            trace = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return None
        wanted = "offline" if args.offline else "agent"
        return trace if trace.get("row") and trace.get("mode") == wanted else None

    def work(req: Request) -> dict:
        existing = load_existing(req)
        if existing:
            return existing
        if fatal:
            raise fatal[0]
        if args.offline:
            trace = agent_mod.offline_case(store, req)
        else:
            import anthropic
            try:
                trace = planner.run_case(req)
            except (anthropic.AuthenticationError, anthropic.PermissionDeniedError) as exc:
                fatal.append(exc)
                raise
            except anthropic.RateLimitError as exc:
                trace = agent_mod.offline_case(store, req, note=f"rate limited after retries: {exc}")
                trace["mode"] = "agent_fallback"
            except anthropic.APIStatusError as exc:
                trace = agent_mod.offline_case(store, req, note=f"API error {exc.status_code}: {exc}")
                trace["mode"] = "agent_fallback"
            except anthropic.APIConnectionError as exc:
                trace = agent_mod.offline_case(store, req, note=f"connection error: {exc}")
                trace["mode"] = "agent_fallback"
        (traces_dir / f"{req.case_id}.json").write_text(json.dumps(trace, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
        return trace

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = {pool.submit(work, req): req for req in cases}
        for i, fut in enumerate(as_completed(futures), 1):
            req = futures[fut]
            try:
                trace = fut.result()
            except Exception as exc:  # noqa: BLE001 - report and stop on credential problems
                if fatal:
                    for f in futures:
                        f.cancel()
                    print(f"\nStopped: {type(fatal[0]).__name__}: {fatal[0]}\n"
                          "Authenticate with `ant auth login`, or set ANTHROPIC_API_KEY in .env at the repo root.", file=sys.stderr)
                    return 2
                raise exc
            with lock:
                done[req.case_id] = trace
            if i % 10 == 0 or i == len(cases):
                print(f"{i}/{len(cases)} cases done", flush=True)

    ordered = [done[r.case_id] for r in cases]
    write_csv(output, [t["row"] for t in ordered])
    usage = summarize_usage(ordered)
    usage_path = traces_dir / "usage.json"
    usage_path.write_text(json.dumps(usage, indent=1), encoding="utf-8", newline="\n")
    fallbacks = [t["case_id"] for t in ordered if t.get("mode") == "agent_fallback"]
    print(f"wrote {output} ({len(ordered)} rows), traces in {traces_dir}, usage in {usage_path}")
    if fallbacks:
        print(f"{len(fallbacks)} case(s) fell back to the deterministic baseline: {', '.join(fallbacks[:20])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
