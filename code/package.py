"""Check a finished run and build code.zip for the submission (standard library only).

    python -X utf8 code/package.py --check-only   # check the run's files and list what is missing; writes nothing
    python -X utf8 code/package.py                # check, stage into submission-stage/, write code.zip, list it
    python -X utf8 code/package.py --smoke 3      # also unzip code.zip to a temporary folder and run 3 cases
                                                  # offline from it, the way a reviewer would

The archive holds the contents of code/ at its root (SUBMISSION.md), so it unzips as code/ next to dataset/ in
the challenge checkout. Left out: traces-dev/, traces-cases/, caches, compiled files, .env files other than
.env.example, temporary files, generated CSVs and any other archive.

Every check must hold before anything is staged or written:

- output.csv beside code/: UTF-8 without BOM, LF line endings, the header of dataset/output.csv, one row per
  scored request, every *_json cell a single-line JSON array of objects
- traces/: one case_<id>.json per scored request and no other case, mode agent or agent_fallback, and each
  trace's row equal to the CSV row (so the traces are the ones that produced the output)
- evaluation/evaluation.md: one verdict row per scored request, every trace row matching the output
- evaluation/usage_report.md: "Requests in the run: N", every trace row matching, totals not marked incomplete
- the README, entry points, requirements and .env.example are present, and no staged file holds an API key
  found in the environment or in .env (the values are never printed)

Exit status: 0 when ready (and, without --check-only, code.zip written and verified), 1 when a check fails.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent

# The output contract's header, used only when dataset/output.csv (the header template) cannot be read.
CONTRACT_HEADER = ["case_id", "allocations_json", "unallocated_budget_usd", "decision_metrics_json",
                   "creative_recommendations_json", "comparisons_json", "evidence_refs_json", "rationale"]
STAGE_MARKER = ".staged-by-package-py"
EXCLUDED_DIRS = frozenset({"traces-dev", "traces-cases", "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache",
                           ".cache", ".venv", "venv", "node_modules", ".git", ".idea", ".vscode", "submission-stage"})
# SUBMISSION.md: no second ZIP or other archive inside code.zip.
ARCHIVE_SUFFIXES = frozenset({".zip", ".7z", ".rar", ".tar", ".gz", ".tgz", ".bz2", ".xz"})
EXCLUDED_SUFFIXES = frozenset({".pyc", ".pyo", ".tmp", ".swp", ".bak"}) | ARCHIVE_SUFFIXES
EXCLUDED_NAMES = frozenset({".DS_Store", "Thumbs.db", "desktop.ini", STAGE_MARKER})
REQUIRED_FILES = ("README.md", "main.py", "requirements.txt", ".env.example", "package.py", "adplan/__init__.py",
                  "evaluation/main.py", "evaluation/evaluation.md", "evaluation/usage_report.md")
TRACE_MODES = frozenset({"agent", "agent_fallback"})
TRACE_EXTRAS = frozenset({"usage.json"})            # written by main.py beside the case traces
VERDICT_ROW = re.compile(r"^\| (case_\d+) \| (PASS|REVIEW|FAIL) \|", re.M)
MATCHING = re.compile(r"Trace rows matching output: (\d+) of (\d+)")
SECRET_NAME = re.compile(r"(?:API_KEY|_TOKEN|_SECRET)$")
SECRET_LINE = re.compile(r"^\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*?)\s*$")
KEY_SHAPE = re.compile(rb"\bsk-(?:ant-|proj-)?[A-Za-z0-9_\-]{32,}")
EXAMPLES = 5


@dataclass
class Report:
    problems: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def _examples(items) -> str:
    items = list(items)
    return ", ".join(items[:EXAMPLES]) + (f" and {len(items) - EXAMPLES} more" if len(items) > EXAMPLES else "")


def _id_order(case_id: str) -> tuple[str, int]:
    prefix, _, num = case_id.rpartition("_")
    return (prefix, int(num)) if num.isdigit() else (case_id, 0)


def _size(n: int) -> str:
    return f"{n / 1_048_576:.1f} MB" if n >= 1_048_576 else f"{n / 1024:.1f} KB" if n >= 1024 else f"{n} B"


# ---- what goes in ----------------------------------------------------------------


def excluded_file(name: str) -> bool:
    if name in EXCLUDED_NAMES or Path(name).suffix.lower() in EXCLUDED_SUFFIXES:
        return True
    if name == ".env" or (name.startswith(".env.") and name != ".env.example"):
        return True
    return name.lower().startswith("output") and name.lower().endswith(".csv")       # generated submissions


def collect(code_dir: Path) -> tuple[list[Path], list[str]]:
    """(files to stage, relative to code_dir, in archive order; entries left out)."""
    files: list[Path] = []
    skipped: list[str] = []
    for dirpath, dirnames, filenames in os.walk(code_dir):
        rel_dir = Path(dirpath).relative_to(code_dir)
        keep = []
        for name in sorted(dirnames):
            if name in EXCLUDED_DIRS or name.endswith(".egg-info"):
                skipped.append((rel_dir / name).as_posix() + "/")
            else:
                keep.append(name)
        dirnames[:] = keep
        for name in sorted(filenames):
            rel = rel_dir / name
            if excluded_file(name):
                skipped.append(rel.as_posix())
            else:
                files.append(rel)
    return sorted(files, key=lambda p: p.as_posix()), skipped


# ---- checks ----------------------------------------------------------------------


def scored_case_ids(dataset: Path, report: Report) -> list[str] | None:
    path = dataset / "marketing_requests.csv"
    try:
        with open(path, encoding="utf-8", newline="") as fh:
            return [row["case_id"] for row in csv.DictReader(fh)]
    except (OSError, KeyError, UnicodeDecodeError, csv.Error) as exc:
        report.problems.append(f"cannot read the scored requests at {path} ({type(exc).__name__}); pass --dataset or set "
                               "ADPLAN_DATASET")
        return None


def contract_header(dataset: Path) -> list[str]:
    try:
        with open(dataset / "output.csv", encoding="utf-8", newline="") as fh:
            header = next(csv.reader(fh), None)
    except (OSError, UnicodeDecodeError, csv.Error):
        header = None
    return header or CONTRACT_HEADER


def check_output(path: Path, header: list[str], ids: list[str] | None, report: Report) -> dict[str, dict] | None:
    """The output CSV's rows by case ID, or None when it cannot be read."""
    if not path.is_file():
        report.problems.append(f"missing {path.name} at {path} (run code/main.py)")
        return None
    raw = path.read_bytes()
    if raw.startswith(b"\xef\xbb\xbf"):
        report.problems.append(f"{path.name} starts with a UTF-8 byte order mark")
        raw = raw[3:]
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        report.problems.append(f"{path.name} is not UTF-8 ({exc})")
        return None
    if "\r\n" in text:
        report.problems.append(f"{path.name} has CRLF line endings; the contract asks for LF")
    reader = csv.DictReader(io.StringIO(text, newline=""))
    try:
        rows = list(reader)
    except csv.Error as exc:
        report.problems.append(f"{path.name} does not parse as CSV ({exc})")
        return None
    if reader.fieldnames != header:
        report.problems.append(f"{path.name} header is {reader.fieldnames}, expected {header}")
    by_id: dict[str, dict] = {}
    duplicates = []
    for row in rows:
        cid = row.get("case_id") or ""
        if cid in by_id:
            duplicates.append(cid)
        by_id[cid] = row
    if duplicates:
        report.problems.append(f"{path.name} repeats case IDs: {_examples(duplicates)}")
    if ids is not None:
        missing = [c for c in ids if c not in by_id]
        unexpected = sorted(set(by_id) - set(ids), key=_id_order)
        if len(rows) != len(ids):
            report.problems.append(f"{path.name} has {len(rows)} data rows, expected {len(ids)}")
        if missing:
            report.problems.append(f"{path.name} is missing {len(missing)} scored case(s): {_examples(missing)}")
        if unexpected:
            report.problems.append(f"{path.name} has {len(unexpected)} case(s) that are not scored: {_examples(unexpected)}")
    bad: dict[str, list[str]] = {}
    for cid, row in by_id.items():
        for column in header:
            if not column.endswith("_json") or column not in row:
                continue
            value = row[column] or ""
            try:
                parsed = json.loads(value)
                ok = "\n" not in value and isinstance(parsed, list) and all(isinstance(v, dict) for v in parsed)
            except (json.JSONDecodeError, TypeError):
                ok = False
            if not ok:
                bad.setdefault(column, []).append(cid)
    for column, cids in bad.items():
        report.problems.append(f"{path.name}: {column} is not a single-line JSON array of objects in {len(cids)} row(s): "
                               f"{_examples(sorted(cids, key=_id_order))}")
    report.notes.append(f"{path.name}: {len(rows)} data rows, {len(raw):,} bytes")
    return by_id


def check_traces(traces_dir: Path, ids: list[str] | None, rows: dict[str, dict] | None, header: list[str],
                 report: Report) -> None:
    if not traces_dir.is_dir():
        report.problems.append(f"missing the traces folder {traces_dir} (a full run of code/main.py writes it)")
        return
    found: dict[str, Path] = {}
    other, temporary = [], []
    for path in sorted(traces_dir.iterdir()):
        if path.is_file() and path.name.startswith("case_") and path.suffix == ".json":
            found[path.stem] = path
        elif path.suffix == ".tmp":
            temporary.append(path.name)
        elif path.name not in TRACE_EXTRAS:
            other.append(path.name + ("/" if path.is_dir() else ""))
    if other:
        report.problems.append(f"traces/ holds files a run did not write there: {_examples(other)}")
    if temporary:
        report.warnings.append(f"traces/ holds {len(temporary)} temporary file(s) from an interrupted write; they are left out")
    if ids is not None:
        missing = [c for c in ids if c not in found]
        extra = sorted(set(found) - set(ids), key=_id_order)
        if missing:
            report.problems.append(f"traces/ is missing {len(missing)} of {len(ids)} scored case(s): {_examples(missing)}")
        if extra:
            report.problems.append(f"traces/ holds {len(extra)} trace(s) of cases that are not scored: {_examples(extra)}")
    unreadable, wrong_mode, stale = [], [], []
    modes: Counter = Counter()
    identities: Counter = Counter()
    served: Counter = Counter()
    home = Path.home()
    # The home folder as it can appear in a trace: native, JSON-escaped and with forward slashes.
    home_forms = {str(home), json.dumps(str(home))[1:-1], home.as_posix()} if len(str(home)) > 3 else set()
    with_home = 0
    for cid, path in sorted(found.items(), key=lambda kv: _id_order(kv[0])):
        try:
            text = path.read_text(encoding="utf-8")
            trace = json.loads(text)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            unreadable.append(cid)
            continue
        if not isinstance(trace, dict):
            unreadable.append(cid)
            continue
        if any(form in text for form in home_forms):
            with_home += 1
        mode = trace.get("mode")
        modes[str(mode)] += 1
        if mode not in TRACE_MODES:
            wrong_mode.append(f"{cid} ({mode})")
        identities[(trace.get("provider"), trace.get("model"), trace.get("effort"))] += 1
        for step in trace.get("steps") or []:
            if isinstance(step, dict) and step.get("type") == "model":
                served[str(step.get("served_by") or trace.get("model"))] += 1
        if rows is not None and cid in rows:
            recorded = trace.get("row")
            if not isinstance(recorded, dict) or any(str(recorded.get(k, "")) != str(rows[cid].get(k, "")) for k in header):
                stale.append(cid)
    if unreadable:
        report.problems.append(f"{len(unreadable)} trace(s) cannot be read: {_examples(unreadable)}")
    if wrong_mode:
        report.problems.append(f"{len(wrong_mode)} trace(s) are not from a model run (mode agent or agent_fallback): "
                               f"{_examples(wrong_mode)}")
    if stale:
        report.problems.append(f"{len(stale)} trace(s) record a row that differs from the output (stale): {_examples(stale)}")
    if found:
        report.notes.append("traces: " + ", ".join(f"{m} {n}" for m, n in sorted(modes.items())))
        report.notes.append("run identity (provider / model / effort): "
                            + "; ".join(f"{p} / {m} / {e or 'not sent'}: {n}" for (p, m, e), n in identities.most_common()))
        if served:
            report.notes.append("model calls by served model: " + ", ".join(f"{m} {n}" for m, n in served.most_common()))
    if len(identities) > 1:
        report.warnings.append("the traces come from more than one provider, model or effort setting")
    if modes.get("agent_fallback"):
        report.warnings.append(f"{modes['agent_fallback']} case(s) fell back to the deterministic baseline (agent_fallback)")
    if with_home:
        report.warnings.append(f"{with_home} trace(s) contain your home folder path; it ships with code.zip")


def _matching_line(text: str, name: str, expected: int | None, report: Report) -> None:
    m = MATCHING.search(text)
    if not m:
        report.problems.append(f"{name} has no 'Trace rows matching output' line; rerun code/evaluation/main.py")
    elif m.group(1) != m.group(2) or (expected is not None and int(m.group(2)) != expected):
        report.problems.append(f"{name} says trace rows matching output: {m.group(1)} of {m.group(2)}"
                               + (f" (expected {expected} of {expected})" if expected is not None else ""))


def check_reports(eval_dir: Path, ids: list[str] | None, output: Path, report: Report) -> None:
    expected = len(ids) if ids is not None else None
    evaluation, usage = eval_dir / "evaluation.md", eval_dir / "usage_report.md"
    for path in (evaluation, usage):
        if not path.is_file() or not path.read_text(encoding="utf-8", errors="replace").strip():
            report.problems.append(f"{path.name} is missing or empty (run code/evaluation/main.py after the full run)")
        elif output.is_file() and path.stat().st_mtime < output.stat().st_mtime:
            report.warnings.append(f"{path.name} is older than {output.name}; rerun code/evaluation/main.py if the run changed")
    if evaluation.is_file() and (text := evaluation.read_text(encoding="utf-8", errors="replace")).strip():
        verdicts = VERDICT_ROW.findall(text)
        seen = Counter(cid for cid, _ in verdicts)
        repeated = [c for c, n in seen.items() if n > 1]
        if repeated:
            report.problems.append(f"evaluation.md repeats verdicts for {_examples(repeated)}")
        if ids is not None:
            missing = [c for c in ids if c not in seen]
            extra = sorted(set(seen) - set(ids), key=_id_order)
            if missing:
                report.problems.append(f"evaluation.md has no verdict for {len(missing)} scored case(s): {_examples(missing)}")
            if extra:
                report.problems.append(f"evaluation.md has verdicts for {len(extra)} case(s) that are not scored: {_examples(extra)}")
        _matching_line(text, "evaluation.md", expected, report)
        counts = Counter(v for _, v in verdicts)
        report.notes.append(f"evaluation.md: {len(verdicts)} verdict rows ("
                            + ", ".join(f"{v} {counts.get(v, 0)}" for v in ("PASS", "REVIEW", "FAIL")) + ")")
    if usage.is_file() and (text := usage.read_text(encoding="utf-8", errors="replace")).strip():
        if expected is not None and f"Requests in the run: {expected}." not in text:
            report.problems.append(f"usage_report.md does not say 'Requests in the run: {expected}.'")
        _matching_line(text, "usage_report.md", expected, report)
        if "incomplete" in text.lower():
            report.problems.append("usage_report.md marks its totals incomplete (a model has no price); set ADPLAN_PRICE_INPUT "
                                   "and ADPLAN_PRICE_OUTPUT and rerun the evaluator")


def check_required(files: list[Path], report: Report) -> None:
    present = {p.as_posix() for p in files}
    missing = [name for name in REQUIRED_FILES if name not in present]
    if missing:
        report.problems.append(f"the archive would lack {', '.join(missing)}")


def secret_values(root: Path) -> dict[str, str]:
    """API keys and tokens from the environment and from .env beside code/: name -> value. Values stay in memory."""
    found: dict[str, str] = {}
    for name, value in os.environ.items():
        if SECRET_NAME.search(name.upper()) and len(value.strip()) >= 12:
            found[name] = value.strip()
    try:
        lines = (root / ".env").read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        lines = []
    for line in lines:
        m = SECRET_LINE.match(line)
        if m and SECRET_NAME.search(m.group(1).upper()):
            value = m.group(2).split(" #")[0].strip().strip("'\"")
            if len(value) >= 12:
                found.setdefault(m.group(1), value)
    return found


def check_secrets(code_dir: Path, files: list[Path], root: Path, report: Report) -> None:
    secrets = {name: value.encode("utf-8") for name, value in secret_values(root).items()}
    leaks: list[str] = []
    shaped: list[str] = []
    for rel in files:
        try:
            data = (code_dir / rel).read_bytes()
        except OSError:
            continue
        names = sorted(name for name, value in secrets.items() if value in data)
        if names:
            leaks.append(f"{rel.as_posix()} ({', '.join(names)})")
        elif KEY_SHAPE.search(data):
            shaped.append(rel.as_posix())
    if leaks:
        report.problems.append(f"API key values found in {_examples(leaks)}; remove them before packaging")
    if shaped:
        report.problems.append(f"text shaped like an API key in {_examples(shaped)}")


def run_checks(code_dir: Path, output: Path, dataset: Path, files: list[Path]) -> Report:
    report = Report()
    ids = scored_case_ids(dataset, report)
    header = contract_header(dataset)
    rows = check_output(output, header, ids, report)
    check_traces(code_dir / "traces", ids, rows, header, report)
    check_reports(code_dir / "evaluation", ids, output, report)
    check_required(files, report)
    check_secrets(code_dir, files, code_dir.parent, report)
    return report


# ---- staging and the archive -----------------------------------------------------


def stage(code_dir: Path, files: list[Path], stage_dir: Path) -> None:
    """Copy `files` into a fresh stage_dir. An existing stage_dir is cleared only if this script made it."""
    if stage_dir.exists():
        if any(stage_dir.iterdir()) and not (stage_dir / STAGE_MARKER).is_file():
            raise SystemExit(f"{stage_dir} exists and was not made by package.py; move it aside or pass --stage")
        shutil.rmtree(stage_dir)
    stage_dir.mkdir(parents=True)
    (stage_dir / STAGE_MARKER).write_text("Staged by code/package.py; cleared on the next run.\n", encoding="utf-8")
    for rel in files:
        target = stage_dir / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(code_dir / rel, target)


def write_zip(stage_dir: Path, files: list[Path], zip_path: Path) -> list[zipfile.ZipInfo]:
    """A fresh archive of the staged files with forward-slash names at its root, written to a temporary file and
    renamed over zip_path, then reopened and checked."""
    tmp = zip_path.with_name(zip_path.name + ".partial")
    names = [rel.as_posix() for rel in files]
    try:
        with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED, strict_timestamps=False) as zf:
            for rel, name in zip(files, names):
                zf.write(stage_dir / rel, arcname=name)
        os.replace(tmp, zip_path)
    finally:
        tmp.unlink(missing_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        bad = zf.testzip()
        infos = zf.infolist()
    listed = [i.filename for i in infos]
    problems = []
    if bad:
        problems.append(f"corrupt member {bad}")
    if listed != names:
        problems.append("the archive's file list differs from the staged files")
    if any("\\" in n or n.startswith("/") or ".." in n.split("/") for n in listed):
        problems.append("a member name is not a relative forward-slash path")
    if any(Path(n).suffix.lower() in ARCHIVE_SUFFIXES or n.split("/")[-1] == ".env" for n in listed):
        problems.append("the archive holds another archive or a .env file")
    if problems:
        raise SystemExit(f"{zip_path} failed its own check: {'; '.join(problems)}")
    return infos


def print_listing(infos: list[zipfile.ZipInfo], list_all: bool) -> None:
    traces = [i for i in infos if i.filename.startswith("traces/case_")]
    for info in infos:
        if list_all or info not in traces:
            print(f"  {info.file_size:>10,}  {info.filename}")
    if traces and not list_all:
        print(f"  {sum(i.file_size for i in traces):>10,}  traces/case_*.json ({len(traces)} files; --list-all lists them)")
    total = sum(i.file_size for i in infos)
    print(f"  {len(infos)} files, {_size(total)} uncompressed")


def smoke(zip_path: Path, dataset: Path, n: int) -> bool:
    """Unzip the archive as code/ in a temporary folder and run its documented command offline on n cases, with
    ADPLAN_DATASET pointing at the dataset. No model calls."""
    with tempfile.TemporaryDirectory(prefix="code-zip-smoke-", ignore_cleanup_errors=True) as tmp:
        target = Path(tmp) / "code"
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(target)
        missing = [name for name in ("README.md", "main.py", "requirements.txt") if not (target / name).is_file()]
        if missing:
            print(f"smoke: the extracted archive lacks {', '.join(missing)}")
            return False
        out = Path(tmp) / "smoke.csv"
        env = {**os.environ, "ADPLAN_DATASET": str(dataset.resolve()), "PYTHONUTF8": "1"}
        cmd = [sys.executable, "-X", "utf8", str(target / "main.py"), "--offline", "--limit", str(n),
               "--output", str(out), "--traces", str(Path(tmp) / "smoke-traces")]
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace",
                              timeout=900, cwd=tmp)
        if proc.returncode != 0 or not out.is_file():
            print(f"smoke: code/main.py --offline exited {proc.returncode}\n{proc.stderr[-2000:]}")
            return False
        with open(out, encoding="utf-8", newline="") as fh:
            rows = list(csv.DictReader(fh))
        print(f"smoke: unzipped to a temporary code/ folder and ran main.py --offline --limit {n}: {len(rows)} row(s) written")
        return len(rows) == n


# ---- main ------------------------------------------------------------------------


def parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--check-only", action="store_true", help="run every check and list what is missing; write nothing")
    p.add_argument("--smoke", type=int, default=0, metavar="N",
                   help="after writing code.zip, unzip it to a temporary folder and run N cases offline from it")
    p.add_argument("--list-all", action="store_true", help="list every trace file in the archive listing")
    p.add_argument("--code-dir", type=Path, default=CODE_DIR, help="folder to package (default: this script's folder)")
    p.add_argument("--output", type=Path, help="the run's CSV (default: output.csv beside the code folder)")
    p.add_argument("--dataset", type=Path, help="dataset folder (default: ADPLAN_DATASET, else dataset/ beside the code folder)")
    p.add_argument("--stage", type=Path, help="staging folder (default: submission-stage/ beside the code folder)")
    p.add_argument("--zip", type=Path, help="archive to write (default: code.zip beside the code folder)")
    args = p.parse_args(argv)
    if args.check_only and args.smoke:
        p.error("--smoke needs an archive; leave out --check-only")
    if args.smoke < 0:
        p.error("--smoke takes a positive number of cases")
    return args


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    code_dir = args.code_dir.resolve()
    root = code_dir.parent
    output = args.output or root / "output.csv"
    env_dataset = os.environ.get("ADPLAN_DATASET", "").strip()
    dataset = args.dataset or (Path(env_dataset).expanduser() if env_dataset else root / "dataset")
    stage_dir = args.stage or root / "submission-stage"
    zip_path = args.zip or root / "code.zip"
    csv.field_size_limit(2**31 - 1)

    files, skipped = collect(code_dir)
    report = run_checks(code_dir, output, dataset, files)
    size = sum((code_dir / rel).stat().st_size for rel in files)
    print(f"{'Would stage' if args.check_only else 'Staging'} {len(files)} files ({_size(size)}) from {code_dir}")
    if skipped:
        print(f"Left out: {_examples(skipped)}")
    for line in report.notes:
        print(f"  {line}")
    for line in report.warnings:
        print(f"WARNING: {line}")
    for line in report.problems:
        print(f"MISSING OR WRONG: {line}")
    if args.check_only:
        print("READY: every check holds." if not report.problems
              else f"NOT READY: {len(report.problems)} problem(s). Nothing was written (--check-only).")
        return 1 if report.problems else 0
    if report.problems:
        print(f"NOT READY: {len(report.problems)} problem(s). Nothing was staged or zipped.")
        return 1

    stage(code_dir, files, stage_dir)
    existed = zip_path.exists()
    infos = write_zip(stage_dir, files, zip_path)
    print(f"Wrote {zip_path} ({_size(zip_path.stat().st_size)}), a fresh archive"
          + (" that replaced the earlier one" if existed else "") + f", from {stage_dir}:")
    print_listing(infos, args.list_all)
    if args.smoke and not smoke(zip_path, dataset, args.smoke):
        print("NOT READY: the smoke run from the extracted archive failed.")
        return 1
    print("READY: upload code.zip with output.csv and chat_transcript.zip (SUBMISSION.md).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
