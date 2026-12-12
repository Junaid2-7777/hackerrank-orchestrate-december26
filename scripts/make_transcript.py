#!/usr/bin/env python3
"""Build the chat transcript upload for the Orchestrate submission.

Stages the Claude Code history for this checkout into agent-trace/claude-code/,
redacts secrets and private data in the staged copies, writes agent-trace.zip and
chat_transcript.zip at the repository root, and verifies both archives. Standard
library only. It lives outside code/ so it is not shipped in code.zip.

    python -X utf8 scripts/make_transcript.py               # stage, scan, zip, verify
    python -X utf8 scripts/make_transcript.py --check-only  # stage and scan, no zips

Sources, read only (the originals are never opened for writing):
    %USERPROFILE%/.claude/projects/<encoded checkout path>/
        <session-id>.jsonl   a session transcript, included when any record's cwd
                             is this checkout or a path inside it
        <session-id>/        that session's subagents/, workflows/, tool-results/
                             and metadata, copied with their relative structure
    Readable /export files (*.txt) at the repository root, plus any --export FILE.

Excluded: memory/ (auto-memory notes, not a transcript), sessions that never ran in
this checkout, and anything else in the project folder that is not a session.

Redaction targets: values longer than 8 characters from the repo-root .env, generic
key patterns (sk-, sk-ant-, Bearer, AWS, GitHub, Google, private key blocks), the
and private literals: TRANSCRIPT_PRIVATE (comma separated) from the environment or the
gitignored .env, and any --private VALUE. Nothing private is stored in this file. Email
addresses among the private literals are also matched inside longer tokens.
Matches become [REDACTED:<kind>]; JSONL lines stay valid JSON. Only counts are
printed, never a matched value.

agent-trace.zip holds agent-trace/claude-code/... (the layout of
`python -m zipfile -c agent-trace.zip agent-trace/`). chat_transcript.zip holds
exactly log.txt and agent-trace.zip at its root. Exit status: 0 ok, 1 a check
failed, 2 setup error.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import time
import zipfile
from collections import Counter
from pathlib import Path

STAGE_DIR = "agent-trace"
TOOL_DIR = "claude-code"
TRACE_ZIP = "agent-trace.zip"
OUTER_ZIP = "chat_transcript.zip"
LOG_NAME = "log.txt"


UUID_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9\-]+(?:\.[A-Za-z0-9\-]+)+")

# Start-of-token boundary that also accepts a token right after a literal escape
# such as \n inside doubly encoded text.
_B = r"(?:(?<![A-Za-z0-9])|(?<=\\[nrtbf]))"

# (kind, regex, group to redact (0 = whole match), require a digit in the value)
PATTERNS = [
    ("private_key", re.compile(
        r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----", re.S), 0, False),
    ("anthropic_key", re.compile(_B + r"sk-ant-[A-Za-z0-9_\-]{20,}"), 0, True),
    ("sk_key", re.compile(_B + r"sk-[A-Za-z0-9_\-]{20,}"), 0, True),
    ("github_token", re.compile(
        _B + r"(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{40,})"), 0, False),
    ("google_api_key", re.compile(_B + r"AIza[0-9A-Za-z_\-]{35}"), 0, False),
    ("aws_access_key_id", re.compile(_B + r"(?:AKIA|ASIA)[A-Z0-9]{16}(?![A-Za-z0-9])"), 0, False),
    ("aws_secret_key", re.compile(
        r"(?i)(aws_secret_access_key[\"'\s]*[:=]\s*[\"']?)([A-Za-z0-9/+=]{40})"), 2, False),
    ("bearer_token", re.compile(_B + r"(?i:bearer)\s+([A-Za-z0-9\-._~+/]{20,}=*)"), 1, True),
]

TRIGGER_PARTS = [r"sk-", r"(?i:bearer)", r"AKIA", r"ASIA", r"gh[pousr]_", r"github_pat_",
                 r"AIza", r"PRIVATE KEY", r"(?i:aws_secret)", r"@"]


def human(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return str(n)


def is_jsonl(name: str) -> bool:
    return name.endswith(".jsonl") or ".jsonl." in name


def is_json(name: str) -> bool:
    return name.endswith(".json")


# --------------------------------------------------------------------------- scanner


class Scanner:
    """Finds and redacts secrets. Counts hits per kind in self.counts."""

    def __init__(self, env_values: dict[str, str], private_literals: list[str]):
        self.counts: Counter = Counter()
        self._clean_emails: set[str] = set()  # email-like tokens already checked
        self.email_digests = {hashlib.sha256(v.strip().lower().encode()).hexdigest()
                              for v in private_literals if "@" in v}
        literals =[(f"env:{k}", v, 0) for k, v in env_values.items()]
        literals += [("private_literal", v, re.I) for v in private_literals]
        literals.sort(key=lambda t: -len(t[1]))
        self.literals = [(kind, re.compile(re.escape(v), flags)) for kind, v, flags in literals]
        trig = list(TRIGGER_PARTS)
        for _, v, flags in literals:
            for form in {v, json.dumps(v)[1:-1], json.dumps(v, ensure_ascii=False)[1:-1]}:
                trig.append(("(?i:%s)" if flags else "%s") % re.escape(form))
        self.trigger = re.compile("|".join(trig))
        self.literal_kinds = sorted({k for k, _, _ in literals})

    def take(self) -> Counter:
        c, self.counts = self.counts, Counter()
        return c

    def _hit(self, kind: str) -> str:
        self.counts[kind] += 1
        return f"[REDACTED:{kind}]"

    def _pattern_sub(self, kind: str, group: int, need_digit: bool):
        def sub(m: re.Match) -> str:
            value = m.group(group)
            if need_digit and not any(c.isdigit() for c in value):
                return m.group(0)
            whole, base = m.group(0), m.start()
            s, e = m.span(group)
            return whole[: s - base] + self._hit(kind) + whole[e - base:]
        return sub

    def _email_sub(self, m: re.Match) -> str:
        token = m.group(0)
        if token in self._clean_emails:
            return token
        local, domain = token.split("@", 1)
        labels = domain.split(".")
        # Also try suffixes of the local part (text such as "\njunaid@...") and
        # shorter domains, so escapes or trailing text cannot hide the address.
        for i in range(len(local)):
            for j in range(len(labels), 1, -1):
                cand = f"{local[i:]}@{'.'.join(labels[:j])}".lower()
                if hashlib.sha256(cand.encode()).hexdigest() in self.email_digests:
                    rest = "." + ".".join(labels[j:]) if j < len(labels) else ""
                    return local[:i] + self._hit("private_email") + rest
        self._clean_emails.add(token)
        return token

    def redact(self, text: str) -> str:
        if not text:
            return text
        for kind, rx in self.literals:
            text = rx.sub(lambda m, k=kind: self._hit(k), text)
        for kind, rx, group, need_digit in PATTERNS:
            text = rx.sub(self._pattern_sub(kind, group, need_digit), text)
        if "@" in text and self.email_digests:
            text = EMAIL_RE.sub(self._email_sub, text)
        return text

    def redact_obj(self, obj):
        if isinstance(obj, str):
            return self.redact(obj)
        if isinstance(obj, list):
            return [self.redact_obj(x) for x in obj]
        if isinstance(obj, dict):
            return {(self.redact(k) if isinstance(k, str) else k): self.redact_obj(v)
                    for k, v in obj.items()}
        return obj


def dump_compact(obj) -> bytes:
    try:
        return json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    except UnicodeEncodeError:  # lone surrogates: fall back to \u escapes
        return json.dumps(obj, ensure_ascii=True, separators=(",", ":")).encode("ascii")


def redact_file(name: str, data: bytes, sc: Scanner) -> tuple[bytes, dict]:
    """Return (redacted bytes, notes). Counts accumulate in sc.counts."""
    notes: dict = {}
    if is_jsonl(name):
        complete = data.endswith(b"\n")
        lines = data.split(b"\n")
        if complete:
            lines.pop()
        out = []
        for idx, raw in enumerate(lines):
            text = raw.decode("utf-8", errors="surrogateescape")
            if not text.strip():
                out.append(raw)
                continue
            try:
                obj = json.loads(text)
            except ValueError:
                if idx == len(lines) - 1 and not complete:
                    notes["dropped_partial_last_line"] = True  # still being written
                    continue
                out.append(sc.redact(text).encode("utf-8", errors="surrogateescape"))
                continue
            if not sc.trigger.search(text):
                out.append(raw)
                continue
            before = sum(sc.counts.values())
            new = sc.redact_obj(obj)
            out.append(raw if sum(sc.counts.values()) == before else dump_compact(new))
        return (b"\n".join(out) + b"\n") if out else b"", notes

    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        before = sum(sc.counts.values())
        sc.redact(data.decode("latin-1"))
        if sum(sc.counts.values()) != before:
            notes["binary_with_secret"] = True
        notes["binary"] = True
        return data, notes

    if is_json(name):
        try:
            obj = json.loads(text)
        except ValueError:
            obj = None
        if obj is not None:
            if not sc.trigger.search(text):
                return data, notes
            before = sum(sc.counts.values())
            new = sc.redact_obj(obj)
            if sum(sc.counts.values()) == before:
                return data, notes
            indent = 2 if re.match(r"\s*[\[{]\s*\n", text) else None
            sep = None if indent else (",", ":")
            return json.dumps(new, ensure_ascii=False, indent=indent, separators=sep).encode(
                "utf-8", errors="surrogatepass"), notes

    new_text = sc.redact(text)
    return (data if new_text == text else new_text.encode("utf-8")), notes


def scan_content(name: str, data: bytes, sc: Scanner) -> tuple[Counter, list[str]]:
    """Count remaining secrets (raw text and parsed JSON strings) and parse errors."""
    errors: list[str] = []
    sc.take()
    text = data.decode("utf-8", errors="surrogateescape")
    sc.redact(text)
    found = sc.take()
    if is_jsonl(name):
        for n, line in enumerate(text.split("\n")[:-1] if text.endswith("\n") else text.split("\n"), 1):
            try:
                obj = json.loads(line)
            except ValueError:
                errors.append(f"line {n} is not valid JSON")
                continue
            if sc.trigger.search(line):
                sc.redact_obj(obj)
        if not text.endswith("\n") and text:
            errors.append("missing trailing newline")
    elif is_json(name):
        try:
            sc.redact_obj(json.loads(text))
        except ValueError:
            errors.append("not valid JSON")
    found.update(sc.take())
    return found, errors


# --------------------------------------------------------------------------- selection


def read_env(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#") or "=" not in s:
            continue
        if s.startswith("export "):
            s = s[7:].lstrip()
        key, val = s.split("=", 1)
        val = val.strip()
        if val[:1] in ("'", '"') and val.endswith(val[:1]) and len(val) >= 2:
            val = val[1:-1]
        else:
            val = re.split(r"\s+#", val, maxsplit=1)[0].strip()
        if len(val) > 8:
            values[key.strip()] = val
    return values


def encode_project_dir(repo_root: Path) -> str:
    return re.sub(r"[^A-Za-z0-9]", "-", str(repo_root))


def inside(path: str, root: Path) -> bool:
    p = os.path.normcase(os.path.normpath(path))
    r = os.path.normcase(os.path.normpath(str(root)))
    return p == r or p.startswith(r.rstrip(os.sep) + os.sep)


def inspect_jsonl(path: Path) -> dict:
    cwds: Counter = Counter()
    stamps: list[str] = []
    records = 0
    with path.open("rb") as fh:
        for raw in fh:
            try:
                rec = json.loads(raw)
            except ValueError:
                continue
            records += 1
            if isinstance(rec, dict):
                if isinstance(rec.get("cwd"), str):
                    cwds[rec["cwd"]] += 1
                if isinstance(rec.get("timestamp"), str):
                    stamps.append(rec["timestamp"])
    return {"records": records, "cwds": cwds,
            "first": min(stamps) if stamps else None, "last": max(stamps) if stamps else None}


def tree_files(root: Path) -> list[Path]:
    return sorted(p for p in root.rglob("*") if p.is_file())


def select_sources(project_dir: Path, repo_root: Path) -> tuple[list[dict], list[tuple[str, str]]]:
    included: list[dict] = []
    excluded: list[tuple[str, str]] = []
    entries = sorted(project_dir.iterdir(), key=lambda p: p.name)
    session_ids = {p.stem for p in entries if p.is_file() and p.suffix == ".jsonl"}
    for p in entries:
        if p.is_file() and p.suffix == ".jsonl":
            info = inspect_jsonl(p)
            here = sum(n for cwd, n in info["cwds"].items() if inside(cwd, repo_root))
            if info["records"] == 0:
                excluded.append((p.name, "no parseable records"))
            elif here == 0:
                other = ", ".join(sorted(info["cwds"])) or "none recorded"
                excluded.append((p.name, f"no record ran in this checkout (cwd: {other})"))
            else:
                folder = project_dir / p.stem
                included.append({"id": p.stem, "jsonl": p, "folder": folder if folder.is_dir() else None,
                                 "info": info, "records_here": here})
        elif p.is_dir() and p.name == "memory":
            excluded.append((p.name + "/", "auto-memory notes, not a session transcript"))
        elif p.is_dir() and p.name in session_ids:
            continue  # reported with its session
        elif p.is_dir() and UUID_RE.match(p.name):
            excluded.append((p.name + "/", "session folder without its main transcript"))
        else:
            excluded.append((p.name + ("/" if p.is_dir() else ""), "not a session transcript"))
    return included, excluded


def find_exports(repo_root: Path, explicit: list[str]) -> list[Path]:
    tracked: set[str] = set()
    try:
        out = subprocess.run(["git", "-C", str(repo_root), "ls-files"], capture_output=True,
                             text=True, check=True).stdout
        tracked = {line for line in out.splitlines() if "/" not in line}
    except (OSError, subprocess.CalledProcessError):
        pass
    found = []
    for p in sorted(repo_root.iterdir()):
        if not p.is_file() or p.name == LOG_NAME or p.suffix.lower() != ".txt" or p.name in tracked:
            continue
        with p.open("rb") as fh:
            head = fh.read(4096).decode("utf-8", errors="replace")
        if re.match(r"^\d{4}-\d{2}-\d{2}", p.name) or "Claude Code" in head:
            found.append(p)
    for e in explicit:
        q = Path(e).resolve()
        if not q.is_file():
            raise SystemExit(f"error: --export file not found: {e}")
        if q not in found:
            found.append(q)
    return found


# --------------------------------------------------------------------------- build


def stage(repo_root: Path, sessions: list[dict], exports: list[Path], sc: Scanner) -> tuple[Path, list, list[str]]:
    stage_root = repo_root / STAGE_DIR
    dest_root = stage_root / TOOL_DIR
    if not inside(str(dest_root), repo_root) or dest_root.resolve() == repo_root.resolve():
        raise SystemExit("error: refusing to stage outside the repository")
    if dest_root.exists():
        shutil.rmtree(dest_root)
    dest_root.mkdir(parents=True)

    jobs: list[tuple[Path, Path]] = []
    for s in sessions:
        jobs.append((s["jsonl"], dest_root / s["jsonl"].name))
        if s["folder"]:
            for f in tree_files(s["folder"]):
                jobs.append((f, dest_root / s["id"] / f.relative_to(s["folder"])))
    for e in exports:
        jobs.append((e, dest_root / e.name))
    # Anything else already in agent-trace/ (another tool's traces) is scanned in place.
    for f in tree_files(stage_root):
        if not inside(str(f), dest_root):
            jobs.append((f, f))

    report = []
    problems: list[str] = []
    for src, dst in jobs:
        data = src.read_bytes()  # originals are only ever read
        sc.take()
        new, notes = redact_file(dst.name, data, sc)
        counts = sc.take()
        dst.parent.mkdir(parents=True, exist_ok=True)
        if src != dst or new != data:
            dst.write_bytes(new)
        if src != dst:
            shutil.copystat(src, dst)
        rel = dst.relative_to(repo_root).as_posix()
        report.append((rel, len(new), counts, notes))
        if notes.get("binary_with_secret"):
            problems.append(f"{rel}: binary file contains a secret and cannot be redacted")
        elif notes.get("binary"):
            print(f"  note: {rel} is binary; review it by hand")
    return stage_root, report, problems


def check_staged(stage_root: Path, sc: Scanner) -> list[str]:
    problems = []
    for f in tree_files(stage_root):
        found, errors = scan_content(f.name, f.read_bytes(), sc)
        rel = f.relative_to(stage_root.parent).as_posix()
        problems += [f"{rel}: {e}" for e in errors]
        problems += [f"{rel}: {n} unredacted {k} remain" for k, n in sorted(found.items()) if n]
    return problems


def write_zip(out: Path, members: list[tuple[Path, str]]) -> None:
    """Write members (path, arcname) to a temp file, then replace out in one step."""
    tmp = out.with_name(out.name + ".tmp")
    try:
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zf:
            for path, arc in members:
                zf.write(path, arc)
        os.replace(tmp, out)
    finally:
        if tmp.exists():
            tmp.unlink()


def zip_dir(stage_root: Path, out: Path) -> None:
    base = stage_root.parent
    members = [(stage_root, stage_root.name + "/")]
    for p in sorted(stage_root.rglob("*")):
        arc = p.relative_to(base).as_posix()
        members.append((p, arc + "/" if p.is_dir() else arc))
    write_zip(out, members)


def zip_outer(repo_root: Path) -> None:
    write_zip(repo_root / OUTER_ZIP, [(repo_root / LOG_NAME, LOG_NAME), (repo_root / TRACE_ZIP, TRACE_ZIP)])


def list_zip(label: str, zf: zipfile.ZipFile) -> None:
    infos = zf.infolist()
    files = [i for i in infos if not i.is_dir()]
    print(f"\n{label}: {len(files)} files, {len(infos) - len(files)} directories")
    print(f"  {'size':>10}  {'packed':>10}  name")
    for i in infos:
        print(f"  {i.file_size:>10}  {i.compress_size:>10}  {i.filename}")


def verify(repo_root: Path, stage_root: Path, sc: Scanner) -> list[str]:
    problems: list[str] = []
    trace_path, outer_path = repo_root / TRACE_ZIP, repo_root / OUTER_ZIP
    for p in (trace_path, outer_path):
        if not zipfile.is_zipfile(p):
            problems.append(f"{p.name} does not open as a ZIP")
    if problems:
        return problems

    with zipfile.ZipFile(outer_path) as outer:
        list_zip(OUTER_ZIP, outer)
        if outer.testzip() is not None:
            problems.append(f"{OUTER_ZIP}: CRC check failed")
        names = outer.namelist()
        if sorted(names) != sorted([LOG_NAME, TRACE_ZIP]):
            problems.append(f"{OUTER_ZIP}: root entries are {names}, expected log.txt and agent-trace.zip")
        log_bytes = outer.read(LOG_NAME) if LOG_NAME in names else b""
        inner_bytes = outer.read(TRACE_ZIP) if TRACE_ZIP in names else b""
    if log_bytes != (repo_root / LOG_NAME).read_bytes():
        problems.append(f"{OUTER_ZIP}: log.txt differs from the file on disk")
    if inner_bytes != trace_path.read_bytes():
        problems.append(f"{OUTER_ZIP}: agent-trace.zip differs from the file on disk")

    found, errors = scan_content(LOG_NAME, log_bytes, sc)
    problems += [f"{OUTER_ZIP}/log.txt: {n} {k} found (fix log.txt by hand)" for k, n in sorted(found.items()) if n]
    if b"SESSION START" not in log_bytes:
        print("  warning: log.txt has no SESSION START entry")

    staged = {p.relative_to(repo_root).as_posix() for p in tree_files(stage_root)}
    with zipfile.ZipFile(io.BytesIO(inner_bytes)) as inner:
        list_zip(TRACE_ZIP + " (read from inside " + OUTER_ZIP + ")", inner)
        if inner.testzip() is not None:
            problems.append(f"{TRACE_ZIP}: CRC check failed")
        files = []
        for info in inner.infolist():
            n = info.filename
            if "\\" in n or n.startswith("/") or ".." in n.split("/") or not n.startswith(STAGE_DIR + "/"):
                problems.append(f"{TRACE_ZIP}: bad entry path {n!r}")
            if not info.is_dir():
                files.append(n)
        if set(files) != staged:
            problems.append(f"{TRACE_ZIP}: entries do not match the staged files "
                            f"({len(set(files) - staged)} extra, {len(staged - set(files))} missing)")
        total = Counter()
        jsonl_lines = 0
        for n in files:
            data = inner.read(n)
            found, errors = scan_content(n, data, sc)
            if is_jsonl(n):
                jsonl_lines += data.count(b"\n")
            total.update(found)
            problems += [f"{TRACE_ZIP}/{n}: {e}" for e in errors]
            problems += [f"{TRACE_ZIP}/{n}: {c} {k} found after redaction" for k, c in sorted(found.items()) if c]
    print(f"\nrescan of zipped content: {len(files)} files, {jsonl_lines} JSONL lines parsed, "
          f"{sum(total.values())} secret or private-email hits")
    return problems


# --------------------------------------------------------------------------- main


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
    repo_default = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--check-only", action="store_true", help="stage and scan, do not write zips")
    ap.add_argument("--repo-root", type=Path, default=repo_default)
    ap.add_argument("--project-dir", type=Path, default=None,
                    help="Claude Code project history folder (default: derived from the repo path)")
    ap.add_argument("--env-file", type=Path, default=None, help="default: <repo>/.env")
    ap.add_argument("--private", action="append", default=[], metavar="VALUE",
                    help="extra literal to redact (repeatable); also TRANSCRIPT_PRIVATE=a,b")
    ap.add_argument("--export", action="append", default=[], metavar="FILE",
                    help="readable /export file to include (repeatable)")
    args = ap.parse_args()

    repo_root = args.repo_root.resolve()
    home = Path(os.environ.get("USERPROFILE") or Path.home())
    project_dir = (args.project_dir or home / ".claude" / "projects" / encode_project_dir(repo_root)).resolve()
    env_file = args.env_file or repo_root / ".env"
    if not project_dir.is_dir():
        print(f"error: Claude Code project folder not found: {project_dir}")
        return 2
    if not (repo_root / LOG_NAME).is_file() and not args.check_only:
        print(f"error: {LOG_NAME} not found at the repository root")
        return 2

    env_values = read_env(env_file)
    private_env = env_values.pop("TRANSCRIPT_PRIVATE", "") + "," + os.environ.get("TRANSCRIPT_PRIVATE", "")
    extra = [v.strip() for v in private_env.split(",") if v.strip()]
    if not extra and not args.private:
        print("warning: no private literals set (TRANSCRIPT_PRIVATE in .env or the environment, or --private)")
    sc = Scanner(env_values, args.private + extra)
    print(f"repo root:      {repo_root}")
    print(f"project folder: {project_dir}")
    print(f"redaction rules: {len(env_values)} .env value(s) ({', '.join(sorted(env_values)) or 'none'}), "
          f"{len(PATTERNS)} key patterns, "
          f"{len(args.private) + len(extra)} extra literal(s)")

    sessions, excluded = select_sources(project_dir, repo_root)
    exports = find_exports(repo_root, args.export)
    print("\nselection:")
    now = time.time()
    for s in sessions:
        info = s["info"]
        files = tree_files(s["folder"]) if s["folder"] else []
        sub = [f for f in files if is_jsonl(f.name) and f.name.startswith("agent-")]
        wf = [f for f in sub if "workflows" in f.relative_to(s["folder"]).parts]
        size = s["jsonl"].stat().st_size + sum(f.stat().st_size for f in files)
        age = (now - max([s["jsonl"].stat().st_mtime] + [f.stat().st_mtime for f in files])) / 60
        print(f"  INCLUDE {s['jsonl'].name}: {info['records']} records, {s['records_here']} with cwd in "
              f"this checkout, {info['first']} .. {info['last']}")
        print(f"          + {s['id']}/: {len(files)} files ({len(sub) - len(wf)} subagent and {len(wf)} "
              f"workflow agent transcripts), {human(size)} with the main transcript")
        if age < 10:
            print(f"          note: modified {age:.1f} min ago, session may still be open; rerun after it closes")
    for name, why in excluded:
        print(f"  EXCLUDE {name}: {why}")
    for e in exports:
        print(f"  INCLUDE export {e.name}")
    if not exports:
        print("  (no /export readable exports found at the repository root)")
    if not sessions:
        print("error: no session ran in this checkout")
        return 2

    print("\nstaging and redacting:")
    stage_root, report, problems = stage(repo_root, sessions, exports, sc)
    total = Counter()
    staged_bytes = 0
    for rel, size, counts, notes in report:
        staged_bytes += size
        total.update(counts)
        if counts:
            print(f"  {rel}: " + ", ".join(f"{k}={n}" for k, n in sorted(counts.items())))
        if notes.get("dropped_partial_last_line"):
            print(f"  {rel}: dropped an incomplete last line (file was being written)")
    print(f"  staged {len(report)} files, {human(staged_bytes)} in {stage_root.relative_to(repo_root).as_posix()}/")
    print("  redactions by kind: " + (", ".join(f"{k}={n}" for k, n in sorted(total.items())) or "none"))

    problems += check_staged(stage_root, sc)
    print(f"  staged copies rescanned: {'clean' if not problems else str(len(problems)) + ' problem(s)'}")

    log_path = repo_root / LOG_NAME
    if log_path.is_file():
        found, _ = scan_content(LOG_NAME, log_path.read_bytes(), sc)
        if sum(found.values()):
            problems += [f"log.txt: {n} {k} found (fix log.txt by hand)" for k, n in sorted(found.items()) if n]
        else:
            print("  log.txt scanned: clean")

    if not args.check_only and not problems:
        zip_dir(stage_root, repo_root / TRACE_ZIP)
        zip_outer(repo_root)
        print(f"\nwrote {TRACE_ZIP} ({human((repo_root / TRACE_ZIP).stat().st_size)}) and "
              f"{OUTER_ZIP} ({human((repo_root / OUTER_ZIP).stat().st_size)})")
        problems += verify(repo_root, stage_root, sc)
    elif args.check_only:
        print("\n--check-only: no zips written")

    if problems:
        print(f"\nFAILED ({len(problems)}):")
        for p in problems:
            print(f"  - {p}")
        return 1
    print("\nOK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
