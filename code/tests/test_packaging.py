"""code/package.py (what goes into code.zip and the checks before it is written) and the dataset location.

package.py is exercised on a small fake checkout in a temporary folder, never on the repo's own run files.
"""
from __future__ import annotations

import csv
import io
import json
import shutil
import sys
import zipfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import package  # noqa: E402
from adplan import data  # noqa: E402
from adplan.data import DatasetError, Store  # noqa: E402

HEADER = package.CONTRACT_HEADER
CASES = ("case_1", "case_2")
LEAKED_KEY = "adapt-0123456789abcdefghijklmnop"


def plan_row(case_id: str) -> dict:
    return {"case_id": case_id, "allocations_json": "[]", "unallocated_budget_usd": "100",
            "decision_metrics_json": '[{"ad_id":"ad_01"}]', "creative_recommendations_json": "[]", "comparisons_json": "[]",
            "evidence_refs_json": '[{"source_id":"case_1","detail":"x"}]', "rationale": "Nothing is funded."}


def write_csv(path: Path, rows: list[dict], lineterminator: str = "\n") -> None:
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=HEADER, lineterminator=lineterminator)
    writer.writeheader()
    writer.writerows(rows)
    path.write_bytes(buf.getvalue().encode("utf-8"))


def write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")


@pytest.fixture
def checkout(tmp_path) -> Path:
    """A checkout whose run is complete: two scored cases, their traces, the reports and the solution files."""
    root = tmp_path / "checkout"
    code = root / "code"
    write(root / "dataset" / "marketing_requests.csv", "case_id,campaign_id\n" + "".join(f"{c},camp_1\n" for c in CASES))
    write(root / "dataset" / "output.csv", ",".join(HEADER) + "\n")
    write_csv(root / "output.csv", [plan_row(c) for c in CASES])
    for name in ("README.md", "main.py", "requirements.txt", "package.py", "adplan/__init__.py", "adplan/engine.py",
                 "evaluation/main.py", "tests/test_x.py"):
        write(code / name, f"# {name}\n")
    write(code / ".env.example", "ADAPTION_API_KEY=\n")
    for c in CASES:
        trace = {"case_id": c, "mode": "agent", "provider": "adaption", "model": "qwen3.5-397b", "effort": None,
                 "steps": [{"type": "model", "served_by": "qwen3.5-397b"}], "row": plan_row(c)}
        write(code / "traces" / f"{c}.json", json.dumps(trace))
    write(code / "traces" / "usage.json", "{}")
    matching = f"Trace rows matching output: {len(CASES)} of {len(CASES)}."
    write(code / "evaluation" / "evaluation.md", f"# Evaluation\n\n- {matching}\n\n| case_id | verdict |\n| --- | --- |\n"
          + "".join(f"| {c} | PASS | PASS | PASS | PASS | ok | steps | |\n" for c in CASES))
    write(code / "evaluation" / "usage_report.md", f"# Token usage and cost\n\nRequests in the run: {len(CASES)}. "
          f"Plans by mode: agent {len(CASES)}.\n{matching}\n")
    # What must stay out of the archive.
    write(code / ".env", f"ADAPTION_API_KEY={LEAKED_KEY}\n")
    write(code / ".env.local", "X=1\n")
    write(code / "adplan" / "__pycache__" / "engine.cpython-314.pyc", "compiled")
    write(code / ".pytest_cache" / "README.md", "cache")
    write(code / "traces-dev" / "case_1.json", "{}")
    write(code / "traces-cases" / "case_2.json", "{}")
    write(code / "traces" / ".case_1.json.123.456.tmp", "half")
    write(code / "output.dev.csv", "case_id\n")
    write(code / "old.zip", "zip")
    write(code / "frames.tar.gz", "tgz")
    return root


def run(root: Path, *extra: str) -> int:
    return package.main(["--code-dir", str(root / "code"), *extra])


def test_a_complete_run_is_zipped_with_only_the_solution(checkout, capsys):
    assert run(checkout) == 0
    out = capsys.readouterr().out
    assert "READY" in out and "Wrote" in out
    with zipfile.ZipFile(checkout / "code.zip") as zf:
        names = zf.namelist()
        assert zf.testzip() is None
    assert names == sorted(names)
    for needed in ("README.md", "main.py", "requirements.txt", ".env.example", "package.py", "adplan/__init__.py",
                   "evaluation/main.py", "evaluation/evaluation.md", "evaluation/usage_report.md", "tests/test_x.py",
                   "traces/case_1.json", "traces/case_2.json", "traces/usage.json"):
        assert needed in names, needed
    for name in names:
        assert "\\" not in name and not name.startswith(("traces-dev/", "traces-cases/", ".pytest_cache/"))
        assert "__pycache__" not in name and not name.endswith((".tmp", ".zip", ".gz", ".pyc"))
        assert name not in (".env", ".env.local", "output.dev.csv", package.STAGE_MARKER)
    staged = checkout / "submission-stage"
    assert (staged / "main.py").is_file() and (staged / package.STAGE_MARKER).is_file()
    assert not (checkout / "code.zip.partial").exists()

    # A second run replaces the stage it made and writes a fresh archive.
    assert run(checkout) == 0
    assert "replaced the earlier one" in capsys.readouterr().out


def test_check_only_lists_what_is_missing_and_writes_nothing(checkout, capsys):
    (checkout / "output.csv").unlink()
    (checkout / "code" / "traces" / "case_2.json").unlink()
    write(checkout / "code" / "evaluation" / "evaluation.md", "")
    assert run(checkout, "--check-only") == 1
    out = capsys.readouterr().out
    assert "missing output.csv" in out
    assert "traces/ is missing 1 of 2 scored case(s): case_2" in out
    assert "evaluation.md is missing or empty" in out
    assert "NOT READY" in out and "Nothing was written" in out
    assert not (checkout / "code.zip").exists() and not (checkout / "submission-stage").exists()


def test_check_only_on_a_complete_run_says_ready(checkout, capsys):
    assert run(checkout, "--check-only") == 0
    out = capsys.readouterr().out
    assert "READY: every check holds." in out
    assert "adaption / qwen3.5-397b / not sent: 2" in out
    assert not (checkout / "code.zip").exists()


@pytest.mark.parametrize("breakage, message", [
    ("stale", "record a row that differs from the output (stale): case_1"),
    ("offline", "not from a model run (mode agent or agent_fallback): case_1 (offline)"),
    ("extra_trace", "trace(s) of cases that are not scored: case_9"),
    ("crlf", "CRLF line endings"),
    ("header", "header is"),
    ("json_cell", "allocations_json is not a single-line JSON array of objects in 1 row(s): case_2"),
    ("verdict", "evaluation.md has no verdict for 1 scored case(s): case_2"),
    ("requests", "usage_report.md does not say 'Requests in the run: 2.'"),
    ("matching", "usage_report.md says trace rows matching output: 1 of 2"),
    ("unpriced", "marks its totals incomplete"),
    ("readme", "the archive would lack README.md"),
])
def test_each_check_blocks_the_archive(checkout, capsys, breakage, message):
    code = checkout / "code"
    if breakage == "stale":
        trace = json.loads((code / "traces" / "case_1.json").read_text(encoding="utf-8"))
        trace["row"]["rationale"] = "An earlier plan."
        write(code / "traces" / "case_1.json", json.dumps(trace))
    elif breakage == "offline":
        trace = json.loads((code / "traces" / "case_1.json").read_text(encoding="utf-8"))
        write(code / "traces" / "case_1.json", json.dumps({**trace, "mode": "offline"}))
    elif breakage == "extra_trace":
        shutil.copy(code / "traces" / "case_1.json", code / "traces" / "case_9.json")
    elif breakage == "crlf":
        write_csv(checkout / "output.csv", [plan_row(c) for c in CASES], lineterminator="\r\n")
    elif breakage == "header":
        text = (checkout / "output.csv").read_text(encoding="utf-8").replace("rationale", "reasoning", 1)
        write(checkout / "output.csv", text)
    elif breakage == "json_cell":
        rows = [plan_row(c) for c in CASES]
        rows[1]["allocations_json"] = '{"ad_id": "ad_01"}'
        write_csv(checkout / "output.csv", rows)
        for row in rows:          # keep the traces matching, so only the cell check fires
            trace = json.loads((code / "traces" / f"{row['case_id']}.json").read_text(encoding="utf-8"))
            write(code / "traces" / f"{row['case_id']}.json", json.dumps({**trace, "row": row}))
    elif breakage == "verdict":
        text = (code / "evaluation" / "evaluation.md").read_text(encoding="utf-8")
        write(code / "evaluation" / "evaluation.md", text.replace("| case_2 | PASS", "| case_x | PASS"))
    elif breakage == "requests":
        text = (code / "evaluation" / "usage_report.md").read_text(encoding="utf-8")
        write(code / "evaluation" / "usage_report.md", text.replace("Requests in the run: 2.", "Requests in the run: 37."))
    elif breakage == "matching":
        text = (code / "evaluation" / "usage_report.md").read_text(encoding="utf-8")
        write(code / "evaluation" / "usage_report.md", text.replace("matching output: 2 of 2", "matching output: 1 of 2"))
    elif breakage == "unpriced":
        with open(code / "evaluation" / "usage_report.md", "a", encoding="utf-8", newline="\n") as fh:
            fh.write("| Estimated cost (USD) | 0.00 (incomplete: unpriced some-model) |\n")
    elif breakage == "readme":
        (code / "README.md").unlink()
    assert run(checkout) == 1
    out = capsys.readouterr().out
    assert message in out, out
    assert "Nothing was staged or zipped" in out
    assert not (checkout / "code.zip").exists() and not (checkout / "submission-stage").exists()


def test_an_api_key_in_a_staged_file_blocks_the_archive_without_printing_it(checkout, capsys, monkeypatch):
    for name in list(package.os.environ):
        if package.SECRET_NAME.search(name.upper()):
            monkeypatch.delenv(name, raising=False)
    write(checkout / ".env", f"ADAPTION_API_KEY={LEAKED_KEY}\n")
    write(checkout / "code" / "adplan" / "engine.py", f'KEY = "{LEAKED_KEY}"\n')
    assert run(checkout) == 1
    out = capsys.readouterr().out
    assert "API key values found in adplan/engine.py (ADAPTION_API_KEY)" in out
    assert LEAKED_KEY not in out
    assert not (checkout / "code.zip").exists()


def test_a_stage_folder_the_script_did_not_make_is_never_cleared(checkout):
    keep = checkout / "submission-stage" / "notes.txt"
    write(keep, "mine")
    with pytest.raises(SystemExit, match="was not made by package.py"):
        run(checkout)
    assert keep.read_text(encoding="utf-8") == "mine" and not (checkout / "code.zip").exists()


def test_smoke_needs_an_archive():
    with pytest.raises(SystemExit):
        package.parse_args(["--check-only", "--smoke", "2"])


# ---- dataset location (adplan/data.py) ----------------------------------------------


def test_a_missing_dataset_names_the_folder_and_the_fix(tmp_path, monkeypatch):
    monkeypatch.delenv(data.DATASET_ENV, raising=False)
    with pytest.raises(DatasetError) as info:
        Store(tmp_path / "nowhere")
    text = str(info.value)
    assert str(tmp_path / "nowhere") in text and "marketing_requests.csv" in text
    assert "unzip code.zip as code/" in text and "ADPLAN_DATASET" in text
    assert isinstance(info.value, FileNotFoundError)


def test_adplan_dataset_points_the_store_elsewhere(tmp_path, monkeypatch):
    monkeypatch.setenv(data.DATASET_ENV, str(tmp_path))
    assert data.dataset_dir() == tmp_path
    with pytest.raises(DatasetError, match="ADPLAN_DATASET points to"):
        Store()
    monkeypatch.setenv(data.DATASET_ENV, str(data.DEFAULT_DATASET))
    assert len(Store().scored) == 500
    monkeypatch.delenv(data.DATASET_ENV)
    assert data.dataset_dir() == data.DEFAULT_DATASET
