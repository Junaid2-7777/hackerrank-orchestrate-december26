# Solution: Are the Campaigns Working?

Status: scaffold only. The agent (`main.py`) and evaluator (`evaluation/main.py`) are not implemented yet.

## Setup

Requires Python 3.14 and, for video frame inspection, `ffmpeg` on `PATH`. Run from the repository root.

```bash
uv venv .venv
uv pip install --python .venv -r code/requirements.txt
```

Without `uv`: `python -m venv .venv`, then `.venv/Scripts/pip install -r code/requirements.txt` (Windows) or `.venv/bin/pip install -r code/requirements.txt`.

Copy `code/.env.example` to `.env` at the repository root and set `ANTHROPIC_API_KEY`.

## Run

```bash
.venv/Scripts/python code/main.py             # writes output.csv at the repo root (500 rows)
.venv/Scripts/python code/evaluation/main.py  # writes code/evaluation/evaluation.md and usage_report.md
```

## To document before submission

- How the agent uses completed comparisons and proposes tests.
- How the evaluator reviews evidence, reasoning and decision for each case.
- Model, cost, and any nondeterminism that affects reproducibility.
