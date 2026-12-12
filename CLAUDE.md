# CLAUDE.md

@AGENTS.md

AGENTS.md above is the challenge's own instruction file (logging format, run checks, submission). Everything below is specific to this fork.

## What this is

HackerRank Orchestrate December 2026, "Are the Campaigns Working?". Build an agent that writes one budget-allocation plan per row of `dataset/marketing_requests.csv` (500 cases, 30 campaigns) and an evaluator that gives one verdict per case.

- Task contract: [problem_statement.md](problem_statement.md)
- My digest of the task and scoring: [docs/problem_understanding.md](docs/problem_understanding.md)
- Schemas, joins and data traps: [docs/data_model.md](docs/data_model.md)
- Output JSON shapes: [dataset/output_json.md](dataset/output_json.md)
- Architecture and the decision rules the code encodes: [docs/solution_design.md](docs/solution_design.md)

## Layout

| Path | Purpose |
| --- | --- |
| `code/main.py` | Agent entry point. Writes `output.csv` at the repo root and traces to `code/traces/`. `--offline` runs without a model. |
| `code/adplan/` | `data` (load), `metrics` + `engine` (deterministic rules and booking modes), `terms` (terms parsed from the request), `evidence` (pack, checklist and citations), `agent` + `prompts` (model loop), `backends` (providers, rate limits), `verify` (hard checks, directive and exclusion guards), `creative` (frames and contact sheets), `offline` (baseline). |
| `code/evaluation/main.py` | Evaluator. Writes `code/evaluation/evaluation.md` and `usage_report.md`. `sample_check.py` compares with the worked samples. |
| `code/package.py` | Checks a finished run and builds `code.zip` via `submission-stage/`. `--check-only` writes nothing. |
| `code/tests/` | pytest suite. No API calls. |
| `code/requirements.txt`, `code/.env.example`, `code/README.md` | Ship inside `code.zip`. |
| `dataset/` | Supplied inputs. Read-only. Never edit, including `dataset/output.csv` (header template). |
| `docs/` | Working notes for this fork. Not part of the submission. |
| `log.txt` | Append-only development transcript (gitignored). Append one entry per user turn. |

## Environment

- Windows 11, Python 3.14, `uv`. The venv lives at the repo root so it never lands in `code.zip`.
- Setup: `uv venv .venv` then `uv pip install --python .venv -r code/requirements.txt`
- Run: `.venv/Scripts/python code/main.py`
- Tests: `.venv/Scripts/python -m pytest code`
- After any engine change run `.venv/Scripts/python -X utf8 code/evaluation/sample_check.py`. It must report 37/37.
- Dev runs (`--samples`, `--cases`, `--limit`, `--offline --output ...`) write to `output.*.csv` and `code/traces-dev/` or `code/traces-cases/`, all gitignored. Only a full model run writes `output.csv` and `code/traces/`.
- `ffmpeg` and `ffprobe` are on `PATH` for extracting video frames at segment timestamps.
- Secrets go in `.env` at the repo root (gitignored). The model provider is Adaption Labs (`ADPLAN_PROVIDER=adaption`, `ADAPTION_API_KEY`), reached through its OpenAI-compatible endpoint with the `openai` SDK. `code/adplan/backends.py` also supports `openai` and `anthropic`.
- The Windows console is cp1252. Dataset text has curly quotes, en dashes and emoji, so run Python with `-X utf8` and open files with `encoding="utf-8"`.

## Rules for the solution

- Every claim uses only records with `reported_on <= as_of`. Later rows exist in the data as traps.
- `output.csv` must come from running the solution. Never hand-edit or patch rows. Fix the code and rerun.
- CSV: UTF-8, LF line endings, compact single-line JSON, exact header order, exactly 500 rows.
- `unallocated_budget_usd` = `budget_usd` minus the sum of rollout allocations. Proposed-test cost is reported inside the comparison, not deducted.
- Keep deterministic work (retrieval, metric arithmetic, cap and budget checks) in code. Use the model for creative inspection and wording.

## Git

- `origin` is the fork `Junaid2-7777/hackerrank-orchestrate-december26` and is the only remote. Commit to `main` and `git push origin main`.
- Commits use the repo-local git identity (`Junaid2-7777`). No `Co-Authored-By` trailers.
- Never open a pull request. Do not run `gh pr create`. The parent repo is `interviewstreet/hackerrank-orchestrate-december26`, and a PR from this fork would target it.
- Do not add an `upstream` remote with a push URL.
- The fork is public. Never commit `log.txt`, traces, `output.csv`, `code.zip`, or `.env`.
