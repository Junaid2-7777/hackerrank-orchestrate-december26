# Campaign budget planner

Solution for HackerRank Orchestrate December 2026, "Are the Campaigns Working?". It writes one budget plan per request in `dataset/marketing_requests.csv` and reviews its own run.

## Setup

Python 3.12 or newer. `ffmpeg` and `ffprobe` must be on `PATH` for video frames.

```bash
uv venv .venv
uv pip install --python .venv -r code/requirements.txt
```

Credentials: run `ant auth login`, or copy `code/.env.example` to `.env` at the repo root and set `ANTHROPIC_API_KEY`.

## Reproduce

Run from the repo root. On Windows add `-X utf8` after `python`.

```bash
.venv/Scripts/python code/main.py                # 500 scored requests -> output.csv, traces in code/traces/
.venv/Scripts/python code/evaluation/main.py     # -> code/evaluation/evaluation.md and usage_report.md
```

Other entry points:

| Command | What it does |
| --- | --- |
| `code/main.py --samples` | Runs the 37 worked samples to `output.samples.csv` and `code/traces-dev/`. |
| `code/main.py --cases case_36,case_54` | Runs chosen cases to `output.dev.csv`. |
| `code/main.py --resume` | Keeps finished traces and runs only the missing cases. |
| `code/main.py --offline` | Deterministic baseline with no model calls. |
| `code/main.py --workers 8` | Concurrent cases. Default 4. |
| `code/evaluation/main.py --samples` | Evaluates the sample run and compares it with `dataset/sample_output.csv`. |
| `code/evaluation/main.py --judge` | Adds a model review of each plan's claims. |
| `code/evaluation/sample_check.py [csv]` | Compares the engine, or a CSV, with the worked samples. |
| `python -m pytest code` | Tests. No API calls. |

Settings (environment or `.env`): `ADPLAN_MODEL` (default `claude-opus-5-5`), `ADPLAN_EFFORT` (default `medium`), `ADPLAN_REFUSAL_FALLBACKS` (default `1`), `ADPLAN_JUDGE_MODEL` (default `claude-sonnet-5-5`).

## How it works

The work is split by what each side is good at. Code owns facts and arithmetic. The model owns reading and judgment.

1. **Retrieve** (`adplan/data.py`, `adplan/evidence.py`). For each request the harness loads the campaign brief, the case's scopes, every delivery with its outcome, secondary, funnel and video-segment reports, ad limits, completed comparisons, the campaign's creatives and its peer ads. Any row with `reported_on` after `as_of` is dropped here, so it never reaches the model.
2. **Compute** (`adplan/metrics.py`, `adplan/engine.py`). Per ad and scope: the latest signed outcome snapshot at the cutoff (dashboard and operational exports never replace it), the primary metric, the secondary rate against the limit, the limit in force (latest `effective_on` at the cutoff), and the resulting cap. A greedy pass books the best fundable cell first, up to its cap.
3. **Decide** (`adplan/agent.py`, `adplan/prompts.py`). One model loop per request reads the question and the evidence pack. Its tools:
   - `inspect_creative`: copy, images, or video frames with timestamps from the original video, for a chosen playback window.
   - `recompute_plan`: re-runs step 2 with terms taken from the question (per-ad unit values, a minimum outcome count, a shared cap, an excluded creative, a snapshot override).
   - `calculate`: exact arithmetic.
   - `submit_plan`: allocations, creative recommendations, comparisons, extra citations and the rationale.
4. **Verify** (`adplan/verify.py`). A submission is rejected, with the reasons returned to the model, if it funds an ineligible scope, an ad with no delivery there, a cell without a confirmed outcome or with a missed or pending secondary metric, or if it exceeds a cell cap, scope cap, shared cap or the budget. Citations must exist, belong to the case and predate the cutoff. After three rejections the deterministic baseline is booked and the trace says so.
5. **Write**. Decision metrics, the unallocated budget, comparison arm results and `available_for_test_usd` / `fits_budget` are always written by code from the records.

Each case writes a trace to `code/traces/<case_id>.json`: retrieval steps, every model turn with token counts, every tool call with its input and result, the directives used, and the final row.

## How comparisons are used

- Completed comparisons are retrieved with pooled per-arm spend, outcomes, cost per outcome and secondary counts, the assignment method, and what was recorded as changed and held fixed.
- A test result informs funding only through the same rule as any other evidence: the arm's own confirmed outcome and secondary metric in an eligible scope. Segment clicks and playbacks only inform what to test.
- The model is told to credit a single element only when audience, placement and offer were held fixed and one element changed, and to verify the recorded description against the catalog and the creative.
- A proposed test never changes today's allocation. Its cost is reported inside the comparison and checked against the unallocated budget.

## How the evaluator reviews a run

`evaluation/main.py` re-derives every case from the dataset and gives `PASS`, `REVIEW` or `FAIL` for three stages:

- **Evidence**: the trace shows the right brief, scopes and cutoff; every citation is real, in scope and visible at the cutoff; funded placements cite their reports, scope and limit; visual claims have an inspection in the trace.
- **Reasoning**: metrics match an independent recomputation; analyzed comparisons use recorded IDs, arms and figures; proposed tests are complete and their cost fields reconcile.
- **Decision**: eligibility, proof, caps, budget and the unallocated amount hold. A booking that departs from the default-rule baseline without a recorded directive is flagged.

`REVIEW` means no hard rule failed but a person should confirm it. `--judge` adds a second model that reads the question, the evidence and the plan and reports unsupported claims or missed instructions.

## Cost, speed and repeatability

- Expect a few model calls per request (one to read and decide, more when it inspects creatives or recomputes). The system prompt and tool list are cached. Measured tokens and estimated cost are in `evaluation/usage_report.md` after a run.
- Arithmetic, caps and the verifier are deterministic. Model wording, creative observations and test designs vary between runs. Allocations can vary only where the question states a rule the baseline does not cover, and the verifier bounds them either way.
- Refusal fallbacks are on: if the main model declines a request, the API retries on a fallback model and the trace records which model served the turn.

## Known limits

- Audio is not analysed. Video is read as frames.
- The offline mode ignores terms that appear only in the question text. It is a fallback and a regression baseline.
