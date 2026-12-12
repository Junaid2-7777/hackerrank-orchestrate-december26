# Campaign budget planner

Solution for HackerRank Orchestrate December 2026, "Are the Campaigns Working?". It writes one budget plan per request in `dataset/marketing_requests.csv` and reviews its own run.

## Setup

Python 3.12 or newer. `ffmpeg` and `ffprobe` must be on `PATH` for video frames.

```bash
uv venv .venv
uv pip install --python .venv -r code/requirements.txt
```

Credentials: copy `code/.env.example` to `.env` at the repo root and set `ADAPTION_API_KEY`. The default provider is Adaption Labs, called through its OpenAI-compatible Chat Completions endpoint. `ADPLAN_PROVIDER=openai` or `anthropic` switches provider with the matching key.

### Running from code.zip

The archive holds the contents of `code/` at its root. Unzip it into a folder named `code/` at the root of the challenge checkout, next to `dataset/`, then install and run from that root:

```bash
unzip code.zip -d code                           # PowerShell: Expand-Archive code.zip -DestinationPath code
uv venv .venv && uv pip install --python .venv -r code/requirements.txt
.venv/Scripts/python -X utf8 code/main.py        # on macOS or Linux: .venv/bin/python
```

The code finds the data at `dataset/` beside `code/`. If the dataset is elsewhere, set `ADPLAN_DATASET` to the folder that holds `marketing_requests.csv` and the `.sqlite` tables; without either, the run stops with a message naming the folder it looked in. `.env` is read from the folder that holds `code/`.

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
| `code/main.py --cases case_36,case_54` | Runs chosen cases to `output.dev.csv` and `code/traces-cases/` (also used by `--limit`). |
| `code/main.py --resume` | Keeps finished traces made with the same provider, model, effort and prompt, and runs the rest. Prints how many it reused and how many it reran. |
| `code/main.py --offline` | Deterministic baseline with no model calls. |
| `code/main.py --workers 8` | Concurrent cases. Default 4. |
| `code/evaluation/main.py --samples` | Evaluates the sample run and compares it with `dataset/sample_output.csv`. |
| `code/evaluation/main.py --judge` | Adds a model review of each plan's claims. |
| `code/evaluation/sample_check.py [csv]` | Compares the engine, or a CSV, with the worked samples. |
| `code/package.py --check-only` | Checks a finished run (`output.csv`, `code/traces/`, both reports) and lists what is missing. Writes nothing. |
| `code/package.py [--smoke 3]` | Runs the same checks, stages `code/` into `submission-stage/` and writes `code.zip`; `--smoke N` then unzips it to a temporary folder and runs N cases offline from it. |
| `python -m pytest code` | Tests. No API calls. |

Settings (environment or `.env`): `ADPLAN_PROVIDER` (default `adaption`), `ADPLAN_MODEL` (default `qwen3.5-397b` on Adaption), `ADPLAN_JUDGE_MODEL`, `ADPLAN_VISION` (set `0` for a text-only model), `ADPLAN_BASE_URL`, `ADPLAN_EFFORT` (see below), `ADPLAN_DATASET`. All options are listed in `code/.env.example`.

`code/package.py` builds the upload. It refuses to stage or zip unless `output.csv` has the exact header and one row per scored request, `code/traces/` has one `agent` or `agent_fallback` trace per scored request whose recorded row equals the CSV row, `evaluation.md` has one verdict per scored request, `usage_report.md` covers the same run with priced totals, and no staged file holds an API key from the environment or `.env`. It leaves out `traces-dev/`, `traces-cases/`, caches, compiled files, `.env` files other than `.env.example`, temporary files and other archives.

## How it works

The work is split by what each side is good at. Code owns facts and arithmetic. The model owns reading and judgment.

1. **Retrieve** (`adplan/data.py`, `adplan/evidence.py`). For each request the harness loads the campaign brief, the case's scopes, every delivery with its outcome, secondary, funnel and video-segment reports, ad limits, completed comparisons, the campaign's creatives and its peer ads. Any row with `reported_on` after `as_of` is dropped here, so it never reaches the model.
2. **Compute** (`adplan/metrics.py`, `adplan/engine.py`). Per ad and scope: the latest signed outcome snapshot at the cutoff (dashboard and operational exports never replace it), the primary metric, the secondary rate against the limit, the limit in force (latest `effective_on` at the cutoff), and the resulting cap. A greedy pass books the best fundable cell first, up to its cap; when at most one indivisible block may be bought, or the question offers fixed booking options, the best single block or option is booked exactly as priced instead. Terms the request states in a fixed wording (the shared cap in force at the cutoff, per-ad contribution terms in the question or in a limit in force) are parsed by `adplan/terms.py` and applied here as well, so the baseline and the verifier enforce them whether or not the model repeats them.
3. **Decide** (`adplan/agent.py`, `adplan/prompts.py`, `adplan/backends.py`). One model loop per request reads the question and the evidence pack. The loop is provider-neutral: `backends.py` translates it to Chat Completions (Adaption, OpenAI) or the Anthropic Messages API. Its tools:
   - `inspect_creative`: copy, images, or video frames with timestamps from the original video, for a chosen playback window.
   - `recompute_plan`: re-runs step 2 with terms taken from the question (per-ad unit values, a minimum outcome count, a shared cap, an excluded creative, a snapshot override).
   - `calculate`: exact arithmetic.
   - `submit_plan`: allocations, creative recommendations, comparisons, extra citations and the rationale.
4. **Verify** (`adplan/verify.py`). A submission is rejected, with the reasons returned to the model, if it funds an ineligible scope, an ad with no delivery there, a cell without a confirmed outcome or with a missed or pending secondary metric, or if it exceeds a cell cap, scope cap, shared cap or the budget. Citations must exist, belong to the case and predate the cutoff. After three rejections the deterministic baseline is booked and the trace says so.
5. **Write**. Decision metrics, the unallocated budget, comparison arm results and `available_for_test_usd` / `fits_budget` are always written by code from the records.

Each case writes a trace to `code/traces/<case_id>.json`: retrieval steps, every model turn with token counts (and the model's reasoning, when the endpoint returns it), every tool call with its input and result, the directives used, and the final row. Traces and `output.csv` are written to a temporary file and renamed, so an interrupted run never leaves half a file.

## How comparisons are used

- Completed comparisons are retrieved with pooled per-arm spend, outcomes, cost per outcome and secondary counts, the assignment method, and what was recorded as changed and held fixed.
- A test result informs funding only through the same rule as any other evidence: the arm's own confirmed outcome and secondary metric in an eligible scope. Segment clicks and playbacks only inform what to test.
- The model is told to credit a single element only when audience, placement and offer were held fixed and one element changed, and to verify the recorded description against the catalog and the creative.
- A proposed test never changes today's allocation. Its cost is reported inside the comparison and checked against the unallocated budget.

## How the evaluator reviews a run

`evaluation/main.py` re-derives every case from the dataset and gives `PASS`, `REVIEW` or `FAIL` for three stages. Its reference booking is the default rules plus the terms parsed from the request (`terms.py`), never the agent's own directives: each directive is checked against the question and the records first, and only the grounded ones are replayed.

- **Evidence**: the trace produced this exact row (otherwise it is a stale trace and its usage is not counted); the harness's brief, scope and cutoff steps are present (trace completeness); every citation is real, in scope, visible at the cutoff and shown in the evidence pack; funded placements cite their reports, scope and limit; a record ID written in the rationale, findings or creative fields is citable for the case; creative recommendations name an ad of the campaign and a resolvable source, their timestamps fall inside the video (`ffprobe`) and inside a window the trace inspected, and copy they quote is the ad's own.
- **Reasoning**: metrics match an independent recomputation; analyzed comparisons use recorded IDs and arms, give each confirmed arm's figures, and do not contradict the recorded limit verdicts or the cheaper arm, or credit one element when the catalog shows the arms differ in several; proposed tests are complete and their cost and deadline fields match the price and timing the request states; the plan delivers what the question asks for (a proposed test, a creative reference, the completed comparisons); a figure computed with `calculate` and written under a metric label it does not match is flagged.
- **Decision**: eligibility, proof, caps (cell, scope, shared, block, fixed option), budget and the unallocated amount hold. A directive that raises a cap, swaps in an operational or superseded snapshot, or contradicts a parsed term fails. A booking that departs from the reference rests either on grounded directives (noted) or is flagged, and cases the records alone cannot settle (a tie broken by ID order, a creative check, an address check, unreadable fixed options) are always flagged.

`REVIEW` means no hard rule failed but a person should confirm it; checks that read wording never go beyond `REVIEW`. The usage report counts only traces whose row is in the output, adds provider-reported cost to table prices for the calls without one, matches served model IDs to `PRICES` by prefix (`claude-opus-5-5-uc` is priced as `claude-opus-5-5`), and marks the totals incomplete (exit status 1) when a model has no price. `--judge` adds a second model that reads the question, the evidence and the plan and reports unsupported claims or missed instructions.

## Cost, speed and repeatability

- Model: the runs so far used Adaption `qwen3.5-397b`, the default. Each trace records the provider, the configured model, the effort and the model that served every call (`served_by`), and `evaluation/usage_report.md` lists the models behind the submitted output.
- Calls and time: on Adaption we observed about 2.4 model calls per request (one to read and decide, more when it inspects creatives or recomputes) and a median of about 150 s per request, so a full run of 500 requests at the default 4 workers takes several hours. Measured tokens and estimated cost are in `evaluation/usage_report.md` after a run.
- Caching depends on the provider. On Anthropic the system prompt, tools and earlier turns are cached through cache breakpoints. Adaption's endpoint takes no caching parameter, and it reported cached tokens on one of the 89 calls we measured, so expect every Adaption call to pay for its full input. The usage report shows cached tokens as measured.
- Reasoning effort: `ADPLAN_EFFORT` (for example `low` or `medium`) is sent as `reasoning_effort`. OpenAI and Anthropic get `medium` when it is unset. On Adaption it is opt-in and nothing is sent unless it is set; if the endpoint refuses the value, the run stops instead of continuing without it. A setting changes the model's output and cost, so try it on `--samples` (and `sample_check.py`) before a full run and keep it for the whole run: `--resume` treats traces made with another effort as a different run. Reasoning tokens are recorded per call when the endpoint reports them.
- Arithmetic, caps and the verifier are deterministic. Model wording, creative observations and test designs vary between runs. Allocations can vary only where the question states a rule the baseline does not cover, and the verifier bounds them either way.
- The planning model must accept tool calls and image input. On a text-only model set `ADPLAN_VISION=0`; creative advice then rests on copy alone.
- If the API fails for one case after retries, that case books the deterministic baseline and its trace and verdict say so. A bad key or unknown model stops the run.
- On a 429 rate limit the OpenAI-compatible backend waits as long as the server asks ("retry after N seconds" or `Retry-After`) plus up to 15 s of jitter, up to 12 times per call, and records the count as `rate_limit_retries` in the call's usage. Adaption rate-limited 8 workers, so the default is 4.
- A malformed tool argument goes back to the model as an error it can fix. Any other unexpected error in a case books the deterministic baseline for that case (`agent_fallback`, with the traceback in the trace). If even that fails, the run writes the other rows to `output.partial.csv` and exits non-zero instead of writing `output.csv`.
- Ctrl+C cancels the queued cases; the ones already running finish and save their traces. `--resume` then continues. A rerun keeps the token usage of the trace it replaces under `previous_attempts`, and the usage report counts it.

## Known limits

- Audio is not analysed. Video is read as frames.
- The offline mode applies only the terms `adplan/terms.py` parses; any other term that appears only in the question text is left to the model. It is a fallback and a regression baseline.
