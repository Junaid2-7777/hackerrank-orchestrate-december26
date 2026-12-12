# Campaign budget planner

Solution for HackerRank Orchestrate December 2026, "Are the Campaigns Working?". It writes one budget plan per request in `dataset/marketing_requests.csv` and reviews its own run.

## Setup

Python 3.12 or newer (developed on 3.14). `ffmpeg` and `ffprobe` must be on `PATH` for video frames.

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

Run from the repo root. On macOS or Linux use `.venv/bin/python`.

```bash
.venv/Scripts/python -X utf8 code/main.py --workers 6   # 500 scored requests -> output.csv, traces in code/traces/
.venv/Scripts/python -X utf8 code/evaluation/main.py    # -> code/evaluation/evaluation.md and usage_report.md
.venv/Scripts/python -X utf8 code/package.py            # checks the run, stages submission-stage/, writes code.zip
```

The submitted `output.csv` came from the first command (`--workers 6`; the default of 4 is slower). A full run overwrites `output.csv` and `code/traces/`.

Other entry points:

| Command | What it does |
| --- | --- |
| `code/main.py --samples` | Runs the 37 worked samples to `output.samples.csv` and `code/traces-dev/`. |
| `code/main.py --cases case_36,case_54` | Runs chosen cases to `output.dev.csv` and `code/traces-cases/`. `--limit N` (first N cases) writes to the same places. |
| `code/main.py --output F --traces D` | Writes the CSV and traces elsewhere. |
| `code/main.py --resume` | Keeps finished traces made with the same provider, model, effort and prompt, and runs the rest. Prints how many it reused and how many it reran. |
| `code/main.py --offline` | Deterministic baseline with no model calls. Without `--output` and `--traces` it writes the same paths as a model run. |
| `code/evaluation/main.py --samples` | Evaluates `output.samples.csv` with `code/traces-dev/`, writes both reports into that traces folder, and adds the match count against `dataset/sample_output.csv`. |
| `code/evaluation/main.py --output F --traces D --report-dir R` | Evaluates another run. |
| `code/evaluation/main.py --judge` | Adds a model review of each plan's claims (`--workers` sets its concurrency). |
| `code/evaluation/sample_check.py [csv]` | Compares the engine, or a CSV, with the worked samples. |
| `code/package.py --check-only` | Checks a finished run and lists what is missing. Writes nothing. |
| `code/package.py --smoke 3` | Packages as above, then unzips `code.zip` to a temporary folder and runs 3 cases offline from it. `--list-all` lists every trace in the archive listing. |
| `python -m pytest code` | Tests. No API calls. |

Settings (environment or `.env`): `ADPLAN_PROVIDER` (default `adaption`), `ADPLAN_MODEL` (default `qwen3.5-397b` on Adaption), `ADPLAN_JUDGE_MODEL`, `ADPLAN_VISION` (set `0` for a text-only model), `ADPLAN_MAX_IMAGES` (default 4 on Adaption), `ADPLAN_BASE_URL`, `ADPLAN_EFFORT` (see below), `ADPLAN_DATASET`, and `ADPLAN_PRICE_INPUT` / `ADPLAN_PRICE_OUTPUT` / `ADPLAN_PRICE_CACHED` for a model missing from the evaluator's price table. `code/.env.example` lists the common ones.

`code/package.py` refuses to stage or zip unless `output.csv` has the exact header, LF endings and one row per scored request; `code/traces/` has one `agent` or `agent_fallback` trace per scored request whose recorded row equals the CSV row; `evaluation.md` has one verdict per scored request; `usage_report.md` covers the same run with priced totals; and no staged file holds an API key from the environment or `.env`. It leaves out `traces-dev/`, `traces-cases/`, caches, compiled files, `.env` files other than `.env.example`, temporary files and other archives.

## How it works

Code owns facts and arithmetic. The model owns reading and judgment, and code checks what it sends.

1. **Retrieve** (`adplan/data.py`, `adplan/evidence.py`). For each request the harness loads the campaign brief, the case's scopes, every delivery with its outcome, secondary, funnel and video-segment reports, ad limits, completed comparisons, the campaign's creatives and its peer ads. Any row with `reported_on` after `as_of` is dropped here, so it never reaches the model.
2. **Compute** (`adplan/metrics.py`, `adplan/engine.py`). Per ad and scope: the latest signed outcome snapshot at the cutoff (dashboard and operational exports never replace it), the primary metric, the secondary rate against the limit on exact counts, the limit in force (latest `effective_on` at the cutoff), and the resulting cap. The default booking is greedy: the best fundable cell first, up to its cap. When at most one indivisible block may be bought it books the best single block at its exact price, and when the question offers fixed booking options it books the best feasible option set exactly as offered. Exact ties that only the ID order decides are recorded.
3. **Read the stated terms** (`adplan/terms.py`). Rules the request writes in a fixed template become the same directives the model can send, and are applied everywhere (metric table, baseline, verifier, offline fallback, evaluator) whether or not the model repeats them: the shared cap in force at the cutoff, per-ad contribution terms in the question or in a limit in force, creative requirements (cross-check decoys, a placement approval matched against the catalog, slot length, body-copy script and PDF edition in a signed handoff), indivisible blocks, fixed booking options, and the worst case of a fixed audit cohort. The price and timing of a proposed test are read the same way. What the records alone cannot settle becomes a flag for the model (`CREATIVE CHECK REQUIRED`, `ADDRESS CHECK`, `FIXED OPTIONS CHECK`).
4. **Decide** (`adplan/agent.py`, `adplan/prompts.py`, `adplan/backends.py`). One model loop per request (up to 10 turns) reads the question, the evidence pack and a checklist built from the records (the comparisons to report, a requested or priced test, blocks, ties, creative checks, cells exactly at the limit). The system prompt is the same for every case. Tools:
   - `inspect_creative`: copy and CTA, the image, a carousel as one labelled contact sheet (or up to 3 cards at full size), or a video as one contact sheet of up to 8 timestamped frames from a chosen playback window.
   - `recompute_plan`: re-runs steps 2 and 3 with directives taken from the question (unit values, minimum outcome count, shared cap, exclusions, snapshot overrides, a projected secondary).
   - `calculate`: exact arithmetic.
   - `submit_plan`: allocations, directives, creative recommendations, comparisons, extra citations and the rationale.
5. **Verify** (`adplan/verify.py`). A submission is rejected, with the reasons returned to the model, if it funds an ineligible scope, an ad with no delivery there, a cell without a confirmed outcome or with a missed or pending secondary metric, or exceeds a cell, scope or shared cap, a block, a fixed option or the budget. Directives may only narrow what the records allow:
   - IDs must belong to the case; a report override must name a signed snapshot of that delivery's qualifying event visible at the cutoff (an older one only when the question names it); a unit value must be a figure the request states for that ad, or its own outcome value; a projected secondary needs a pending result and the cohort the question fixes; nothing may contradict a parsed term.
   - An exclusion that moves money must rest on a requirement the records state: a requirement in a limit in force (cited by ID or quoted), a question sentence worded as a requirement (quoted, or one that names the ad and rules it out), or a check the parsed terms leave open (`CREATIVE CHECK`, `ADDRESS CHECK`, an exact tie). A phrase that only describes an ad, a closure the scopes already apply, or a view of the secondary limit attributed to someone is refused: the request's `secondary_operator` and `secondary_limit_pct` decide the secondary on exact counts, and a result equal to the limit meets it.
   - A minimum outcome count or an unparsed shared cap that moves money must be a figure the question (or, for a cap, a limit in force) states.
   - The allocations must be the booking the accepted directives give, or one an exact tie allows. Any other departure is rejected (a note instead when the request states a term the parser could not read).

   Citations must exist, belong to the case and predate the cutoff. An unresolvable citation is dropped after one warning, and a sentence naming a record the case cannot cite is removed on the last attempt. A plan that passes gets at most one "Almost accepted" nudge when it seems to miss a requested or priced test, a creative recommendation for it, a source, or the right unallocated amount; the nudge is not an attempt. With no accepted plan (three rejected submissions, the turns run out, or the API fails mid-case) the deterministic baseline is booked under the last valid directives, keeping the model's comparisons and creative recommendations that are valid on their own, and the trace says so.
6. **Write**. Decision metrics, the unallocated budget, comparison arm results and the standard citations are written by code from the records, never typed by the model. So are a proposed test's `available_for_test_usd` and `fits_budget`, and, when the request prices and times the test, its `estimated_cost_usd` (the model only picks among several offered slots) and `fits_deadline`.

Each case writes a trace to `code/traces/<case_id>.json`: retrieval steps, every model turn with token counts (and the model's reasoning, when the endpoint returns it), every tool call with its input and result, the model's directives, the parsed terms (`auto_terms`), any nudge, dropped citations or text, and the final row. Traces and `output.csv` are written to a temporary file and renamed, so an interrupted run never leaves half a file.

## How comparisons are used

- Completed comparisons visible at the cutoff are retrieved with per-arm spend, outcomes, cost per outcome and secondary counts, the assignment method, and what was recorded as changed and held fixed. Each arm pools only the deliveries in its first delivery's scope; a delivery recorded in another scope (such as a refill outside the assigned cohort) is listed apart with its own figures.
- A test result informs funding only through the same rule as any other evidence: the arm's own confirmed outcome and secondary metric in an eligible scope. Segment clicks and playbacks only inform what to test.
- The model is told to credit a single element only when audience, placement and offer were held fixed and one element changed, and to check the recorded description against the catalog and the creative.
- Every completed comparison is reported. If the plan leaves one out, code adds an analyzed entry with the recorded figures.
- A proposed test never changes today's allocation. Its cost (from the prices the request states, when it gives them) is reported inside the comparison against the unallocated budget, never deducted from it; `fits_deadline` comes from the stated start date, delivery days and review days.

## How the evaluator reviews a run

`evaluation/main.py` re-derives every case from the dataset, independent of the numbers the agent wrote, and gives `PASS`, `REVIEW` or `FAIL` for three stages. Its reference booking is the default rules plus the terms `terms.py` parses from the request, never the agent's own directives: each directive is checked against the question and the records first, and only the grounded ones are replayed.

- **Evidence**: the trace produced this exact row (otherwise it is stale and its usage is not counted); the harness's brief, scope and cutoff steps are present; every citation is real, in scope, visible at the cutoff and shown in the evidence pack; funded placements cite their outcome and secondary reports, scope and limit; a record ID in the rationale, findings, creative fields or citation details is citable for the case; creative recommendations name an ad of the campaign and a resolvable source, their timestamps fall inside the video (`ffprobe`) and inside a window the trace inspected, and copy they quote is the ad's own.
- **Reasoning**: metrics match the recomputation field by field; analyzed comparisons use the recorded ID and arms, give each confirmed arm's figures, and do not contradict the recorded limit verdicts or the cheaper arm, or credit one element when the catalog shows the arms differ in several; proposed tests are complete and their cost and deadline fields match the stated price and timing; the plan delivers what the question asks for. Numbers in the prose must trace to the records or to a `calculate` call whose operands all trace to the records, the request, the question or earlier grounded calls; a calculated figure written under a metric label it does not match is flagged.
- **Decision**: eligibility, proof, caps (cell, scope, shared, block, fixed option), budget and the unallocated amount hold. A directive that raises a cap, swaps in an operational or superseded snapshot, or contradicts a parsed term fails. A booking that departs from the reference is noted when every directive behind it is grounded and flagged otherwise (an exclusion must cite a limit in force or quote the question; a minimum count or unparsed shared cap must be a figure the request states). Cases the records alone cannot settle (a tie broken by ID order, a creative check, an address check, unreadable fixed options) are always flagged.

`REVIEW` means no hard rule failed but a person should confirm it; checks that read wording never go beyond `REVIEW`. The usage report counts only traces whose row is in the output plus earlier attempts a `--resume` replaced, adds provider-reported cost to table prices for the calls without one, matches served model IDs to `PRICES` by prefix, and marks the totals incomplete (exit status 1) when a model has no price. `--judge` adds a second model that reads the question, the evidence and the plan and reports unsupported claims or missed instructions.

## Cost, speed and repeatability

- **Model.** The submitted run used Adaption Labs `qwen3.5-397b` through the OpenAI-compatible endpoint, 6 workers, no reasoning effort sent. Each trace records the provider, the configured model, the effort and the model that served every call (`served_by`). The full run's verdicts, call counts, tokens and estimated cost are in `evaluation/evaluation.md` and `evaluation/usage_report.md`.
- **Latest sample run** (the 37 worked samples, same model and settings): 37 of 37 match on allocations, unallocated budget and decision metrics; the evaluator gives 37 `PASS`, 0 `REVIEW`, 0 `FAIL`; no fallbacks; 58 model calls (1 to 3 per case); median 79 s per case.
- **Caching.** Adaption's endpoint takes no caching parameter and reported cached tokens for about 3% of prompt tokens on that sample run, so expect nearly every call to pay for its full input. On Anthropic the system prompt, tools and earlier turns are cached through cache breakpoints. The usage report shows cached tokens as measured.
- **Rate limits.** On a 429 the OpenAI-compatible backend waits as long as the server asks ("retry after N seconds", `Retry-After` or `retry-after-ms`) plus up to 15 s of jitter, up to 12 times per call, and records `rate_limit_retries` in the call's usage. More workers draw more 429s on Adaption.
- **Images.** Adaption rejects a request with more than 4 images, so the backend keeps the newest images within `ADPLAN_MAX_IMAGES`, one whole tool result at a time, and replaces the rest with a note; carousels and video frames each arrive as one contact sheet. On a text-only model set `ADPLAN_VISION=0`; creative advice then rests on copy alone.
- **Reasoning effort.** `ADPLAN_EFFORT` (for example `low` or `medium`) is sent as `reasoning_effort`. OpenAI and Anthropic get `medium` when it is unset; on Adaption nothing is sent unless it is set, and a refused value stops the run. A setting changes output and cost, so try it on `--samples` (and `sample_check.py`) first and keep it for the whole run: `--resume` treats traces made with another effort as a different run.
- **Nondeterminism.** Arithmetic, parsed terms, caps and the verifier are deterministic. Model wording, creative observations, comparison findings and test designs vary between runs. Allocations can differ from the deterministic booking only through directives the verifier accepts (or an exact tie), so a rerun can change which grounded directive the model sends but not let it fund an unproven or over-cap cell.
- **Failures.** A malformed tool argument goes back to the model as an error it can fix. If the API fails for one case after retries, or any other unexpected error occurs in a case, that case books the deterministic baseline (`agent_fallback`, with the error in the trace) and its verdict says so. A bad key, unknown model or refused effort stops the run. If even the baseline fails for a case, the run writes the other rows to `output.partial.csv` and exits non-zero instead of writing `output.csv`.
- **Interruptions.** Ctrl+C cancels the queued cases; the ones already running finish and save their traces. `--resume` then continues. A rerun keeps the token usage of the trace it replaces under `previous_attempts`, and the usage report counts it.

## Known limits

- Video is read as frames; audio is not analysed.
- `terms.py` matches the dataset's templates. A term worded another way is left to the model, and the offline mode does not apply it.
- The exclusion guard and the evaluator's wording checks read the text with patterns. A genuine requirement worded unusually can be refused until the model cites the limit or quotes the sentence, and the wording checks are heuristics, which is why they stop at `REVIEW`.
