# Solution design

How the solution in `code/` is built and which rules it encodes. Rules marked "verified" reproduce the worked plans in `dataset/sample_output.csv` (37 of 37 on allocations, unallocated budget and decision metrics).

## Split of work

| Part | Owner | Why |
| --- | --- | --- |
| Retrieval, cutoff filter, metric arithmetic, caps, budget | Code | Must be exact and repeatable |
| Reading the question's special terms | Model, expressed as `Directives` that code applies; terms in a fixed template are parsed by code (`terms.py`) into the same `Directives` | Terms vary per case and live in prose; templated ones are exact |
| Looking at images and video frames | Model, through `inspect_creative` | Needs vision |
| Comparison findings, test design, creative edits, rationale | Model | Judgment and wording |
| Hard-constraint check of the final plan | Code (`verify.py`) | The model cannot overspend or fund unproven ads |

## Model provider

The agent loop keeps one message format (content blocks: text, tool call, tool result, image). `backends.py` translates it per provider. Adaption Labs is the default, through OpenAI-compatible Chat Completions at `https://api.prod.adaptionlabs.ai/api/v1`, with `qwen3.5-397b`; the submitted run used it with `--workers 6` (default 4). Chat tool messages carry text only, so images from `inspect_creative` are sent as a user message right after the tool results. Adaption's docs do not say which models support tool calls, so that is confirmed by a smoke run, not by documentation.

- **Effort.** `backends.default_effort`: `ADPLAN_EFFORT` when set, else `medium` on OpenAI and Anthropic and nothing on Adaption (opt-in). The trace records the effort actually requested, and `--resume` compares it. If Adaption refuses an opted-in value, `EffortRejectedError` stops the run rather than dropping the setting mid-run.
- **Caching.** Anthropic caches the system prompt, tools and earlier turns through cache breakpoints. Adaption has no caching parameter; on the latest sample run it reported cached tokens for about 3% of prompt tokens, so nearly every call pays its full input.
- **Rate limits.** A 429 waits as long as the server asks (message text, `Retry-After`, `retry-after-ms`) plus up to 15 s of jitter, up to 12 times per call, counted as `rate_limit_retries` in the call's usage. Out-of-quota 429s are not retried.
- **Images.** Adaption rejects a request with more than 4 images (`max_images`, `ADPLAN_MAX_IMAGES`). `_cap_images` keeps the newest tool result's images (up to the cap) and each older result's images whole or not at all, replacing removed images with a note naming the ad. Video frames and carousel cards each arrive as one labelled contact sheet.
- **Observed on Adaption.** Latest live sample run (37 worked samples): 37/37 on allocations, unallocated budget and decision metrics; evaluator 37 PASS, 0 REVIEW, 0 FAIL; 0 fallbacks; 58 model calls (1 to 3 per case); median 79 s per case. Full-run figures are in `code/evaluation/evaluation.md` and `usage_report.md`. Reasoning tokens are recorded per call when reported.
- **Dataset path.** `data.dataset_dir()`: `ADPLAN_DATASET`, else `dataset/` beside `code/`. A missing file raises `DatasetError` naming the folder and the fix; `main.py` and the evaluator print it and exit 2.

## Default rules (verified)

- A cell is one ad in one scope. Use the latest snapshot with `reported_on <= as_of`.
- NULL count or numerator means pending. No report means unavailable. Pending never funds, even if it settles before the deadline.
- `cost_per_outcome` = spend / outcomes. Zero outcomes gives no usable value.
- `net_value` = outcomes × unit value − spend.
- Secondary = numerator / denominator × 100, compared with the limit on exact counts.
- Fundable = eligible scope, confirmed primary, confirmed secondary meeting the limit, cap above zero.
- Booking is a global greedy pass over cells ranked by efficiency. A second ad in a scope is booked only when an ad limit stops the leader short of the scope cap.
- Decision metrics list every cell in eligible scopes, including scopes with a zero cap.

## Rules found in the scored set

- **Limit in force.** Among limits reported by the cutoff, the one with the latest `effective_on <= as_of` applies. Earlier ones are superseded. Ones effective after the cutoff are not in force yet.
- **Signed counts.** A dashboard or operational export does not replace the signed qualifying count, even when newer (case_164).
- **Capacity.** A limit can give `remaining_capacity` in outcomes. The dollar cap is capacity × historical cost per outcome, rounded down.

## Terms parsed from the request (`terms.py`)

Rules written in a fixed template, in the question or in a limit in force, become **auto-directives**: the same `Directives` the model can send. Each regex matches one dataset template; anything else is left to the model.

- `auto_directives(store, req)` returns the parsed directives, the terms behind them and flags. `evidence.build_pack` merges them with the model's directives (`terms.merge`): a parsed unit value, shared cap or secondary override wins over the model's; exclusions are the union; `subtract_incentive` comes from the terms only when a term states it; fixed options are only ever parsed. Every replaced model value is listed.
- `pack["directives"]` is the merged set, so the metric table, the baseline, the verifier, the offline fallback and the evaluator's reference all apply the terms whether or not the model repeats them. `pack["auto_terms"]` keeps what was parsed for the "Terms parsed from the request" section of the pack and for `recompute_plan`. The trace's `directives` stay model-only.
- Parsed today: the shared cap in force at the cutoff; per-ad contribution terms in the question; a contribution in a limit in force; creative requirements (cross-check decoys, the question's placement approval scored against catalog copy, CTA and file names, and the signed-handoff checks of slot length, body-copy script and PDF edition); indivisible blocks; fixed booking options; the worst case of a fixed audit cohort.
- Flags (`CREATIVE CHECK REQUIRED`, `ADDRESS CHECK`, `FIXED OPTIONS CHECK`) mark cases the records alone cannot settle. The baseline still books its fallback; the model decides after inspecting. Flags that say a stated term could not be read (`UNSETTLED_FLAG`) turn a booking departure from a rejection into a note.
- `test_terms` reads the price and timing of a proposed test; `verify.normalize_comparisons` sets `estimated_cost_usd` (one price; with several slots the model's figure picks one), `available_for_test_usd`, `fits_budget` and `fits_deadline` from it.
- `requested_deliverables` reads whether the question asks for a test (checklist and nudge). `stated_unit_values` and `says_subtract_incentive` ground the model's unit values and incentive setting.
- `limit_requirements` (sentences of a limit's reason that state what may run, not money, capacity, dates or boilerplate) and `question_requirements` (question sentences worded as a requirement that no parsed term already applies, with the ads they name, whether they rule one out, and "Require at least N confirmed outcomes") are the only text an exclusion that moves money may rest on; the other source is a check the parsed terms leave open (see the exclusion guard below).

## Booking modes (`engine.plan_booking`)

| Mode | When | Booking |
| --- | --- | --- |
| `greedy` | Default | Best fundable cell first by efficiency, within cell, scope and shared caps and the budget |
| `single_block` | Fundable cells are indivisible blocks and at most one may be bought (question says so, or every fundable cell is a block) | The block with the best rounded-down projection, at exactly its signed price |
| `fixed_options` | The question's fixed booking options were parsed | The feasible option set with the best projection for the objective, booked exactly as offered, never prorated |

Every mode returns `ties`: exact ties that only the ID order decided. They are shown in the pack as `TIE` lines and never leave money unallocated. `engine.acceptable_bookings` lists the booking plus every booking a tie allows instead (another order of an equally ranked run, another equally projected block or option set); a plan may book any of them. The verifier rejects partial blocks, a second block in single-block mode, and any allocation set that is not one of the fixed options.

## Completed comparisons (`evidence.py`)

Each arm pools only the deliveries recorded in the scope of its first delivery (by ID). A second batch on the same roster and scope is pooled; a delivery in another scope is listed apart as EXCLUDED with its own figures (`scope outside the assigned eligibility cohort` or `scope differs from the arm's main delivery`). That keeps the out-of-cohort refills of case_52, 219, 541 and 596 out of the treatment result. `verify.add_missing_analyzed` adds a deterministic analyzed entry for any visible comparison the plan leaves out.

## Terms that only appear in the question

| Term | Example | Directive or handling |
| --- | --- | --- |
| Minimum confirmed outcomes | case_43 | `min_confirmed_outcomes`; when it moves money it must be a count the question states |
| Cap shared by two ads | case_82 | `shared_caps`, parsed by `terms.py` (latest dated cap effective by the cutoff); an unparsed cap that moves money must be a figure the question or a limit in force states |
| Per-ad signed contribution | case_36 | `unit_values`, `subtract_incentive: false`, parsed by `terms.py` |
| Contribution in the limit in force | case_59 | `unit_values`, incentive still subtracted, parsed by `terms.py` |
| Cross-check decoy in the limit in force | case_236 | Excluded by `terms.py` ("fails the placement sign-off") |
| Placement approval names the creative | case_61 | `terms.py` scores catalog copy, CTA and file names; a strict winner excludes the rest, a draw is a CREATIVE CHECK flag and a TIE line (case_157) |
| Creative fails a slot requirement | case_71 | Signed handoff: slot length, body-copy script and PDF edition are settled by `terms.py` (case_249, 455, 241); the rest is a CREATIVE CHECK flag, then `exclude` after inspecting the played window |
| Indivisible block, at most one | case_54 | Single-block booking in `engine.plan_booking`: the best rounded-down projection, at exactly the signed price; the verifier rejects partial or second blocks |
| Fixed booking options | case_293, case_442 | Parsed by `terms.py`; the best feasible option set is booked exactly as offered, never prorated |
| Worst case of a fixed audit cohort | case_642 | `secondary_overrides`: the pending secondary is judged on the worst case, status `projected` |
| Net value not positive | case_470 | Not fundable |
| Use or ignore a snapshot | | `report_overrides` |
| Test slot prices, result-date maths | many | `estimated_cost_usd`, `fits_deadline` on the proposed comparison |

## Directive guardrails

Directives can only narrow what the records allow (`verify.validate_directives`, run by `recompute_plan` and `submit_plan`):

- `cap_overrides` is not offered to the model, and `_cell_cap` applies an override only when it is lower than the record cap.
- Unit values must equal the term `terms.py` parsed for that ad. If no term was parsed, the value must be a $ figure stated for that ad (`stated_unit_values`: its current limit reason, or the question clause that names it) or the request's own outcome value.
- `subtract_incentive: false` is rejected when the terms say to subtract the incentive, or state the value before it.
- A report override must name an outcome report of a case or comparison delivery. The report must carry the success event, be reported by the cutoff and not be an operational export. An older snapshot is allowed only when the question names its ID or its count.
- A secondary override must match a parsed worst case, or name a pending secondary and a cohort size the question states.
- `min_confirmed_outcomes`, and a shared cap no term parsed, are checked only when they move money (`_booking_without`: the booking without that one directive differs). Then the count must be written in the question (digits or a number word), and the cap must be a figure the question or a limit in force states.
- Unknown keys, ads, scopes, deliveries and reports are problems.

### Exclusion guard (`verify.exclusion_problem`)

An exclusion that changes nothing passes: a parsed term already excludes the cell, or the booking without it (parsed terms and the model's other directives still applied) gives the cell no money. One that takes money from a cell needs a source:

- a check the parsed terms leave to the model (`_model_checks`): the variants of a signed handoff no check settled, cells a placement approval matches equally, an exact tie, or an `ADDRESS CHECK` in an eligible scope
- a limit in force in that scope whose `limit_requirements` sentence the reason cites by ID or quotes (five words in a row)
- a `question_requirements` sentence that names the ad and rules it out, or that the reason quotes and that names no other ad ("Require at least N" rules out only a cell with fewer)

Checked first, unless the reason cites or quotes a limit requirement: a reason that re-judges the secondary result the request's `secondary_operator` and `secondary_limit_pct` pass (`_limit_reading`: talk of the limit, floor, boundary, cushion, "treat as a rejection", or the cell's own counts or rate; a cell exactly at the limit with no creative word). The refusal says the operator and value are the request's own and that a view the question attributes to someone is answered in the rationale. "Inclusive", "exclusive" and "strict" count only beside a word for the limit, and a reason that cites a limit or a video segment, names another metric of the cell, or names a creative element on a model-check cell is not limit reading. A quoted question sentence does not get past this check, since a view of the limit is told in the question. Also refused when no source above applies: a closure or eligibility fact (the scopes already apply it; "out of" counts only for slots, stock and the like), and a descriptive phrase ("the pickup ad"), which says which ad the client means and rules out nothing. A cell a parsed term found to pass its requirement cannot be excluded for that requirement.

### Booking departure (`verify.booking_departure`)

With directives that passed, the allocations must equal one of `engine.acceptable_bookings` under the pack's directives. Leaving a fundable cell out, cutting it or funding a lower-ranked cell is an exclusion and must go through a directive. The message gives the expected booking, any tie alternatives and the cells exactly at the limit (which meet it). It blocks, unless a flag says the request states a term the parser could not read; then it is a soft note.

## Submit loop

- **Checklist.** The user prompt ends with a checklist built from the records and the question (`evidence.checklist`): the completed comparisons, a requested or conditional test, test pricing, blocks, fixed options, ties, creative and address checks, fundable cells exactly at the limit (which meet it), and missing unit values. The system prompt is the same for every case. A case runs at most 10 model turns and 3 failed submissions.
- **Carry-over.** `submit_plan` without a directives key first tries the directives of the last successful `recompute_plan`, then none. An explicit `{}` means none.
- **Problem classes.**
  - Blocking problems reject the plan and count as an attempt.
  - Citations the case cannot resolve reject the plan once, then are dropped (`dropped_refs`).
  - Record IDs in the text that the case cannot cite reject the plan until the last attempt, when their sentences are removed (`dropped_text`).
- **Soft nudge.** A plan with no problems gets one "Almost accepted" nudge per case when it seems to miss something (`verify.soft_checks`). That covers a requested test (asked for in the question, or priced by it without a condition), the creative recommendation for a proposed test, a reference without a source, or a wrong unallocated amount in the rationale. The nudge is not an attempt, and a nudged plan stands if the model stops.
- **Fallback.** With no accepted plan (attempts exhausted, turns run out, or an API error mid-case), the row is the baseline under the last valid directives with the templated rationale, and the trace mode is `agent_fallback`. It keeps the comparisons and creative recommendations of the last submission that are valid on their own (`verify.salvage`).

## Evaluator (`code/evaluation/main.py`)

Each case gets `PASS`, `REVIEW` or `FAIL` in three stages (evidence, reasoning, decision), re-derived from the dataset rather than taken from the agent's numbers. The reference booking is `build_pack(store, req)`: the default rules plus the parsed terms, never the agent's own directives. Checks that read wording give `REVIEW` at most; `FAIL` is kept for facts.

- **Directive grounding** (`ground_directives`). Each model directive is run through `validate_directives` on its own, then the evaluator's stricter rules. Fail: a cap override above the record cap; a report override to an operational, superseded, post-cutoff or foreign snapshot; a unit value, shared cap, incentive setting or projected secondary that contradicts a parsed term. Ungrounded (REVIEW only when the booking departs from the reference): an exclusion whose reason cites no limit in force by ID and quotes no five-word run of the question; a unit value, shared cap or minimum count the question and the limits in force do not state; `subtract_incentive: false` with no term saying the values are net. Replayed: the rest, without cap overrides and without the failed report and secondary overrides.
- **Evidence.** The trace must have produced this exact row; otherwise it is a stale trace and its usage is not counted. Citations must exist, belong to the case, be visible at the cutoff and appear in the pack. Funded cells must cite their outcome and secondary reports, scope and limit in force. Record IDs in the prose must resolve. Creative recommendations must name a campaign ad and a resolvable source, with timestamps inside the video and inside an inspected window, and must quote copy the ad carries.
- **Reasoning.** Metrics are recomputed under grounded directives only. Comparisons must use the recorded arms, give each confirmed arm's figures, not contradict the recorded limit verdicts or the cheaper arm, and not credit one element when the catalog shows several differ. Proposed tests must match the parsed price and timing (FAIL only while `test_parser_validated` reproduces case_636 and case_637). The plan must deliver what the question asks for.
- **Numbers in the prose** (`check_numbers`, REVIEW at most). A number is grounded when it is a record value (`_record_values`) or the result of a successful `calculate` call whose operands are all grounded: record and engine values, the request's figures, the question's figures, number words and percentages (also as fractions), 1 and 100, and the results of earlier grounded calls (`_calculations`). A calculated number written next to a metric label whose engine values differ is flagged unless the call is grounded and builds on the engine's own value of that metric ("$578 net value" from 620 - 42); hypothetical and gross sentences are exempt. Other untraced numbers go in a note.
- **Decision.** Eligibility, proof, cell, scope and shared caps, blocks, fixed options, budget and the unallocated amount. A booking off the reference is noted when every directive behind it is grounded, and flagged otherwise. Ties, creative checks, address checks and unreadable fixed options are always flagged.
- **Usage report.** Counts only traces whose row is in the output, plus earlier attempts a `--resume` replaced. Provider-reported cost is added to table prices, and model IDs are matched to `PRICES` by prefix. A model with no price marks the totals incomplete and exits 1.

## Packaging (`code/package.py`)

Standard library only. `--check-only` runs every check and lists what is missing without writing anything. Without it, the script refuses to stage unless:

- `output.csv` has the exact header, one row per scored request, LF endings and single-line JSON arrays of objects
- `code/traces/` holds one `agent` or `agent_fallback` trace per scored request, and no other, each recording the CSV row
- `evaluation.md` has one verdict per scored request, and both reports say every trace row matches
- `usage_report.md` says `Requests in the run: 500` and its totals are priced
- the README, entry points, `requirements.txt` and `.env.example` are present
- no staged file holds an API key from the environment or `.env`

It then copies `code/` into `submission-stage/`, leaving out `traces-dev/`, `traces-cases/`, caches, compiled files, `.env*` except `.env.example`, temporary files and archives. It clears the stage only if it made it. It writes a fresh `code.zip` with forward-slash names at the root, reopens it to check it, and prints the listing (`--list-all` lists every trace). `--smoke N` unzips the archive as `code/` in a temporary folder and runs N cases offline from it with `ADPLAN_DATASET` set. `--code-dir`, `--output`, `--dataset`, `--stage` and `--zip` override the default paths.

## Checks

- `python -m pytest code`: samples, cutoff leaks in prompts, verifier rejections, output contract, agent loop with a scripted client, baseline snapshot, parsed terms and requirements, comparison pooling, citations, directive guardrails, the exclusion guard, robustness, evaluator verdicts, packaging.
- `code/evaluation/sample_check.py`: engine or any CSV against the worked samples.
- `code/evaluation/main.py`: per-case verdicts for a run.
- `code/package.py --check-only`: whether a finished run is ready to package.
