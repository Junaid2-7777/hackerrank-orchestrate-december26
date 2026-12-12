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

The agent loop keeps one message format (content blocks: text, tool call, tool result, image). `backends.py` translates it per provider. Adaption Labs is the default, through OpenAI-compatible Chat Completions at `https://api.prod.adaptionlabs.ai/api/v1`, with `qwen3.5-397b`. Chat tool messages carry text only, so frames from `inspect_creative` are sent as a user message right after the tool results. Adaption's docs do not say which models support tool calls, so that is confirmed by a smoke run, not by documentation.

- **Effort.** `backends.default_effort`: `ADPLAN_EFFORT` when set, else `medium` on OpenAI and Anthropic and nothing on Adaption (opt-in). The trace records the effort actually requested, and `--resume` compares it. If Adaption refuses an opted-in value, `EffortRejectedError` stops the run rather than dropping the setting mid-run.
- **Caching.** Anthropic caches the system prompt, tools and earlier turns through cache breakpoints. Adaption has no caching parameter and reported cached tokens on 1 of 89 measured calls.
- **Observed on Adaption.** About 2.4 model calls and a median of about 150 s per case. Reasoning tokens are recorded per call when reported.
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
- Flags (`CREATIVE CHECK REQUIRED`, `ADDRESS CHECK`, `FIXED OPTIONS CHECK`) mark cases the records alone cannot settle. The baseline still books its fallback; the model decides after inspecting.
- `test_terms` reads the price and timing of a proposed test; `verify.normalize_comparisons` sets `estimated_cost_usd`, `available_for_test_usd`, `fits_budget` and `fits_deadline` from it.
- `requested_deliverables` reads whether the question asks for a test (checklist and nudge). `stated_unit_values` and `says_subtract_incentive` ground the model's unit values and incentive setting.

## Booking modes (`engine.plan_booking`)

| Mode | When | Booking |
| --- | --- | --- |
| `greedy` | Default | Best fundable cell first by efficiency, within cell, scope and shared caps and the budget |
| `single_block` | Fundable cells are indivisible blocks and at most one may be bought (question says so, or every fundable cell is a block) | The block with the best rounded-down projection, at exactly its signed price |
| `fixed_options` | The question's fixed booking options were parsed | The feasible option set with the best projection for the objective, booked exactly as offered, never prorated |

Every mode returns `ties`: exact ties that only the ID order decided. They are shown in the pack as `TIE` lines and never leave money unallocated. The verifier rejects partial blocks, a second block in single-block mode, and any allocation set that is not one of the fixed options.

## Terms that only appear in the question

| Term | Example | Directive or handling |
| --- | --- | --- |
| Minimum confirmed outcomes | case_43 | `min_confirmed_outcomes` |
| Cap shared by two ads | case_82 | `shared_caps`, parsed by `terms.py` (latest dated cap effective by the cutoff) |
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
- Unit values must equal the term `terms.py` parsed for that ad. If no term was parsed, the value must be a $ figure in that ad's current limit reason, or in the question clause that names the ad.
- `subtract_incentive: false` is rejected when the terms say to subtract the incentive, or state the value before it.
- A report override must name an outcome report of a case or comparison delivery. The report must carry the success event, be reported by the cutoff and not be an operational export. An older snapshot is allowed only when the question names it.
- Unknown keys, ads, scopes, deliveries and reports are problems.

## Submit loop

- **Checklist.** The user prompt ends with a checklist built from the records and the question (`evidence.checklist`): the completed comparisons, a requested or conditional test, test pricing, blocks, ties and creative checks. The system prompt is the same for every case.
- **Carry-over.** `submit_plan` without a directives key first tries the directives of the last successful `recompute_plan`, then none. An explicit `{}` means none.
- **Problem classes.**
  - Blocking problems reject the plan and count as an attempt.
  - Citations the case cannot resolve reject the plan once, then are dropped (`dropped_refs`).
  - Record IDs in the text that the case cannot cite reject the plan until the last attempt, when their sentences are removed (`dropped_text`).
- **Soft nudge.** A plan with no problems gets one "Almost accepted" nudge per case when it seems to miss something (`verify.soft_checks`). That covers a requested test (asked for in the question, or priced by it without a condition), the creative recommendation for a proposed test, a reference without a source, or a wrong unallocated amount in the rationale. The nudge is not an attempt, and a nudged plan stands if the model stops.
- **Fallback.** With no accepted plan, the row is the baseline under the last valid directives with the templated rationale. It keeps the comparisons and creative recommendations of the last submission that are valid on their own (`verify.salvage`).

## Evaluator (`code/evaluation/main.py`)

Each case gets `PASS`, `REVIEW` or `FAIL` in three stages. The reference booking is `build_pack(store, req)`: the default rules plus the parsed terms, never the agent's own directives. Checks that read wording give `REVIEW` at most; `FAIL` is kept for facts.

- **Evidence.** The trace must have produced this exact row; otherwise it is a stale trace and its usage is not counted. Citations must exist, belong to the case, be visible at the cutoff and appear in the pack. Record IDs in the prose must resolve. Creative recommendations must name a campaign ad and a resolvable source, with timestamps inside the video and inside an inspected window, and must quote copy the ad carries.
- **Reasoning.** Metrics are recomputed under grounded directives only. Comparisons must use the recorded arms, give each confirmed arm's figures and not credit one element when the catalog shows several differ. Proposed tests must match the parsed price and timing. The plan must deliver what the question asks for.
- **Decision.** Eligibility, proof, cell, scope and shared caps, blocks, fixed options, budget and the unallocated amount. A directive that raises a cap, swaps in an operational or superseded snapshot, or contradicts a parsed term fails. A booking off the reference is noted when every directive behind it is grounded, and flagged otherwise. Ties, creative checks, address checks and unreadable fixed options are always flagged.
- **Usage report.** Counts only traces whose row is in the output, plus earlier attempts a `--resume` replaced. Provider-reported cost is added to table prices, and model IDs are matched to `PRICES` by prefix. A model with no price marks the totals incomplete and exits 1.

## Packaging (`code/package.py`)

Standard library only. `--check-only` runs every check and lists what is missing without writing anything. Without it, the script refuses to stage unless:

- `output.csv` has the exact header, one row per scored request, LF endings and single-line JSON arrays of objects
- `code/traces/` holds one `agent` or `agent_fallback` trace per scored request, and no other, each recording the CSV row
- `evaluation.md` has one verdict per scored request, and both reports say every trace row matches
- `usage_report.md` says `Requests in the run: 500` and its totals are priced
- no staged file holds an API key from the environment or `.env`

It then copies `code/` into `submission-stage/`, leaving out `traces-dev/`, `traces-cases/`, caches, compiled files, `.env*` except `.env.example`, temporary files and archives. It clears the stage only if it made it. It writes a fresh `code.zip` with forward-slash names at the root, reopens it to check it, and prints the listing. `--smoke N` unzips the archive as `code/` in a temporary folder and runs N cases offline from it with `ADPLAN_DATASET` set.

## Checks

- `python -m pytest code`: samples, cutoff leaks in prompts, verifier rejections, output contract, agent loop with a scripted client, baseline snapshot, evaluator verdicts, packaging.
- `code/evaluation/sample_check.py`: engine or any CSV against the worked samples.
- `code/evaluation/main.py`: per-case verdicts for a run.
- `code/package.py --check-only`: whether a finished run is ready to package.
