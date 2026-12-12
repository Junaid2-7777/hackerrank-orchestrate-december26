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

The agent loop keeps one message format (content blocks: text, tool call, tool result, image). `backends.py` translates it per provider. Adaption Labs is the default, through OpenAI-compatible Chat Completions at `https://api.prod.adaptionlabs.ai/api/v1`. Chat tool messages carry text only, so frames from `inspect_creative` are sent as a user message right after the tool results. Adaption's docs do not say which models support tool calls, so that is confirmed by a smoke run, not by documentation.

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

## Checks

- `python -m pytest code`: samples, cutoff leaks in prompts, verifier rejections, output contract, agent loop with a scripted client.
- `code/evaluation/sample_check.py`: engine or any CSV against the worked samples.
- `code/evaluation/main.py`: per-case verdicts for a run.
