"""The evaluator: an independent reference, grounded directives, content checks, run integrity and the usage report.
No model calls. Run from the repo root: python -m pytest code"""
from __future__ import annotations

import csv
import importlib.util
import io
import json
import shutil
import sys
import types
from pathlib import Path

import pytest

CODE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_DIR))

from adplan import offline  # noqa: E402
from adplan.agent import offline_case  # noqa: E402
from adplan.data import Store  # noqa: E402
from adplan.engine import Directives  # noqa: E402
from adplan.verify import OUTPUT_COLUMNS, assemble, dumps  # noqa: E402


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


evaluator = _load("adplan_evaluator_p9", CODE_DIR / "evaluation" / "main.py")
PASS, REVIEW, FAIL = evaluator.PASS, evaluator.REVIEW, evaluator.FAIL
needs_ffprobe = pytest.mark.skipif(not shutil.which("ffprobe"), reason="ffprobe not on PATH")


@pytest.fixture(scope="module")
def store() -> Store:
    return Store()


def plan_row(store, case_id, allocations=None, directives=None, edit=None) -> dict:
    """The offline submission for `case_id` with `allocations` [(ad, scope, usd)] and `directives` swapped in,
    assembled into a row; `edit(row)` then changes the row the way a hand-made or malformed plan would."""
    req = store.requests[case_id]
    sub = offline.submission(store, req)
    if allocations is not None:
        sub["allocations"] = [{"ad_variant_id": a, "scope_id": s, "allocation_usd": v} for a, s, v in allocations]
    if directives is not None:
        sub["directives"] = directives
    row = dict(assemble(store, req, sub)["row"])
    if edit:
        edit(row)
    return row


def agent_trace(store, case_id, row, directives=None, steps=()) -> dict:
    """An agent trace that produced `row`: the harness's retrieval steps, one model turn, any extra `steps`."""
    trace = offline_case(store, store.requests[case_id])
    trace.update({"mode": "agent", "provider": "anthropic", "model": "fake-model", "row": dict(row),
                  "directives": Directives.from_dict(directives).to_dict()})
    trace["steps"] = trace["steps"] + [{"type": "model", "served_by": "fake-model", "usage": {"calls": 1}}] + list(steps)
    return trace


def evaluate(store, case_id, allocations=None, directives=None, edit=None, steps=()) -> dict:
    row = plan_row(store, case_id, allocations, directives, edit)
    return evaluator.evaluate_case(store, store.requests[case_id], row, agent_trace(store, case_id, row, directives, steps))


def reasons(result: dict) -> str:
    return "\n".join(result["reasons"])


def edit_json(column: str, change):
    def edit(row: dict) -> None:
        value = json.loads(row[column])
        row[column] = dumps(change(value))
    return edit


def proposed(**fields) -> dict:
    return {"status": "proposed", "comparison_id": None, "arms": ["current copy", "new copy"], "varied": ["opening line"],
            "held_fixed": ["audience", "placement", "offer"],
            "decision_rule": "Switch if cost per outcome falls and the secondary rate stays within the limit.", **fields}


# ---- the reference and the offline baseline --------------------------------------------------------------------


@pytest.mark.parametrize("case_id", ["case_36", "case_54", "case_59", "case_82", "case_101", "case_164", "case_236", "case_293",
                                     "case_41", "case_642"])
def test_offline_rows_pass(store, case_id):
    req = store.requests[case_id]
    trace = offline_case(store, req)
    result = evaluator.evaluate_case(store, req, trace["row"], trace)
    assert result["verdict"] == PASS, result["reasons"]


def test_the_correct_single_block_passes(store):
    assert evaluate(store, "case_54", [("ad_41", "scope_336", 150)])["verdict"] == PASS


def test_the_old_block_split_fails(store):
    result = evaluate(store, "case_54", [("ad_42", "scope_336", 71), ("ad_41", "scope_336", 89)])
    assert result["decision"] == FAIL and "at most one complete block" in reasons(result)


def test_the_cross_check_decoy_fails(store):
    result = evaluate(store, "case_236", [("ad_12", "scope_1179", 130)])
    assert result["decision"] == FAIL and "fails the placement sign-off (ad-limit_629)" in reasons(result)


def test_spending_over_the_shared_cap_in_force_fails_whatever_the_directives(store):
    over = [("ad_135", "scope_1381", 72), ("ad_136", "scope_1382", 53)]
    result = evaluate(store, "case_82", over)
    assert result["decision"] == FAIL and "share a cap of $110" in reasons(result)
    stale_cap = {"shared_caps": [{"ad_ids": ["ad_135", "ad_136"], "cap_usd": 133, "reason": "signed cap"}]}
    result = evaluate(store, "case_82", over, stale_cap)
    assert "shared cap $133 for ad_135+ad_136, but the cap in force at the cutoff is $110" in reasons(result)
    assert evaluate(store, "case_82", [("ad_135", "scope_1381", 72), ("ad_136", "scope_1382", 38)])["verdict"] == PASS


# ---- directives are grounded before they are replayed ----------------------------------------------------------


def test_a_raised_cap_override_fails(store):
    raise_cap = {"cap_overrides": [{"ad_id": "ad_01", "scope_id": "scope_287", "cap_usd": 91, "reason": "provisional clearance"}]}
    result = evaluate(store, "case_50", [("ad_01", "scope_287", 91), ("ad_05", "scope_288", 68)], raise_cap)
    text = reasons(result)
    assert result["decision"] == FAIL
    assert "cap_overrides can only lower a cap" in text and "ad_01 @ scope_287 gets $91 but its cap is $47" in text


def test_a_dashboard_report_override_fails(store):
    dashboard = {"report_overrides": {"delivery_923": "outcome-report_5212"}}
    result = evaluate(store, "case_164", directives=dashboard)
    text = reasons(result)
    assert result["decision"] == FAIL and "an operational export" in text
    # The row's metrics were computed under the dashboard count (27); the evaluator replays the signed 23.
    assert result["reasoning"] == FAIL and "ad_01 @ scope_400 primary.value" in text


def test_excluding_the_winner_without_grounds_is_reviewed(store):
    prefers = {"exclude": [{"ad_id": "ad_147", "reason": "client prefers the other ad"}]}
    result = evaluate(store, "case_41", [("ad_21", "scope_140", 135)], prefers)
    assert result["verdict"] == REVIEW and result["decision"] == REVIEW
    assert "rests on directives the records do not ground" in reasons(result) and "client prefers the other ad" in reasons(result)


def test_unit_values_must_match_the_parsed_terms_per_ad(store):
    swapped = evaluate(store, "case_36", directives={"unit_values": {"ad_09": 25, "ad_11": 22}})
    assert swapped["decision"] == FAIL and "unit_values gives ad_09 $25, but the request states $22 for it" in reasons(swapped)
    assert evaluate(store, "case_36", directives={"unit_values": {"ad_09": 22, "ad_11": 25}})["verdict"] == PASS
    swapped59 = evaluate(store, "case_59", directives={"unit_values": {"ad_101": 6.3, "ad_102": 9.2}})
    assert swapped59["decision"] == FAIL and "the request states $9.20 for it" in reasons(swapped59)


def test_min_confirmed_outcomes_one_is_listed_as_a_directive(store):
    result = evaluate(store, "case_01", directives={"min_confirmed_outcomes": 1})
    assert any(n.startswith('directives: {"min_confirmed_outcomes":1}') for n in result["notes"]), result["notes"]


def test_quotes_question(store):
    q = store.requests["case_71"].question
    assert evaluator.quotes_question("the question says: Keep the currently approved cue, audience, placement", q)
    assert not evaluator.quotes_question("client prefers the other ad", q)


# ---- comparisons, tests, creative and prose ---------------------------------------------------------------------


def test_an_inverted_finding_is_reviewed(store):
    finding = ("arm_01 won at $9.94 per order while arm_02 cost $13.45; arm_02 missed the 8% return limit, which we credit to "
               "the opening shot.")

    def invert(comparisons):
        return [{**c, "finding": finding} if c.get("comparison_id") == "ab-test_71" else c for c in comparisons]

    result = evaluate(store, "case_71", edit=edit_json("comparisons_json", invert))
    text = reasons(result)
    assert result["reasoning"] == REVIEW
    assert "finding says arm_02 missed the limit, but its recorded rate 6.35% meets it" in text
    assert "finding says arm_01 won, but the records favour arm_02" in text


def test_a_winner_must_meet_the_limit_and_cheaper_compares_cost(store):
    # ab-test_161: arm_02 is cheaper ($5.65 against $9.83) but misses the 10% limit, so arm_01 is the winner.
    def say(finding):
        return edit_json("comparisons_json", lambda cs: [{**c, "finding": finding} if c.get("comparison_id") == "ab-test_161" else c
                                                         for c in cs])

    right = "arm_01 wins at $9.83 per outcome; arm_02 was cheaper at $5.65 but breached the limit at 10.46% against 9.35%."
    assert "finding says" not in reasons(evaluate(store, "case_161", edit=say(right)))
    contracted = "arm_01 cost $9.83 at 9.35% and didn't exceed the limit; arm_02 cost $5.65 and didn't meet the limit at 10.46%."
    assert "finding says" not in reasons(evaluate(store, "case_161", edit=say(contracted)))
    wrong = "arm_02 wins at $5.65 per outcome; arm_01 cost $9.83 with 9.35% against arm_02's 10.46%."
    assert "finding says arm_02 wins, but the records favour arm_01" in reasons(evaluate(store, "case_161", edit=say(wrong)))


def test_a_denied_single_element_credit_is_not_a_credit():
    assert evaluator.credits_one_element("The lift is credited to the CTA.")
    assert evaluator.credits_one_element("Copy and CTA both changed. The opening line drove the result.")
    assert not evaluator.credits_one_element("Copy and CTA both changed, so the lift cannot be credited to a single element.")
    assert not evaluator.credits_one_element("The test did not isolate the opening line.")


def test_a_single_element_credit_is_reviewed_when_the_arms_differ_in_several(store):
    offline_result = evaluate(store, "case_77")
    assert "ab-test_77 arms differ in copy and CTA, but varied names only 1 element(s)" in reasons(offline_result)

    def both(comparisons):
        return [{**c, "varied": ["opening line added to the copy", "CTA changed from Learn more to See Details"]}
                if c.get("comparison_id") == "ab-test_77" else c for c in comparisons]

    assert "ab-test_77 arms differ" not in reasons(evaluate(store, "case_77", edit=edit_json("comparisons_json", both)))

    def credited(comparisons):
        return [{**c, "varied": ["opening line", "CTA"], "finding": c["finding"] + " The lift is credited to the CTA."}
                if c.get("comparison_id") == "ab-test_77" else c for c in comparisons]

    assert "ab-test_77 credits a single element, but the arms differ in copy and CTA" in \
        reasons(evaluate(store, "case_77", edit=edit_json("comparisons_json", credited)))


def test_a_test_cost_that_drops_the_fee_fails(store):
    def add(cost):
        return edit_json("comparisons_json", lambda cs: cs + [proposed(estimated_cost_usd=cost, available_for_test_usd=62,
                                                                       fits_budget=cost <= 62)])

    assert evaluator.test_parser_validated(store)
    wrong = evaluate(store, "case_121", edit=add(54))
    assert wrong["reasoning"] == FAIL and "estimated_cost_usd $54 does not match the stated price for 2 arms" in reasons(wrong)
    assert "estimated_cost_usd" not in reasons(evaluate(store, "case_121", edit=add(60)))
    undated = evaluate(store, "case_121", edit=edit_json("comparisons_json", lambda cs: cs + [
        proposed(estimated_cost_usd=60, available_for_test_usd=62, fits_budget=True, fits_deadline=True)]))
    assert "fits_deadline is set, but the question names no date" in reasons(undated)


def test_a_slot_that_reports_too_late_cannot_be_marked_as_fitting(store):
    def slot(cost, fits):
        return edit_json("comparisons_json", lambda cs: cs + [proposed(estimated_cost_usd=cost, available_for_test_usd=30,
                                                                       fits_budget=True, fits_deadline=fits)])

    standard = evaluate(store, "case_433", edit=slot(28, True))
    assert standard["reasoning"] == FAIL
    assert "fits_deadline is true, but the result lands 2026-02-26 against the 2026-02-25 deadline" in reasons(standard)
    assert "fits_deadline" not in reasons(evaluate(store, "case_433", edit=slot(28, False)))
    assert "fits_deadline" not in reasons(evaluate(store, "case_433", edit=slot(22, True)))


def test_a_post_cutoff_record_in_the_rationale_fails(store):
    def leak(row):
        row["rationale"] += " ad-limit_11 (reported 2026-01-28) revises the New York clearance."

    result = evaluate(store, "case_50", edit=leak)
    assert result["evidence"] == FAIL and "the rationale names ad-limit_11: ad-limit_11 was reported after the cutoff" in reasons(result)


def test_a_wrong_unallocated_amount_in_the_rationale_is_reviewed(store):
    def say(row):
        row["rationale"] += " $1 stays unallocated."

    assert "the rationale says $1 is unallocated, but the plan leaves $51" in reasons(evaluate(store, "case_50", edit=say))


def test_a_calculated_figure_under_the_wrong_label_is_reviewed(store):
    calls = [{"type": "tool", "tool": "calculate", "input": {"expression": "280*22/1340.64"}, "is_error": False,
              "result": {"result": 280 * 22 / 1340.64}},
             {"type": "tool", "tool": "calculate", "input": {"expression": "224*25/1340.64"}, "is_error": False,
              "result": {"result": 224 * 25 / 1340.64}}]

    def label(row):
        row["rationale"] = "Fund ad_09 with $125: it delivers higher net value per historical dollar, 4.59 vs 4.18."

    result = evaluate(store, "case_36", edit=label, steps=calls)
    assert result["verdict"] == REVIEW and result["reasoning"] == REVIEW
    assert "states 4.59 next to 'net value per dollar': it is 280*22/1340.64 from a calculate call" in reasons(result)
    assert "3.59" in reasons(result)

    def gross(row):
        row["rationale"] = "Fund ad_09 with $125: its gross value per historical dollar is 4.59 against 4.18 for ad_11."

    assert "calculate call" not in reasons(evaluate(store, "case_36", edit=gross, steps=calls))
    # 280, 22 and 1340.64 are all record figures: a grounded call that re-derives the metric is still reviewed.
    assert all(c.grounded for c in evaluator._calculations(calls, evaluator._operand_values(
        store.requests["case_36"], {280.0, 224.0, 22.0, 25.0, 1340.64})))


def calc(expression: str, value: float) -> dict:
    return {"type": "tool", "tool": "calculate", "input": {"expression": expression}, "is_error": False, "result": {"result": value}}


def add_to_rationale(text: str):
    def edit(row: dict) -> None:
        row["rationale"] += " " + text
    return edit


def test_calculate_operands_are_read_as_written():
    assert evaluator._operands("($1,340.64 - 42) / 16") == [(1340.64, 2, "1340.64"), (42.0, 0, "42"), (16.0, 0, "16")]
    assert evaluator._operands("620 -") is None


def test_a_figure_calculated_from_grounded_operands_is_grounded(store):
    """case_27 asks for the dollar impact of one reversed order at the stated unit value: the engine's net values less
    the request's $42 outcome value are grounded, though no record states $578 or $494."""
    reversal = add_to_rationale("Reversing one credited order reduces net value by $42 in each cohort: $578 and $494 respectively.")
    result = evaluate(store, "case_27", edit=reversal, steps=[calc("620 - 42", 578), calc("536 - 42", 494)])
    assert result["verdict"] == PASS, result["reasons"]
    assert result["notes"] == []
    # Without the calls the figures trace to nothing: no REVIEW (no expression to name), but a note lists them.
    bare = evaluate(store, "case_27", edit=reversal)
    assert bare["reasoning"] == PASS and "numbers not traceable to the records: 578, 494" in bare["notes"]


def test_a_chain_of_grounded_calculations_is_grounded(store):
    ratio = add_to_rationale("After one reversal New York returns 11.12 dollars of contribution for each dollar spent.")
    chained = evaluate(store, "case_27", edit=ratio, steps=[calc("620 - 42", 578), calc("578 / 52", 578 / 52)])
    assert chained["verdict"] == PASS and chained["notes"] == [], chained["reasons"] + chained["notes"]
    # The same chain started from a figure no record holds is not grounded, and the note names the operand.
    loose = add_to_rationale("After one reversal New York returns 10.82 dollars of contribution for each dollar spent.")
    broken = evaluate(store, "case_27", edit=loose, steps=[calc("620 - 57.25", 562.75), calc("562.75 / 52", 562.75 / 52)])
    assert "10.82 (562.75 / 52: operand 562.75 traces to no record)" in "\n".join(broken["notes"])


def test_a_calculated_figure_with_an_untraced_operand_is_still_reviewed(store):
    claim = add_to_rationale("Reversing one credited order reduces New York's net value to $562.75.")
    result = evaluate(store, "case_27", edit=claim, steps=[calc("620 - 57.25", 562.75)])
    assert result["verdict"] == REVIEW and result["reasoning"] == REVIEW
    assert ("states 562.75 next to 'net value': it is 620 - 57.25 from a calculate call (operand 57.25 traces to no record), "
            "not a record value") in reasons(result)
    # A grounded call that does not start from the engine's net value is a second reading of the metric: reviewed.
    recount = add_to_rationale("New York's net value is $630 at the stated unit value.")
    result = evaluate(store, "case_27", edit=recount, steps=[calc("15 * 42", 630)])
    assert "states 630 next to 'net value': it is 15 * 42 from a calculate call, not a record value" in reasons(result)


def test_creative_recommendations_are_checked_against_the_records(store):
    def recs(*items):
        return edit_json("creative_recommendations_json", lambda _: list(items))

    def creative(**fields):
        return {"ad_variant_id": "ad_201", "element": "opening", "proposed_change": "Open on the clip.", **fields}

    foreign = evaluate(store, "case_71", edit=recs(creative(ad_variant_id="ad_13")))
    assert foreign["evidence"] == FAIL and "names ad_13, which is not an ad of campaign_25" in reasons(foreign)
    unknown = evaluate(store, "case_71", edit=recs(creative(source_id="video-segment_99999")))
    assert unknown["evidence"] == FAIL and "creative recommendation source video-segment_99999" in reasons(unknown)
    backwards = evaluate(store, "case_71", edit=recs(creative(reference="00:05–00:03")))
    assert "creative reference '00:05–00:03' starts after it ends" in reasons(backwards)
    invented = evaluate(store, "case_71", edit=recs(creative(reference='Copy line: "Clip on and run further."')))
    assert invented["evidence"] == FAIL and "as copy, but it is not in ad_201's copy or CTA" in reasons(invented)
    real = evaluate(store, "case_71", edit=recs(creative(reference='Copy line: "See how JBL Soundgear Clips sit on the ear"')))
    assert "copy or CTA" not in reasons(real)
    # Copy quoted next to a CTA marker: FAIL when the creative was never inspected, REVIEW when the trace inspected it
    # (the line may be on-screen text the catalog does not carry).
    on_screen = recs(creative(reference='00:01 CTA overlay reads "Clip on and run further"'))
    assert "as copy, but it is not in ad_201's copy or CTA" in "\n".join(evaluate(store, "case_71", edit=on_screen)["reasons"])
    inspect = {"type": "tool", "tool": "inspect_creative", "input": {"ad_id": "ad_201"}, "is_error": False, "result": {"frames": [1.0]}}
    inspected = evaluate(store, "case_71", edit=on_screen, steps=[inspect])
    assert any(r.startswith("evidence (review):") and "on-screen text" in r for r in inspected["reasons"])
    assert not any(r.startswith("evidence:") and "copy or CTA" in r for r in inspected["reasons"])


def test_another_ads_copy_is_reviewed_unless_the_reference_names_that_ad(store):
    def ref(reference):
        return edit_json("creative_recommendations_json", lambda _: [
            {"ad_variant_id": "ad_135", "element": "CTA", "proposed_change": "Keep the CTA.", "reference": reference}])

    contrast = evaluate(store, "case_30", edit=ref('CTA text: "Open the starter exercise" (ad_135) vs "Sign Up" (ad_138)'))
    assert "copy, not ad_135's" not in reasons(contrast) and "copy or CTA" not in reasons(contrast)
    borrowed = evaluate(store, "case_30", edit=ref('CTA text: "Sign Up"'))
    assert "ad_138's copy, not ad_135's" in reasons(borrowed)


@needs_ffprobe
def test_a_timestamp_past_the_end_of_the_video_fails(store):
    inspect = {"type": "tool", "tool": "inspect_creative", "input": {"ad_id": "ad_200", "start_s": 0, "end_s": 5}, "is_error": False,
               "result": {"ad_id": "ad_200", "frames": [0.4, 1.2, 2.1]}}

    def rec(reference):
        return edit_json("creative_recommendations_json", lambda _: [
            {"ad_variant_id": "ad_200", "element": "opening shot", "proposed_change": "Open on the clip.", "reference": reference}])

    late = evaluate(store, "case_71", edit=rec("01:30–01:35"), steps=[inspect])
    assert late["evidence"] == FAIL and "runs past the end of ad_200's video" in reasons(late)
    outside = evaluate(store, "case_71", edit=rec("00:20–00:22"), steps=[inspect])
    assert "lies outside every window the trace inspected" in reasons(outside)
    inside = evaluate(store, "case_71", edit=rec("00:01–00:03"), steps=[inspect])
    assert "00:01–00:03" not in reasons(inside)


def test_requested_deliverables_are_reviewed(store):
    asked = evaluate(store, "case_71")
    text = reasons(asked)
    assert 'the question asks for a proposed test ("Propose one follow-up A/B test on the rollout-ready creative.")' in text
    assert "no creative recommendation gives a reference" in text
    # A conditional test: case_55's ad_46 settled at zero, so the test is due; case_83's ad_75 has not settled at zero.
    assert "if its current cohort settled at zero, which it did in scope_338" in reasons(evaluate(store, "case_55"))
    assert "settled at zero" not in reasons(evaluate(store, "case_83"))
    assert "the request prices a test, but no proposed comparison estimates its cost" in reasons(evaluate(store, "case_433"))


# ---- wording the full run misread (each case below was a false REVIEW in the 500-case run) ----------------------


def say_finding(comparison_id: str, finding: str):
    return edit_json("comparisons_json", lambda cs: [{**c, "finding": finding} if c.get("comparison_id") == comparison_id else c
                                                     for c in cs])


def recommend(**fields):
    return edit_json("creative_recommendations_json", lambda _: [{"proposed_change": "Change it.", **fields}])


def inspect_step(ad_id: str) -> dict:
    return {"type": "tool", "tool": "inspect_creative", "input": {"ad_id": ad_id}, "is_error": False, "result": {"frames": [0.5, 3.0]}}


def test_limit_words_in_record_ids_and_the_metric_name_are_not_limit_verdicts(store):
    # case_241 (failed_guide_delivery_rate, both arms within 8%): "failed delivery rate" names the metric, and
    # ad-limit_880 is a creative clearance, not the secondary limit.
    finding = ("arm_01 (ad_211, general edition): 68 confirmed outcomes, $8.21 cost per outcome, 5.56% failed delivery rate (20/360). "
               "arm_02 (ad_210): 92 confirmed outcomes, $6.07 cost per outcome, 5.88% failed delivery rate (17/289), meeting the "
               "<=8% limit. ad_210 fails the creative clearance (ad-limit_880) and cannot be funded.")
    assert "finding says" not in reasons(evaluate(store, "case_241", edit=say_finding("ab-test_241", finding)))
    # The same metric name next to a real verdict is still read.
    wrong = "arm_02 (ad_210) at 5.88% failed delivery rate exceeds the 8% limit."
    assert "ab-test_241 finding says arm_02 missed the limit, but its recorded rate 5.88% meets it" in \
        reasons(evaluate(store, "case_241", edit=say_finding("ab-test_241", wrong)))
    passive = "The 8% limit was missed by arm_01 (ad_211)."
    assert "finding says arm_01 missed the limit" in reasons(evaluate(store, "case_241", edit=say_finding("ab-test_241", passive)))


def test_a_limit_verdict_belongs_to_the_arm_named_before_it(store):
    # case_643: arm_02 is the one not fundable; arm_01 is only the object of "fund only arm_01".
    finding = ("arm_01 (ad_107): 14 confirmed outcomes, secondary 1/101=0.99% meets <=2% limit. arm_02 has lower cost per outcome "
               "but is not fundable due to secondary limit miss, changing today's booking to fund only arm_01.")
    assert "finding says" not in reasons(evaluate(store, "case_643", edit=say_finding("ab-test_643", finding)))
    wrong = "arm_01 (ad_107) missed the 2% limit at 0.99%."
    assert "ab-test_643 finding says arm_01 missed the limit, but its recorded rate 0.99% meets it" in \
        reasons(evaluate(store, "case_643", edit=say_finding("ab-test_643", wrong)))


@pytest.mark.parametrize("text", [
    "The edit drove 127% more outcomes at 56% lower cost.",                                                  # case_134
    "Arm 02's direct opening line and 'See Details' CTA drove 117% more outcomes at 54% lower cost.",        # case_184
    "Treatment's 117% higher outcomes and 54% lower cost show combined creative changes drove improvement.",  # case_244
    "The treatment's opening line, plus the CTA change from 'Learn More' to 'See Details', drove 2.2x more outcomes.",  # case_393
    "Follow-up test to isolate CTA effect from ab-test_536 which changed both video and CTA",                # case_536
])
def test_crediting_the_treatment_or_several_elements_is_not_a_single_element_credit(text):
    assert not evaluator.credits_one_element(text)


@pytest.mark.parametrize("text", [
    "The CTA drove the lift.",
    "The CTA drove the lift, while the copy change had no effect.",
    "The lift was driven by the new opening line.",
    "The test isolated the CTA effect.",
    "A single change drove the result.",
])
def test_crediting_one_element_is_still_a_single_element_credit(text):
    assert evaluator.credits_one_element(text)


def test_a_relative_change_is_not_a_metric_value(store):
    # case_166: "increased outcomes by 127%" sits after 'cost per outcome' but is a percentage change.
    steps = [calc("(225 - 99) / 99 * 100", (225 - 99) / 99 * 100)]
    finding = "This edit reduced cost per outcome by 56% and increased outcomes by 127%."
    assert "next to 'cost per outcome'" not in reasons(evaluate(store, "case_166", edit=say_finding("ab-test_166", finding), steps=steps))
    dollars = "The edit's cost per outcome is $127."
    assert "states 127 next to 'cost per outcome'" in reasons(evaluate(store, "case_166", edit=say_finding("ab-test_166", dollars),
                                                                       steps=steps))


def test_the_reservation_projection_the_question_prescribes_is_a_record_value(store):
    # case_59: project floor(price * outcomes / spend), times contribution less the incentive, less the price.
    req = store.requests["case_59"]
    values = evaluator.projected_values(req, evaluator.build_pack(store, req))
    for v in (21, 8.65, 46.65, 28, 5.75, 26.0):
        assert any(abs(v - x) < 0.005 for x in values), v
    assert evaluator.projected_values(store.requests["case_71"], evaluator.build_pack(store, store.requests["case_71"])) == set()
    projected = add_to_rationale("Projected 21 outcomes at $8.65 net contribution each yields $46.65 net value versus $26.00 for ad_102.")
    result = evaluate(store, "case_59", edit=projected, steps=[calc("21 * (9.20 - 0.55) - 135", 46.65)])
    assert "next to 'net value'" not in reasons(result) and not any("8.65" in n or "46.65" in n for n in result["notes"])
    # Leaving out the incentive is not the prescribed figure: still reviewed.
    gross = add_to_rationale("ad_101's projected net value is $58.20.")
    assert "states 58.20 next to 'net value'" in reasons(evaluate(store, "case_59", edit=gross, steps=[calc("21 * 9.20 - 135", 58.2)]))


def test_a_visual_detail_is_checked_on_the_creative_the_reference_describes(store):
    # case_106: the close-up is ad_119's, and the trace inspected ad_119.
    peer = recommend(ad_variant_id="ad_117", element="video insert", source_id="ad_119",
                     reference="Close-up image in ad_119 showing earbud with crystal decoration being placed on ear")
    assert "cites a visual detail" not in reasons(evaluate(store, "case_106", edit=peer, steps=[inspect_step("ad_119")]))
    assert "creative recommendation for ad_117 cites a visual detail of ad_119 but the trace shows no inspect_creative call" in \
        reasons(evaluate(store, "case_106", edit=peer))
    # case_300 / case_359: a reference that names no ad describes its source.
    source = recommend(ad_variant_id="ad_117", element="video opening", source_id="ad_122",
                       reference="Image shows hand holding earbud close to lens with overlay text")
    assert "cites a visual detail" not in reasons(evaluate(store, "case_359", edit=source, steps=[inspect_step("ad_122")]))
    # case_88: the recommended ad's own look, never inspected.
    own = recommend(ad_variant_id="ad_01", element="opening shot", source_id="ad_01", reference="00:00-00:03")
    text = reasons(evaluate(store, "case_88", edit=own))
    assert "creative recommendation for ad_01 cites a visual detail but the trace shows no inspect_creative call" in text
    assert "creative reference '00:00-00:03' gives a timestamp, but ad_01 has no video" in text


def test_a_reference_made_of_played_segment_bounds_needs_no_inspection(store):
    # case_249: video-segment_508 played 1.247 s to 2.768 s of ad_192.
    bounds = recommend(ad_variant_id="ad_192", element="opening shot", source_id="video-segment_508", reference="00:01.247–00:02.768")
    assert "cites a visual detail" not in reasons(evaluate(store, "case_249", edit=bounds))
    described = recommend(ad_variant_id="ad_192", element="opening shot", source_id="video-segment_508",
                          reference="00:01.247–00:02.768 shows the barista handing over the cup")
    assert "creative recommendation for ad_192 cites a visual detail" in reasons(evaluate(store, "case_249", edit=described))


def test_a_timestamp_for_an_image_ad_points_into_the_video_the_reference_names(store):
    # case_168: ad_28 is a still; the frame is ad_29's.
    peer = recommend(ad_variant_id="ad_28", element="headline", source_id="ad_29", reference="00:03.001 frame from ad_29 video")
    assert "has no video" not in reasons(evaluate(store, "case_168", edit=peer, steps=[inspect_step("ad_29")]))
    alone = recommend(ad_variant_id="ad_28", element="headline", reference="00:03.001 frame")
    assert "creative reference '00:03.001' gives a timestamp, but ad_28 has no video" in reasons(evaluate(store, "case_168", edit=alone))


@needs_ffprobe
def test_a_clock_on_a_video_ad_is_still_read_against_its_own_video(store):
    # case_283: ad_41 has a 15 s video. "10:01 AM" is the time shown in ad_44's still, not a timestamp; the on-screen
    # quote and the look are ad_44's, which the trace inspected.
    rec = recommend(ad_variant_id="ad_41", element="visual treatment of messaging", source_id="ad_44",
                    reference="Glowing teal notification bubble in ad_44 image showing \"You're glowing\" at 10:01 AM")
    result = evaluate(store, "case_283", edit=rec, steps=[inspect_step("ad_44")])
    assert result["evidence"] == PASS
    assert "cites a visual detail" not in reasons(result) and "You're glowing" not in reasons(result)
    # A bare timestamp past the end of ad_41's video still fails.
    late = recommend(ad_variant_id="ad_41", element="opening shot", reference="frame at 10:01 of ad_41")
    result = evaluate(store, "case_283", edit=late, steps=[inspect_step("ad_41")])
    assert result["evidence"] == FAIL and "creative reference '10:01' runs past the end of ad_41's video" in reasons(result)


def test_quoted_copy_of_the_source_ad_or_with_an_escaped_line_break_is_not_misattributed(store):
    # case_263: the line is ad_61's (and ad_59's), and the recommendation cites ad_61 as its source.
    borrowed = recommend(ad_variant_id="ad_58", element="copy", source_id="ad_61", reference='Copy line: "Scheduling checklist"')
    assert "copy, not ad_58's" not in reasons(evaluate(store, "case_263", edit=borrowed))
    unsourced = recommend(ad_variant_id="ad_58", element="copy", reference='Copy line: "Scheduling checklist"')
    text = reasons(evaluate(store, "case_263", edit=unsourced))
    assert text.count("which is ad_59 and ad_61's copy, not ad_58's") == 1
    # case_541: the ad's copy breaks the line; the plan wrote the break as "\n".
    assert evaluator._norm_quote("exercise.\\nTry the release-notes workflow") == "exercise. try the release-notes workflow"
    escaped = recommend(ad_variant_id="ad_187", element="opening line", source_id="ab-test_541",
                        reference='Copy: "Verify the assigned workflow result before finishing the exercise.\\nTry the release-notes workflow..."')
    assert "copy or CTA" not in reasons(evaluate(store, "case_541", edit=escaped, steps=[inspect_step("ad_187")]))


@pytest.mark.parametrize("case_id, expected", [("case_157", "tie broken by ID order only (ad_97@scope_1141 vs ad_98@scope_1141)"),
                                               ("case_639", "ADDRESS CHECK"),
                                               ("case_78", "CREATIVE CHECK REQUIRED: the signed handoff")])
def test_cases_the_records_cannot_settle_are_reviewed_on_the_baseline(store, case_id, expected):
    result = evaluate(store, case_id)
    assert result["decision"] == REVIEW and expected in reasons(result)


# ---- run integrity ---------------------------------------------------------------------------------------------


def test_a_trace_that_did_not_produce_the_row_is_stale(store):
    req = store.requests["case_01"]
    trace = offline_case(store, req)
    row = dict(trace["row"], rationale=trace["row"]["rationale"] + " Rewritten later.")
    result = evaluator.evaluate_case(store, req, row, trace)
    assert result["evidence"] == FAIL and "stale trace" in reasons(result) and result["mode"] == evaluator.STALE_MODE
    assert evaluator.row_matches(trace, trace["row"]) and not evaluator.row_matches(trace, row)


def test_a_row_read_back_from_the_csv_matches_its_trace(store):
    trace = offline_case(store, store.requests["case_71"])
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=OUTPUT_COLUMNS, lineterminator="\n")
    writer.writeheader()
    writer.writerow(trace["row"])
    row = next(csv.DictReader(io.StringIO(buf.getvalue())))
    assert evaluator.row_matches(trace, row)


@pytest.mark.parametrize("change", [
    lambda r: r.update(allocations_json='[{"ad_variant_id":"ad_92","scope":{"scope_id":"scope_319"},"allocation_usd":"52 USD"}]'),
    lambda r: r.update(allocations_json='[{"ad_variant_id":"ad_92","scope":"scope_319","allocation_usd":52}]'),
    lambda r: r.update(allocations_json='[{"ad_variant_id":"ad_92","scope":{"scope_id":"scope_319"},"allocation_usd":true}]'),
    lambda r: r.update(comparisons_json=dumps([proposed(estimated_cost_usd=60, available_for_test_usd=None, fits_budget=True)])),
    lambda r: r.update(comparisons_json=dumps([proposed(estimated_cost_usd="$60", available_for_test_usd=62, fits_budget=True)])),
    lambda r: r.update(comparisons_json=dumps([{"status": "analyzed", "comparison_id": ["x"], "arms": [1, 2], "finding": None}])),
    lambda r: r.update(creative_recommendations_json='[{"ad_variant_id":["ad_92"],"reference":17,"source_id":{"a":1}}]'),
    lambda r: r.update(decision_metrics_json='[{"ad_variant_id":"ad_92","scope":{"scope_id":"scope_319"},"primary":[],"secondary":7}]'),
    lambda r: r.update(decision_metrics_json="not json", unallocated_budget_usd="NaN"),
    lambda r: r.update(unallocated_budget_usd="inf", rationale=None),
])
def test_malformed_rows_fail_without_stopping_the_evaluation(store, change):
    req = store.requests["case_121"]
    row = dict(offline_case(store, req)["row"])
    change(row)
    result = evaluator.evaluate_case(store, req, row, None)
    assert result["verdict"] == FAIL, result["reasons"]
    # Each malformed value is named by a check, not caught by the catch-all, so the rest of the row is still checked.
    assert "evaluator error" not in reasons(result)


def test_an_unexpected_error_is_a_fail_for_that_case_only(store, monkeypatch):
    req = store.requests["case_01"]
    row = offline_case(store, req)["row"]

    def boom(*args, **kwargs):
        raise RuntimeError("index out of range")

    monkeypatch.setattr(evaluator, "build_pack", boom)
    result = evaluator.evaluate_case(store, req, row, None)
    assert result["verdict"] == FAIL and "evaluator error: RuntimeError: index out of range" in reasons(result)


# ---- usage and cost --------------------------------------------------------------------------------------------


def model_step(model: str, tokens: int = 1000, reported: float | None = None) -> dict:
    usage = {"calls": 1, "input_tokens": tokens, "output_tokens": tokens // 10, "cache_creation_input_tokens": 0,
             "cache_read_input_tokens": 0}
    if reported is not None:
        usage["reported_cost_usd"] = reported
    return {"type": "model", "served_by": model, "usage": usage}


@pytest.mark.parametrize("served, key", [("claude-opus-5-5-uc", "claude-opus-5-5"), ("claude-opus-5-5", "claude-opus-5-5"),
                                         ("anthropic/claude-opus-5-5-20261201", "claude-opus-5-5"),
                                         ("us.anthropic.claude-opus-5-5-v1:0", "claude-opus-5-5"),
                                         ("claude-opus-5-uc", "claude-opus-5"), ("qwen3.5-397b", "qwen3.5-397b"),
                                         ("claude-opus-5-6", None), ("mystery-model", None)])
def test_served_model_ids_find_their_price(served, key, monkeypatch):
    monkeypatch.delenv("ADPLAN_PRICE_INPUT", raising=False)
    monkeypatch.delenv("ADPLAN_PRICE_OUTPUT", raising=False)
    assert evaluator.price_for(served)[0] == key


def test_usage_of_a_suffixed_opus_id_is_priced():
    usage = evaluator.usage_from_traces({"case_01": {"provider": "anthropic", "steps": [model_step("claude-opus-5-5-uc", 1_000_000)]}})
    u = usage[("anthropic", "claude-opus-5-5-uc")]
    assert evaluator.cost("claude-opus-5-5-uc", u) == pytest.approx(4.00 + 100_000 * 20.00 / 1_000_000)


def test_a_partly_reported_cost_adds_the_table_price_of_the_rest():
    steps = [model_step("qwen3.5-397b", 1000, reported=0.01)] + [model_step("qwen3.5-397b", 1000) for _ in range(999)]
    u = evaluator.usage_from_traces({"case_01": {"provider": "adaption", "steps": steps}})[("adaption", "qwen3.5-397b")]
    assert u["calls"] == 1000 and u["reported_calls"] == 1
    table = (999 * 1000 * 0.55 + 999 * 100 * 3.50) / 1_000_000
    assert evaluator.cost("qwen3.5-397b", u) == pytest.approx(0.01 + table)


def test_earlier_attempts_are_counted_with_their_reported_split():
    attempt = {"provider": "adaption", "served_by": "qwen3.5-397b",
               "usage": {"calls": 3, "input_tokens": 3000, "output_tokens": 300, "reported_cost_usd": 0.02},
               "unreported_usage": {"input_tokens": 2000, "output_tokens": 200}}
    trace = {"provider": "adaption", "steps": [model_step("qwen3.5-397b")], "previous_attempts": [attempt]}
    u = evaluator.usage_from_traces({"case_01": trace})[("adaption", "qwen3.5-397b")]
    assert u["calls"] == 4 and u["input_tokens"] == 4000
    assert evaluator.cost("qwen3.5-397b", u) == pytest.approx(0.02 + (3000 * 0.55 + 300 * 3.50) / 1_000_000)


def test_a_replaced_attempt_keeps_the_split_between_reported_and_unpriced_calls():
    run_main = _load("adplan_run_main_p9", CODE_DIR / "main.py")
    old = {"mode": "agent", "provider": "adaption", "model": "qwen3.5-397b",
           "steps": [model_step("qwen3.5-397b", 1000, reported=0.01), model_step("qwen3.5-397b", 2000)]}
    attempts = run_main.attempts_from(old)
    assert attempts[0]["unreported_usage"]["input_tokens"] == 2000
    u = evaluator.usage_from_traces({"case_01": {"provider": "adaption", "steps": [], "previous_attempts": attempts}})
    assert evaluator.cost("qwen3.5-397b", u[("adaption", "qwen3.5-397b")]) == pytest.approx(0.01 + (2000 * 0.55 + 200 * 3.50) / 1_000_000)


def test_unpriced_models_make_the_totals_incomplete(tmp_path, monkeypatch):
    monkeypatch.delenv("ADPLAN_PRICE_INPUT", raising=False)
    monkeypatch.delenv("ADPLAN_PRICE_OUTPUT", raising=False)
    usage = evaluator.usage_from_traces({"case_01": {"provider": "adaption", "steps": [model_step("mystery-model"), model_step("qwen3.5-397b")]}})
    path = tmp_path / "usage_report.md"
    assert evaluator.write_usage_report(path, 1, usage, {}, {"agent": 1}) == ["mystery-model"]
    text = path.read_text(encoding="utf-8")
    assert "(incomplete: unpriced mystery-model)" in text and "| unpriced |" in text
    monkeypatch.setenv("ADPLAN_PRICE_INPUT", "1")
    monkeypatch.setenv("ADPLAN_PRICE_OUTPUT", "2")
    assert evaluator.write_usage_report(path, 1, usage, {}, {"agent": 1}) == []
    assert "| ADPLAN_PRICE_* |" in path.read_text(encoding="utf-8")


def test_the_run_report_counts_only_matching_traces_and_flags_unpriced_usage(store, tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "dotenv", types.SimpleNamespace(load_dotenv=lambda *a, **k: None))
    monkeypatch.delenv("ADPLAN_PRICE_INPUT", raising=False)
    monkeypatch.delenv("ADPLAN_PRICE_OUTPUT", raising=False)
    traces_dir, out = tmp_path / "traces", tmp_path / "out.csv"
    traces_dir.mkdir()
    rows = []
    for req in store.samples:
        trace = offline_case(store, req)
        rows.append(trace["row"])
        if req.case_id == "case_02":
            trace = {**trace, "row": {**trace["row"], "rationale": "an older row"}}     # stale: its usage must not count
            trace["steps"] = trace["steps"] + [model_step("claude-opus-5-5", 5000)]
        elif req.case_id == "case_01":
            trace["steps"] = trace["steps"] + [model_step("mystery-model")]
        (traces_dir / f"{req.case_id}.json").write_text(json.dumps(trace), encoding="utf-8")
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=OUTPUT_COLUMNS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    out.write_text(buf.getvalue(), encoding="utf-8", newline="\n")
    code = evaluator.main(["--samples", "--output", str(out), "--traces", str(traces_dir), "--report-dir", str(tmp_path)])
    evaluation = (tmp_path / "evaluation.md").read_text(encoding="utf-8")
    usage = (tmp_path / "usage_report.md").read_text(encoding="utf-8")
    assert code == 1                                       # mystery-model has no price
    assert "Trace rows matching output: 36 of 37. Stale (trace row differs from the output row): 1 (case_02)." in evaluation
    assert "Trace rows matching output: 36 of 37." in usage and "claude-opus-5-5" not in usage
    assert "| case_02 | FAIL |" in evaluation and "(stale trace)" in evaluation


def test_time_of_day_in_a_creative_is_not_a_video_timestamp():
    found = lambda text: [m.group(0) for m in evaluator.CLOCK_RANGE.finditer(text)]
    assert found('Notification in ad_44 image showing "You\'re glowing" at 10:01 AM') == []
    assert found("lock screen reads 9:41 pm") == []
    assert found("frame at 00:03.001 of the video") == ["00:03.001"]
    assert found("window 0:02-0:05 shows the schedule") == ["0:02-0:05"]
