"""Comparisons (P4): arm pooling restricted to the arm's main scope, an analyzed entry for every completed comparison,
ab-test citations built from the records, and the cost and timing of a proposed test computed from the request."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

CODE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_DIR))

from adplan import offline, terms  # noqa: E402
from adplan.agent import AgentConfig, Planner  # noqa: E402
from adplan.data import Store  # noqa: E402
from adplan.evidence import EXCLUDED_INELIGIBLE, build_pack, render_pack  # noqa: E402
from adplan.verify import assemble, normalize_comparisons  # noqa: E402
from test_adplan import FakeClient, complete_plan, tool_use  # noqa: E402


@pytest.fixture(scope="module")
def store() -> Store:
    return Store()


def arms_of(store, case_id, comparison_id):
    pack = build_pack(store, store.requests[case_id])
    return {a["arm_id"]: a for a in next(c for c in pack["comparisons"] if c["comparison_id"] == comparison_id)["arms"]}


# ---- pooling ---------------------------------------------------------------------------------------------


def test_refill_delivery_outside_the_cohort_is_not_pooled(store):
    arm = arms_of(store, "case_219", "ab-test_219")["arm_02"]
    assert arm["delivery_ids"] == ["delivery_540", "delivery_541"]
    assert arm["pooled_delivery_ids"] == ["delivery_540"]
    assert (arm["spend_usd"], arm["qualifying_outcomes"], arm["cost_per_outcome_usd"]) == (528.08, 48, 11)
    (excluded,) = arm["excluded_deliveries"]
    assert excluded["delivery_id"] == "delivery_541" and excluded["eligible"] is False
    assert excluded["reason"] == EXCLUDED_INELIGIBLE == "scope outside the assigned eligibility cohort"
    assert (excluded["spend_usd"], excluded["qualifying_outcomes"]) == (352.08, 144)


@pytest.mark.parametrize("case_id, treatment, control", [
    ("case_52", 8.80, 7.34), ("case_541", 8.52, 6.55), ("case_596", 8.74, 7.28), ("case_219", 11.00, 8.46),
])
def test_clean_treatment_figures_flip_the_winner(store, case_id, treatment, control):
    arms = arms_of(store, case_id, case_id.replace("case_", "ab-test_"))
    assert arms["arm_02"]["cost_per_outcome_usd"] == pytest.approx(treatment)
    assert arms["arm_01"]["cost_per_outcome_usd"] == pytest.approx(control)
    assert len(arms["arm_02"]["excluded_deliveries"]) == 1


@pytest.mark.parametrize("case_id, cpo", [
    ("case_107", 3.47), ("case_355", 3.55), ("case_412", 4.58), ("case_457", 4.35), ("case_638", 4.28), ("case_639", 4.28),
])
def test_second_batch_on_the_same_roster_stays_pooled(store, case_id, cpo):
    arm = arms_of(store, case_id, case_id.replace("case_", "ab-test_"))["arm_02"]
    assert len(arm["pooled_delivery_ids"]) == 2 and arm["excluded_deliveries"] == []
    assert arm["cost_per_outcome_usd"] == pytest.approx(cpo)


def test_pack_row_and_finding_show_the_excluded_delivery(store):
    req = store.requests["case_219"]
    text = render_pack(build_pack(store, req))
    assert "delivery_540 @ scope_137 [ELIGIBLE]" in text and "-> POOLED" in text
    assert "delivery_541 @ scope_139 [NOT ELIGIBLE]" in text and f"-> EXCLUDED: {EXCLUDED_INELIGIBLE}" in text
    result = assemble(store, req, offline.submission(store, req))
    assert result["problems"] == []
    (cmp_,) = json.loads(result["row"]["comparisons_json"])
    control, treatment = cmp_["arm_results"]
    assert "pooled_delivery_ids" not in control                     # a single delivery has nothing to pool
    assert treatment["pooled_delivery_ids"] == ["delivery_540"]
    assert [x["delivery_id"] for x in treatment["excluded_deliveries"]] == ["delivery_541"]
    assert treatment["qualifying_outcomes"] == 48 and treatment["cost_per_outcome_usd"] == 11
    assert "48 qualifying outcomes on $528.08 ($11 per outcome)" in cmp_["finding"]
    assert "not pooled: delivery_541 (Seattle, scope outside the assigned eligibility cohort" in cmp_["finding"]


# ---- every completed comparison is reported -----------------------------------------------------------------


def test_every_visible_comparison_gets_an_analyzed_entry(store):
    with_comparisons = 0
    for req in store.scored:
        pack = build_pack(store, req)
        if not pack["comparisons"]:
            continue
        with_comparisons += 1
        plan = offline.submission(store, req)
        plan["comparisons"] = []                                    # the model reported none
        result = assemble(store, req, plan)
        assert result["problems"] == [], req.case_id
        reported = [c["comparison_id"] for c in json.loads(result["row"]["comparisons_json"]) if c["status"] == "analyzed"]
        assert reported == [c["comparison_id"] for c in pack["comparisons"]] == result["auto_added_comparisons"], req.case_id
    assert with_comparisons == 96


def test_added_entry_sits_with_the_analyzed_ones_and_never_duplicates(store):
    req = store.requests["case_01"]
    plan = offline.submission(store, req)
    model_entry = dict(plan["comparisons"][0], finding="Video was cheaper but missed the uninstall limit.")
    proposed = {"status": "proposed", "comparison_id": None, "arms": ["current", "edit"], "varied": ["opening"],
                "held_fixed": ["audience"], "decision_rule": "Switch if cost falls and uninstalls stay at or below 10%."}
    plan["comparisons"] = [proposed]
    result = assemble(store, req, plan)
    assert [c["status"] for c in json.loads(result["row"]["comparisons_json"])] == ["analyzed", "proposed"]
    assert result["auto_added_comparisons"] == ["ab-test_01"]
    plan["comparisons"] = [model_entry, proposed]
    result = assemble(store, req, plan)
    rows = json.loads(result["row"]["comparisons_json"])
    assert result["auto_added_comparisons"] == [] and len(rows) == 2 and rows[0]["finding"] == model_entry["finding"]


def test_trace_records_the_added_comparisons(store):
    req = store.requests["case_01"]
    plan = complete_plan(store, "case_01")
    plan["comparisons"] = [c for c in plan["comparisons"] if c["status"] == "proposed"]
    client = FakeClient([[tool_use("submit_plan", plan, 1)]])
    trace = Planner(store, AgentConfig(provider="anthropic", model="fake-model", refusal_fallbacks=False), client=client).run_case(req)
    assert trace["mode"] == "agent" and trace["stop"] == "submitted"
    assert trace["auto_added_comparisons"] == ["ab-test_01"] and trace["soft_problems"] == []
    assert json.loads(trace["row"]["comparisons_json"])[0]["comparison_id"] == "ab-test_01"


def test_comparison_citation_is_built_from_the_records(store):
    req = store.requests["case_01"]
    refs = {r["source_id"]: r["detail"] for r in json.loads(assemble(store, req, offline.submission(store, req))["row"]["evidence_refs_json"])}
    assert refs["ab-test_01"] == ("The attachment changed from video to text only. arm_01 ad_13: 12 outcomes at $6 each; "
                                  "arm_02 ad_12: 8 outcomes at $9 each.")
    req = store.requests["case_219"]
    refs = {r["source_id"]: r["detail"] for r in json.loads(assemble(store, req, offline.submission(store, req))["row"]["evidence_refs_json"])}
    assert refs["ab-test_219"].endswith("arm_01 ad_13: 104 outcomes at $8.46 each; arm_02 ad_146: 48 outcomes at $11 each "
                                        "(delivery_541 excluded).")
    assert "Completed comparison used in the plan." not in refs.values()


# ---- price and timing of a proposed test ------------------------------------------------------------------------


def proposed_test(**fields) -> dict:
    entry = {"status": "proposed", "comparison_id": None, "arms": ["current", "edit"], "varied": ["opening line"],
             "held_fixed": ["audience", "placement"], "decision_rule": "Switch if cost per outcome falls and the secondary stays within its limit."}
    entry.update(fields)
    return entry


def submit_test(store, case_id, **fields) -> tuple[dict, dict]:
    req = store.requests[case_id]
    plan = offline.submission(store, req)
    plan["comparisons"] = plan["comparisons"] + [proposed_test(**fields)]
    result = assemble(store, req, plan)
    assert result["problems"] == [], result["problems"]
    return next(c for c in json.loads(result["row"]["comparisons_json"]) if c["status"] == "proposed"), result


@pytest.mark.parametrize("case_id, model_cost, cost, available, fits", [
    ("case_121", None, 60, 62, True),       # 2 x $27 + $6 setup
    ("case_446", None, 54, 54, True),       # fits only at equality
    ("case_91", 10, 48, 27, False),         # the model's figure is replaced
    ("case_636", None, 50, 60, True),       # "$25 of media for each arm" (sample)
    ("case_637", 75, 50, 30, False),        # "the $25-per-arm minimum" (sample)
    ("case_88", None, 50, 17, False),       # $22 per arm + $6 once, from the limit in force
])
def test_test_cost_comes_from_the_parsed_price(store, case_id, model_cost, cost, available, fits):
    fields = {} if model_cost is None else {"estimated_cost_usd": model_cost}
    entry, _ = submit_test(store, case_id, **fields)
    assert (entry["estimated_cost_usd"], entry["available_for_test_usd"], entry["fits_budget"]) == (cost, available, fits)


@pytest.mark.parametrize("case_id, result_date, fits", [
    ("case_50", "2026-01-31", True),        # slot Jan 28 + 1 delivery day + 2 review days, needed by January 31
    ("case_138", "2026-12-13", True),       # clearance begins Dec 10
    ("case_426", "2026-12-14", False),      # clearance begins Dec 11, review on December 13
])
def test_fits_deadline_is_recomputed_from_the_signed_timing(store, case_id, result_date, fits):
    entry, _ = submit_test(store, case_id, fits_deadline=not fits)
    assert entry["result_date"] == result_date and entry["fits_deadline"] is fits
    assert entry["delivery_days"] == 1 and entry["review_days"] == 2


def test_slot_choice_follows_the_models_price(store):
    standard, _ = submit_test(store, "case_433", estimated_cost_usd=28, fits_deadline=True)
    assert (standard["result_date"], standard["fits_deadline"], standard["fits_budget"]) == ("2026-02-26", False, True)
    assert standard["delivery_days"] == 2 and standard["sample_size_per_arm"] == 24
    accelerated, _ = submit_test(store, "case_433", estimated_cost_usd=22)
    assert (accelerated["result_date"], accelerated["fits_deadline"], accelerated["fits_budget"]) == ("2026-02-25", True, True)
    assert accelerated["available_for_test_usd"] == 30
    # A price that matches no slot, or none at all, is a soft problem: the plan is still accepted.
    unmatched, result = submit_test(store, "case_433", estimated_cost_usd=25, fits_deadline=True)
    assert unmatched["fits_deadline"] is True and "result_date" not in unmatched
    assert result["soft_problems"] and "matches none of the priced test options" in result["soft_problems"][0]
    missing, result = submit_test(store, "case_433")
    assert "available_for_test_usd" not in missing and "fits_budget" not in missing
    assert "standard $28; accelerated $22" in result["soft_problems"][0]


def test_slot_without_enough_units_cannot_meet_the_deadline(store):
    entry, _ = submit_test(store, "case_459", estimated_cost_usd=22, fits_deadline=True)
    assert entry["fits_deadline"] is False and entry["available_per_arm"] == 13 and entry["sample_size_per_arm"] == 16
    assert "result_date" not in entry and "delivery_days" not in entry


def test_budget_fields_without_a_cost_are_dropped(store):
    req = store.requests["case_01"]
    pack = build_pack(store, req)
    out, problems = normalize_comparisons(store, req, pack, [proposed_test(estimated_cost_usd=None, available_for_test_usd=999,
                                                                           fits_budget=True)], 15)
    assert problems == [] and "available_for_test_usd" not in out[0] and "fits_budget" not in out[0]


def test_model_timing_gives_a_result_date(store):
    entry, result = submit_test(store, "case_01", estimated_cost_usd=40, start_date="2026-06-08", delivery_days=2, review_days=1,
                                fits_deadline=True)
    assert entry["result_date"] == "2026-06-11" and entry["fits_budget"] is False and entry["available_for_test_usd"] == 15
    assert entry["fits_deadline"] is True              # no date for the result in the question: kept as sent
    entry, result = submit_test(store, "case_01", start_date="soon", delivery_days=2, review_days=1)
    assert "result_date" not in entry and "timing" in result["soft_problems"][0]


@pytest.mark.parametrize("fields", [
    {"start_date": "2026-02-30", "delivery_days": 2, "review_days": 1},     # not a calendar date
    {"start_date": "2026-06-08", "delivery_days": 1e12, "review_days": 1},  # would overflow the date
    {"start_date": "2026-06-08", "delivery_days": -1, "review_days": 1},
])
def test_unreadable_model_timing_is_a_soft_problem_not_a_crash(store, fields):
    entry, result = submit_test(store, "case_01", fits_deadline=True, **fields)
    assert "result_date" not in entry and entry["fits_deadline"] is True and "timing" in result["soft_problems"][0]


def test_bad_cost_is_not_a_problem_when_the_price_is_parsed(store):
    entry, _ = submit_test(store, "case_121", estimated_cost_usd="about sixty")
    assert (entry["estimated_cost_usd"], entry["fits_budget"]) == (60, True)
    req = store.requests["case_01"]                     # no parsed price: the model's figure is all there is
    out, problems = normalize_comparisons(store, req, build_pack(store, req), [proposed_test(estimated_cost_usd="lots")], 15)
    assert problems == ["estimated_cost_usd must be a finite number"] and "estimated_cost_usd" not in out[0]


def test_change_summary_keeps_quoted_captions_whole(store):
    from adplan.evidence import change_summary
    for case_id in ("case_642", "case_643"):
        cmp_ = next(c for c in build_pack(store, store.requests[case_id])["comparisons"] if c["comparison_id"] == case_id.replace("case_", "ab-test_"))
        assert change_summary(cmp_) == "Primary ad copy language from English to Spanish"
    cmp_ = next(c for c in build_pack(store, store.requests["case_78"])["comparisons"] if c["comparison_id"] == "ab-test_78")
    assert change_summary(cmp_) == "The planned comparison changed the presentation"


def test_parsed_terms_cover_the_priced_requests(store):
    parsed = {}
    for req in store.scored + store.samples:
        t = build_pack(store, req)["test_terms"]
        if t:
            parsed[req.case_id] = t
    assert len(parsed) == 22
    assert {cid for cid, t in parsed.items() if t["deadline"]} == {"case_50", "case_88", "case_138", "case_426", "case_433", "case_459"}
    assert terms.option_cost(parsed["case_121"]["options"][0], 3) == 87     # three arms: 3 x $27 + $6


def test_pack_shows_the_test_pricing(store):
    text = render_pack(build_pack(store, store.requests["case_121"]))
    assert "Test pricing and timing parsed from the request" in text
    assert "$27 media per arm + $6 one-time fee = $60 for 2 arms" in text and "leaves unallocated it fits" in text
    text = render_pack(build_pack(store, store.requests["case_433"]))
    assert "Standard slot (ad-limit_698): $28 total for both arms" in text and "result Feb 26" in text
    assert "does not fit the deadline" in text and "Accelerated slot" in text and "set estimated_cost_usd" in text
