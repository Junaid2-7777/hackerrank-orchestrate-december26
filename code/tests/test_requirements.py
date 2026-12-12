"""Creative requirements and special booking modes read from the request (adplan/terms.py, adplan/engine.py).

P2: a cross-check decoy in the limit in force, the question's placement approval, the three checks of a signed
trafficking handoff, the flags for what no check settles, and ties the booking breaks by ID order alone.
P3: indivisible blocks, fixed booking options, the worst case of a fixed audit cohort, and net value that is not
positive. Each reaches the baseline, the verifier, the offline fallback and the evaluator through build_pack.
"""
from __future__ import annotations

import dataclasses
import importlib.util
import json
import sys
from pathlib import Path

import pytest

CODE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_DIR))

from adplan import offline  # noqa: E402
from adplan.agent import AgentConfig, Planner  # noqa: E402
from adplan.data import Store  # noqa: E402
from adplan.engine import Directives, build_cells  # noqa: E402
from adplan.evidence import build_pack, render_cells, render_pack  # noqa: E402
from adplan.terms import (CROSS_CHECK, HANDOFF, PLACEMENT_APPROVAL, AutoTerms, _placement_approval,  # noqa: E402
                          auto_directives, is_block_limit, requirement_tokens, single_block_requested)
from adplan.verify import assemble  # noqa: E402
from test_adplan import FakeClient  # noqa: E402


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


evaluator = _load("adplan_evaluator_requirements", CODE_DIR / "evaluation" / "main.py")


@pytest.fixture(scope="module")
def store() -> Store:
    return Store()


def plan(allocations, rationale="Booking per the stated terms.") -> dict:
    return {"allocations": [{"ad_variant_id": ad, "scope_id": sid, "allocation_usd": usd} for ad, sid, usd in allocations],
            "creative_recommendations": [], "comparisons": [], "extra_evidence": [], "rationale": rationale}


def booked(store, case_id) -> list[tuple]:
    base = build_pack(store, store.requests[case_id])["baseline"]
    return sorted((a["ad_variant_id"], a["scope"]["scope_id"], a["allocation_usd"]) for a in base["allocations"])


def by_number(cases):
    return sorted(cases, key=lambda c: int(c.split("_")[1]))


# ---- bookings ---------------------------------------------------------------------------------


BOOKINGS = {
    # P2: cross-check decoy excluded
    "case_101": [("ad_102", "scope_1113", 135)],
    "case_103": [("ad_55", "scope_1115", 108)],
    "case_188": [("ad_34", "scope_1156", 118)],
    "case_236": [("ad_13", "scope_1179", 105)],
    "case_237": [("ad_23", "scope_1181", 135)],
    "case_513": [],
    "case_614": [("ad_21", "scope_1373", 116)],
    "case_625": [("ad_76", "scope_1375", 128)],
    # P2: placement approval
    "case_61": [("ad_64", "scope_1087", 140)],
    "case_64": [("ad_132", "scope_1089", 120)],
    "case_171": [("ad_68", "scope_1151", 145)],
    "case_267": [("ad_47", "scope_1194", 120)],
    "case_304": [("ad_124", "scope_1227", 155)],
    "case_326": [("ad_61", "scope_1240", 135)],
    "case_407": [("ad_51", "scope_1279", 125)],
    "case_452": [("ad_72", "scope_1297", 150)],
    "case_516": [("ad_11", "scope_1325", 125)],
    # P2: handoff checks
    "case_249": [("ad_192", "scope_792", 130)],
    "case_455": [("ad_217", "scope_1301", 120)],
    "case_241": [("ad_211", "scope_1186", 140)],
    # P3: one indivisible block
    "case_54": [("ad_41", "scope_336", 150)],
    "case_63": [("ad_28", "scope_345", 131)],
    "case_197": [("ad_76", "scope_417", 142)],
    "case_247": [("ad_132", "scope_451", 107)],
    "case_307": [("ad_42", "scope_480", 151)],
    "case_308": [("ad_131", "scope_482", 112)],
    "case_440": [("ad_29", "scope_556", 138)],
    "case_477": [("ad_12", "scope_568", 116)],
    "case_520": [("ad_13", "scope_596", 123)],
    "case_586": [("ad_75", "scope_638", 139)],
    # P3: fixed booking options
    "case_293": [("ad_12", "scope_292", 60), ("ad_13", "scope_291", 60)],
    "case_442": [("ad_12", "scope_294", 58), ("ad_13", "scope_293", 42)],
    # P3: worst case of a fixed audit cohort
    "case_642": [("ad_191", "scope_1462", 140)],
}

# Cases these rules must leave on their earlier booking.
UNCHANGED = {
    "case_75": [("ad_54", "scope_1102", 130)],        # decoy is the less preferred unit already
    "case_162": [("ad_75", "scope_1146", 155)],
    "case_303": [("ad_33", "scope_1225", 150)],
    "case_570": [("ad_12", "scope_1335", 130)],
    "case_388": [("ad_216", "scope_1273", 120)],      # English body copy: ad_216 passes, ad_217 is excluded
    "case_579": [("ad_210", "scope_1342", 140)],      # financial-services edition: ad_210 passes, ad_211 is excluded
    "case_599": [("ad_58", "scope_1358", 135)],       # "no checklist" rules out ad_61
    "case_643": [("ad_107", "scope_1464", 140)],      # worst case 3/100 misses the 2% limit
    "case_639": [("ad_188", "scope_1455", 150)],      # address check is a flag, never an empty booking
    "case_470": [],                                   # both cells have negative net value
}


@pytest.mark.parametrize("case_id", by_number(BOOKINGS))
def test_rules_give_the_verified_booking(store, case_id):
    req = store.requests[case_id]
    assert booked(store, case_id) == sorted(BOOKINGS[case_id])
    base = build_pack(store, req)["baseline"]
    assert base["unallocated_budget_usd"] == req.budget_usd - sum(usd for *_, usd in BOOKINGS[case_id])


@pytest.mark.parametrize("case_id", by_number(UNCHANGED))
def test_rules_leave_these_bookings_alone(store, case_id):
    assert booked(store, case_id) == sorted(UNCHANGED[case_id])


def test_each_template_matches_only_its_cases(store):
    requests = store.scored + store.samples
    samples = {r.case_id for r in store.samples}

    def with_limit(test):
        return {r.case_id for r in requests for s in store.case_scopes(r.case_id)
                for l in store.limits_by_scope.get(s["scope_id"], []) if test(l["reason"] or "")}

    decoys = with_limit(lambda reason: reason.startswith(CROSS_CHECK))
    handoffs = with_limit(lambda reason: reason.startswith(HANDOFF))
    blocks = with_limit(is_block_limit)
    placement = {r.case_id for r in requests if PLACEMENT_APPROVAL.search(r.question)}
    single = {r.case_id for r in requests if single_block_requested(r)}
    assert (len(decoys), len(placement), len(handoffs), len(blocks)) == (12, 20, 30, 10)
    assert single == blocks
    assert not (decoys | placement | handoffs | blocks) & samples
    kinds: dict[str, set] = {}
    for r in requests:
        for t in auto_directives(store, r).terms:
            kinds.setdefault(t["kind"], set()).add(r.case_id)
    assert kinds["fixed_options"] == {"case_293", "case_442"}
    assert kinds["worst_case_secondary"] == {"case_642", "case_643"}


# ---- P2: creative requirements ----------------------------------------------------------------------


def test_cross_check_decoy_fails_the_verifier(store):
    req = store.requests["case_236"]
    result = assemble(store, req, plan([("ad_12", "scope_1179", 130)]))
    assert any("ad_12 @ scope_1179 is not fundable" in p and "fails the placement sign-off (ad-limit_629)" in p
               for p in result["problems"]), result["problems"]
    assert assemble(store, req, plan([("ad_13", "scope_1179", 105)]))["problems"] == []


def test_placement_tokens_read_no_as_a_negative():
    assert requirement_tokens("calendar-first text proof with no checklist") == (["calendar", "first", "text", "proof"], ["checklist"])
    assert requirement_tokens("Panchvati, Nashik parlour wording and storefront creative") == (
        ["panchvati", "nashik", "parlour", "storefront"], [])


def test_placement_resolver_decides_18_and_flags_2(store):
    decided, flagged = {}, []
    for req in store.scored:
        for t in auto_directives(store, req).terms:
            if t["kind"] == "placement":
                if t["winner"]:
                    decided[req.case_id] = t["winner"]
                else:
                    flagged.append(req.case_id)
    assert len(decided) == 18 and sorted(flagged) == ["case_157", "case_257"]
    assert decided["case_599"] == "ad_58@scope_1358" and decided["case_452"] == "ad_72@scope_1297"
    reason = next(e["reason"] for e in auto_directives(store, store.requests["case_599"]).directives.exclude if e["ad_id"] == "ad_61")
    assert "ruled-out checklist" in reason


def test_placement_winner_fundable_in_two_scopes_is_still_one_winner(store):
    req = store.requests["case_61"]
    cells = [c for c in build_cells(store, req) if c["fundable"]]
    assert {c["ad_id"] for c in cells} == {"ad_63", "ad_64"}
    winner = next(c for c in cells if c["ad_id"] == "ad_64")
    cells.append({**winner, "scope_id": "scope_9999"})          # the same ad in a second fundable scope
    auto = AutoTerms()
    _placement_approval(store, req, auto, cells)
    assert not auto.flags
    assert auto.terms[0]["winner"] == "ad_64@scope_1087 and ad_64@scope_9999"
    assert [(e["ad_id"], e["scope_id"]) for e in auto.directives.exclude] == [("ad_63", "scope_1087")]


def test_unresolved_tie_is_shown_and_keeps_the_money_booked(store):
    pack = build_pack(store, store.requests["case_157"])
    assert pack["baseline"]["ties"] == [{"cells": ["ad_97@scope_1141", "ad_98@scope_1141"], "metric": "cost_per_outcome",
                                         "value": 4.5, "booked": ["ad_97@scope_1141"]}]
    assert pack["baseline"]["allocations"] == [{"ad_variant_id": "ad_97", "scope": {"scope_id": "scope_1141"}, "allocation_usd": 130}]
    text = render_pack(pack)
    assert "TIE broken by id order only: ad_97@scope_1141 vs ad_98@scope_1141" in text
    assert "CREATIVE CHECK REQUIRED: placement approval requires the shipped creative to use first app order browsing" in text
    # The offline fallback books the same id-order pick rather than leaving the money unallocated.
    result = assemble(store, store.requests["case_157"], offline.submission(store, store.requests["case_157"]))
    assert result["problems"] == [] and result["unallocated"] == 0


def test_only_unsettled_ties_are_reported(store):
    tied = {r.case_id for r in store.scored + store.samples if build_pack(store, r)["baseline"]["ties"]}
    assert tied == {"case_157", "case_257"}


def test_handoff_checks_settle_five_cases_and_flag_the_rest(store):
    decided, flagged = set(), set()
    for req in store.scored:
        auto = auto_directives(store, req)
        for t in auto.terms:
            if t["kind"] == "handoff":
                (decided if t["decided"] else flagged).add(req.case_id)
        if req.case_id in flagged:
            assert any(f.startswith("CREATIVE CHECK REQUIRED: the signed handoff") for f in auto.flags)
    assert decided == {"case_241", "case_249", "case_388", "case_455", "case_579"}
    assert len(flagged) == 25 and not decided & flagged
    text = render_pack(build_pack(store, store.requests["case_71"]))
    assert "CREATIVE CHECK REQUIRED: the signed handoff (ad-limit_819, ad-limit_820) clears one variant" in text
    cells = {c["ad_id"]: c for c in build_pack(store, store.requests["case_249"])["cells"] if c["scope_id"] == "scope_792"}
    assert not cells["ad_193"]["fundable"] and "10.005s" in cells["ad_193"]["blockers"][0]


def test_address_check_is_a_flag_only(store):
    pack = build_pack(store, store.requests["case_639"])
    assert any(f.startswith("ADDRESS CHECK:") for f in pack["auto_terms"]["flags"])
    assert "- ADDRESS CHECK: the question says the creative must run in full" in render_pack(pack)
    assert not any(f.startswith("ADDRESS CHECK:") for f in build_pack(store, store.requests["case_638"])["auto_terms"]["flags"])


# ---- P3: indivisible blocks --------------------------------------------------------------------------


def test_block_is_booked_whole_or_not_at_all(store):
    req = store.requests["case_54"]
    pack = build_pack(store, req)
    assert pack["baseline"]["mode"] == "single_block" and pack["baseline"]["unallocated_budget_usd"] == 10
    partial = assemble(store, req, plan([("ad_41", "scope_336", 89)]))
    assert any("indivisible block: book exactly $150 or nothing" in p for p in partial["problems"]), partial["problems"]
    split = assemble(store, req, plan([("ad_42", "scope_336", 71), ("ad_41", "scope_336", 89)]))
    assert any("at most one complete block" in p for p in split["problems"]), split["problems"]
    assert assemble(store, req, plan([("ad_41", "scope_336", 150)]))["problems"] == []
    # The smaller block breaks no hard constraint, but it is not the booking: the larger block projects more outcomes.
    smaller = assemble(store, req, plan([("ad_42", "scope_336", 71)]))["problems"]
    assert len(smaller) == 1 and "depart from the booking" in smaller[0] and "That booking is ad_41 @ scope_336 $150" in smaller[0]
    cells = render_cells(pack)
    assert "BLOCK $150 all-or-nothing, projected 11" in cells and "BLOCK $71 all-or-nothing, projected 7" in cells


def test_evaluator_reference_uses_the_single_block(store):
    req = store.requests["case_54"]
    right = assemble(store, req, plan([("ad_41", "scope_336", 150)]))["row"]
    assert evaluator.evaluate_case(store, req, right, None)["decision"] == evaluator.PASS
    wrong = assemble(store, req, plan([("ad_42", "scope_336", 71), ("ad_41", "scope_336", 89)]))["row"]
    assert evaluator.evaluate_case(store, req, wrong, None)["decision"] == evaluator.FAIL


# ---- P3: fixed booking options -----------------------------------------------------------------------


def test_fixed_options_are_booked_exactly_as_offered(store):
    req = store.requests["case_442"]
    greedy = assemble(store, req, plan([("ad_13", "scope_293", 62), ("ad_12", "scope_294", 58)]))
    assert any("fixed and cannot be prorated" in p for p in greedy["problems"]), greedy["problems"]
    pair = assemble(store, req, plan([("ad_13", "scope_293", 60), ("ad_12", "scope_294", 60)]))
    assert any("over the 12% per-market cap" in p for p in pair["problems"]), pair["problems"]
    assert assemble(store, req, plan([("ad_13", "scope_293", 42), ("ad_12", "scope_294", 58)]))["problems"] == []
    # Booking nothing, or a feasible set that projects less than the best one, leaves the booking without a directive.
    (empty,) = assemble(store, req, plan([]))["problems"]
    assert "depart from the booking" in empty and "That booking is ad_13 @ scope_293 $42, ad_12 @ scope_294 $58" in empty
    worse = assemble(store, store.requests["case_293"], plan([("ad_13", "scope_291", 42), ("ad_12", "scope_292", 58)]))["problems"]
    assert len(worse) == 1 and "That booking is ad_13 @ scope_291 $60, ad_12 @ scope_292 $60" in worse[0], worse
    assert "combined projected secondary 4/40 = 10% meets at or below 10%" in worse[0]
    seattle = assemble(store, store.requests["case_293"], plan([("ad_13", "scope_291", 60)]))
    assert any("misses the <= 10% limit" in p for p in seattle["problems"]), seattle["problems"]
    text = render_pack(build_pack(store, store.requests["case_293"]))
    assert "Seattle video + Boston text: $120, 20 projected outcomes, secondary 4/40 = 10% -> feasible <- baseline" in text


def test_unreadable_fixed_options_keep_the_greedy_baseline(store):
    req = store.requests["case_442"]
    garbled = dataclasses.replace(req, question=req.question.replace("Two-market bundle: spend $42", "Two-market bundle: pay $42"))
    pack = build_pack(store, garbled)
    assert pack["baseline"]["mode"] == "greedy" and pack["baseline"]["allocations"]
    assert any(f.startswith("FIXED OPTIONS CHECK:") for f in pack["auto_terms"]["flags"])


def test_model_cannot_send_fixed_options():
    with pytest.raises(ValueError, match="fixed_options"):
        Directives.from_dict({"fixed_options": {"options": [{"name": "x"}]}})
    assert Directives.from_dict({"fixed_options": {}}) == Directives()


# ---- P3: worst case of a fixed audit cohort ---------------------------------------------------------------


def test_worst_case_secondary_is_a_projected_value(store):
    req = store.requests["case_642"]
    result = assemble(store, req, plan([("ad_191", "scope_1462", 140)]))
    assert result["problems"] == []
    metrics = {m["ad_variant_id"]: m["secondary"] for m in json.loads(result["row"]["decision_metrics_json"])}
    assert metrics["ad_191"] == {"name": "live_mode_misrouting_rate", "value": 2, "unit": "percent", "status": "projected",
                                 "operator": "<=", "limit": 2, "meets_limit": True, "numerator": 2, "denominator": 100}
    refs = {r["source_id"]: r["detail"] for r in json.loads(result["row"]["evidence_refs_json"])}
    assert "projected at 2 of 100" in refs["secondary-report_2494"]
    worse = assemble(store, store.requests["case_643"], plan([("ad_191", "scope_1464", 140)]))
    assert any("projected secondary limit missed" in p for p in worse["problems"]), worse["problems"]


def test_secondary_override_directive(store):
    dv = Directives.from_dict({"secondary_overrides": {"delivery_2486": {"numerator": 2, "denominator": 100, "basis": "x"}}})
    assert dv.secondary_overrides == {"delivery_2486": {"numerator": 2, "denominator": 100, "basis": "x"}}
    for bad in ({"delivery_1": {"numerator": 3, "denominator": 2}}, {"delivery_1": {"numerator": -1, "denominator": 2}},
                {"delivery_1": {"numerator": 1.5, "denominator": 2}}, {"delivery_1": {"denominator": 2}}):
        with pytest.raises(ValueError):
            Directives.from_dict({"secondary_overrides": bad})
    # The parsed worst case replaces a model override for the same delivery, and says so.
    pack = build_pack(store, store.requests["case_643"], dv)
    assert any("secondary override for delivery_2486: 2/100 replaced by the parsed 3/100" in r for r in pack["auto_terms"]["replaced"])
    # A settled report is never overridden.
    settled = Directives.from_dict({"secondary_overrides": {"delivery_2482": {"numerator": 0, "denominator": 101, "basis": "x"}}})
    cell = next(c for c in build_pack(store, store.requests["case_642"], settled)["cells"] if c["ad_id"] == "ad_107")
    assert cell["secondary"]["status"] == "confirmed" and cell["secondary"]["numerator"] == 1


# ---- P3: net value that is not positive --------------------------------------------------------------------


def test_negative_net_value_is_not_fundable(store):
    req = store.requests["case_470"]
    pack = build_pack(store, req)
    cells = [c for c in pack["cells"] if c["scope"]["eligible"] == 1]
    assert cells and all(not c["fundable"] and "net value is not positive" in c["blockers"] for c in cells)
    text = render_cells(pack)
    assert text.count("NOT FUNDABLE") >= 2 and "net value is not positive" in text
    result = assemble(store, req, plan([("ad_101", "scope_564", 135)]))
    assert any("not fundable" in p and "net value is not positive" in p for p in result["problems"]), result["problems"]


def test_recompute_plan_shows_ties_and_the_booking_mode(store):
    planner = Planner(store, AgentConfig(provider="anthropic", model="fake-model", refusal_fallbacks=False), client=FakeClient([]))
    state = {"final": None, "last": None, "attempts": 0}
    text, is_error, _ = planner._run_tool(store.requests["case_157"], "recompute_plan", {"directives": {}}, state)
    assert not is_error and "TIE broken by id order only" in text
    text, _, summary = planner._run_tool(store.requests["case_54"], "recompute_plan", {"directives": {}}, state)
    assert "Booking (one complete block" in text and summary["allocations"][0]["allocation_usd"] == 150
