"""Terms parsed from the request text (adplan/terms.py): shared caps, question contribution terms, and the
contribution in a limit in force. They reach the baseline, the verifier, the pack text, recompute_plan and the
evaluator through build_pack, while the directives a trace records stay the model's own."""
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
from adplan.agent import AgentConfig, Planner, offline_case  # noqa: E402
from adplan.data import Store  # noqa: E402
from adplan.engine import Directives  # noqa: E402
from adplan.evidence import TERMS_HEADING, build_pack, render_pack  # noqa: E402
from adplan.terms import LIMIT_CONTRIBUTION, QUESTION_UNIT_VALUES, SHARED_CAP_COVERS, auto_directives, merge  # noqa: E402
from adplan.verify import assemble  # noqa: E402
from test_adplan import FakeClient  # noqa: E402


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


evaluator = _load("adplan_evaluator_terms", CODE_DIR / "evaluation" / "main.py")


@pytest.fixture(scope="module")
def store() -> Store:
    return Store()


def plan(allocations, rationale="Booking per the stated terms.") -> dict:
    return {"allocations": [{"ad_variant_id": ad, "scope_id": sid, "allocation_usd": usd} for ad, sid, usd in allocations],
            "creative_recommendations": [], "comparisons": [], "extra_evidence": [], "rationale": rationale}


# ---- the bookings the parsed terms produce --------------------------------------------


PARSED_TERM_BOOKINGS = {
    # shared cap in force at the cutoff
    "case_82": [("ad_135", 72), ("ad_136", 38)],
    "case_207": [("ad_131", 70), ("ad_132", 35)],
    "case_221": [("ad_139", 75), ("ad_140", 40)],
    "case_332": [("ad_46", 70), ("ad_47", 35)],
    "case_333": [("ad_72", 85), ("ad_71", 50)],
    "case_375": [("ad_113", 82), ("ad_114", 48)],
    "case_392": [("ad_24", 80), ("ad_25", 45)],
    "case_416": [("ad_107", 80), ("ad_108", 45)],
    "case_523": [("ad_85", 70), ("ad_86", 35)],
    # contribution terms in the question
    "case_36": [("ad_09", 125)],
    "case_44": [("ad_50", 125)],
    "case_158": [("ad_123", 155)],
    "case_296": [("ad_124", 155)],
    "case_532": [("ad_11", 125)],
    "case_569": [("ad_51", 125)],
    # contribution in the limit in force
    "case_59": [("ad_101", 135)],
    "case_145": [("ad_92", 125)],
    "case_245": [("ad_33", 150)],
    "case_282": [("ad_34", 150)],
    "case_291": [("ad_128", 160)],
    "case_343": [("ad_82", 160)],
    "case_346": [("ad_93", 125)],
    "case_518": [("ad_127", 160)],
    "case_626": [("ad_81", 160)],
    # both contributions give a negative net value, so nothing is booked
    "case_470": [],
}


@pytest.mark.parametrize("case_id", sorted(PARSED_TERM_BOOKINGS, key=lambda c: int(c.split("_")[1])))
def test_parsed_terms_give_the_stated_booking(store, case_id):
    req = store.requests[case_id]
    base = build_pack(store, req)["baseline"]
    assert sorted((a["ad_variant_id"], a["allocation_usd"]) for a in base["allocations"]) == sorted(PARSED_TERM_BOOKINGS[case_id])
    spent = sum(usd for _, usd in PARSED_TERM_BOOKINGS[case_id])
    assert base["unallocated_budget_usd"] == req.budget_usd - spent


def test_each_template_matches_only_its_cases(store):
    """The regexes are written against one template each; these counts pin them to it."""
    shared = [r.case_id for r in store.scored + store.samples if SHARED_CAP_COVERS.search(r.question)]
    unit = [r.case_id for r in store.scored + store.samples if QUESTION_UNIT_VALUES.search(r.question)]
    limit = sorted({r.case_id for r in store.scored + store.samples for s in store.case_scopes(r.case_id)
                    for l in store.limits_by_scope.get(s["scope_id"], []) if LIMIT_CONTRIBUTION.search(l["reason"] or "")})
    assert len(shared) == 18 and len(unit) == 6 and len(limit) == 10
    assert not set(shared) & {r.case_id for r in store.samples}
    p1_kinds = {"shared_cap", "unit_values", "limit_contribution"}      # the other kinds are pinned in test_requirements.py
    parsed = {r.case_id for r in store.scored + store.samples if any(t["kind"] in p1_kinds for t in auto_directives(store, r).terms)}
    assert parsed == set(shared) | set(unit) | set(limit)


# ---- parsing ----------------------------------------------------------------------------


def test_shared_cap_in_force_is_the_latest_effective_by_the_cutoff(store):
    req = store.requests["case_82"]          # $133 effective Sep 29, $110 effective Oct 5, cutoff Oct 6
    auto = auto_directives(store, req)
    assert auto.directives.shared_caps == [{"ad_ids": ["ad_135", "ad_136"], "cap_usd": 110.0,
                                            "reason": "shared cap in force at the cutoff, effective 2026-10-05 (question)"}]
    assert auto.terms[0]["superseded"] == [{"cap_usd": 133.0, "effective_on": "2026-09-29"}] and not auto.flags
    between = auto_directives(store, dataclasses.replace(req, as_of="2026-10-01"))
    assert between.directives.shared_caps[0]["cap_usd"] == 133.0
    assert between.terms[0]["not_yet_in_force"] == [{"cap_usd": 110.0, "effective_on": "2026-10-05"}]
    before = auto_directives(store, dataclasses.replace(req, as_of="2026-09-28"))
    assert before.directives.shared_caps == [] and before.flags


def test_question_contribution_terms_apply_once_effective(store):
    req = store.requests["case_296"]
    auto = auto_directives(store, req)
    assert auto.directives.unit_values == {"ad_123": 18.0, "ad_124": 25.0}
    assert auto.sets_subtract_incentive and auto.directives.subtract_incentive is False
    early = auto_directives(store, dataclasses.replace(req, as_of="2026-06-15"))      # terms effective Jun 16
    assert early.directives.unit_values == {} and not early.sets_subtract_incentive and early.flags


def test_limit_contribution_is_read_from_the_limit_in_force(store):
    auto = auto_directives(store, store.requests["case_59"])
    assert auto.directives.unit_values == {"ad_101": 9.2, "ad_102": 6.3}
    # "before the per-order incentive": the request's $0.55 incentive is still subtracted.
    assert auto.sets_subtract_incentive and auto.directives.subtract_incentive is True
    assert [t["source_id"] for t in auto.terms] == ["ad-limit_737", "ad-limit_739"]
    cells = {c["ad_id"]: c for c in build_pack(store, store.requests["case_59"])["cells"]}
    assert cells["ad_101"]["fundable"] and cells["ad_101"]["primary"]["status"] == "confirmed"


def test_requests_without_a_template_parse_nothing(store):
    auto = auto_directives(store, store.requests["case_01"])
    assert auto.directives == Directives() and not auto.sets_subtract_incentive and not auto.terms and not auto.flags
    pack = build_pack(store, store.requests["case_01"])
    assert pack["auto_terms"] == {"directives": {}, "terms": [], "flags": [], "replaced": []}
    assert TERMS_HEADING not in render_pack(pack)


# ---- merging with the model's directives ------------------------------------------------


def test_parsed_terms_win_over_the_models_values(store):
    req = store.requests["case_82"]
    model = Directives.from_dict({"shared_caps": [{"ad_ids": ["ad_136", "ad_135"], "cap_usd": 133},
                                                  {"ad_ids": ["ad_135"], "cap_usd": 60}],
                                  "min_confirmed_outcomes": 2, "exclude": [{"ad_id": "ad_999", "reason": "x"}]})
    merged, replaced = merge(auto_directives(store, req), model)
    # The cap on the same ads is replaced by the one in force; a cap on another set of ads stays.
    assert sorted((sorted(c["ad_ids"]), c["cap_usd"]) for c in merged.shared_caps) == [(["ad_135"], 60), (["ad_135", "ad_136"], 110.0)]
    assert replaced == ["shared cap for ad_136+ad_135: $133 replaced by the parsed $110"]
    assert merged.min_confirmed_outcomes == 2 and merged.exclude == model.exclude

    req36 = store.requests["case_36"]
    merged, replaced = merge(auto_directives(store, req36), Directives.from_dict({"unit_values": {"ad_09": 30, "ad_99": 5},
                                                                                 "subtract_incentive": True}))
    assert merged.unit_values == {"ad_09": 22.0, "ad_11": 25.0, "ad_99": 5.0} and merged.subtract_incentive is False
    assert replaced == ["unit value for ad_09: $30 replaced by the parsed $22"]
    # Without a stated setting the model's subtract_incentive stands.
    assert merge(auto_directives(store, req), Directives(subtract_incentive=False))[0].subtract_incentive is False
    # A limit that states the contribution before the incentive overrides a sent false, and says so.
    merged, replaced = merge(auto_directives(store, store.requests["case_59"]), Directives(subtract_incentive=False))
    assert merged.subtract_incentive is True and replaced == [
        "subtract_incentive false replaced by the parsed true (the terms state the contribution before the incentive)"]
    # Fields the parsed terms do not touch keep the model's values.
    model = Directives.from_dict({"min_confirmed_outcomes": 3, "report_overrides": {"delivery_1": "outcome-report_1"},
                                  "cap_overrides": [{"ad_id": "ad_135", "scope_id": "scope_1381", "cap_usd": 50}]})
    merged, _ = merge(auto_directives(store, req), model)
    assert (merged.min_confirmed_outcomes, merged.report_overrides, merged.cap_overrides) == \
        (3, model.report_overrides, model.cap_overrides)


# ---- the verifier, the trace and the evaluator ---------------------------------------------


def test_verifier_enforces_the_parsed_shared_cap_without_directives(store):
    req = store.requests["case_82"]
    over = assemble(store, req, plan([("ad_135", "scope_1381", 72), ("ad_136", "scope_1382", 53)]))
    assert any("share a cap of $110" in p for p in over["problems"]), over["problems"]
    assert assemble(store, req, plan([("ad_135", "scope_1381", 72), ("ad_136", "scope_1382", 38)]))["problems"] == []


def test_verifier_accepts_a_limit_contribution_booking_without_directives(store):
    req = store.requests["case_59"]
    result = assemble(store, req, plan([("ad_101", "scope_340", 135)]))
    assert result["problems"] == [] and result["unallocated"] == 0
    metrics = {m["ad_variant_id"]: m["primary"] for m in json.loads(result["row"]["decision_metrics_json"])}
    assert metrics["ad_101"]["status"] == "confirmed" and metrics["ad_101"]["value"] is not None


def test_assemble_keeps_the_models_directives_apart_from_the_parsed_terms(store):
    req = store.requests["case_36"]
    result = assemble(store, req, offline.submission(store, req))
    assert result["problems"] == []
    assert result["directives"] == Directives().to_dict()
    assert result["auto_terms"]["directives"] == {"unit_values": {"ad_09": 22.0, "ad_11": 25.0}, "subtract_incentive": False}
    trace = offline_case(store, req)
    assert trace["directives"] == Directives().to_dict() and trace["auto_terms"] == result["auto_terms"]
    assert json.loads(trace["row"]["allocations_json"]) == [{"ad_variant_id": "ad_09", "scope": {"scope_id": "scope_1379"}, "allocation_usd": 125}]
    json.dumps(trace)       # the trace stays JSON


def test_evaluator_reference_applies_the_parsed_terms(store):
    req = store.requests["case_82"]
    wrong = assemble(store, req, plan([("ad_135", "scope_1381", 72), ("ad_136", "scope_1382", 53)]))["row"]
    result = evaluator.evaluate_case(store, req, wrong, None)
    assert result["decision"] == evaluator.FAIL and any("share a cap" in r for r in result["reasons"])
    right = assemble(store, req, plan([("ad_135", "scope_1381", 72), ("ad_136", "scope_1382", 38)]))["row"]
    assert evaluator.evaluate_case(store, req, right, None)["decision"] == evaluator.PASS


# ---- what the model reads ------------------------------------------------------------------


def test_pack_lists_the_parsed_terms(store):
    text = render_pack(build_pack(store, store.requests["case_82"]))
    assert TERMS_HEADING in text
    assert "Shared cap in force for ad_135+ad_136: $110 (effective Oct 5; the $133 cap effective Sep 29 is superseded)" in text
    assert "Baseline booking from the default rules and the parsed terms" in text
    text59 = render_pack(build_pack(store, store.requests["case_59"]))
    assert "Contribution for ad_101 @ scope_340: $9.20 per qualifying outcome (ad-limit_737" in text59
    assert "$0.55 per-outcome incentive is subtracted" in text59
    text36 = render_pack(build_pack(store, store.requests["case_36"]))
    assert "ad_09 $22, ad_11 $25" in text36 and "so the incentive is not subtracted" in text36


def test_recompute_plan_shows_the_parsed_terms(store):
    req = store.requests["case_82"]
    planner = Planner(store, AgentConfig(provider="anthropic", model="fake-model", refusal_fallbacks=False), client=FakeClient([]))
    state = {"final": None, "last": None, "attempts": 0}
    # A directive that contradicts a parsed term is not applied: it comes back as a problem naming the parsed value.
    text, is_error, summary = planner._run_tool(
        req, "recompute_plan", {"directives": {"shared_caps": [{"ad_ids": ["ad_135", "ad_136"], "cap_usd": 133}]}}, state)
    assert is_error and "in force at the cutoff is $110 (parsed from the question), not $133" in text
    # The trace summary keeps what the model sent.
    assert summary["directives"]["shared_caps"][0]["cap_usd"] == 133
    text, is_error, summary = planner._run_tool(req, "recompute_plan", {"directives": {}}, state)
    assert not is_error and text.startswith("Applied directives: none (the default rules)")
    assert f"{TERMS_HEADING}:" in text and "$110" in text and "'allocation_usd': 38" in text
    plain, _, _ = planner._run_tool(store.requests["case_01"], "recompute_plan", {"directives": {}}, state)
    assert plain.startswith("Applied directives: none (the default rules)\n\nMetric table with these directives:")
