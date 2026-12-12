"""Directive guardrails (directives can only narrow the records), directive carry-over, the completeness nudge,
repairable and prose problems, the fallback salvage, and the pack and creative rendering the agent relies on.
Run from the repo root: python -m pytest code"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

CODE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_DIR))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from adplan import creative, offline  # noqa: E402
from adplan.agent import DIRECTIVES_SCHEMA, TOOLS, AgentConfig, Planner  # noqa: E402
from adplan.backends import OpenAICompatBackend  # noqa: E402
from adplan.data import Store  # noqa: E402
from adplan.engine import MODEL_DIRECTIVE_KEYS, Directives  # noqa: E402
from adplan.evidence import booking_ranks, build_pack, checklist, render_cells, render_pack  # noqa: E402
from adplan.prompts import SYSTEM_PROMPT, user_prompt  # noqa: E402
from adplan.terms import requested_deliverables  # noqa: E402
from adplan.verify import (assemble, rationale_unallocated_mismatch, salvage, soft_checks,  # noqa: E402
                           validate_directives)
from test_adplan import FakeClient, complete_plan, tool_use  # noqa: E402


@pytest.fixture(scope="module")
def store() -> Store:
    return Store()


def problems(store, case_id, directives):
    req = store.requests[case_id]
    dv = Directives.from_dict(directives)
    return validate_directives(store, req, build_pack(store, req, dv), dv)


def booked(store, case_id, directives=None):
    pack = build_pack(store, store.requests[case_id], Directives.from_dict(directives))
    return {(a["ad_variant_id"], a["allocation_usd"]) for a in pack["baseline"]["allocations"]}


def planner(store, script):
    return Planner(store, AgentConfig(provider="anthropic", model="fake-model", refusal_fallbacks=False), client=FakeClient(script))


def tool_steps(trace):
    return [s for s in trace["steps"] if s["type"] == "tool"]


def excluded(directives):
    return [e["ad_id"] for e in directives["exclude"]]


def tool_result_text(client, tool_use_id):
    """The text the scripted model was sent back for one tool call."""
    for m in client.requests[-1]["messages"]:
        if m["role"] == "user" and isinstance(m["content"], list):
            for part in m["content"]:
                if part.get("tool_use_id") == tool_use_id:
                    return part["content"]
    raise AssertionError(f"no result for {tool_use_id}")


# ---- P6: directives can only narrow the records ------------------------------------------------------------


def test_cap_overrides_are_not_offered_to_the_model():
    assert "cap_overrides" not in DIRECTIVES_SCHEMA["properties"] and DIRECTIVES_SCHEMA["additionalProperties"] is False
    assert set(DIRECTIVES_SCHEMA["properties"]) == set(MODEL_DIRECTIVE_KEYS)
    submit = next(t for t in TOOLS if t["name"] == "submit_plan")["input_schema"]
    assert "directives" in submit["required"] and "repeat every directive" in submit["properties"]["directives"]["description"].lower()


def test_a_cap_override_can_only_lower_a_cap(store):
    # case_01: ad_12 @ scope_110 is capped at $55 by ad-limit_01 (the scope allows $70).
    found = problems(store, "case_01", {"cap_overrides": [{"ad_id": "ad_12", "scope_id": "scope_110", "cap_usd": 70, "reason": "scope"}]})
    assert found and "ad-limit_01" in found[0] and "$70 would raise it" in found[0]
    assert booked(store, "case_01", {"cap_overrides": [{"ad_id": "ad_12", "scope_id": "scope_110", "cap_usd": 70, "reason": "x"}]}) \
        == {("ad_13", 110), ("ad_12", 55)}
    # A lower cap is a valid narrowing and is applied.
    assert not problems(store, "case_01", {"cap_overrides": [{"ad_id": "ad_12", "scope_id": "scope_110", "cap_usd": 40, "reason": "x"}]})
    assert booked(store, "case_01", {"cap_overrides": [{"ad_id": "ad_12", "scope_id": "scope_110", "cap_usd": 40, "reason": "x"}]}) \
        == {("ad_13", 110), ("ad_12", 40)}


def test_a_cap_override_cannot_reopen_a_closed_ad(store):
    # case_62: the limit in force (ad-limit_138) closes ad_135; an override to $20 must not reopen it.
    found = problems(store, "case_62", {"cap_overrides": [{"ad_id": "ad_135", "scope_id": "scope_674", "cap_usd": 20, "reason": "x"}]})
    assert found and "ad-limit_138" in found[0]
    assert booked(store, "case_62", {"cap_overrides": [{"ad_id": "ad_135", "scope_id": "scope_674", "cap_usd": 20, "reason": "x"}]}) \
        == {("ad_136", 62)}


def test_a_raised_cap_still_books_the_record_cap(store):
    # case_55: ad_47 is capped at $60 by ad-limit_72; an override to $120 is ignored by the booking.
    override = {"cap_overrides": [{"ad_id": "ad_47", "scope_id": "scope_338", "cap_usd": 120, "reason": "x"}]}
    assert problems(store, "case_55", override)
    assert booked(store, "case_55", override) == {("ad_47", 60)}


@pytest.mark.parametrize("raw", [
    {"cap_overrides": [{"ad_id": "ad_47", "scope_id": "scope_338", "cap_usd": math.nan, "reason": "x"}]},
    {"cap_overrides": [{"ad_id": "ad_47", "scope_id": "scope_338", "cap_usd": -5, "reason": "x"}]},
    {"unit_values": {"ad_09": math.inf}},
    {"unit_values": {"ad_09": -3}},
    {"shared_caps": [{"ad_ids": ["ad_135", "ad_136"], "cap_usd": math.nan}]},
])
def test_non_finite_or_negative_amounts_are_rejected(raw):
    with pytest.raises(ValueError):
        Directives.from_dict(raw)


def test_unknown_directive_keys_raise_and_list_the_valid_ones():
    with pytest.raises(ValueError) as err:
        Directives.from_dict({"exclusions": ["ad_12"]})
    assert "'exclusions'" in str(err.value) and "exclude" in str(err.value) and "unit_values" in str(err.value)


@pytest.mark.parametrize("case_id,delivery,report,why", [
    ("case_54", "delivery_825", "outcome-report_1651", "older than"),       # an older snapshot the question does not name
    ("case_164", "delivery_923", "outcome-report_5212", "operational"),     # a dashboard export
    ("case_58", "delivery_698", "outcome-report_5214", "after the cutoff"),  # reported after the cutoff
])
def test_report_overrides_cannot_pick_an_invalid_snapshot(store, case_id, delivery, report, why):
    found = problems(store, case_id, {"report_overrides": {delivery: report}})
    assert len(found) == 1 and report in found[0] and why in found[0]


def test_report_overrides_name_a_case_delivery_and_a_report(store):
    assert "is not a delivery" in " ".join(problems(store, "case_01", {"report_overrides": {"delivery_999999": "outcome-report_1"}}))
    found = problems(store, "case_54", {"report_overrides": {"delivery_825": "outcome-report_999999"}})
    assert found


def test_unit_values_must_be_the_stated_terms(store):
    # case_36: the question gives $22 for ad_09 and $25 for ad_11.
    assert not problems(store, "case_36", {"unit_values": {"ad_09": 22, "ad_11": 25}})
    swapped = problems(store, "case_36", {"unit_values": {"ad_09": 25, "ad_11": 22}})
    assert len(swapped) == 2 and "send $22" in swapped[0]
    # case_59: the signed contribution terms per ad are parsed as $9.20 and $6.30; swapping them is rejected.
    assert not problems(store, "case_59", {"unit_values": {"ad_101": 9.2, "ad_102": 6.3}})
    assert len(problems(store, "case_59", {"unit_values": {"ad_101": 6.3, "ad_102": 9.2}})) == 2
    # Each key must be an ad of the case.
    assert "ad_13" in problems(store, "case_36", {"unit_values": {"ad_13": 5}})[0]


def test_subtract_incentive_false_needs_the_terms_to_allow_it(store):
    # case_59: the contribution is "before incentives" and the question says to subtract the incentive.
    found = problems(store, "case_59", {"subtract_incentive": False})
    assert found and "subtract_incentive is false" in found[0]
    # case_36: the amounts already reflect credits, so false is what the terms say.
    assert not problems(store, "case_36", {"subtract_incentive": False})


def test_unknown_ids_in_directives_are_problems(store):
    assert "ad_999" in problems(store, "case_01", {"exclude": ["ad_999"]})[0]
    assert problems(store, "case_01", {"exclude": ["scope_99999"]})


def test_a_contradicting_shared_cap_is_rejected_not_replaced(store):
    found = problems(store, "case_82", {"shared_caps": [{"ad_ids": ["ad_135", "ad_136"], "cap_usd": 133}]})
    assert found and "$110" in found[0]


def test_bad_directives_reject_the_submitted_plan(store):
    req = store.requests["case_36"]
    plan = offline.submission(store, req)
    plan["directives"] = {"unit_values": {"ad_09": 25, "ad_11": 22}}
    result = assemble(store, req, plan)
    assert not result["directives_valid"] and all(p.startswith("directives: ") for p in result["blocking"][:2])


# case_93: the signed handoff (ad-limit_903, ad-limit_904) clears the dark device hero and says the silver render is not
# approved, and no check settles which variant is which, so the parsed terms leave it to the model as a CREATIVE CHECK.
# Excluding ad_215 there is grounded and moves the booking from ad_215 to ad_214.
GROUNDED = {"exclude": [{"ad_id": "ad_215", "scope_id": "scope_1108",
                         "reason": "ad-limit_904: a silver-device front-and-back render is not approved for this reservation"}]}


def test_recompute_plan_reports_the_applied_directives(store):
    req = store.requests["case_93"]
    agent = planner(store, [])
    state = {"final": None, "last": None, "attempts": 0}
    text, is_error, _ = agent._run_tool(req, "recompute_plan", {"directives": GROUNDED}, state)
    assert not is_error and text.startswith('Applied directives: {"exclude":[{"ad_id":"ad_215"')
    assert state["carried"] == Directives.from_dict(GROUNDED).to_dict()
    assert "[{'ad_variant_id': 'ad_214', 'scope': {'scope_id': 'scope_1108'}, 'allocation_usd': 155}]" in text
    text, is_error, _ = agent._run_tool(req, "recompute_plan", {"directives": {"exclude": ["ad_999"]}}, state)
    assert is_error and text.startswith("These directives were not applied")
    assert excluded(state["carried"]) == ["ad_215"]          # a rejected recompute keeps the last valid directives
    text, is_error, _ = agent._run_tool(req, "recompute_plan", {"directives": {"exclusions": ["ad_215"]}}, state)
    assert is_error and text.startswith("Bad directives:") and "the directive keys are" in text


def grounded_plan(store):
    """case_93's plan for the booking under GROUNDED (ad_214 alone), without a directives key."""
    req = store.requests["case_93"]
    alt = offline.submission(store, req, GROUNDED)
    plan = complete_plan(store, "case_93")
    plan["allocations"] = alt["allocations"]
    plan["rationale"] = alt["rationale"]
    plan["comparisons"] = [c for c in plan["comparisons"] if c["status"] == "proposed"]
    plan["creative_recommendations"][0]["ad_variant_id"] = plan["creative_recommendations"][0]["source_id"] = "ad_214"
    plan["comparisons"][0]["varied"] = ["opening of ad_214"]
    del plan["directives"]
    return plan


def test_submit_without_directives_carries_the_recompute_directives(store):
    req = store.requests["case_93"]
    trace = planner(store, [
        [tool_use("recompute_plan", {"directives": GROUNDED}, 1)],
        [tool_use("submit_plan", grounded_plan(store), 2)],
    ]).run_case(req)
    submit = tool_steps(trace)[-1]
    assert trace["mode"] == "agent" and trace["stop"] == "submitted" and not submit["is_error"]
    assert submit["result"]["directives_from"] == "recompute_plan" and excluded(trace["directives"]) == ["ad_215"]


def test_submit_with_unit_values_from_recompute_is_accepted_first_time(store):
    req = store.requests["case_36"]
    plan = complete_plan(store, "case_36")
    del plan["directives"]
    client = FakeClient([
        [tool_use("recompute_plan", {"directives": {"unit_values": {"ad_09": 22, "ad_11": 25}}}, 1)],
        [tool_use("submit_plan", plan, 2)],
    ])
    agent = Planner(store, AgentConfig(provider="anthropic", model="fake-model", refusal_fallbacks=False), client=client)
    trace = agent.run_case(req)
    steps = tool_steps(trace)
    assert [s["is_error"] for s in steps] == [False, False] and trace["stop"] == "submitted"
    assert trace["directives"]["unit_values"] == {"ad_09": 22, "ad_11": 25}


def test_an_explicit_empty_directives_object_is_respected(store):
    req = store.requests["case_93"]
    plan = complete_plan(store, "case_93")            # the default booking, with "directives": {}
    trace = planner(store, [
        [tool_use("recompute_plan", {"directives": GROUNDED}, 1)],
        [tool_use("submit_plan", plan, 2)],
    ]).run_case(req)
    submit = tool_steps(trace)[-1]
    assert not submit["is_error"] and "directives_from" not in submit["result"] and trace["directives"]["exclude"] == []


def test_without_directives_a_plan_matching_the_defaults_is_still_accepted(store):
    # The carried directives are tried first; when the plan only fits the default rules, those are used.
    req = store.requests["case_93"]
    plan = complete_plan(store, "case_93")
    del plan["directives"]
    trace = planner(store, [
        [tool_use("recompute_plan", {"directives": GROUNDED}, 1)],
        [tool_use("submit_plan", plan, 2)],
    ]).run_case(req)
    assert trace["stop"] == "submitted" and trace["directives"]["exclude"] == []


def test_the_fallback_books_under_the_last_valid_directives(store):
    req = store.requests["case_93"]
    bad = complete_plan(store, "case_93")
    bad["allocations"][0]["allocation_usd"] = 9999
    trace = planner(store, [
        [tool_use("recompute_plan", {"directives": GROUNDED}, 1)],
        [tool_use("submit_plan", {**bad, "directives": GROUNDED}, 2)],
        [tool_use("submit_plan", {**bad, "directives": GROUNDED}, 3)],
        [tool_use("submit_plan", {**bad, "directives": GROUNDED}, 4)],
    ]).run_case(req)
    assert trace["mode"] == "agent_fallback" and trace["problems"] == []
    assert excluded(trace["directives"]) == ["ad_215"] and excluded(trace["salvaged"]["directives"]) == ["ad_215"]
    assert json.loads(trace["row"]["allocations_json"]) == [
        {"ad_variant_id": "ad_214", "scope": {"scope_id": "scope_1108"}, "allocation_usd": 155}]


# ---- P5: checklist, nudge, repairable and prose problems, salvage -----------------------------------------


def test_the_checklist_lists_what_the_request_needs(store):
    items = checklist(build_pack(store, store.requests["case_01"]))
    assert any("ab-test_01" in i and '"analyzed"' in i for i in items)
    assert any(i.startswith("- The question asks for a proposed test") and "source_id" in i for i in items)
    assert any("never deducted" in i for i in items)
    tie = checklist(build_pack(store, store.requests["case_157"]))
    assert any(i.startswith("- Tie broken only by ID order") for i in tie)
    assert any(i.startswith("- CREATIVE CHECK REQUIRED") for i in tie)
    priced = checklist(build_pack(store, store.requests["case_637"]))
    assert any("estimated_cost_usd" in i for i in priced)


def test_the_checklist_goes_in_the_user_prompt_only(store):
    req = store.requests["case_01"]
    pack = build_pack(store, req)
    text = user_prompt(req, render_pack(pack), checklist(pack))
    assert "# Checklist for this request" in text and text.rstrip().endswith("call submit_plan.")
    assert "case_01" not in SYSTEM_PROMPT and "ab-test_01" not in SYSTEM_PROMPT


def test_requested_tests_are_read_from_the_question(store):
    assert requested_deliverables(store.requests["case_01"])["test"].startswith("Explain why the pending Seattle text result")
    assert requested_deliverables(store.requests["case_637"])["test"].startswith("Then sketch the two-arm verification-message test")
    assert sum(1 for r in store.scored if requested_deliverables(r)["test"]) == 44


def test_a_missing_requested_test_gets_one_nudge_that_is_not_an_attempt(store):
    req = store.requests["case_01"]
    plain = offline.submission(store, req)              # no proposed test, although the question asks for one
    client = FakeClient([[tool_use("submit_plan", plain, 1)], [tool_use("submit_plan", complete_plan(store, "case_01"), 2)]])
    agent = Planner(store, AgentConfig(provider="anthropic", model="fake-model", refusal_fallbacks=False), client=client)
    trace = agent.run_case(req)
    first, second = tool_steps(trace)
    assert first["is_error"] and "soft_nudge" in first["result"] and not second["is_error"]
    assert trace["mode"] == "agent" and trace["stop"] == "submitted" and trace["soft_nudge"]
    sent = tool_result_text(client, "toolu_1")
    assert sent.startswith("Almost accepted") and "resubmit unchanged" in sent and "does not count as a failed attempt" in sent
    assert json.loads(trace["row"]["comparisons_json"])[-1]["status"] == "proposed"


def test_a_second_omission_is_accepted(store):
    req = store.requests["case_01"]
    plain = offline.submission(store, req)
    trace = planner(store, [[tool_use("submit_plan", plain, 1)], [tool_use("submit_plan", plain, 2)]]).run_case(req)
    assert [s["is_error"] for s in tool_steps(trace)] == [True, False]
    assert trace["mode"] == "agent" and trace["stop"] == "submitted"


def test_the_nudge_does_not_use_up_a_submit_attempt(store):
    # With a single attempt allowed, a nudge that counted as one would end the case in the fallback.
    req = store.requests["case_01"]
    plain = offline.submission(store, req)
    client = FakeClient([[tool_use("submit_plan", plain, 1)], [tool_use("submit_plan", complete_plan(store, "case_01"), 2)]])
    config = AgentConfig(provider="anthropic", model="fake-model", refusal_fallbacks=False, max_submit_attempts=1)
    trace = Planner(store, config, client=client).run_case(req)
    assert [s["is_error"] for s in tool_steps(trace)] == [True, False]
    assert trace["mode"] == "agent" and trace["stop"] == "submitted" and "accepted_after_nudge" not in trace


def test_a_priced_test_without_an_imperative_ask_is_still_requested(store):
    # case_433 asks for "an A/B design" and prices two slots, but no sentence starts a clause with propose/design.
    req = store.requests["case_433"]
    assert requested_deliverables(req)["test"] is None
    pack = build_pack(store, req)
    assert any(i.startswith("- The request prices a test") and "add one proposed comparison" in i for i in checklist(pack))
    notes = soft_checks(store, req, assemble(store, req, offline.submission(store, req)))
    assert any(n.startswith("the request prices a test") for n in notes)
    # A question that asks for the test keeps the plain pricing line.
    assert any(i.startswith("- The request prices the test") for i in checklist(build_pack(store, store.requests["case_637"])))


def test_a_failing_soft_check_never_rejects_a_valid_plan(store, monkeypatch):
    import adplan.agent as agent_mod

    def broken(*_args, **_kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(agent_mod, "soft_checks", broken)
    req = store.requests["case_01"]
    trace = planner(store, [[tool_use("submit_plan", offline.submission(store, req), 1)]]).run_case(req)
    step = tool_steps(trace)[-1]
    assert trace["mode"] == "agent" and trace["stop"] == "submitted" and "soft_check_error" in step["result"]


def test_a_nudged_plan_is_kept_when_the_model_stops(store):
    req = store.requests["case_01"]
    plain = offline.submission(store, req)
    trace = planner(store, [[tool_use("submit_plan", plain, 1)], [SimpleNamespace(type="text", text="Done.")],
                            [SimpleNamespace(type="text", text="Done.")]]).run_case(req)
    assert trace["mode"] == "agent" and trace["problems"] == [] and trace["accepted_after_nudge"] == "no_submission"


def test_soft_checks_catch_a_missing_creative_source_and_a_wrong_unallocated_amount(store):
    req = store.requests["case_01"]
    plan = complete_plan(store, "case_01")
    plan["creative_recommendations"][0].pop("source_id")
    plan["rationale"] += " That leaves $20 unallocated."
    notes = soft_checks(store, req, assemble(store, req, plan))
    assert any("no source_id" in n for n in notes)
    assert any("says $20 is unallocated, but the plan leaves $15" in n for n in notes)


@pytest.mark.parametrize("text,amount,wrong", [
    ("Book ad_13; $15 stays unallocated.", 15, []),
    ("Leaving $15.00 unallocated.", 15, []),
    ("The unallocated balance is $5.", 15, [5.0]),
    ("Nothing is left unallocated.", 0, []),
    ("Nothing is left unallocated.", 15, [0.0]),
    ("$65 of the budget stays unallocated", 64.6, []),
    ("A $25 test fits the $40 unallocated.", 40, []),
])
def test_unallocated_mentions(text, amount, wrong):
    assert rationale_unallocated_mismatch(text, amount) == wrong


def test_a_bad_evidence_id_is_dropped_on_the_next_submit(store):
    req = store.requests["case_01"]
    plan = complete_plan(store, "case_01")
    plan["extra_evidence"] = [{"source_id": "outcome-report_999999", "detail": "made up"}]
    trace = planner(store, [[tool_use("submit_plan", plan, 1)], [tool_use("submit_plan", plan, 2)]]).run_case(req)
    first, second = tool_steps(trace)
    assert first["is_error"] and any("evidence reference rejected" in p for p in first["result"]["problems"])
    assert not second["is_error"] and trace["stop"] == "submitted"
    assert trace["dropped_refs"] and trace["dropped_refs"][0]["source_id"] == "outcome-report_999999"
    assert "outcome-report_999999" not in trace["row"]["evidence_refs_json"]


def test_a_bad_creative_source_is_dropped_but_the_recommendation_kept(store):
    req = store.requests["case_01"]
    plan = complete_plan(store, "case_01")
    plan["creative_recommendations"][0]["source_id"] = "video-segment_999999"
    first = assemble(store, req, plan)
    assert first["repairable"] and not first["blocking"]
    second = assemble(store, req, plan, drop_bad_refs=True)
    assert not second["problems"] and second["dropped_refs"][0]["source_id"] == "video-segment_999999"
    assert len(json.loads(second["row"]["creative_recommendations_json"])) == 1


def test_an_unknown_record_in_the_rationale_is_rejected_then_stripped(store):
    req = store.requests["case_01"]
    plan = complete_plan(store, "case_01")
    plan["rationale"] += " The late snapshot outcome-report_999999 agrees."
    trace = planner(store, [[tool_use("submit_plan", plan, n)] for n in (1, 2, 3)]).run_case(req)
    steps = tool_steps(trace)
    assert [s["is_error"] for s in steps] == [True, True, False] and trace["stop"] == "submitted"
    assert "outcome-report_999999" not in trace["row"]["rationale"] and trace["dropped_text"]


def test_salvage_keeps_the_valid_comparisons_of_a_rejected_plan(store):
    req = store.requests["case_01"]
    bad = complete_plan(store, "case_01")
    bad["allocations"][0]["allocation_usd"] = 9999
    analyzed = next(c for c in bad["comparisons"] if c["status"] == "analyzed")
    analyzed["finding"] = "The text arm lost on cost per outcome, so the current opening stays."
    kept_comparisons, kept_creative = salvage(store, req, build_pack(store, req), bad)
    assert len(kept_comparisons) == 2 and len(kept_creative) == 1
    trace = planner(store, [[tool_use("submit_plan", bad, n)] for n in (1, 2, 3)]).run_case(req)
    assert trace["mode"] == "agent_fallback" and trace["problems"] == []
    comparisons = json.loads(trace["row"]["comparisons_json"])
    assert any(c.get("finding") == analyzed["finding"] for c in comparisons)
    assert any(c["status"] == "proposed" for c in comparisons) and json.loads(trace["row"]["creative_recommendations_json"])
    assert trace["salvaged"]["comparisons"] and trace["salvaged"]["creative_recommendations"] == 1
    # The rationale is the templated one: the model's was written for the rejected allocations.
    assert trace["row"]["rationale"] == assemble(store, req, offline.submission(store, req))["row"]["rationale"]


def test_salvage_drops_comparisons_with_problems(store):
    req = store.requests["case_01"]
    bad = complete_plan(store, "case_01")
    bad["comparisons"].append({"status": "analyzed", "comparison_id": "ab-test_999999", "finding": "x"})
    bad["comparisons"].append({"status": "proposed", "comparison_id": None, "arms": ["a"], "varied": ["x"], "held_fixed": [],
                               "decision_rule": "See outcome-report_999999."})
    kept, _ = salvage(store, req, build_pack(store, req), bad)
    assert all(c.get("comparison_id") != "ab-test_999999" for c in kept)
    assert all("outcome-report_999999" not in str(c) for c in kept)


# ---- P5: pack rendering, carousels, image cap -----------------------------------------------------------


def test_segments_show_the_cta_rate_and_mark_the_highest(store):
    text = render_pack(build_pack(store, store.requests["case_01"]))
    line = next(line for line in text.splitlines() if "video-segment_02" in line)
    assert "video-segment_02 3s-4s playbacks 690->580 cta_clicks 36 (CTA per 100 starts 5.22) <- highest CTA rate" in line
    assert line.count("<- highest CTA rate") == 1
    other = render_pack(build_pack(store, store.requests["case_34"]))
    assert "video-segment_473 4s-7.8s playbacks 549->301 cta_clicks 29 (CTA per 100 starts 5.28) <- highest CTA rate" in other


def test_fundable_cells_show_their_rank_and_key(store):
    text = render_cells(build_pack(store, store.requests["case_36"]))
    assert "FUNDABLE (rank #1, net value per historical $ 3.59)" in text
    assert "FUNDABLE (rank #2, net value per historical $ 3.18)" in text
    assert "FUNDABLE (rank #1, cost per outcome $6)" in render_cells(build_pack(store, store.requests["case_01"]))
    # The rank order is the booking order: rank #1 is booked first in every greedy case.
    for req in store.scored[:120]:
        pack = build_pack(store, req)
        if pack["baseline"]["mode"] != "greedy" or not pack["baseline"]["allocations"]:
            continue
        ranks = booking_ranks(pack)
        first = pack["baseline"]["allocations"][0]
        assert ranks[(first["ad_variant_id"], first["scope"]["scope_id"])][0] == 1, req.case_id


def test_the_brief_sits_inside_the_pack_and_the_budget_governs(store):
    text = render_pack(build_pack(store, store.requests["case_01"]))
    brief = text.split("## Campaign brief", 1)[1]
    assert "\n# " not in brief.split("\n## ", 1)[0]
    assert "#### Budget" in brief and "The request's budget_usd ($180) governs this decision" in text
    assert "(the baseline leaves $15)" in text


def test_a_carousel_comes_back_as_one_labelled_sheet(store):
    campaign = store.ads["ad_36"]["campaign_id"]
    blocks, summary = creative.inspect(store, campaign, "ad_36")
    assert sum(b["type"] == "image" for b in blocks) == 1 and summary["cards"] == list(range(1, 9))
    assert any(b["type"] == "text" and b["text"].startswith("Carousel of 8 cards") and "card 8 = " in b["text"] for b in blocks)
    chosen, summary = creative.inspect(store, campaign, "ad_36", cards=[2, 8])
    assert sum(b["type"] == "image" for b in chosen) == 2 and summary["cards"] == [2, 8]
    too_many, summary = creative.inspect(store, campaign, "ad_36", cards=[1, 2, 3, 4])
    assert "error" in summary and not any(b["type"] == "image" for b in too_many)
    out_of_range, summary = creative.inspect(store, campaign, "ad_36", cards=[9])
    assert "error" in summary


def test_the_image_cap_never_splits_a_tool_result():
    backend = OpenAICompatBackend("adaption", client=object(), max_images=4)
    img = {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": "AAAA"}}
    messages = [{"role": "user", "content": "plan"}]
    for n, count in enumerate((1, 3, 2)):
        messages.append({"role": "assistant", "content": [SimpleNamespace(type="tool_use", id=f"t{n}", name="inspect_creative", input={})]})
        body = [{"type": "text", "text": f"ad_{n + 10} creative"}] + [img] * count
        messages.append({"role": "user", "content": [{"type": "tool_result", "tool_use_id": f"t{n}", "content": body}]})
    chat = backend.to_chat("system", messages)
    per_call = []
    for m in chat:
        if isinstance(m["content"], list):
            per_call.append([p["type"] for p in m["content"]].count("image_url"))
    # The newest call keeps its 2 images; the 3-image call no longer fits whole, so it is dropped; the oldest fits.
    assert per_call == [1, 0, 2]
    notes = [p["text"] for m in chat if isinstance(m["content"], list) for p in m["content"]
             if p["type"] == "text" and p["text"].startswith("(An image")]
    assert len(notes) == 3 and all("ad_11" in n for n in notes) and not any("inspect_creative again" in n for n in notes)


def test_the_system_prompt_is_the_same_for_every_case(store):
    texts = set()
    for case_id in ("case_01", "case_36", "case_637"):
        req = store.requests[case_id]
        client = FakeClient([[tool_use("submit_plan", complete_plan(store, case_id), 1)],
                             [tool_use("submit_plan", complete_plan(store, case_id), 2)]])
        Planner(store, AgentConfig(provider="anthropic", model="fake-model", refusal_fallbacks=False), client=client).run_case(req)
        system = client.requests[0]["system"]
        texts.add(json.dumps(system, sort_keys=True, default=str))
    assert len(texts) == 1
