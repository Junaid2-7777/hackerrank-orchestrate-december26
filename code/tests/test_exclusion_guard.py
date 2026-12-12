"""Exclusions and departures the records do not ground (adplan/verify.py exclusion_problem, booking_departure).

A model directive may move money off a fundable cell only for a requirement the records state: a limit in force
that states one, a question sentence worded as a requirement, or a check the parsed terms leave to the model
(CREATIVE CHECK, ADDRESS CHECK, an exact tie). A phrase describing an ad, a closure the scopes already apply, and a
reading of the secondary limit other than the request's own operator are refused with the reason, so the model can
retry. The allocations must then be the booking those directives give. No API calls.
Run from the repo root: python -m pytest code"""
from __future__ import annotations

import dataclasses
import json
import re
import sys
from pathlib import Path

import pytest

CODE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_DIR))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from adplan import offline  # noqa: E402
from adplan.agent import AgentConfig, Planner  # noqa: E402
from adplan.data import Store  # noqa: E402
from adplan.engine import Directives  # noqa: E402
from adplan.evidence import build_pack, checklist  # noqa: E402
from adplan.metrics import at_limit  # noqa: E402
from adplan.prompts import SYSTEM_PROMPT, user_prompt  # noqa: E402
from adplan.verify import assemble, validate_directives  # noqa: E402
from test_adplan import FakeClient, complete_plan, tool_use  # noqa: E402


@pytest.fixture(scope="module")
def store() -> Store:
    return Store()


def problems(store, req_or_id, directives):
    req = store.requests[req_or_id] if isinstance(req_or_id, str) else req_or_id
    dv = Directives.from_dict(directives)
    return validate_directives(store, req, build_pack(store, req, dv), dv)


def booking(store, case_id, directives=None):
    pack = build_pack(store, store.requests[case_id], Directives.from_dict(directives))
    return [(a["ad_variant_id"], a["scope"]["scope_id"], a["allocation_usd"]) for a in pack["baseline"]["allocations"]]


def exclude(*items):
    return {"exclude": [{"ad_id": ad, "scope_id": sid, "reason": reason} for ad, sid, reason in items]}


def planner(store, script):
    return Planner(store, AgentConfig(provider="anthropic", model="fake-model", refusal_fallbacks=False), client=FakeClient(script))


def tool_result_text(client, tool_use_id):
    """The text the scripted model was sent back for one tool call."""
    for m in client.requests[-1]["messages"]:
        if m["role"] == "user" and isinstance(m["content"], list):
            for part in m["content"]:
                if part.get("tool_use_id") == tool_use_id:
                    return part["content"]
    raise AssertionError(f"no result for {tool_use_id}")


# ---- refused: the reason is not a requirement the records state ----------------------------------------------


def test_a_phrase_that_describes_an_ad_does_not_exclude_it(store):
    # The question names "the pickup ad"; that says which ad the client means, not that the others are ruled out.
    why = "Not a pickup ad - focuses on payment and rewards"
    found = problems(store, "case_04", exclude(("ad_14", None, why), ("ad_16", None, why)))
    assert len(found) == 1, found                                   # ad_14 gets nothing either way: that one changes nothing
    assert found[0].startswith("exclude drops ad_16 @ scope_69") and f'"{why}"' in found[0]
    assert "is not a requirement the records state" in found[0] and "the booking is then ad_16 @ scope_69 $81" in found[0]
    assert booking(store, "case_04") == [("ad_16", "scope_69", 81)]


def test_a_closure_the_scopes_apply_needs_no_exclusion(store):
    why = "Boston is closed for this buy"
    found = problems(store, "case_04", exclude(*[(f"ad_{n}", None, why) for n in range(12, 17)]))
    assert found and all("closure or eligibility fact about Boston" in p for p in found), found
    assert all("scope_04 (Boston) not eligible" in p and "scope_103 (Boston) cap $0" in p for p in found)
    # Every unscoped exclusion is refused alone, even though the others would also empty the booking.
    assert {re.match(r"exclude drops (ad_\d+)", p).group(1) for p in found} == {"ad_12", "ad_13", "ad_16"}


@pytest.mark.parametrize("why", [
    "secondary rate exactly at floor (94%) treated as rejection per West Coast operator rule",
    "The West Coast reviewer rejects this result",
    "47/50 sits on the boundary",
])
def test_a_result_equal_to_the_limit_is_not_excluded(store, why):
    req = store.requests["case_25"]
    assert (req.secondary_operator, req.secondary_limit_pct) == (">=", 94)
    (found,) = problems(store, "case_25", exclude(("ad_113", "scope_94", why)))
    assert found.startswith("exclude drops ad_113 @ scope_94 for its secondary result")
    assert "47/50 = 94% meets the request's limit (secondary_operator >=, secondary_limit_pct 94" in found
    assert "a result equal to the limit meets it" in found and "the booking is then ad_113 @ scope_94 $65" in found


def test_a_reason_the_parser_settled_cannot_be_overruled(store):
    # Without the guard, a reason naming no requirement would move the booking off the parsed winner.
    found = problems(store, "case_41", exclude(("ad_147", None, "client prefers the other ad")))
    assert len(found) == 1 and '"client prefers the other ad"' in found[0] and "$135" in found[0]


def test_a_cell_a_parsed_term_found_to_pass_is_not_excluded_for_that_term(store):
    # case_241: the parsed handoff check settles which variant the signed handoff clears, and ad_211 passes it.
    (found,) = problems(store, "case_241", exclude(("ad_211", "scope_1186", "ad-limit_880 says this variant is not cleared")))
    assert "the signed handoff (ad-limit_879, ad-limit_880) is settled from the records" in found
    assert "an exclusion cannot overrule a term parsed from the request" in found
    # case_132: the question's placement approval is settled from the catalog in ad_09's favour.
    (found,) = problems(store, "case_132", exclude(("ad_09", "scope_1127", "the question approval does not match it")))
    assert "the question's placement approval (Apple Watch close-up) is settled from the catalog" in found


def test_an_unquoted_requirement_is_refused(store):
    req = store.requests["case_01"]
    q = dataclasses.replace(req, question=req.question + " Every rollout creative must show the in-store pickup shelf.")
    (found,) = problems(store, q, exclude(("ad_13", None, "it does not show a shelf")))
    assert "is not a requirement the records state" in found and "quoted word for word" in found


# ---- accepted: grounded, or changing nothing ----------------------------------------------------------------


def test_a_cell_left_to_a_creative_check_can_be_excluded(store):
    assert any(f.startswith("CREATIVE CHECK") for f in build_pack(store, store.requests["case_93"])["auto_terms"]["flags"])
    directives = exclude(("ad_215", "scope_1108", "ad-limit_904: the silver render is not approved for this reservation"))
    assert problems(store, "case_93", directives) == []
    assert booking(store, "case_93", directives) == [("ad_214", "scope_1108", 155)]


def test_a_requirement_in_a_limit_in_force_grounds_an_exclusion(store):
    base = booking(store, "case_188")
    assert ("ad_34", "scope_1156") in {(a, s) for a, s, _ in base}
    cited = exclude(("ad_34", "scope_1156", "ad-limit_662: the paid unit accepts exactly one image and this ad is a carousel"))
    quoted = exclude(("ad_34", "scope_1156", "The paid unit accepts exactly one image, and this ad has three"))
    assert problems(store, "case_188", cited) == [] and problems(store, "case_188", quoted) == []
    (found,) = problems(store, "case_188", exclude(("ad_34", "scope_1156", "the creative feels off-brand")))
    assert "no limit in force in that scope states one it fails" in found


def test_a_requirement_in_the_question_grounds_an_exclusion(store):
    req = store.requests["case_01"]
    named = dataclasses.replace(req, question=req.question + " The rollout must not use ad_13 in any market.")
    assert problems(store, named, exclude(("ad_13", None, "the question rules it out"))) == []
    shelf = dataclasses.replace(req, question=req.question + " Every rollout creative must show the in-store pickup shelf.")
    why = "Every rollout creative must show the in-store pickup shelf; ad_13 never does"
    assert problems(store, shelf, exclude(("ad_13", None, why))) == []


def test_a_creative_word_that_reads_like_limit_wording_does_not_refuse_a_grounded_exclusion(store):
    # case_157 leaves ad_97 and ad_98 to a CREATIVE CHECK. "Exclusive" is the PUMA creative's own word
    # ("app-exclusive drops"), not a reading of the secondary limit.
    why = "ad_97 shows the app-exclusive drops visual, not the first app order browsing wording and visual"
    assert problems(store, "case_157", exclude(("ad_97", "scope_1141", why))) == []
    # A quoted requirement of a limit in force is about the creative even when a limit-like word appears in it.
    quoted = "The cover showing multiple colorways is not the accepted render, and this cover crops the case at the margin"
    assert problems(store, "case_188", exclude(("ad_34", "scope_1156", quoted))) == []
    # Limit wording still refuses a cell the parsed terms leave open when the reason names no creative element.
    (found,) = problems(store, "case_157", exclude(("ad_97", "scope_1141", "too close to the uninstall ceiling")))
    assert "for its secondary result" in found


def test_a_minimum_or_shared_cap_the_request_does_not_state_cannot_drop_a_cell(store):
    # Without this, case_25's at-limit cell could leave the booking through another directive instead.
    (found,) = problems(store, "case_25", {"min_confirmed_outcomes": 60})
    assert "min_confirmed_outcomes 60 is not a count the question states" in found
    assert "the booking is ad_113 @ scope_94 $65" in found
    (found,) = problems(store, "case_25", {"shared_caps": [{"ad_ids": ["ad_113"], "cap_usd": 0, "reason": "reviewer"}]})
    assert "shared_caps gives ad_113 a cap of $0, which is not a figure the question or a limit in force states" in found
    # Stated, parsed or moving no money: accepted.
    assert problems(store, "case_43", {"min_confirmed_outcomes": 9}) == []
    assert problems(store, "case_25", {"min_confirmed_outcomes": 2}) == []
    shared = {"shared_caps": [{"ad_ids": ["ad_135", "ad_136"], "cap_usd": 110, "reason": "shared cap in the question"}]}
    assert problems(store, "case_82", shared) == []


def test_an_exclusion_that_changes_nothing_is_accepted(store):
    why = "Not a pickup ad - focuses on payment and rewards"
    assert problems(store, "case_04", exclude(("ad_14", None, why))) == []
    # A duplicate of an exclusion the parsed terms already apply is accepted whatever its reason.
    auto = build_pack(store, store.requests["case_61"])["auto_terms"]["directives"]["exclude"]
    assert auto and problems(store, "case_61", exclude((auto[0]["ad_id"], auto[0].get("scope_id"), "duplicate"))) == []


# ---- the allocations are the booking the directives give ---------------------------------------------------


def test_leaving_a_fundable_cell_out_is_an_exclusion(store):
    req = store.requests["case_25"]
    plan = complete_plan(store, "case_25")
    assert assemble(store, req, plan)["problems"] == []
    empty = {**plan, "allocations": [], "directives": {}}
    (found,) = [p for p in assemble(store, req, empty)["problems"] if "depart from the booking" in p]
    assert "ad_113 @ scope_94 gets $0 where the booking gives it $65" in found
    assert "ad_113 @ scope_94 is at the limit: published_workflow_verification_rate 47/50 = 94% meets at least 94%" in found


def test_a_departure_with_its_directive_is_accepted(store):
    req = store.requests["case_93"]
    directives = exclude(("ad_215", "scope_1108", "ad-limit_904: the silver render is not approved for this reservation"))
    alt = offline.submission(store, req, directives)
    assert assemble(store, req, alt)["problems"] == []
    (found,) = assemble(store, req, {**alt, "directives": {}})["problems"]
    assert "depart from the booking" in found and "That booking is ad_215 @ scope_1108 $155" in found


def test_either_cell_of_an_exact_tie_is_the_booking(store):
    req = store.requests["case_157"]
    plan = offline.submission(store, req)
    assert [(a["ad_variant_id"], a["allocation_usd"]) for a in plan["allocations"]] == [("ad_97", 130)]
    swapped = {**plan, "allocations": [{"ad_variant_id": "ad_98", "scope_id": "scope_1141", "allocation_usd": 130}]}
    assert assemble(store, req, swapped)["problems"] == []


# ---- the agent loop: refused with the reason, retried, and booked from the records on fallback ---------------


def test_the_agent_is_told_why_and_the_fallback_keeps_the_cell(store):
    req = store.requests["case_25"]
    bad = exclude(("ad_113", "scope_94", "secondary rate exactly at floor (94%) treated as rejection per West Coast operator rule"))
    empty = {**complete_plan(store, "case_25"), "allocations": [], "directives": bad}
    client = FakeClient([
        [tool_use("recompute_plan", {"directives": bad}, 1)],
        [tool_use("submit_plan", empty, 2)],
        [tool_use("submit_plan", empty, 3)],
        [tool_use("submit_plan", empty, 4)],
    ])
    trace = Planner(store, AgentConfig(provider="anthropic", model="fake-model", refusal_fallbacks=False), client=client).run_case(req)
    steps = [s for s in trace["steps"] if s["type"] == "tool"]
    assert all(s["is_error"] for s in steps)
    sent = tool_result_text(client, "toolu_1")
    assert sent.startswith("These directives were not applied") and "meets the request's limit" in sent
    assert "meets the request's limit" in tool_result_text(client, "toolu_4")
    assert trace["mode"] == "agent_fallback" and trace["directives"]["exclude"] == []
    assert json.loads(trace["row"]["allocations_json"]) == [
        {"ad_variant_id": "ad_113", "scope": {"scope_id": "scope_94"}, "allocation_usd": 65}]
    assert float(trace["row"]["unallocated_budget_usd"]) == 106


def test_after_the_refusal_the_agent_can_submit_the_booking(store):
    req = store.requests["case_25"]
    bad = exclude(("ad_113", "scope_94", "The West Coast reviewer rejects this result"))
    trace = planner(store, [
        [tool_use("recompute_plan", {"directives": bad}, 1)],
        [tool_use("submit_plan", complete_plan(store, "case_25"), 2)],
    ]).run_case(req)
    assert trace["mode"] == "agent" and trace["stop"] == "submitted" and trace["problems"] == []


# ---- the prompts say how the limit is read ---------------------------------------------------------------------


def test_the_prompts_read_the_limit_from_the_request(store):
    assert "a result equal to the limit meets both <= and >=" in SYSTEM_PROMPT
    assert "rules out nothing" in SYSTEM_PROMPT and "never a reason to exclude a cell that meets the request's limit" in SYSTEM_PROMPT
    assert not re.search(r"\b(?:case|ad|scope|ad-limit)_\d+\b", SYSTEM_PROMPT)      # the same text for every case
    req = store.requests["case_25"]
    pack = build_pack(store, req)
    prompt = user_prompt(req, "", checklist(pack))
    assert "secondary_operator: >= (a result equal to the limit meets it)\nsecondary_limit_pct: 94" in prompt
    assert "At the limit: ad_113 @ scope_94 47/50 = 94% exactly. secondary_operator >= includes equality" in prompt


def test_at_limit_compares_exact_counts():
    assert at_limit(">=", 94, 47, 50) and at_limit("<=", 10, 60, 600)
    assert not at_limit(">=", 94, 48, 50) and not at_limit("<=", 10, 59, 600) and not at_limit(">=", 94, None, 50)
