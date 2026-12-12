"""Regression tests. Run from the repo root: python -m pytest code"""
from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

CODE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_DIR))
sys.path.insert(0, str(CODE_DIR / "evaluation"))

from adplan import offline  # noqa: E402
from adplan.agent import AgentConfig, Planner, calculate  # noqa: E402
from adplan.backends import OpenAICompatBackend, default_model, resolve_provider  # noqa: E402
from adplan.data import Store  # noqa: E402
from adplan.engine import Directives, allocate, build_cells  # noqa: E402
from adplan.evidence import build_pack, render_pack  # noqa: E402
from adplan.terms import requested_deliverables  # noqa: E402
from adplan.verify import OUTPUT_COLUMNS, assemble, resolve_source  # noqa: E402
from sample_check import compare, engine_row  # noqa: E402


@pytest.fixture(scope="module")
def store() -> Store:
    return Store()


def booking(store, case_id, directives=None):
    req = store.requests[case_id]
    dv = Directives.from_dict(directives)
    return {(a["ad_variant_id"], a["allocation_usd"]) for a in allocate(req, build_cells(store, req, dv), dv)}


def test_engine_reproduces_every_worked_sample(store):
    with open(store.dataset / "sample_output.csv", encoding="utf-8", newline="") as fh:
        expected = {r["case_id"]: r for r in csv.DictReader(fh)}
    assert len(expected) == 37
    wrong = {cid: compare(exp, engine_row(store, cid)) for cid, exp in expected.items()}
    assert not {cid: d for cid, d in wrong.items() if d}


def test_dashboard_export_does_not_replace_signed_count(store):
    # case_164: signed 23 before the cutoff, a dashboard export of 27 on the cutoff day, signed 13 after it.
    req = store.requests["case_164"]
    cell = next(c for c in build_cells(store, req) if c["ad_id"] == "ad_01")
    assert cell["qualifying_outcomes"] == 23
    assert booking(store, "case_164") == {("ad_01", 120)}


def test_limit_in_force_is_latest_effective_at_cutoff(store):
    # case_62: the current limit closes ad_135, so ad_136 takes the booking.
    assert booking(store, "case_62") == {("ad_136", 62)}


def test_zero_outcomes_give_no_usable_cost(store):
    assert booking(store, "case_55") == {("ad_47", 60)}


def test_directives_change_the_booking(store):
    assert booking(store, "case_43", {"min_confirmed_outcomes": 9}) == {("ad_41", 160)}
    shared = {"shared_caps": [{"ad_ids": ["ad_135", "ad_136"], "cap_usd": 110, "reason": "shared cap"}]}
    assert booking(store, "case_82", shared) == {("ad_135", 72), ("ad_136", 38)}


def test_net_value_terms_rank_the_cells(store):
    # case_36: the question gives $22 per unit for ad_09 and $25 for ad_11, already net of incentives.
    req = store.requests["case_36"]
    terms = {"unit_values": {"ad_09": 22, "ad_11": 25}, "subtract_incentive": False}
    values = {c["ad_id"]: c["primary"]["value"] for c in build_cells(store, req, Directives.from_dict(terms))}
    assert values["ad_09"] == pytest.approx(4819.36) and values["ad_11"] == pytest.approx(4259.36)
    assert booking(store, "case_36", terms) == {("ad_09", 125)}
    # A higher unit value for ad_11 must flip the booking, so the ranking is really compared.
    assert booking(store, "case_36", {"unit_values": {"ad_09": 22, "ad_11": 99}, "subtract_incentive": False}) == {("ad_11", 125)}


# ---- families verified correct in the review; frozen so engine changes cannot regress them ----


def test_limit_states_at_the_cutoff_are_frozen(store):
    counts: dict[str, int] = {}
    for req in store.scored:
        for c in build_cells(store, req):
            for lim in c["limits"]:
                counts[lim["state"]] = counts.get(lim["state"], 0) + 1
    assert counts == {"current": 414, "future": 68, "superseded": 184}


def test_minimum_confirmed_outcomes_rule_matches_the_baseline(store):
    # The 40 "at least N confirmed" questions: the default rules already book what the directive books.
    cases = [(r.case_id, int(m.group(1))) for r in store.scored if (m := re.search(r"at least (\d+) confirmed", r.question, re.I))]
    assert len(cases) == 40
    differ = [cid for cid, n in cases if booking(store, cid) != booking(store, cid, {"min_confirmed_outcomes": n})]
    assert not differ


def test_rounding_matches_the_samples():
    from adplan.metrics import clean
    assert clean(82 / 16) == 5.12          # dataset/sample_output.csv, case_02
    assert clean(110.0) == 110 and isinstance(clean(110.0), int)


def test_pending_audit_defers_the_ad(store):
    # case_189: ad_140's audit is pending at the cutoff, so it is deferred and the settled ad_139 takes the budget.
    cells = {c["ad_id"]: c for c in build_cells(store, store.requests["case_189"]) if c["scope_id"] == "scope_415"}
    assert not cells["ad_140"]["fundable"] and "secondary pending" in cells["ad_140"]["blockers"]
    assert cells["ad_139"]["fundable"]
    assert booking(store, "case_189") == {("ad_139", 130)}


def test_no_record_after_the_cutoff_is_citable(store):
    checked = {"outcome": 0, "secondary": 0, "segment": 0, "limit": 0, "comparison": 0}
    for req in store.scored:
        deliveries = store.case_deliveries(req.case_id)
        for d in deliveries:
            did = d["delivery_id"]
            for kind, rows, key in (("outcome", store.outcomes_by_delivery.get(did, []), "report_id"),
                                    ("secondary", store.secondary_by_delivery.get(did, []), "report_id"),
                                    ("segment", store.segments_by_delivery.get(did, []), "segment_report_id")):
                for r in rows:
                    ok, why = resolve_source(store, req, r[key])
                    assert ok == (r["reported_on"] <= req.as_of), (req.case_id, r[key], why)
                    checked[kind] += 1
        for scope in store.case_scopes(req.case_id):
            for lim in store.limits_by_scope.get(scope["scope_id"], []):
                ok, why = resolve_source(store, req, lim["limit_id"])
                assert ok == (lim["reported_on"] <= req.as_of), (req.case_id, lim["limit_id"], why)
                checked["limit"] += 1
        ids = {d["delivery_id"] for d in deliveries}
        for cid in {a["comparison_id"] for did in ids for a in store.ab_by_delivery.get(did, [])}:
            rows = [r for r in store.ab_by_comparison[cid] if r["delivery_id"] in ids]
            ok, why = resolve_source(store, req, cid)
            assert ok == any(r["reported_on"] <= req.as_of for r in rows), (req.case_id, cid, why)
            checked["comparison"] += 1
        for cmp_ in build_pack(store, req)["comparisons"]:
            assert resolve_source(store, req, cmp_["comparison_id"])[0], (req.case_id, cmp_["comparison_id"])
    assert checked["outcome"] > 500 and all(checked.values()), checked


def test_prompt_never_contains_a_record_from_after_the_cutoff(store):
    late: dict[str, str] = {}
    for table, key in ((store.outcomes_by_delivery, "report_id"), (store.secondary_by_delivery, "report_id"),
                       (store.segments_by_delivery, "segment_report_id"), (store.limits_by_scope, "limit_id")):
        for rows in table.values():
            for r in rows:
                late[r[key]] = r["reported_on"]
    leaks = []
    for req in store.scored + store.samples:
        text = render_pack(build_pack(store, req))
        for rid in set(re.findall(r"(?:outcome-report|secondary-report|video-segment|ad-limit)_\d+", text)):
            if late.get(rid, "") > req.as_of:
                leaks.append((req.case_id, rid))
    assert not leaks


def test_verifier_rejects_bad_bookings(store):
    req = store.requests["case_01"]
    good = offline.submission(store, req)
    assert assemble(store, req, good)["problems"] == []

    over = json.loads(json.dumps(good))
    over["allocations"][0]["allocation_usd"] = req.budget_usd + 500
    problems = " ".join(assemble(store, req, over)["problems"])
    assert "cap" in problems and "budget" in problems

    cells = build_cells(store, req)
    blocked = next(c for c in cells if c["scope"]["eligible"] == 1 and not c["fundable"])
    unproven = json.loads(json.dumps(good))
    unproven["allocations"] = [{"ad_variant_id": blocked["ad_id"], "scope_id": blocked["scope_id"], "allocation_usd": 1}]
    assert any("not fundable" in p for p in assemble(store, req, unproven)["problems"])

    cited = json.loads(json.dumps(good))
    cited["extra_evidence"] = [{"source_id": "outcome-report_999999", "detail": "made up"}]
    assert any("evidence reference rejected" in p for p in assemble(store, req, cited)["problems"])


def test_offline_rows_meet_the_output_contract(store):
    for req in store.scored:
        result = assemble(store, req, offline.submission(store, req))
        assert result["problems"] == [], req.case_id
        row = result["row"]
        assert list(row) == OUTPUT_COLUMNS
        for column, value in row.items():
            assert "\n" not in value
            if column.endswith("_json"):
                parsed = json.loads(value)
                assert isinstance(parsed, list) and all(isinstance(v, dict) for v in parsed)
        spent = sum(a["allocation_usd"] for a in json.loads(row["allocations_json"]))
        assert abs(float(row["unallocated_budget_usd"]) - (req.budget_usd - spent)) < 0.005
        assert spent <= req.budget_usd + 0.005


def test_calculate_is_exact_and_safe():
    assert calculate("floor(150 / 1453.08 * 108)") == 11
    assert calculate("280 * 22 - 1,340.64") == pytest.approx(4819.36)
    for bad in ("__import__('os')", "a + 1", "open('x')", "2 ** 9999"):
        with pytest.raises((ValueError, SyntaxError)):
            calculate(bad)


class FakeClient:
    """Stands in for the Anthropic client: replays scripted responses and records requests."""

    def __init__(self, script):
        self.script = list(script)
        self.requests = []
        self.messages = SimpleNamespace(create=self._create)
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.requests.append(kwargs)
        blocks = self.script.pop(0)
        return SimpleNamespace(
            content=blocks, model="fake-model",
            stop_reason="tool_use" if any(b.type == "tool_use" for b in blocks) else "end_turn",
            usage=SimpleNamespace(input_tokens=100, output_tokens=20, cache_creation_input_tokens=0, cache_read_input_tokens=0))


def tool_use(name, args, n):
    return SimpleNamespace(type="tool_use", name=name, input=args, id=f"toolu_{n}")


def complete_plan(store, case_id):
    """The offline plan, plus what the agent's soft check asks for when the question requests a test: one proposed
    comparison and a creative recommendation for the ad under test, with a reference and its source. A scripted
    client that submits this is accepted at once."""
    req = store.requests[case_id]
    plan = offline.submission(store, req)
    if requested_deliverables(req)["test"]:
        ad = plan["allocations"][0]["ad_variant_id"] if plan["allocations"] else store.ads_by_campaign[req.campaign_id][0]["ad_id"]
        plan["comparisons"] = plan["comparisons"] + [{
            "status": "proposed", "comparison_id": None, "arms": ["current opening", "new opening"], "varied": [f"opening of {ad}"],
            "held_fixed": ["audience", "placement", "offer"],
            "decision_rule": "Switch if the new opening lowers the cost per outcome and keeps the secondary metric within its limit."}]
        plan["creative_recommendations"] = [{"ad_variant_id": ad, "element": "opening", "proposed_change": "Open on the product.",
                                             "reference": "00:00–00:01", "source_id": ad}]
    return plan


def test_agent_loop_retries_after_a_rejected_plan(store):
    req = store.requests["case_01"]
    good = complete_plan(store, "case_01")
    bad = json.loads(json.dumps(good))
    bad["allocations"][0]["allocation_usd"] = 9999
    client = FakeClient([
        [SimpleNamespace(type="text", text="Checking the numbers."), tool_use("calculate", {"expression": "72 / 12"}, 1)],
        [tool_use("submit_plan", bad, 2)],
        [tool_use("submit_plan", good, 3)],
    ])
    planner = Planner(store, AgentConfig(provider="anthropic", model="fake-model", refusal_fallbacks=False), client=client)
    trace = planner.run_case(req)

    assert trace["mode"] == "agent" and trace["stop"] == "submitted" and trace["problems"] == []
    tools = [(s["tool"], s["is_error"]) for s in trace["steps"] if s["type"] == "tool"]
    assert tools == [("calculate", False), ("submit_plan", True), ("submit_plan", False)]
    assert trace["usage"]["calls"] == 3 and trace["usage"]["input_tokens"] == 300
    assert json.loads(trace["row"]["allocations_json"]) == json.loads(assemble(store, req, good)["row"]["allocations_json"])
    # The evidence pack is in the first user message.
    first = client.requests[0]["messages"][0]["content"]
    assert req.question in first and "Evidence pack" in first


def test_agent_falls_back_to_baseline_when_no_plan_is_accepted(store):
    req = store.requests["case_01"]
    bad = offline.submission(store, req)
    bad["allocations"][0]["allocation_usd"] = 9999
    client = FakeClient([[tool_use("submit_plan", bad, n)] for n in range(3)])
    trace = Planner(store, AgentConfig(provider="anthropic", model="fake-model", refusal_fallbacks=False), client=client).run_case(req)
    assert trace["mode"] == "agent_fallback" and trace["fallback_reason"] == "submit_attempts_exhausted"
    assert trace["problems"] == [] and trace["rejected_problems"]


# ---- OpenAI-compatible backend (Adaption, OpenAI) ------------------------------


class FakeChatClient:
    """Stands in for an OpenAI-compatible client: replays scripted chat completions."""

    def __init__(self, script):
        self.script = list(script)
        self.requests = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.requests.append(json.loads(json.dumps(kwargs)))     # also proves the request is plain JSON
        text, calls = self.script.pop(0)
        message = SimpleNamespace(content=text, refusal=None, tool_calls=[
            SimpleNamespace(id=f"call_{len(self.requests)}_{i}", function=SimpleNamespace(name=name, arguments=arguments))
            for i, (name, arguments) in enumerate(calls)])
        usage = SimpleNamespace(prompt_tokens=1000, completion_tokens=50, prompt_tokens_details=SimpleNamespace(cached_tokens=400))
        return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="tool_calls" if calls else "stop")],
                               usage=usage, model="qwen3.5-397b")


def test_provider_defaults_to_adaption(monkeypatch):
    for name in ("ADPLAN_PROVIDER", "ADPLAN_MODEL", "ADAPTION_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    assert resolve_provider() == "adaption" and default_model("adaption") == "qwen3.5-397b"
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    assert resolve_provider() == "openai"
    monkeypatch.setenv("ADPLAN_PROVIDER", "anthropic")
    assert resolve_provider() == "anthropic"
    with pytest.raises(RuntimeError):
        OpenAICompatBackend("adaption")          # no key configured


def test_agent_loop_on_an_openai_compatible_endpoint(store):
    req = store.requests["case_71"]              # video ads: the creative comes back as frames
    good = complete_plan(store, "case_71")
    client = FakeChatClient([
        ("Looking at the creative.", [("inspect_creative", json.dumps({"ad_id": "ad_200", "start_s": 0.4, "end_s": 4.4, "frames": 2}))]),
        (None, [("submit_plan", '{"allocations": [')]),          # truncated arguments
        (None, [("submit_plan", json.dumps(good))]),
    ])
    planner = Planner(store, AgentConfig(provider="adaption", model="qwen3.5-397b"), client=client)
    trace = planner.run_case(req)

    assert trace["mode"] == "agent" and trace["stop"] == "submitted" and trace["provider"] == "adaption"
    assert [(s["tool"], s["is_error"]) for s in trace["steps"] if s["type"] == "tool"] == \
        [("inspect_creative", False), ("submit_plan", True), ("submit_plan", False)]
    # Cached prompt tokens are split out of the input count.
    assert trace["usage"]["input_tokens"] == 1800 and trace["usage"]["cache_read_input_tokens"] == 1200

    first, second = client.requests[0], client.requests[1]
    assert first["messages"][0]["role"] == "system" and first["tool_choice"] == "auto" and first["max_tokens"] == 16000
    assert {t["function"]["name"] for t in first["tools"]} == {"inspect_creative", "recompute_plan", "calculate", "submit_plan"}
    # The assistant turn is replayed as a tool call, its result as a tool message, and the frames as a user message after it.
    roles = [m["role"] for m in second["messages"]]
    assert roles == ["system", "user", "assistant", "tool", "user"]
    assert second["messages"][2]["tool_calls"][0]["function"]["name"] == "inspect_creative"
    assert second["messages"][3]["tool_call_id"] == second["messages"][2]["tool_calls"][0]["id"]
    images = [p for p in second["messages"][4]["content"] if p["type"] == "image_url"]
    # Video frames arrive as one labelled contact sheet.
    assert len(images) == 1 and images[0]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    # The rejected call comes back to the model as an error it can act on.
    assert client.requests[2]["messages"][-1]["content"].startswith("ERROR: The tool arguments were not valid JSON")


def test_image_cap_keeps_only_the_newest_images():
    backend = OpenAICompatBackend("adaption", client=object(), max_images=2)
    img = {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": "AAAA"}}
    messages = [{"role": "user", "content": "plan"}]
    for n in range(3):
        messages.append({"role": "assistant", "content": [SimpleNamespace(type="tool_use", id=f"t{n}", name="inspect_creative", input={})]})
        messages.append({"role": "user", "content": [{"type": "tool_result", "tool_use_id": f"t{n}", "content": [img, img]}]})
    chat = backend.to_chat("system", messages)
    kept = [p for m in chat if isinstance(m["content"], list) for p in m["content"] if p["type"] == "image_url"]
    assert len(kept) == 2
    last = chat[-1]["content"]
    assert [p["type"] for p in last].count("image_url") == 2      # the newest call keeps its images
