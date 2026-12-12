"""Run robustness: malformed tool arguments, odd API replies, rate limits, interrupted runs, --resume identity,
the frame cache and unreadable traces. No test here makes a network call."""
from __future__ import annotations

import csv
import importlib.util
import json
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import httpx2
import openai
import pytest

CODE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_DIR))

from adplan import agent as agent_mod, backends, creative, offline  # noqa: E402
from adplan.agent import AgentConfig, Planner  # noqa: E402
from adplan.backends import AnthropicBackend, EmptyReplyError, OpenAICompatBackend, rate_limit_wait  # noqa: E402
from adplan.data import Store  # noqa: E402
from adplan.engine import Directives  # noqa: E402
from adplan.evidence import build_pack  # noqa: E402
from adplan.verify import OUTPUT_COLUMNS, assemble  # noqa: E402
from test_adplan import FakeChatClient, FakeClient, complete_plan, tool_use  # noqa: E402


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


run_main = _load("adplan_run_main", CODE_DIR / "main.py")              # code/main.py
evaluator = _load("adplan_evaluator", CODE_DIR / "evaluation" / "main.py")

URL = "https://api.example.invalid/v1/chat/completions"
ANTHROPIC = AgentConfig(provider="anthropic", model="fake-model", refusal_fallbacks=False)
ADAPTION = AgentConfig(provider="adaption", model="qwen3.5-397b")
needs_ffmpeg = pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="ffmpeg/ffprobe not on PATH")


@pytest.fixture(scope="module")
def store() -> Store:
    return Store()


def good_plan(store, case_id="case_01") -> dict:
    return complete_plan(store, case_id)


def api_error(cls, status: int, message: str, headers: dict | None = None):
    response = httpx2.Response(status, request=httpx2.Request("POST", URL), headers=headers or {})
    return cls(message, response=response, body=None)


# ---- directives -----------------------------------------------------------------


def test_directives_take_json_strings_and_tolerant_scalars():
    dv = Directives.from_dict(json.dumps({
        "unit_values": {"ad_09": 22, "ad_11": "$25"}, "subtract_incentive": "false",
        "shared_caps": '[{"ad_ids": "ad_135, ad_136", "cap_usd": "110"}]', "exclude": ["ad_12"]}))
    assert dv.unit_values == {"ad_09": 22.0, "ad_11": 25.0} and dv.subtract_incentive is False
    assert dv.shared_caps == [{"ad_ids": ["ad_135", "ad_136"], "cap_usd": 110.0, "reason": ""}]
    assert dv.exclude == [{"ad_id": "ad_12", "scope_id": None, "reason": ""}]
    assert Directives.from_dict(None) == Directives() == Directives.from_dict({}) == Directives.from_dict("")
    assert Directives.from_dict({"subtract_incentive": None}).subtract_incentive is True
    # What a trace stores replays to the same directives.
    assert Directives.from_dict(dv.to_dict()) == dv


@pytest.mark.parametrize("raw, field", [
    ("none", "directives"),
    ([1, 2], "directives"),
    ({"unit_values": [{"ad_09": 22}]}, "unit_values"),
    ({"unit_values": {"ad_09": float("nan")}}, "unit_values"),
    ({"unit_values": {"ad_09": float("inf")}}, "unit_values"),
    ({"unit_values": {"ad_09": 1e300}}, "unit_values"),
    ({"report_overrides": ["delivery_1"]}, "report_overrides"),
    ({"report_overrides": {"delivery_1": ["outcome-report_1"]}}, "report_overrides"),
    ({"shared_caps": ["x"]}, "shared_caps"),
    ({"shared_caps": [{"ad_ids": ["ad_1"]}]}, "cap_usd"),
    ({"min_confirmed_outcomes": True}, "min_confirmed_outcomes"),
    ({"subtract_incentive": "maybe"}, "subtract_incentive"),
    ({"exclude": [{"reason": "fails the slot"}]}, "exclude"),
    ({"cap_overrides": [{"ad_id": "ad_1", "scope_id": "scope_1", "cap_usd": float("inf")}]}, "cap_overrides"),
])
def test_directives_name_the_bad_field(raw, field):
    with pytest.raises(ValueError, match=field):
        Directives.from_dict(raw)


# ---- assemble -------------------------------------------------------------------


def _set(path, value):
    def apply(plan):
        target = plan
        for key in path[:-1]:
            target = target[key]
        target[path[-1]] = value
    return apply


BAD_SUBMISSIONS = {
    "directives as a non-JSON string": _set(["directives"], "none"),
    "directives as a list": _set(["directives"], [1, 2]),
    "unit_values as a list": _set(["directives"], {"unit_values": [1, 2]}),
    "unit_values NaN": _set(["directives"], {"unit_values": {"ad_13": float("nan")}}),
    "report_overrides as a list": _set(["directives"], {"report_overrides": ["delivery_1"]}),
    "shared_caps of strings": _set(["directives"], {"shared_caps": ["x"]}),
    "allocation Infinity": _set(["allocations", 0, "allocation_usd"], float("inf")),
    "allocation NaN": _set(["allocations", 0, "allocation_usd"], float("nan")),
    "allocation as text": _set(["allocations", 0, "allocation_usd"], "seventy"),
    "allocation as a boolean": _set(["allocations", 0, "allocation_usd"], True),
    "allocations not JSON": _set(["allocations"], "ad_13 110"),
    "allocation entry a string": _set(["allocations"], ["ad_13"]),
    "extra_evidence of strings": _set(["extra_evidence"], ["ad_13"]),
    "extra_evidence detail None": _set(["extra_evidence"], [{"source_id": "ad_13", "detail": None}]),
    "extra_evidence source as a list": _set(["extra_evidence"], [{"source_id": ["ad_13", "ad_12"], "detail": "copy"}]),
    "rationale None": _set(["rationale"], None),
    "creative ad as a list": _set(["creative_recommendations"], [{"ad_variant_id": ["ad_13", "ad_12"], "element": "hook", "proposed_change": "x"}]),
    "creative source as a list": _set(["creative_recommendations"], [{"ad_variant_id": "ad_13", "element": "hook", "proposed_change": "x",
                                                                       "source_id": ["ad_13", "ad_12"]}]),
    "analyzed comparison id as a list": _set(["comparisons"], [{"status": "analyzed", "comparison_id": ["ab-test_01", "x"], "arms": ["a"],
                                                                "varied": ["v"], "held_fixed": ["h"], "finding": "f"}]),
    "test cost Infinity": _set(["comparisons"], [{"status": "proposed", "comparison_id": None, "arms": ["a", "b"], "varied": ["v"],
                                                  "held_fixed": ["h"], "decision_rule": "switch if", "estimated_cost_usd": float("inf")}]),
}


@pytest.mark.parametrize("name", sorted(BAD_SUBMISSIONS))
def test_assemble_reports_malformed_values_instead_of_raising(store, name):
    req = store.requests["case_01"]
    plan = good_plan(store)
    BAD_SUBMISSIONS[name](plan)
    result = assemble(store, req, plan)
    assert result["problems"], name
    row = result["row"]
    assert list(row) == OUTPUT_COLUMNS and row["rationale"] != "None"
    for column in OUTPUT_COLUMNS:
        if column.endswith("_json"):
            assert isinstance(json.loads(row[column]), list)
            assert "None" not in json.dumps(json.loads(row[column]))
    assert not any("ab-test" in p and "unhashable" in p for p in result["problems"])


def test_assemble_rejects_a_plan_that_is_not_an_object(store):
    assert assemble(store, store.requests["case_01"], ["ad_13"])["problems"]


def test_assemble_accepts_shapes_a_model_plausibly_sends(store):
    req = store.requests["case_01"]
    plan = good_plan(store)
    plan["extra_evidence"] = {"source_id": "ad_13", "detail": "The copy names the free trial."}   # one object, not a list
    plan["allocations"] = json.dumps(plan["allocations"])                                       # the list as a JSON string
    plan["creative_recommendations"] = [{"ad_variant_id": ["ad_13"], "element": "hook", "proposed_change": "Open on the product.",
                                         "source_id": "ad_13"}]
    result = assemble(store, req, plan)
    assert result["problems"] == []
    assert {"source_id": "ad_13", "detail": "The copy names the free trial."} in json.loads(result["row"]["evidence_refs_json"])
    assert json.loads(result["row"]["creative_recommendations_json"])[0]["ad_variant_id"] == "ad_13"
    assert result["row"]["allocations_json"] == assemble(store, req, good_plan(store))["row"]["allocations_json"]

    # Directives sent as a JSON string still bind: case_82's shared cap.
    req82 = store.requests["case_82"]
    shared = {"shared_caps": [{"ad_ids": ["ad_135", "ad_136"], "cap_usd": 110, "reason": "shared cap in the question"}]}
    plan82 = good_plan(store, "case_82")
    plan82["directives"] = json.dumps(shared)
    plan82["allocations"] = [{"ad_variant_id": a["ad_variant_id"], "scope_id": a["scope"]["scope_id"], "allocation_usd": a["allocation_usd"]}
                             for a in build_pack(store, req82, Directives.from_dict(shared))["baseline"]["allocations"]]
    assert assemble(store, req82, plan82)["problems"] == []
    over = json.loads(json.dumps(plan82))
    over["allocations"][1]["allocation_usd"] = 53
    assert any("share a cap" in p for p in assemble(store, req82, over)["problems"])


# ---- the agent loop ---------------------------------------------------------------


def test_malformed_tool_arguments_never_end_a_case(store):
    req = store.requests["case_71"]
    good = good_plan(store, "case_71")
    client = FakeClient([
        [tool_use("recompute_plan", {"directives": '{"min_confirmed_outcomes": 1}'}, 1),          # a JSON string: accepted
         tool_use("recompute_plan", {"directives": {"unit_values": [1, 2]}}, 2),                  # wrong type: an error to fix
         tool_use("inspect_creative", {"ad_id": "ad_200", "start_s": "0:00.4", "end_s": "00:04.4", "frames": "2"}, 3),
         tool_use("inspect_creative", {"ad_id": "ad_200", "frames": "six"}, 4)],
        [tool_use("submit_plan", {**good, "extra_evidence": ["ad_200"]}, 5)],
        [tool_use("submit_plan", {**good, "directives": "none"}, 6)],
        [tool_use("submit_plan", good, 7)],
    ])
    trace = Planner(store, AgentConfig(provider="anthropic", model="fake-model", refusal_fallbacks=False, max_submit_attempts=3),
                    client=client).run_case(req)
    assert trace["mode"] == "agent" and trace["stop"] == "submitted"
    steps = [(s["tool"], s["is_error"]) for s in trace["steps"] if s["type"] == "tool"]
    assert steps == [("recompute_plan", False), ("recompute_plan", True), ("inspect_creative", False), ("inspect_creative", True),
                     ("submit_plan", True), ("submit_plan", True), ("submit_plan", False)]
    inspected = next(s for s in trace["steps"] if s.get("tool") == "inspect_creative")
    assert len(inspected["result"]["frames"]) == 2 if shutil.which("ffmpeg") else True


def test_an_exception_inside_a_tool_becomes_a_tool_error(store, monkeypatch):
    req = store.requests["case_01"]
    good = good_plan(store)
    calls = {"n": 0}
    real = agent_mod.assemble

    def flaky(store_, req_, submission, **options):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("boom")
        return real(store_, req_, submission, **options)

    monkeypatch.setattr(agent_mod, "assemble", flaky)
    trace = Planner(store, ANTHROPIC, client=FakeClient([[tool_use("submit_plan", good, 1)], [tool_use("submit_plan", good, 2)]])).run_case(req)
    assert trace["stop"] == "submitted"
    failed = [s for s in trace["steps"] if s["type"] == "tool"][0]
    assert failed["is_error"] and failed["result"]["error"].startswith("RuntimeError: boom")

    # The error counts as a submit attempt, so the loop stays bounded.
    calls["n"] = 0
    one_try = AgentConfig(provider="anthropic", model="fake-model", refusal_fallbacks=False, max_submit_attempts=1)
    trace = Planner(store, one_try, client=FakeClient([[tool_use("submit_plan", good, 1)]])).run_case(req)
    assert trace["mode"] == "agent_fallback" and trace["fallback_reason"] == "submit_attempts_exhausted"


def test_an_unexpected_reply_falls_back_and_keeps_the_paid_usage(store):
    class BrokenClient(FakeClient):
        def _create(self, **kwargs):
            self.requests.append(kwargs)
            return SimpleNamespace(model="fake-model", stop_reason="end_turn",       # no content attribute at all
                                   usage=SimpleNamespace(input_tokens=100, output_tokens=20))

    trace = Planner(store, ANTHROPIC, client=BrokenClient([])).run_case(store.requests["case_01"])
    assert trace["mode"] == "agent_fallback" and trace["stop"] == "internal_error: AttributeError"
    assert trace["usage"]["calls"] == 1 and trace["row"]["allocations_json"]
    assert any(s["type"] == "error" and "traceback" in s for s in trace["steps"])


class EmptyChoiceClient(FakeChatClient):
    def _create(self, **kwargs):
        self.requests.append(kwargs)
        return SimpleNamespace(choices=[], usage=None, model="qwen3.5-397b")


def test_empty_choices_fall_back_for_that_case(store):
    trace = Planner(store, ADAPTION, client=EmptyChoiceClient([])).run_case(store.requests["case_01"])
    assert trace["mode"] == "agent_fallback" and trace["stop"] == "api_error: EmptyReplyError"
    _, soft = backends.error_classes()
    assert issubclass(EmptyReplyError, soft)


# ---- OpenAI-compatible backend: rate limits and request parameters ---------------


class RateLimitedClient(FakeChatClient):
    """Answers 429 `failures` times, then replays the script."""

    def __init__(self, script, failures, message="Error code: 429 - Inference rate limit reached for this user; retry after 60 seconds",
                 headers=None):
        super().__init__(script)
        self.failures, self.message, self.headers, self.calls = failures, message, headers, 0

    def _create(self, **kwargs):
        self.calls += 1
        if self.calls <= self.failures:
            raise api_error(openai.RateLimitError, 429, self.message, self.headers)
        return super()._create(**kwargs)


@pytest.fixture
def sleeps(monkeypatch):
    waited: list[float] = []
    monkeypatch.setattr(backends.time, "sleep", waited.append)
    return waited


def test_rate_limit_waits_as_asked_then_succeeds(store, sleeps, capsys):
    req = store.requests["case_01"]
    client = RateLimitedClient([(None, [("submit_plan", json.dumps(good_plan(store)))])], failures=2)
    trace = Planner(store, ADAPTION, client=client).run_case(req)

    assert trace["mode"] == "agent" and trace["stop"] == "submitted"
    assert client.calls == 3 and len(sleeps) == 2
    assert all(60 <= s <= 75 for s in sleeps)                 # "retry after 60 seconds" plus up to 15 s of jitter
    model_step = next(s for s in trace["steps"] if s["type"] == "model")
    assert model_step["usage"]["rate_limit_retries"] == 2 and trace["usage"]["rate_limit_retries"] == 2
    assert capsys.readouterr().out == ""                      # nothing printed per retry


def test_rate_limit_gives_up_after_twelve_retries(sleeps):
    backend = OpenAICompatBackend("adaption", client=RateLimitedClient([], failures=10**6))
    with pytest.raises(openai.RateLimitError) as info:
        backend.create(system="s", tools=[], messages=[{"role": "user", "content": "hi"}], model="m", max_tokens=10, effort=None)
    assert len(sleeps) == 12 and info.value.rate_limit_retries == 12


def test_rate_limit_from_an_exhausted_quota_is_not_retried(sleeps):
    client = RateLimitedClient([], failures=10**6, message="Error code: 429 - You exceeded your current quota (insufficient_quota)")
    backend = OpenAICompatBackend("adaption", client=client)
    with pytest.raises(openai.RateLimitError):
        backend.create(system="s", tools=[], messages=[{"role": "user", "content": "hi"}], model="m", max_tokens=10, effort=None)
    assert sleeps == [] and client.calls == 1


@pytest.mark.parametrize("message, headers, expected", [
    ("Inference rate limit reached for this user; retry after 60 seconds", {}, 60),
    ("Inference rate limit reached for this user; retry after 60 seconds", {"retry-after": "7"}, 60),
    ("Too many requests", {"retry-after": "90"}, 90),
    ("Too many requests", {"retry-after-ms": "1500"}, 1.5),
    ("Please retry after 2 minutes", {}, 120),
    ("Too many requests", {}, backends.RATE_LIMIT_DEFAULT_WAIT_S),
    ("retry after 99999 seconds", {}, backends.RATE_LIMIT_MAX_WAIT_S),
])
def test_rate_limit_wait_reads_the_message_and_headers(message, headers, expected):
    assert rate_limit_wait(api_error(openai.RateLimitError, 429, message, headers)) == pytest.approx(expected)


def test_the_sdk_leaves_429_to_the_backend(monkeypatch):
    monkeypatch.setenv("ADAPTION_API_KEY", "test-key")
    client = OpenAICompatBackend("adaption").client
    request = httpx2.Request("POST", URL)
    assert client._should_retry(httpx2.Response(429, request=request)) is False
    assert client._should_retry(httpx2.Response(503, request=request)) is True
    assert client.max_retries == 5


class BadRequestClient(FakeChatClient):
    def __init__(self, script, message, failures=1):
        super().__init__(script)
        self.message, self.failures, self.calls, self.sent = message, failures, 0, []

    def _create(self, **kwargs):
        self.calls += 1
        self.sent.append(sorted(k for k in kwargs if k.startswith("max_")))
        if self.calls <= self.failures:
            raise api_error(openai.BadRequestError, 400, self.message)
        return super()._create(**kwargs)


def test_context_length_error_is_not_mistaken_for_an_unsupported_parameter():
    message = ("Error code: 400 - 'max_tokens' or 'max_completion_tokens' is too large: 16000. "
               "This model's maximum context length is 32768 tokens and your request has 20000 input tokens.")
    client = BadRequestClient([], message, failures=10)
    backend = OpenAICompatBackend("adaption", client=client)
    with pytest.raises(openai.BadRequestError):
        backend.create(system="s", tools=[], messages=[{"role": "user", "content": "hi"}], model="m", max_tokens=16000, effort=None)
    assert client.calls == 1 and backend._max_param == "max_tokens"
    _, soft = backends.error_classes()
    assert issubclass(openai.BadRequestError, soft)          # so the case falls back instead of stopping the run


def test_an_unsupported_token_parameter_is_renamed_once():
    message = "Error code: 400 - Unsupported parameter: 'max_tokens' is not supported with this model. Use 'max_completion_tokens' instead."
    client = BadRequestClient([("done", [])], message, failures=1)
    backend = OpenAICompatBackend("adaption", client=client)
    reply = backend.create(system="s", tools=[], messages=[{"role": "user", "content": "hi"}], model="m", max_tokens=100, effort=None)
    assert reply.content[0].text == "done"
    assert client.sent == [["max_tokens"], ["max_completion_tokens"]] and backend._max_param == "max_completion_tokens"


def test_reasoning_effort_is_opt_in_on_adaption(monkeypatch):
    monkeypatch.delenv("ADPLAN_EFFORT", raising=False)
    assert backends.default_effort("adaption") is None
    assert backends.default_effort("openai") == backends.default_effort("anthropic") == "medium"
    assert AgentConfig(provider="adaption", model="m").effort is None
    assert AgentConfig(provider="anthropic", model="m").effort == "medium"
    monkeypatch.setenv("ADPLAN_EFFORT", "Low")
    assert backends.default_effort("adaption") == backends.default_effort("anthropic") == "low"
    config = AgentConfig(provider="adaption", model="m")
    assert config.effort == "low"
    assert AgentConfig(provider="adaption", model="m", effort=None).effort is None


@pytest.mark.parametrize("effort, sent", [(None, None), ("low", "low")])
def test_adaption_sends_reasoning_effort_only_when_one_is_given(effort, sent):
    client = FakeChatClient([("done", [])])
    backend = OpenAICompatBackend("adaption", client=client)
    backend.create(system="s", tools=[], messages=[{"role": "user", "content": "hi"}], model="m", max_tokens=10, effort=effort)
    assert client.requests[0].get("reasoning_effort") == sent


def test_the_run_records_the_effort_it_requests(store, monkeypatch):
    monkeypatch.delenv("ADPLAN_EFFORT", raising=False)
    client = FakeChatClient([(None, [("submit_plan", json.dumps(good_plan(store)))])])
    planner = Planner(store, AgentConfig(provider="adaption", model="qwen3.5-397b"), client=client)
    trace = planner.run_case(store.requests["case_01"])
    assert trace["effort"] is None and planner.run_identity()["effort"] is None
    assert "reasoning_effort" not in client.requests[0]
    monkeypatch.setenv("ADPLAN_EFFORT", "low")
    client = FakeChatClient([(None, [("submit_plan", json.dumps(good_plan(store)))])])
    trace = Planner(store, AgentConfig(provider="adaption", model="qwen3.5-397b"), client=client).run_case(store.requests["case_01"])
    assert trace["effort"] == "low" and client.requests[0]["reasoning_effort"] == "low"
    assert run_main.resume_status(trace, False, {**planner.run_identity(), "effort": None}) == "mismatch"


class EffortRejectingClient(FakeChatClient):
    def __init__(self, script):
        super().__init__(script)
        self.calls = 0

    def _create(self, **kwargs):
        self.calls += 1
        if "reasoning_effort" in kwargs:
            raise api_error(openai.BadRequestError, 400, "Error code: 400 - Unrecognized request argument: reasoning_effort")
        return super()._create(**kwargs)


def test_a_refused_effort_stops_an_adaption_run_but_is_dropped_on_openai():
    backend = OpenAICompatBackend("adaption", client=EffortRejectingClient([]))
    with pytest.raises(backends.EffortRejectedError, match="ADPLAN_EFFORT"):
        backend.create(system="s", tools=[], messages=[{"role": "user", "content": "hi"}], model="m", max_tokens=10, effort="low")
    fatal, _ = backends.error_classes()
    assert issubclass(backends.EffortRejectedError, fatal)        # main.py stops instead of falling back per case

    client = EffortRejectingClient([("done", [])])
    backend = OpenAICompatBackend("openai", client=client)
    reply = backend.create(system="s", tools=[], messages=[{"role": "user", "content": "hi"}], model="m", max_tokens=10, effort="low")
    assert reply.content[0].text == "done" and client.calls == 2 and backend._send_effort is False


def test_reasoning_tokens_are_recorded_apart_from_output_tokens():
    class Client(FakeChatClient):
        def _create(self, **kwargs):
            resp = super()._create(**kwargs)
            resp.usage.completion_tokens_details = SimpleNamespace(reasoning_tokens=30)
            return resp

    reply = OpenAICompatBackend("adaption", client=Client([("done", [])])).create(
        system="s", tools=[], messages=[{"role": "user", "content": "hi"}], model="m", max_tokens=10, effort=None)
    used = agent_mod.Usage().add("m", reply.usage)
    assert used["reasoning_tokens"] == 30 and used["output_tokens"] == 50
    plain = OpenAICompatBackend("adaption", client=FakeChatClient([("done", [])])).create(
        system="s", tools=[], messages=[{"role": "user", "content": "hi"}], model="m", max_tokens=10, effort=None)
    assert "reasoning_tokens" not in agent_mod.Usage().add("m", plain.usage)


class ReasoningChatClient(FakeChatClient):
    def __init__(self, script, reasoning):
        super().__init__(script)
        self.reasoning = reasoning

    def _create(self, **kwargs):
        resp = super()._create(**kwargs)
        message = resp.choices[0].message
        message.reasoning_content = self.reasoning
        message.model_extra = {"reasoning_content": self.reasoning}
        return resp


def test_reasoning_is_traced_but_never_sent_back(store):
    req = store.requests["case_01"]
    reasoning = "I compared ad_13 and ad_12 on cost per outcome. " + "x" * 5000
    client = ReasoningChatClient([(None, [("calculate", json.dumps({"expression": "110 + 55"}))]),
                                  (None, [("submit_plan", json.dumps(good_plan(store)))])], reasoning)
    trace = Planner(store, ADAPTION, client=client).run_case(req)
    assert trace["stop"] == "submitted" and trace["reply_fields"] == ["reasoning_content"]
    model_steps = [s for s in trace["steps"] if s["type"] == "model"]
    assert model_steps[0]["reasoning"].startswith("I compared ad_13") and len(model_steps[0]["reasoning"]) == agent_mod.REASONING_CHARS
    assert model_steps[0]["text"] == ""
    assert "I compared ad_13" not in json.dumps(client.requests[1]["messages"])


# ---- Anthropic backend -----------------------------------------------------------


def test_anthropic_backend_retries_more_and_caches_the_conversation(store, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    assert AnthropicBackend(refusal_fallbacks=False).client.max_retries == 6

    thinking = SimpleNamespace(type="thinking", thinking="ad_13 is cheaper per outcome.", signature="sig")
    client = FakeClient([[thinking, tool_use("submit_plan", good_plan(store), 1)]])
    trace = Planner(store, ANTHROPIC, client=client).run_case(store.requests["case_01"])
    sent = client.requests[0]
    assert sent["cache_control"] == {"type": "ephemeral"} and sent["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert trace["stop"] == "submitted"
    assert next(s for s in trace["steps"] if s["type"] == "model")["reasoning"] == "ad_13 is cheaper per outcome."


# ---- main.py: pool, fallback, resume, usage, files ----------------------------------


@pytest.mark.parametrize("stop", [KeyboardInterrupt, RuntimeError])
def test_stopping_the_run_cancels_queued_cases(stop):
    ran, lock = [], threading.Lock()

    def work(i):
        time.sleep(0.02)
        with lock:
            ran.append(i)
        return i

    def on_result(item, fut):
        fut.result()
        raise stop("stop")

    with pytest.raises(stop):
        run_main.run_pool(range(200), work, 8, on_result)
    assert len(ran) < 50, len(ran)


def test_last_resort_fallback_books_the_baseline_or_records_a_failure(store, monkeypatch):
    req = store.requests["case_01"]
    identity = {"provider": "adaption", "model": "qwen3.5-397b", "effort": "medium", "prompt_fingerprint": "abc"}
    trace = run_main.fallback_trace(agent_mod, store, req, ValueError("odd"), "Traceback ...", identity)
    assert trace["mode"] == "agent_fallback" and trace["fallback_reason"] == "internal_error: ValueError"
    assert trace["row"]["allocations_json"] and trace["model"] == "qwen3.5-397b" and trace["traceback"]

    def broken(*args, **kwargs):
        raise OSError("dataset unreadable")

    monkeypatch.setattr(agent_mod, "offline_case", broken)
    failed = run_main.fallback_trace(agent_mod, store, req, ValueError("odd"), "Traceback ...", identity)
    assert failed["mode"] == "failed" and failed["row"] is None and "ValueError" in failed["error"]
    assert run_main.fallback_trace(agent_mod, store, req, ValueError("odd"), "tb", None)["mode"] == "failed"


def test_tracebacks_in_traces_carry_no_local_paths():
    try:
        json.loads("{")                       # raises inside the standard library, under the Python install
    except ValueError:
        tb = agent_mod.short_traceback(4000)
    assert "JSONDecodeError" in tb and "<repo>" in tb
    for local in (str(Path.home()), str(CODE_DIR), sys.base_prefix):
        assert local not in tb, local


def test_resume_reuses_only_traces_from_the_same_run_identity(store):
    planner = Planner(store, ANTHROPIC, client=FakeClient([[tool_use("submit_plan", good_plan(store), 1)]]))
    identity = planner.run_identity()
    trace = planner.run_case(store.requests["case_01"])
    assert trace["prompt_fingerprint"] == identity["prompt_fingerprint"] == agent_mod.prompt_fingerprint(16000)
    assert run_main.resume_status(trace, False, identity) == "reuse"
    assert run_main.resume_status({**trace, "provider": "adaption", "model": "qwen3.5-397b"}, False, identity) == "mismatch"
    assert run_main.resume_status({**trace, "effort": "high"}, False, identity) == "mismatch"
    assert run_main.resume_status({**trace, "prompt_fingerprint": "0123456789abcdef"}, False, identity) == "mismatch"
    older = {k: v for k, v in trace.items() if k != "prompt_fingerprint"}          # written before fingerprints existed
    assert run_main.resume_status(older, False, identity) == "mismatch"
    assert run_main.resume_status({**trace, "mode": "agent_fallback"}, False, identity) == "rerun"
    assert run_main.resume_status({**trace, "row": None}, False, identity) == "rerun"
    assert run_main.resume_status(None, False, identity) == "rerun"
    offline_trace = agent_mod.offline_case(store, store.requests["case_01"])
    assert run_main.resume_status(offline_trace, True, None) == "reuse"
    assert run_main.resume_status(trace, True, None) == "rerun"
    assert agent_mod.prompt_fingerprint(8000) != identity["prompt_fingerprint"]


def test_usage_of_a_replaced_attempt_is_still_counted(store):
    step = {"type": "model", "served_by": "qwen3.5-397b",
            "usage": {"calls": 1, "input_tokens": 6507, "output_tokens": 8654, "cache_creation_input_tokens": 0,
                      "cache_read_input_tokens": 0, "rate_limit_retries": 1}}
    old = {"case_id": "case_52", "mode": "agent_fallback", "provider": "adaption", "model": "qwen3.5-397b", "steps": [step, step]}
    attempts = run_main.attempts_from(old)
    assert len(attempts) == 1 and attempts[0]["usage"]["input_tokens"] == 13014 and attempts[0]["usage"]["calls"] == 2
    new = {"case_id": "case_52", "mode": "agent", "provider": "adaption", "model": "qwen3.5-397b", "steps": [step],
           "previous_attempts": attempts}
    usage = run_main.summarize_usage([new])
    assert usage["by_model"]["qwen3.5-397b"]["calls"] == 3 and usage["by_model"]["qwen3.5-397b"]["input_tokens"] == 3 * 6507
    assert usage["by_model"]["qwen3.5-397b"]["rate_limit_retries"] == 3 and usage["previous_attempts"] == 1
    report = evaluator.usage_from_traces({"case_52": new})
    assert report[("adaption", "qwen3.5-397b")]["calls"] == 3
    # A second rerun keeps both earlier attempts.
    assert len(run_main.attempts_from(new)) == 2


def test_traces_and_csv_are_written_whole(tmp_path):
    path = tmp_path / "case_01.json"
    path.write_text("stale", encoding="utf-8")
    run_main.atomic_write_text(path, json.dumps({"a": "é"}, ensure_ascii=False, indent=1))
    assert json.loads(path.read_text(encoding="utf-8")) == {"a": "é"}
    assert [p.name for p in tmp_path.iterdir()] == ["case_01.json"]          # no temporary file left behind

    out = tmp_path / "out.csv"
    run_main.write_csv(out, [{c: (f"{c}, with a comma" if c == "rationale" else "x") for c in OUTPUT_COLUMNS}])
    raw = out.read_bytes()
    assert b"\r\n" not in raw and raw.count(b"\n") == 2
    with open(out, encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        assert reader.fieldnames == OUTPUT_COLUMNS and next(reader)["rationale"] == "rationale, with a comma"


def test_case_runs_get_their_own_traces_directory():
    paths = lambda argv: run_main.default_paths(run_main.parse_args(argv))  # noqa: E731
    assert paths([])[0].name == "traces" and paths([])[1].name == "output.csv"
    assert paths(["--samples"])[0].name == "traces-dev" and paths(["--samples"])[1].name == "output.samples.csv"
    assert paths(["--cases", "case_01"])[0].name == "traces-cases" and paths(["--cases", "case_01"])[1].name == "output.dev.csv"
    assert paths(["--limit", "3"])[0].name == "traces-cases"
    assert run_main.parse_args([]).workers == 4


# ---- creative inspection ----------------------------------------------------------


def test_timestamps_and_frame_counts_are_parsed():
    assert creative.parse_seconds("0:04", "start_s") == 4.0
    assert creative.parse_seconds("00:03.250", "start_s") == 3.25
    assert creative.parse_seconds("1:00:02", "start_s") == 3602.0
    assert creative.parse_seconds("4.5s", "start_s") == 4.5 and creative.parse_seconds(" 7 ", "end_s") == 7.0
    assert creative.parse_seconds(4, "start_s") == 4.0 and creative.parse_seconds(None, "start_s") is None
    for bad in ("soon", "nan", True, 1e400, [4]):
        with pytest.raises(ValueError):
            creative.parse_seconds(bad, "start_s")
    assert creative.parse_frames(None) == creative.parse_frames(0) == creative.DEFAULT_FRAMES
    assert creative.parse_frames("3") == 3 and creative.parse_frames(4.0) == 4
    for bad in ("six", True, float("inf")):
        with pytest.raises(ValueError):
            creative.parse_frames(bad)


def test_inspect_returns_an_error_for_bad_arguments(store):
    blocks, summary = creative.inspect(store, "campaign_25", "ad_200", start_s="soon")
    assert "error" in summary and "start_s" in blocks[0]["text"]


@needs_ffmpeg
def test_inspect_accepts_clock_times(store):
    blocks, summary = creative.inspect(store, "campaign_25", "ad_200", start_s="0:00.4", end_s="00:04.4", frames="2")
    assert "error" not in summary and len(summary["frames"]) == 2
    assert sum(b["type"] == "image" for b in blocks) == 1


@needs_ffmpeg
def test_a_damaged_cached_frame_is_extracted_again(store, tmp_path, monkeypatch):
    monkeypatch.setattr(creative, "CACHE_DIR", tmp_path / "frames")
    video = store.media_paths("ad_200")[0]
    first = creative.frame_at(video, 1.0)
    cached = next((tmp_path / "frames").glob("*.jpg"))
    assert cached.read_bytes() == first
    for damage in (first[: len(first) // 2], b""):           # truncated by an interrupted write, or empty
        cached.write_bytes(damage)
        again = creative.frame_at(video, 1.0)
        assert again == first and creative._readable_jpeg(cached.read_bytes())
    assert not list((tmp_path / "frames").glob("*.tmp"))


def test_ffmpeg_timeouts_degrade_to_no_frame(store, tmp_path, monkeypatch):
    monkeypatch.setattr(creative, "CACHE_DIR", tmp_path / "frames")
    monkeypatch.setattr(creative.shutil, "which", lambda name: name)

    def hang(*args, **kwargs):
        raise subprocess.TimeoutExpired(args[0], kwargs.get("timeout"))

    monkeypatch.setattr(creative.subprocess, "run", hang)
    video = store.media_paths("ad_200")[0]
    assert creative.probe_duration(video) is None and creative.frame_at(video, 1.0) is None
    blocks, summary = creative.inspect(store, "campaign_25", "ad_200")
    assert "error" not in summary and any("could not read" in b.get("text", "") for b in blocks)


# ---- evaluator ----------------------------------------------------------------------


def test_evaluator_survives_an_unreadable_trace(store, tmp_path):
    cases = [store.requests["case_01"], store.requests["case_02"]]
    (tmp_path / "case_01.json").write_text('{"case_id": "case_01", "steps": [', encoding="utf-8")   # cut short
    traces, errors = evaluator.load_traces(cases, tmp_path)
    assert traces == {} and set(errors) == {"case_01"} and "JSONDecodeError" in errors["case_01"]
    row = assemble(store, cases[0], good_plan(store))["row"]
    result = evaluator.evaluate_case(store, cases[0], row, None, errors["case_01"])
    assert result["evidence"] == evaluator.REVIEW and any("trace unreadable" in r for r in result["reasons"])
