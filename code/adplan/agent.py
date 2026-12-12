"""The planning agent: one tool-using model loop per request.

The harness retrieves the evidence pack, the model reads it and may inspect
creatives, recompute the plan under request-specific directives, or do
arithmetic, and then submits a plan. The verifier rejects anything that
breaks eligibility, a cap, the budget or the cutoff, and the model fixes it.
"""
from __future__ import annotations

import ast
import hashlib
import json
import operator
import os
import sys
import threading
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path

from . import creative, offline
from .backends import default_effort, default_model, error_classes, make_backend, resolve_provider
from .data import REPO_ROOT, Request, Store
from .engine import Directives
from .evidence import (BOOKING_RULES, TERMS_HEADING, TEST_TERMS_HEADING, build_pack, checklist, render_cells, render_pack,
                       render_terms, render_test_terms, render_ties)
from .prompts import SYSTEM_PROMPT, user_prompt
from .verify import _as_id, assemble, dumps, salvaged_submission, soft_checks, test_budget_notes, validate_directives

DIRECTIVE_ERRORS = (KeyError, TypeError, ValueError, AttributeError, OverflowError)
REASONING_CHARS = 4000


def short_traceback(limit: int) -> str:
    """The traceback of the exception being handled, for a trace: its last `limit` characters, with the repo,
    the Python install and the home directory replaced by short labels, so traces shipped in code.zip carry
    no local paths."""
    text = traceback.format_exc()
    paths = [(str(REPO_ROOT), "<repo>"), (sys.prefix, "<venv>"), (sys.base_prefix, "<python>"), (str(Path.home()), "~")]
    for path, label in sorted(paths, key=lambda p: -len(p[0])):
        if path:
            text = text.replace(path, label)
    return text[-limit:]

@dataclass
class AgentConfig:
    provider: str = field(default_factory=resolve_provider)
    model: str = ""
    # "" = ADPLAN_EFFORT, else the provider's default (backends.default_effort): medium on OpenAI and Anthropic,
    # None (not sent) on Adaption. The trace records the effort actually requested.
    effort: str | None = ""
    max_tokens: int = 16000
    max_turns: int = 10
    max_submit_attempts: int = 3
    refusal_fallbacks: bool = field(default_factory=lambda: os.environ.get("ADPLAN_REFUSAL_FALLBACKS", "1") != "0")
    vision: bool = field(default_factory=lambda: os.environ.get("ADPLAN_VISION", "1") != "0")

    def __post_init__(self):
        if not self.model:
            self.model = default_model(self.provider)
        if self.effort == "":
            self.effort = default_effort(self.provider)


DIRECTIVES_SCHEMA = {
    "type": "object",
    "description": "Request-specific adjustments to the default rules. Omit any you do not need; send {} for none.",
    "additionalProperties": False,
    "properties": {
        "unit_values": {"type": "object", "description": "ad_id -> USD value per qualifying outcome, for net_value requests that give "
                                                         "per-ad terms: the figure the question or a limit in force states for that ad.",
                        "additionalProperties": {"type": "number"}},
        "subtract_incentive": {"type": "boolean", "description": "False when the stated unit values already reflect incentives or credits. Default true."},
        "min_confirmed_outcomes": {"type": "integer", "description": "Do not fund a cell with fewer confirmed qualifying outcomes than this."},
        "shared_caps": {"type": "array", "items": {"type": "object", "properties": {
            "ad_ids": {"type": "array", "items": {"type": "string"}}, "cap_usd": {"type": "number"}, "reason": {"type": "string"}},
            "required": ["ad_ids", "cap_usd"]}},
        "exclude": {"type": "array", "items": {"type": "object", "properties": {
            "ad_id": {"type": "string"}, "scope_id": {"type": "string", "description": "Omit to exclude the ad in every scope."},
            "reason": {"type": "string"}}, "required": ["ad_id", "reason"]}},
        "report_overrides": {"type": "object", "description": "delivery_id -> outcome report_id that governs that delivery.",
                             "additionalProperties": {"type": "string"}},
        "secondary_overrides": {
            "type": "object",
            "description": "delivery_id -> projected secondary counts for a delivery whose selected secondary report is still "
                           "pending, when the question fixes them (for example the worst case of a fixed audit cohort). "
                           "The cell is then judged on these counts with status projected. A settled report is never overridden.",
            "additionalProperties": {"type": "object", "properties": {
                "numerator": {"type": "integer"}, "denominator": {"type": "integer"}, "basis": {"type": "string"}},
                "required": ["numerator", "denominator", "basis"]}},
    },
}

TOOLS = [
    {
        "name": "inspect_creative",
        "description": "Look at an ad's creative. Returns the copy and CTA, the image, a labelled contact sheet of a carousel's "
                       "cards, or frames from the video with timestamps measured from the start of the original video. For a video, "
                       "pass start_s and end_s to look at the portion that actually played in a delivery (see that delivery's video "
                       "segments). Audio is not available.",
        "input_schema": {"type": "object", "properties": {
            "ad_id": {"type": "string"},
            "start_s": {"type": "number", "description": "Window start in seconds. Default 0."},
            "end_s": {"type": "number", "description": "Window end in seconds. Default: end of the video."},
            "frames": {"type": "integer", "description": "How many frames to sample in the window, 1 to 8. Default 6."},
            "cards": {"type": "array", "items": {"type": "integer"},
                      "description": "For an ad with several images (a carousel): up to 3 card numbers (1 = first) to see at full "
                                     "size. Without it, all cards come back as one labelled contact sheet."}},
            "required": ["ad_id"]},
    },
    {
        "name": "recompute_plan",
        "description": "Re-run the metric table and the greedy booking with request-specific directives applied. Use it after you "
                       "extract terms from the question (unit values, shared cap, minimum outcomes, exclusions, snapshot overrides).",
        "input_schema": {"type": "object", "properties": {"directives": DIRECTIVES_SCHEMA}, "required": ["directives"]},
    },
    {
        "name": "calculate",
        "description": "Evaluate an arithmetic expression exactly. Supports + - * / // % ** and parentheses, plus floor, ceil, round, min, max, abs. "
                       "Example: floor(150 / 1453.08 * 108).",
        "input_schema": {"type": "object", "properties": {"expression": {"type": "string"}}, "required": ["expression"]},
    },
    {
        "name": "submit_plan",
        "description": "Submit the final plan. The harness validates it against the records. If it returns problems, fix them and submit again.",
        "input_schema": {"type": "object", "properties": {
            "directives": {**DIRECTIVES_SCHEMA,
                           "description": "Repeat every directive you rely on; submit_plan does not remember recompute_plan. "
                                          "Send {} when the default rules and the parsed terms are all you need."},
            "allocations": {"type": "array", "description": "Funded placements. Empty when nothing should be booked.", "items": {
                "type": "object", "properties": {"ad_variant_id": {"type": "string"}, "scope_id": {"type": "string"},
                                                 "allocation_usd": {"type": "number"}},
                "required": ["ad_variant_id", "scope_id", "allocation_usd"]}},
            "creative_recommendations": {"type": "array", "items": {"type": "object", "properties": {
                "ad_variant_id": {"type": ["string", "null"]}, "element": {"type": "string"}, "proposed_change": {"type": "string"},
                "reference": {"type": "string", "description": "Timestamp range, image detail, or exact line of copy."},
                "reason": {"type": "string"}, "source_id": {"type": "string"}},
                "required": ["ad_variant_id", "element", "proposed_change"]}},
            "comparisons": {"type": "array", "items": {"type": "object", "properties": {
                "status": {"type": "string", "enum": ["analyzed", "proposed"]},
                "comparison_id": {"type": ["string", "null"]},
                "arms": {"type": "array", "items": {"type": "string"}},
                "varied": {"type": "array", "items": {"type": "string"}},
                "held_fixed": {"type": "array", "items": {"type": "string"}},
                "finding": {"type": "string", "description": "For analyzed comparisons."},
                "decision_rule": {"type": "string", "description": "For proposed comparisons."},
                "estimated_cost_usd": {"type": "number", "description": "Only when the request gives test prices: all arms plus any "
                                       "one-time fees. With a choice of priced slots, the price of the slot you propose."},
                "fits_deadline": {"type": "boolean", "description": "Only when the question gives a date for the result."},
                "start_date": {"type": "string", "description": "With fits_deadline: the test's start date, YYYY-MM-DD (day zero)."},
                "delivery_days": {"type": "integer", "description": "With fits_deadline: full days of delivery after the start."},
                "review_days": {"type": "integer", "description": "With fits_deadline: full days of review after delivery."}},
                "required": ["status", "comparison_id", "arms", "varied", "held_fixed"]}},
            "extra_evidence": {"type": "array", "items": {"type": "object", "properties": {
                "source_id": {"type": "string"}, "detail": {"type": "string"}}, "required": ["source_id", "detail"]}},
            "rationale": {"type": "string"}},
            "required": ["directives", "allocations", "creative_recommendations", "comparisons", "extra_evidence", "rationale"]},
    },
]

_BIN = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: operator.pow}
_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def calculate(expression: str) -> float:
    """Evaluate arithmetic without eval()."""
    import math
    funcs = {"floor": math.floor, "ceil": math.ceil, "round": round, "min": min, "max": max, "abs": abs}

    def ev(node):
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _BIN:
            left, right = ev(node.left), ev(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 64:
                raise ValueError("exponent too large")
            return _BIN[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
            return _UNARY[type(node.op)](ev(node.operand))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in funcs and not node.keywords:
            return funcs[node.func.id](*[ev(a) for a in node.args])
        raise ValueError(f"unsupported expression element: {ast.dump(node)[:60]}")

    return ev(ast.parse(expression.replace("$", "").replace(",", ""), mode="eval"))


def prompt_fingerprint(max_tokens: int) -> str:
    """Identifies what the model was asked: the system prompt, the tool schemas and the output cap.
    --resume reuses a finished trace only when this matches the current code."""
    text = SYSTEM_PROMPT + json.dumps(TOOLS, sort_keys=True) + str(max_tokens)
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]


class Usage:
    """Thread-safe token counters per model."""

    def __init__(self):
        self._lock = threading.Lock()
        self.by_model: dict[str, dict[str, int]] = {}

    def add(self, model: str, usage) -> dict:
        row = {
            "calls": 1,
            "input_tokens": int(getattr(usage, "input_tokens", 0) or 0),
            "output_tokens": int(getattr(usage, "output_tokens", 0) or 0),
            "cache_creation_input_tokens": int(getattr(usage, "cache_creation_input_tokens", 0) or 0),
            "cache_read_input_tokens": int(getattr(usage, "cache_read_input_tokens", 0) or 0),
        }
        reported = getattr(usage, "cost", None)
        if isinstance(reported, (int, float)) and not isinstance(reported, bool):
            row["reported_cost_usd"] = float(reported)
        retries = int(getattr(usage, "rate_limit_retries", 0) or 0)
        if retries:
            row["rate_limit_retries"] = retries
        reasoning = getattr(usage, "reasoning_tokens", 0)
        if isinstance(reasoning, int) and not isinstance(reasoning, bool) and reasoning > 0:
            row["reasoning_tokens"] = reasoning       # a share of output_tokens, not added to it
        with self._lock:
            total = self.by_model.setdefault(model, {})
            for k, v in row.items():
                total[k] = total.get(k, 0) + v
        return row


def retrieval_steps(req: Request, pack: dict) -> list[dict]:
    """What the harness retrieved before the model ran, for the trace."""
    eligible = [s["scope_id"] for s in pack["scopes"] if s["eligible"] == 1]
    return [
        {"type": "retrieval", "tool": "get_brief", "campaign_id": req.campaign_id, "source": pack["brief"]["path"]},
        {"type": "retrieval", "tool": "get_scopes", "case_id": req.case_id, "scope_ids": [s["scope_id"] for s in pack["scopes"]],
         "eligible_scope_ids": eligible},
        {"type": "retrieval", "tool": "query_performance", "as_of": req.as_of,
         "delivery_ids": [d["delivery_id"] for d in pack["deliveries"]],
         "outcome_report_ids": [d["outcome"]["report_id"] for d in pack["deliveries"] if d["outcome"]["report_id"]],
         "secondary_report_ids": [d["secondary"]["report_id"] for d in pack["deliveries"] if d["secondary"]["report_id"]],
         "withheld_after_cutoff": sum(d["outcome"]["hidden_after_cutoff"] + d["secondary"]["hidden_after_cutoff"] for d in pack["deliveries"])},
        {"type": "retrieval", "tool": "get_ad_limits",
         "limits": [{"limit_id": l["limit_id"], "state": l["state"]} for c in pack["cells"] for l in c["limits"]]},
        {"type": "retrieval", "tool": "get_comparisons", "comparison_ids": [c["comparison_id"] for c in pack["comparisons"]]},
        {"type": "retrieval", "tool": "list_creatives", "ad_ids": [a["ad_id"] for a in pack["ads"]],
         "peer_ad_ids": [p["ad"]["ad_id"] for p in pack["peers"]]},
        {"type": "engine", "tool": "baseline_plan", "allocations": pack["baseline"]["allocations"],
         "unallocated_budget_usd": pack["baseline"]["unallocated_budget_usd"]},
    ]


def offline_case(store: Store, req: Request, note: str = "offline mode") -> dict:
    pack = build_pack(store, req)
    result = assemble(store, req, offline.submission(store, req))
    return {"case_id": req.case_id, "mode": "offline", "note": note, "provider": None, "model": None, "steps": retrieval_steps(req, pack),
            "usage": {}, "directives": result["directives"], "auto_terms": result["auto_terms"], "problems": result["problems"],
            "auto_added_comparisons": result["auto_added_comparisons"], "soft_problems": result["soft_problems"],
            "row": result["row"]}


class Planner:
    def __init__(self, store: Store, config: AgentConfig | None = None, client=None):
        self.store = store
        self.config = config or AgentConfig()
        self.backend = make_backend(self.config.provider, client=client, refusal_fallbacks=self.config.refusal_fallbacks,
                                    vision=self.config.vision)
        self.usage = Usage()
        self.fingerprint = prompt_fingerprint(self.config.max_tokens)

    def run_identity(self) -> dict:
        """What a trace must match to be reused by --resume."""
        cfg = self.config
        return {"provider": cfg.provider, "model": cfg.model, "effort": cfg.effort, "prompt_fingerprint": self.fingerprint}

    # -- model call -----------------------------------------------------------

    def _create(self, messages: list[dict]):
        cfg = self.config
        return self.backend.create(system=SYSTEM_PROMPT, tools=TOOLS, messages=messages, model=cfg.model,
                                   max_tokens=cfg.max_tokens, effort=cfg.effort)

    # -- tools ----------------------------------------------------------------

    def _run_tool(self, req: Request, name: str, args: dict, state: dict) -> tuple[list[dict] | str, bool, dict]:
        """Returns (tool_result content, is_error, trace summary). Never raises: an unexpected error in a tool
        goes back to the model as a tool error it can correct. A failed submit_plan counts as an attempt."""
        try:
            return self._dispatch_tool(req, name, args, state)
        except Exception as exc:  # noqa: BLE001 - malformed arguments must not end the case
            if name == "submit_plan":
                state["attempts"] += 1
            error = f"{type(exc).__name__}: {str(exc)[:300]}"
            return (f"Tool error: {error}. Check the argument types against the tool schema and call again.", True,
                    {"error": error, "traceback": short_traceback(1500)})

    def _dispatch_tool(self, req: Request, name: str, args: dict, state: dict) -> tuple[list[dict] | str, bool, dict]:
        if "_invalid_json" in args:
            return "The tool arguments were not valid JSON. Call the tool again with a complete JSON object.", True, {"error": "invalid JSON arguments"}
        if name == "inspect_creative":
            blocks, summary = creative.inspect(self.store, req.campaign_id, _as_id(args.get("ad_id")) or "", args.get("start_s"),
                                               args.get("end_s"), args.get("frames"), args.get("cards"))
            return blocks, "error" in summary, summary
        if name == "recompute_plan":
            return self._recompute(req, args, state)
        if name == "calculate":
            try:
                value = calculate(str(args.get("expression", "")))
            except (ValueError, SyntaxError, ZeroDivisionError, TypeError, OverflowError) as exc:
                return f"Could not evaluate: {exc}", True, {"error": str(exc)}
            return str(value), False, {"result": value}
        if name == "submit_plan":
            return self._submit(req, args, state)
        return f"Unknown tool {name}", True, {"error": "unknown tool"}

    def _recompute(self, req: Request, args: dict, state: dict) -> tuple[str, bool, dict]:
        """The metric table and booking under the model's directives. Directives that fail validation are not applied
        and come back as problems. Valid ones are remembered: submit_plan without a directives key uses them first."""
        try:
            dv = Directives.from_dict(args.get("directives"))
        except DIRECTIVE_ERRORS as exc:
            return f"Bad directives: {exc}", True, {"error": str(exc)}
        pack = build_pack(self.store, req, dv)
        problems = validate_directives(self.store, req, pack, dv)
        if problems:
            listing = "\n".join(f"- {p}" for p in problems)
            return (f"These directives were not applied. Fix them and call recompute_plan again:\n{listing}", True,
                    {"directives": dv.to_dict(), "problems": problems})
        applied = dv.non_default()
        state["carried"] = dv.to_dict() if applied else None
        state["valid_directives"] = dv.to_dict()
        text = f"Applied directives: {dumps(applied) if applied else 'none (the default rules)'}\n\n"
        terms = render_terms(pack)
        if terms:
            text += "\n".join([f"{TERMS_HEADING}:"] + terms) + "\n\n"
        booking = "Greedy booking" if pack["baseline"]["mode"] == "greedy" else f"Booking ({BOOKING_RULES[pack['baseline']['mode']]})"
        text += (f"Metric table with these directives:\n{render_cells(pack)}\n\n{booking}: {pack['baseline']['allocations']}; "
                 f"unallocated ${pack['baseline']['unallocated_budget_usd']}")
        text += "".join(f"\n{line}" for line in render_ties(pack))
        tests = render_test_terms(pack)
        if tests:
            text += f"\n\n{TEST_TERMS_HEADING}:\n" + "\n".join(tests)
        return text, False, {"directives": dv.to_dict(), "allocations": pack["baseline"]["allocations"]}

    def _submit(self, req: Request, args: dict, state: dict) -> tuple[str, bool, dict]:
        """Check a submitted plan.

        - Directives: without a directives key, the directives of the last successful recompute_plan are tried first,
          then none; the first version with no problem is used. An explicit {} means none.
        - Blocking problems reject the plan and count as an attempt. Repairable ones (citations the case cannot
          resolve) reject it once; after that they are dropped. Record IDs in the text the case cannot cite reject it
          until the last attempt, when the sentences naming them are removed.
        - A plan with no problem gets one soft nudge per case when it seems to miss something the question asks for
          (verify.soft_checks). The nudge is not an attempt, and the next submission is accepted.
        """
        cfg = self.config
        for key, default in (("attempts", 0), ("carried", None), ("valid_directives", None), ("repair_warned", False),
                             ("soft_nudged", False), ("pending", None)):
            state.setdefault(key, default)
        state["last_submission"] = args
        last_try = state["attempts"] + 1 >= cfg.max_submit_attempts
        options = {"drop_bad_refs": state["repair_warned"] or last_try, "strip_prose": last_try}
        carried = state["carried"] if "directives" not in args else None
        if carried:
            result, source = assemble(self.store, req, {**args, "directives": carried}, **options), "recompute_plan"
            if result["problems"]:
                plain = assemble(self.store, req, args, **options)
                if not plain["problems"]:
                    result, source = plain, None
        else:
            result, source = assemble(self.store, req, args, **options), None
        state["last"] = result
        if result["directives_valid"]:
            state["valid_directives"] = result["directives"]
        summary: dict = {}
        preface = ""
        if source:
            summary["directives_from"] = source
            preface = (f"Your submit_plan had no directives, so the directives of your last recompute_plan were applied: "
                       f"{dumps(Directives.from_dict(carried).non_default())}.\n")
        if result["problems"]:
            state["attempts"] += 1
            listing = "\n".join(f"- {p}" for p in result["problems"])
            text = f"{preface}The plan was not accepted. Fix these and call submit_plan again:\n{listing}"
            if result["repairable"]:
                state["repair_warned"] = True
                text += ("\nCitations and creative sources the case cannot resolve are dropped if you resubmit them unchanged.")
            return text, True, {**summary, "problems": result["problems"]}
        try:
            notes = [] if state["soft_nudged"] else soft_checks(self.store, req, result)
            budget_notes = test_budget_notes(result) if notes else []
        except Exception as exc:  # noqa: BLE001 - the nudge is advisory; a plan that passed every check stands
            notes, budget_notes = [], []
            summary["soft_check_error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
        if notes:
            state["soft_nudged"] = True
            state["pending"] = result
            state["nudge"] = notes
            listing = "\n".join(f"- {n}" for n in notes + budget_notes)
            text = (f"{preface}Almost accepted. The plan passes every check, but it seems to miss this:\n{listing}\n"
                    "Add what is missing and call submit_plan again, or resubmit unchanged if it does not apply. This note "
                    "comes once and does not count as a failed attempt.")
            return text, True, {**summary, "soft_nudge": notes}
        state["final"] = result
        for key in ("dropped_refs", "dropped_text"):
            if result[key]:
                summary[key] = result[key]
        return f"{preface}Plan accepted.", False, {**summary, "accepted": True}

    def _fallback(self, req: Request, state: dict) -> tuple[dict, dict]:
        """The row when no plan was accepted: the baseline booking under the agent's last valid directives, with its
        templated rationale, plus the comparisons and creative recommendations of the last submission that are valid
        on their own (verify.salvage). Each step falls back to a plainer row if it has a problem."""
        directives = state.get("valid_directives")
        used = Directives.from_dict(directives).non_default() if directives else {}
        base = offline.submission(self.store, req, directives)
        try:
            salvaged, info = salvaged_submission(self.store, req, base, state.get("last_submission"))
        except Exception as exc:  # noqa: BLE001 - salvage is best effort; the baseline row must still be written
            salvaged, info = base, {"error": f"{type(exc).__name__}: {str(exc)[:200]}"}
        result = assemble(self.store, req, salvaged)
        if result["problems"] and salvaged is not base:
            result, info = assemble(self.store, req, base), {}
        if result["problems"] and used:
            result, info, used = assemble(self.store, req, offline.submission(self.store, req)), {}, {}
        if used:
            info = {**info, "directives": used}
        return result, info

    # -- one case -------------------------------------------------------------

    def run_case(self, req: Request) -> dict:
        cfg = self.config
        started = time.time()
        pack = build_pack(self.store, req)
        trace = {"case_id": req.case_id, "mode": "agent", "provider": cfg.provider, "model": cfg.model, "effort": cfg.effort,
                 "prompt_fingerprint": self.fingerprint, "steps": retrieval_steps(req, pack),
                 "usage": {"calls": 0, "input_tokens": 0, "output_tokens": 0, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0}}
        messages: list[dict] = [{"role": "user", "content": user_prompt(req, render_pack(pack), checklist(pack))}]
        state = {"final": None, "last": None, "attempts": 0, "carried": None, "valid_directives": None, "repair_warned": False,
                 "soft_nudged": False, "pending": None, "nudge": [], "last_submission": None}
        nudged = False
        stop = "max_turns"
        fatal_errors, soft_errors = error_classes()
        try:
            for _ in range(cfg.max_turns):
                try:
                    response = self._create(messages)
                except fatal_errors:
                    raise
                except soft_errors as exc:
                    # Keep what the agent did so far in the trace, then fall back below.
                    error = {"type": "error", "error": f"{type(exc).__name__}: {str(exc)[:500]}"}
                    if getattr(exc, "rate_limit_retries", None):
                        error["rate_limit_retries"] = exc.rate_limit_retries
                    trace["steps"].append(error)
                    stop = f"api_error: {type(exc).__name__}"
                    break
                used = self.usage.add(response.model or cfg.model, response.usage)
                for k, v in used.items():
                    trace["usage"][k] = trace["usage"].get(k, 0) + v
                text = " ".join(b.text for b in response.content if b.type == "text").strip()
                step = {"type": "model", "stop_reason": response.stop_reason, "served_by": response.model, "text": text[:2000], "usage": used}
                # Reasoning is recorded for the trace and never sent back: the OpenAI-compatible request drops it, and
                # Anthropic thinking blocks go back unchanged inside response.content as the API requires.
                reasoning = "\n".join((getattr(b, "thinking", None) or getattr(b, "text", None) or "")
                                      for b in response.content if b.type == "thinking").strip()
                if reasoning:
                    step["reasoning"] = reasoning[:REASONING_CHARS]
                trace["steps"].append(step)
                if "reply_fields" not in trace and getattr(response, "message_fields", None) is not None:
                    trace["reply_fields"] = response.message_fields      # which reply fields the endpoint sends, recorded once
                if response.stop_reason == "refusal":
                    stop = "refusal"
                    break
                messages.append({"role": "assistant", "content": response.content})
                calls = [b for b in response.content if b.type == "tool_use"]
                if not calls:
                    if nudged:
                        stop = "no_submission"
                        break
                    nudged = True
                    messages.append({"role": "user", "content": "Call submit_plan with the final plan now."})
                    continue
                results = []
                for call in calls:
                    args = call.input if isinstance(call.input, dict) else {}
                    content, is_error, summary = self._run_tool(req, call.name, args, state)
                    trace["steps"].append({"type": "tool", "tool": call.name, "input": args, "is_error": is_error, "result": summary})
                    results.append({"type": "tool_result", "tool_use_id": call.id, "content": content, "is_error": is_error})
                messages.append({"role": "user", "content": results})
                if state["final"] is not None:
                    stop = "submitted"
                    break
                if state["attempts"] >= cfg.max_submit_attempts:
                    stop = "submit_attempts_exhausted"
                    break
        except fatal_errors:
            raise
        except Exception as exc:  # noqa: BLE001 - an odd reply or a bug must not end the run; the paid steps stay in the trace
            trace["steps"].append({"type": "error", "error": f"{type(exc).__name__}: {str(exc)[:500]}",
                                   "traceback": short_traceback(3000)})
            stop = f"internal_error: {type(exc).__name__}"
        trace["stop"] = stop
        trace["seconds"] = round(time.time() - started, 1)
        if state["final"] is not None:
            result = state["final"]
            trace["problems"] = []
        elif state["pending"] is not None:
            # The plan passed every check and only got the soft nudge, which was never answered with an accepted plan.
            result = state["pending"]
            trace["problems"] = []
            trace["accepted_after_nudge"] = stop
        else:
            # No accepted plan: book the deterministic baseline so the row is still valid, keeping the parts of the
            # last submission that do not depend on its allocations.
            result, salvaged = self._fallback(req, state)
            trace["mode"] = "agent_fallback"
            trace["fallback_reason"] = stop
            trace["rejected_problems"] = state["last"]["problems"] if state["last"] else []
            trace["problems"] = result["problems"]
            if salvaged:
                trace["salvaged"] = salvaged
        if state["nudge"]:
            trace["soft_nudge"] = state["nudge"]
        trace["dropped_refs"] = result.get("dropped_refs", [])
        trace["dropped_text"] = result.get("dropped_text", [])
        trace["directives"] = result["directives"]
        trace["auto_terms"] = result["auto_terms"]
        trace["auto_added_comparisons"] = result["auto_added_comparisons"]
        trace["soft_problems"] = result["soft_problems"]
        trace["row"] = result["row"]
        return trace
