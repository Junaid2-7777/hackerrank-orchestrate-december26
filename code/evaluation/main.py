"""Evaluate a run of the planning agent.

    python code/evaluation/main.py                       # output.csv + code/traces -> evaluation.md, usage_report.md
    python code/evaluation/main.py --samples             # output.samples.csv + code/traces-dev, also compared with the worked plans
    python code/evaluation/main.py --judge               # add a model review of the claims in each plan

Every case is reviewed in three stages, recomputed from the dataset rather
than trusted from the agent:

  evidence   what was retrieved and cited, and whether it was visible at the cutoff
  reasoning  whether metrics, comparisons and test maths follow from those records
  decision   whether the booking respects eligibility, caps, budget and the secondary limit
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent
CODE_DIR = EVAL_DIR.parent
sys.path.insert(0, str(CODE_DIR))

from adplan.data import REPO_ROOT, Request, Store  # noqa: E402
from adplan.engine import Directives  # noqa: E402
from adplan.evidence import build_pack, decision_metrics, render_pack  # noqa: E402
from adplan.metrics import clean  # noqa: E402
from adplan.verify import EPS, OUTPUT_COLUMNS, check_allocations, resolve_source  # noqa: E402

# Per million tokens: input, output, cache read, cache write. Claude prices are USD list prices.
# Adaption prices are from its models page, which quotes them in credits (taken here as USD, an assumption).
# A model missing from the table can be priced with ADPLAN_PRICE_INPUT / ADPLAN_PRICE_OUTPUT / ADPLAN_PRICE_CACHED.
PRICES = {
    "qwen3.5-397b": (0.55, 3.50, 0.23, 0.55),
    "qwen-SEA-LION-v5-397b-a17b-plus": (0.55, 3.50, 0.23, 0.55),
    "qwen3.8-27b": (0.039, 1.25, 0.0039, 0.039),
    "glm-5.2": (1.40, 4.40, 0.26, 1.40),
    "glm-5.3-flash": (0.15, 0.50, 0.03, 0.15),
    "gemma-4-31b-it": (0.09, 0.34, 0.05, 0.09),
    "gemma-4-26b-a4b-it": (0.077, 0.26, 0.043, 0.077),
    "deepseek-v4-flash": (0.045, 0.14, 0.0015, 0.045),
    "nemotron-SEA-LION-v4.8-120b-a12b": (0.08, 0.45, 0.016, 0.08),
    "claude-fable-5-2": (8.00, 40.00, 0.20, 10.00),
    "claude-opus-5-5": (4.00, 20.00, 0.20, 5.00),
    "claude-opus-5": (5.00, 25.00, 0.50, 6.25),
    "claude-opus-4-8": (5.00, 25.00, 0.50, 6.25),
    "claude-sonnet-5-5": (2.00, 10.00, 0.10, 2.50),
    "claude-sonnet-5": (2.00, 10.00, 0.20, 2.50),
    "claude-haiku-5-5": (0.10, 0.50, 0.01, 0.125),
}

FAIL, REVIEW, PASS = "FAIL", "REVIEW", "PASS"


class Stage:
    def __init__(self):
        self.fails: list[str] = []
        self.warns: list[str] = []

    def fail(self, msg: str):
        self.fails.append(msg)

    def warn(self, msg: str):
        self.warns.append(msg)

    @property
    def verdict(self) -> str:
        return FAIL if self.fails else (REVIEW if self.warns else PASS)


def _loads(row: dict, column: str, stage: Stage) -> list:
    try:
        value = json.loads(row[column])
    except (json.JSONDecodeError, KeyError) as exc:
        stage.fail(f"{column} is not valid JSON ({exc})")
        return []
    if not isinstance(value, list) or not all(isinstance(v, dict) for v in value):
        stage.fail(f"{column} is not an array of objects")
        return []
    return value


def load_traces(cases: list[Request], traces_dir: Path) -> tuple[dict[str, dict], dict[str, str]]:
    """Traces by case ID, plus the reason for each trace file that exists but cannot be read
    (for example one cut short by an interrupted run). An unreadable trace never stops the evaluation."""
    traces, errors = {}, {}
    for req in cases:
        path = traces_dir / f"{req.case_id}.json"
        if not path.exists():
            continue
        try:
            trace = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            errors[req.case_id] = f"{type(exc).__name__}: {exc}"
            continue
        if isinstance(trace, dict):
            traces[req.case_id] = trace
        else:
            errors[req.case_id] = f"expected a JSON object, got {type(trace).__name__}"
    return traces, errors


def evaluate_case(store: Store, req: Request, row: dict | None, trace: dict | None, trace_error: str | None = None) -> dict:
    ev, rs, dc = Stage(), Stage(), Stage()
    if row is None:
        dc.fail("no output row for this case")
        return _result(req, ev, rs, dc, trace, [])
    notes: list[str] = []

    # The agent's own directives are replayed so its numbers can be checked under its stated assumptions.
    try:
        directives = Directives.from_dict((trace or {}).get("directives"))
    except (KeyError, TypeError, ValueError, AttributeError, OverflowError) as exc:
        dc.warn(f"the trace's directives cannot be read ({exc}); the plan is checked under the default rules")
        directives = Directives()
    pack = build_pack(store, req, directives)
    default_pack = build_pack(store, req)
    used = {k: v for k, v in directives.to_dict().items() if v not in ({}, [], None, True)}
    if used:
        notes.append("directives: " + json.dumps(used, ensure_ascii=False, separators=(",", ":")))

    allocations = _loads(row, "allocations_json", dc)
    metrics = _loads(row, "decision_metrics_json", rs)
    creative = _loads(row, "creative_recommendations_json", rs)
    comparisons = _loads(row, "comparisons_json", rs)
    refs = _loads(row, "evidence_refs_json", ev)

    # ---- evidence -----------------------------------------------------------
    steps = (trace or {}).get("steps", [])
    if trace is None:
        ev.warn(f"trace unreadable ({trace_error})" if trace_error else "no agent trace found for this case")
    else:
        tools = {s.get("tool"): s for s in steps if s.get("type") == "retrieval"}
        if tools.get("get_brief", {}).get("campaign_id") != req.campaign_id:
            ev.fail("trace does not show the brief for this campaign being retrieved")
        scope_ids = {s["scope_id"] for s in pack["scopes"]}
        if set(tools.get("get_scopes", {}).get("scope_ids", [])) != scope_ids:
            ev.fail("trace scopes do not match the case's scopes")
        if tools.get("query_performance", {}).get("as_of") != req.as_of:
            ev.fail("performance was not queried at the request's as_of")
    cited = set()
    for r in refs:
        sid = str(r.get("source_id", ""))
        ok, why = resolve_source(store, req, sid)
        if not ok:
            ev.fail(f"citation {why}")
        if not str(r.get("detail", "")).strip():
            ev.warn(f"citation {sid} has no detail")
        cited.add(sid)
    cells = {(c["ad_id"], c["scope_id"]): c for c in pack["cells"]}
    for a in allocations:
        cell = cells.get((a.get("ad_variant_id"), (a.get("scope") or {}).get("scope_id")))
        if not cell:
            continue
        needed = [x["outcome"]["report_id"] for x in cell["deliveries"]] + [x["secondary"]["report_id"] for x in cell["deliveries"]]
        needed += [l["limit_id"] for l in cell["limits"] if l["state"] == "current"] + [cell["scope_id"]]
        missing = [n for n in needed if n and n not in cited]
        if missing:
            ev.fail(f"funded {cell['ad_id']} @ {cell['scope_id']} lacks citations for {missing}")
    inspected = {s["input"].get("ad_id") for s in steps if s.get("type") == "tool" and s.get("tool") == "inspect_creative" and not s.get("is_error")}
    for c in creative:
        ad = c.get("ad_variant_id")
        has_media = bool(ad and ad in store.ads and store.ads[ad]["media_path"])
        visual = bool(re.search(r"\d{1,2}:\d{2}|frame|shot|scene|image|still|visual|video", f"{c.get('element','')} {c.get('reference','')}", re.I))
        if has_media and visual and trace is not None and ad not in inspected:
            ev.warn(f"creative recommendation for {ad} cites a visual detail but the trace shows no inspect_creative call for it")

    # ---- reasoning ----------------------------------------------------------
    expected = {(m["ad_variant_id"], m["scope"]["scope_id"]): m for m in decision_metrics(pack)}
    got = {}
    for m in metrics:
        try:
            got[(m["ad_variant_id"], m["scope"]["scope_id"])] = m
        except (KeyError, TypeError):
            rs.fail("decision metric entry lacks ad_variant_id or scope")
    for key, exp in expected.items():
        g = got.get(key)
        if g is None:
            rs.fail(f"no decision metric for {key[0]} @ {key[1]}")
            continue
        for part, fields in (("primary", ("value", "status")), ("secondary", ("value", "status", "meets_limit", "operator", "limit"))):
            for f in fields:
                a, b = (g.get(part) or {}).get(f), exp[part][f]
                same = (abs(float(a) - float(b)) <= 0.011) if isinstance(a, (int, float)) and isinstance(b, (int, float)) \
                    and not isinstance(a, bool) and not isinstance(b, bool) else a == b
                if not same:
                    rs.fail(f"{key[0]} @ {key[1]} {part}.{f} is {a!r}, records give {b!r}")
    for key in got:
        if key not in expected:
            rs.warn(f"decision metric for {key[0]} @ {key[1]} is outside the eligible scopes")
    known = {c["comparison_id"]: c for c in pack["comparisons"]}
    spent = sum(float(a.get("allocation_usd", 0) or 0) for a in allocations)
    unallocated = req.budget_usd - spent
    for c in comparisons:
        status = c.get("status")
        for key in ("arms", "varied", "held_fixed"):
            if not (isinstance(c.get(key), list) and c[key] and all(isinstance(v, str) for v in c[key])):
                rs.fail(f"{status} comparison lacks a string list for '{key}'")
        if status == "analyzed":
            rec = known.get(c.get("comparison_id"))
            if rec is None:
                rs.fail(f"analyzed comparison {c.get('comparison_id')!r} is not a completed test of this case")
                continue
            if sorted(c.get("arms", [])) != sorted(a["arm_id"] for a in rec["arms"]):
                rs.fail(f"{c['comparison_id']} arms do not match the recorded arms")
            finding = str(c.get("finding", ""))
            if not finding.strip():
                rs.fail(f"{c['comparison_id']} has no finding")
            for arm in rec["arms"]:
                facts = [arm["qualifying_outcomes"], arm["cost_per_outcome_usd"], arm["secondary_value_pct"], arm["secondary_numerator"]]
                if arm["outcome_status"] == "confirmed" and not any(f is not None and re.search(rf"(?<![\d.]){re.escape(str(f))}(?![\d])", finding) for f in facts):
                    rs.warn(f"{c['comparison_id']} finding quotes no recorded figure for {arm['arm_id']}")
        elif status == "proposed":
            if c.get("comparison_id") is not None:
                rs.fail("proposed comparison must have a null comparison_id")
            rule = str(c.get("decision_rule", ""))
            if not rule.strip():
                rs.fail("proposed comparison has no decision_rule")
            elif not re.search(rf"{re.escape(str(clean(req.secondary_limit_pct)))}\s*%|limit|{re.escape(req.secondary_metric.split('_')[-2] if '_' in req.secondary_metric else req.secondary_metric)}", rule, re.I):
                rs.warn("proposed decision_rule does not mention the secondary limit")
            if "estimated_cost_usd" in c:
                if abs(float(c.get("available_for_test_usd", -1)) - unallocated) > EPS:
                    rs.fail("available_for_test_usd does not equal the unallocated budget")
                if c.get("fits_budget") != (float(c["estimated_cost_usd"]) <= unallocated + EPS):
                    rs.fail("fits_budget contradicts the estimated cost and the unallocated budget")
        else:
            rs.fail(f"comparison status {status!r} is not 'analyzed' or 'proposed'")
    priced = re.search(r"\$\s?\d[\d,.]*\s+(?:of media\s+)?(?:per|for each)\s+(?:test\s+)?arm", req.question, re.I)
    if priced and not any("estimated_cost_usd" in c for c in comparisons if c.get("status") == "proposed"):
        rs.warn("the question gives a per-arm test price but no proposed comparison estimates the cost")
    if known and not any(c.get("status") == "analyzed" for c in comparisons):
        rs.warn(f"a completed comparison exists ({', '.join(known)}) but the plan does not report it")
    if not row.get("rationale", "").strip():
        rs.fail("rationale is empty")

    # ---- decision -----------------------------------------------------------
    shaped = []
    for a in allocations:
        try:
            shaped.append({"ad_variant_id": a["ad_variant_id"], "scope": {"scope_id": a["scope"]["scope_id"]},
                           "allocation_usd": float(a["allocation_usd"])})
        except (KeyError, TypeError, ValueError):
            dc.fail(f"malformed allocation {a!r}")
    for problem in check_allocations(req, pack, shaped):
        dc.fail(problem)
    try:
        if abs(float(row["unallocated_budget_usd"]) - unallocated) > EPS:
            dc.fail(f"unallocated_budget_usd is {row['unallocated_budget_usd']} but budget minus allocations is {clean(unallocated)}")
    except ValueError:
        dc.fail("unallocated_budget_usd is not a number")
    key = lambda al: sorted((a["ad_variant_id"], a["scope"]["scope_id"], round(float(a["allocation_usd"]), 2)) for a in al)  # noqa: E731
    if key(shaped) != key(default_pack["baseline"]["allocations"]):
        if used:
            notes.append("booking differs from the default-rule baseline under the directives above")
            if key(shaped) != key(pack["baseline"]["allocations"]):
                dc.warn("booking differs from the greedy booking under its own directives; check the question for a stated rule")
        else:
            dc.warn("booking differs from the default-rule baseline with no directive recorded; check the question for a stated rule")
    if (trace or {}).get("mode") == "agent_fallback":
        dc.warn(f"agent did not produce an accepted plan ({trace.get('fallback_reason') or trace.get('note')}); deterministic baseline was booked")
    return _result(req, ev, rs, dc, trace, notes)


def _result(req: Request, ev: Stage, rs: Stage, dc: Stage, trace: dict | None, notes: list[str]) -> dict:
    stages = {"evidence": ev, "reasoning": rs, "decision": dc}
    verdicts = [s.verdict for s in stages.values()]
    overall = FAIL if FAIL in verdicts else (REVIEW if REVIEW in verdicts else PASS)
    reasons = [f"{name}: {m}" for name, s in stages.items() for m in s.fails] + \
              [f"{name} (review): {m}" for name, s in stages.items() for m in s.warns]
    steps = []
    for s in (trace or {}).get("steps", []):
        if s.get("type") in ("retrieval", "engine", "tool"):
            steps.append(s["tool"])
    compact, last = [], None
    for name in steps:
        if name == last:
            compact[-1][1] += 1
        else:
            compact.append([name, 1])
        last = name
    return {"case_id": req.case_id, "verdict": overall, "evidence": ev.verdict, "reasoning": rs.verdict, "decision": dc.verdict,
            "reasons": reasons, "notes": notes, "mode": (trace or {}).get("mode", "no trace"),
            "steps": " > ".join(n if c == 1 else f"{n} x{c}" for n, c in compact)}


# ---- optional model review ----------------------------------------------------

JUDGE_SYSTEM = """You review one campaign budget plan against the evidence it was built from. The numeric constraints (caps, budget, metric values) were already checked in code. Your job is the part code cannot check:

1. Did the plan follow every instruction in the question, including account notes, stated formulas, rounding rules and conditions?
2. Do the comparison findings and creative claims follow from the evidence? Is credit given to a single element only when the test isolated it?
3. Does the rationale state anything the evidence does not support, or anything reported after the cutoff?

Be strict about facts and lenient about style. Call record_review once."""

JUDGE_TOOL = {
    "name": "record_review",
    "description": "Record the review of this plan.",
    "input_schema": {"type": "object", "properties": {
        "evidence": {"type": "string", "enum": ["pass", "concern", "fail"]},
        "reasoning": {"type": "string", "enum": ["pass", "concern", "fail"]},
        "decision": {"type": "string", "enum": ["pass", "concern", "fail"]},
        "issues": {"type": "array", "items": {"type": "string"}, "description": "Specific problems, each one sentence. Empty when there are none."}},
        "required": ["evidence", "reasoning", "decision", "issues"]},
}


def judge_cases(store: Store, cases: list[Request], rows: dict[str, dict], workers: int) -> tuple[dict[str, dict], dict]:
    from concurrent.futures import ThreadPoolExecutor
    from adplan.backends import default_model, error_classes, make_backend, resolve_provider
    provider = resolve_provider()
    model = default_model(provider, judge=True)
    backend = make_backend(provider)
    fatal_errors, soft_errors = error_classes()
    usage = {"calls": 0, "input_tokens": 0, "output_tokens": 0, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0}

    def one(req: Request):
        row = rows.get(req.case_id)
        if row is None:
            return req.case_id, None, None
        plan = {k: (json.loads(v) if k.endswith("_json") else v) for k, v in row.items() if k != "evidence_refs_json"}
        content = (f"Request {req.case_id}: objective {req.objective}, budget ${req.budget_usd:g}, as_of {req.as_of}, deadline {req.decision_deadline}, "
                   f"{req.secondary_metric} {req.secondary_operator} {req.secondary_limit_pct:g}%\nQuestion: {req.question}\n\n"
                   f"# Evidence\n{render_pack(build_pack(store, req))}\n\n# Plan\n{json.dumps(plan, ensure_ascii=False, indent=1)}")
        try:
            resp = backend.create(system=JUDGE_SYSTEM, tools=[JUDGE_TOOL], messages=[{"role": "user", "content": content}],
                                  model=model, max_tokens=4000, effort="medium")
        except fatal_errors + soft_errors as exc:
            return req.case_id, {"error": f"{type(exc).__name__}: {str(exc)[:200]}"}, None
        review = next((b.input for b in resp.content if b.type == "tool_use" and b.name == "record_review"), None)
        return req.case_id, review if isinstance(review, dict) else {"error": "no review recorded"}, resp.usage

    reviews = {}
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for case_id, review, u in pool.map(one, cases):
            if review is not None:
                reviews[case_id] = review
            if u is not None:
                usage["calls"] += 1
                for k in list(usage)[1:]:
                    usage[k] += int(getattr(u, k, 0) or 0)
    return reviews, {(provider, model): usage}


# ---- reports -----------------------------------------------------------------


def cost(model: str, u: dict) -> float | None:
    if u.get("reported_cost_usd"):          # the provider returned the cost with the usage
        return float(u["reported_cost_usd"])
    price = PRICES.get(model)
    if price is None and os.environ.get("ADPLAN_PRICE_INPUT") and os.environ.get("ADPLAN_PRICE_OUTPUT"):
        p_in, p_out = float(os.environ["ADPLAN_PRICE_INPUT"]), float(os.environ["ADPLAN_PRICE_OUTPUT"])
        price = (p_in, p_out, float(os.environ.get("ADPLAN_PRICE_CACHED") or p_in), p_in)
    if price is None:
        return None
    p_in, p_out, p_read, p_write = price
    return (u["input_tokens"] * p_in + u["output_tokens"] * p_out + u["cache_read_input_tokens"] * p_read
            + u["cache_creation_input_tokens"] * p_write) / 1_000_000


def usage_from_traces(traces: dict[str, dict]) -> dict[tuple, dict]:
    """Token totals keyed by (provider, model actually served)."""
    keys = ("calls", "input_tokens", "output_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")
    by_model: dict[tuple, dict] = {}

    def add(key: tuple, usage: dict) -> None:
        total = by_model.setdefault(key, {k: 0 for k in keys} | {"reported_cost_usd": 0.0})
        for k in keys:
            total[k] += int(usage.get(k, 0) or 0)
        total["reported_cost_usd"] += float(usage.get("reported_cost_usd", 0) or 0)

    for t in traces.values():
        for step in t.get("steps", []):
            if step.get("type") == "model":
                add((t.get("provider") or "anthropic", step.get("served_by") or t.get("model") or "unknown"), step.get("usage") or {})
        # Earlier attempts at the same case that a --resume rerun replaced were paid for too.
        for attempt in t.get("previous_attempts") or []:
            if isinstance(attempt, dict):
                add((attempt.get("provider") or t.get("provider") or "anthropic",
                     attempt.get("served_by") or attempt.get("model") or "unknown"), attempt.get("usage") or {})
    return by_model


def write_usage_report(path: Path, n_requests: int, agent_usage: dict, judge_usage: dict, modes: dict) -> None:
    lines = ["# Token usage and cost", "",
             f"Requests in the run: {n_requests}. Plans by mode: " + (", ".join(f"{k} {v}" for k, v in sorted(modes.items())) or "none") + ".",
             "Counts come from the API usage fields recorded in each case trace. Cost is the provider-reported cost when the API returns "
             "one, otherwise tokens times the per-million-token prices in `evaluation/main.py` (`PRICES`). Adaption publishes its prices in "
             "credits; they are shown here as USD on the assumption of one credit per dollar. Cached input tokens are counted separately "
             "from input tokens.", ""]

    def table(title: str, usage: dict) -> tuple[int, float]:
        lines.extend([f"## {title}", ""])
        if not usage:
            lines.extend(["No model calls.", ""])
            return 0, 0.0
        lines.extend(["| Provider | Model | Calls | Input tokens | Cache write tokens | Cache read tokens | Output tokens | Total tokens | Est. cost (USD) |",
                      "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
        tokens, dollars = 0, 0.0
        from adplan.backends import PROVIDERS
        for (provider, model), u in sorted(usage.items()):
            total = u["input_tokens"] + u["output_tokens"] + u["cache_creation_input_tokens"] + u["cache_read_input_tokens"]
            c = cost(model, u)
            tokens += total
            dollars += c or 0.0
            lines.append(f"| {PROVIDERS.get(provider, {}).get('label', provider)} | {model} | {u['calls']} | {u['input_tokens']:,} | {u['cache_creation_input_tokens']:,} | "
                         f"{u['cache_read_input_tokens']:,} | {u['output_tokens']:,} | {total:,} | {'n/a' if c is None else f'{c:.2f}'} |")
        lines.append("")
        return tokens, dollars

    t1, c1 = table("Agent run (produced output.csv)", agent_usage)
    t2, c2 = table("Evaluator model review", judge_usage)
    n = max(1, n_requests)
    calls = sum(u["calls"] for u in list(agent_usage.values()) + list(judge_usage.values()))
    lines.extend(["## Totals", "",
                  "| | Agent run | Evaluator review | Overall |", "| --- | ---: | ---: | ---: |",
                  f"| Model calls | {sum(u['calls'] for u in agent_usage.values())} | {sum(u['calls'] for u in judge_usage.values())} | {calls} |",
                  f"| Total tokens | {t1:,} | {t2:,} | {t1 + t2:,} |",
                  f"| Average tokens per request | {t1 / n:,.0f} | {t2 / n:,.0f} | {(t1 + t2) / n:,.0f} |",
                  f"| Estimated cost (USD) | {c1:.2f} | {c2:.2f} | {c1 + c2:.2f} |",
                  f"| Estimated cost per request (USD) | {c1 / n:.4f} | {c2 / n:.4f} | {(c1 + c2) / n:.4f} |", ""])
    path.write_text("\n".join(lines), encoding="utf-8", newline="\n")


def _cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def write_evaluation(path: Path, results: list[dict], reviews: dict, header: list[str]) -> None:
    counts = {v: sum(r["verdict"] == v for r in results) for v in (PASS, REVIEW, FAIL)}
    lines = ["# Evaluation", ""] + header + ["",
             "## Method", "",
             "Each case is re-derived from the dataset by `evaluation/main.py`, independent of the numbers the agent wrote.", "",
             "- **Evidence.** The trace must show the right brief, the case's scopes and a query at `as_of`. Every cited ID must exist, belong to the "
             "case and be reported by the cutoff. Each funded placement must cite its outcome report, secondary report, scope and the limit in force. "
             "A creative claim about a visual detail needs an `inspect_creative` call in the trace.",
             "- **Reasoning.** Primary and secondary metrics are recomputed from the selected snapshots and compared field by field. Completed "
             "comparisons must use the recorded ID and arms and quote recorded figures. Proposed tests need arms, one varied element, held-fixed "
             "items and a decision rule that covers the secondary limit. Test cost fields must reconcile with the unallocated budget.",
             "- **Decision.** Allocations must sit in eligible scopes with delivery evidence, be backed by a confirmed outcome and a secondary metric "
             "that meets the limit, and stay within the cell cap, scope cap, any shared cap and the budget. Unallocated must equal budget minus "
             "allocations. A booking that differs from the default-rule baseline is flagged for review unless a recorded directive explains it.", "",
             "Verdicts: `PASS` (all checks hold), `REVIEW` (no hard failure, but something a person should confirm), `FAIL` (a hard check failed).", "",
             "## Summary", "",
             f"| Verdict | Cases |", "| --- | ---: |"] + [f"| {v} | {counts[v]} |" for v in (PASS, REVIEW, FAIL)] + [""]
    lines += ["| Stage | PASS | REVIEW | FAIL |", "| --- | ---: | ---: | ---: |"]
    for stage in ("evidence", "reasoning", "decision"):
        lines.append(f"| {stage} | " + " | ".join(str(sum(r[stage] == v for r in results)) for v in (PASS, REVIEW, FAIL)) + " |")
    if reviews:
        flagged = sum(1 for r in reviews.values() if "fail" in (r.get("evidence"), r.get("reasoning"), r.get("decision")))
        lines += ["", f"Model review ran on {len(reviews)} cases and marked {flagged} with at least one `fail`. Its notes are in the last column."]
    lines += ["", "## Verdict per case", "",
              "| case_id | verdict | evidence | reasoning | decision | reason | relevant steps | model review |",
              "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in results:
        reason = "; ".join(r["reasons"] + r["notes"]) or "All checks hold."
        review = reviews.get(r["case_id"])
        if review is None:
            review_text = ""
        elif "error" in review:
            review_text = review["error"]
        else:
            review_text = f"{review['evidence']}/{review['reasoning']}/{review['decision']}" + (": " + " ".join(review["issues"]) if review.get("issues") else "")
        lines.append(f"| {r['case_id']} | {r['verdict']} | {r['evidence']} | {r['reasoning']} | {r['decision']} | {_cell(reason)} | "
                     f"{_cell(r['steps']) or 'none'} ({r['mode']}) | {_cell(review_text)} |")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8", newline="\n")


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--samples", action="store_true", help="evaluate the sample run and compare it with the worked plans")
    p.add_argument("--output", type=Path, help="generated CSV to evaluate")
    p.add_argument("--traces", type=Path, help="directory of per-case traces")
    p.add_argument("--judge", action="store_true", help="also review each plan with a model (costs tokens)")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--report-dir", type=Path, help="where to write evaluation.md and usage_report.md")
    args = p.parse_args(argv)
    try:
        from dotenv import load_dotenv
        load_dotenv(REPO_ROOT / ".env")
    except ImportError:
        pass

    store = Store()
    cases = store.samples if args.samples else store.scored
    output = args.output or (REPO_ROOT / ("output.samples.csv" if args.samples else "output.csv"))
    traces_dir = args.traces or (CODE_DIR / ("traces-dev" if args.samples else "traces"))
    report_dir = args.report_dir or (traces_dir if args.samples else EVAL_DIR)
    if not output.exists():
        print(f"{output} not found. Run code/main.py first.", file=sys.stderr)
        return 2

    with open(output, encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        header_ok = reader.fieldnames == OUTPUT_COLUMNS
        rows_list = list(reader)
    rows = {r["case_id"]: r for r in rows_list}
    traces, trace_errors = load_traces(cases, traces_dir)

    results = [evaluate_case(store, req, rows.get(req.case_id), traces.get(req.case_id), trace_errors.get(req.case_id)) for req in cases]
    reviews, judge_usage = ({}, {})
    if args.judge:
        reviews, judge_usage = judge_cases(store, cases, rows, args.workers)

    case_ids = {r.case_id for r in cases}
    raw = output.read_bytes()
    header = [
        f"- Output file: `{output.name}`, {len(rows_list)} data rows for {len(cases)} requests.",
        f"- Header matches the contract: {'yes' if header_ok else 'NO'}. Duplicate case IDs: {len(rows_list) - len(rows)}. "
        f"Missing: {len(case_ids - set(rows))}. Unexpected: {len(set(rows) - case_ids)}. Line endings: {'CRLF found' if b'\r\n' in raw else 'LF'}.",
        f"- Traces found: {len(traces)} of {len(cases)}." + (f" Unreadable: {len(trace_errors)} ({', '.join(sorted(trace_errors)[:10])})."
                                                             if trace_errors else ""),
    ]
    if args.samples:
        from sample_check import compare
        with open(store.dataset / "sample_output.csv", encoding="utf-8", newline="") as fh:
            expected = {r["case_id"]: r for r in csv.DictReader(fh)}
        matched = sum(1 for cid, exp in expected.items() if cid in rows and not compare(exp, rows[cid]))
        header.append(f"- Worked samples: {matched} of {len(expected)} match on allocations, unallocated budget and decision metrics.")

    report_dir.mkdir(parents=True, exist_ok=True)
    write_evaluation(report_dir / "evaluation.md", results, reviews, header)
    modes: dict[str, int] = {}
    for t in traces.values():
        modes[t.get("mode", "unknown")] = modes.get(t.get("mode", "unknown"), 0) + 1
    write_usage_report(report_dir / "usage_report.md", len(cases), usage_from_traces(traces), judge_usage, modes)
    counts = {v: sum(r["verdict"] == v for r in results) for v in (PASS, REVIEW, FAIL)}
    print(f"{counts[PASS]} PASS, {counts[REVIEW]} REVIEW, {counts[FAIL]} FAIL -> {report_dir / 'evaluation.md'}")
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main(sys.argv[1:]))
