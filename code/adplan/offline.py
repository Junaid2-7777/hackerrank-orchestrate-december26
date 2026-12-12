"""Deterministic planner: no model calls.

Books the engine's baseline and writes templated text. Of the terms that only
appear in the request's text it applies just the ones `terms.py` parses, so it
is a fallback and a regression baseline, not the submitted agent.
"""
from __future__ import annotations

import re

from .data import Request, Store
from .engine import Directives
from .evidence import build_pack, limit_phrase, money, place, scope_place
from .metrics import clean


def _held_fixed(text: str) -> list[str]:
    m = re.search(r"shared ([^.]+)\.", text)
    if m:
        parts = re.split(r",\s*(?:and\s+)?|\s+and\s+", m.group(1))
        return [p.strip() for p in parts if p.strip()]
    return [text.strip()]


def _varied(text: str) -> list[str]:
    sentences = [s.strip() for s in re.split(r"(?<=[.])\s+", text) if "changed" in s.lower() and "contains the change" not in s.lower()]
    return [sentences[-1].rstrip(".")] if sentences else [text.strip()]


def _arm_phrase(req: Request, arm: dict) -> str:
    if arm["outcome_status"] != "confirmed":
        primary = f"qualifying outcomes {arm['outcome_status']}"
    else:
        cpo = "no cost per outcome" if arm["cost_per_outcome_usd"] is None else f"{money(arm['cost_per_outcome_usd'])} per outcome"
        primary = f"{arm['qualifying_outcomes']} qualifying outcomes on {money(arm['spend_usd'])} ({cpo})"
    if arm["secondary_status"] != "confirmed":
        secondary = f"secondary {arm['secondary_status']}"
    else:
        verdict = "meets" if arm["meets_limit"] else "misses"
        secondary = (f"{arm['secondary_value_pct']}% ({arm['secondary_numerator']}/{arm['secondary_denominator']}), "
                     f"which {verdict} the limit of {limit_phrase(req.secondary_operator, req.secondary_limit_pct)}")
    excluded = []
    for x in arm.get("excluded_deliveries", []):
        result = (f"{x['qualifying_outcomes']} outcomes on {money(x['spend_usd'])}" if x["outcome_status"] == "confirmed"
                  else f"outcomes {x['outcome_status']}")
        excluded.append(f"{x['delivery_id']} ({place(x['region'])}, {x['reason']}: {result})")
    left_out = f"; not pooled: {'; '.join(excluded)}" if excluded else ""
    return f"{arm['arm_id']} ({', '.join(arm['ad_ids'])}): {primary}; {secondary}{left_out}"


def analyzed_entry(req: Request, cmp_: dict) -> dict:
    """The deterministic analyzed entry for a completed comparison in the pack: the recorded arms, what changed and
    what was held fixed from the test's own text, and a finding that states each arm's results."""
    first = cmp_["arms"][0]
    return {
        "status": "analyzed",
        "comparison_id": cmp_["comparison_id"],
        "arms": [a["arm_id"] for a in cmp_["arms"]],
        "varied": _varied(first["changed_element"]),
        "held_fixed": _held_fixed(first["held_fixed"]),
        "finding": ". ".join(_arm_phrase(req, a) for a in cmp_["arms"]) + ".",
    }


def submission(store: Store, req: Request, directives: Directives | dict | None = None) -> dict:
    """The baseline booking under the default rules, the parsed terms and `directives` (the agent's last valid
    directives when this is its fallback), with templated comparisons and rationale."""
    dv = directives if isinstance(directives, Directives) else Directives.from_dict(directives)
    pack = build_pack(store, req, dv)
    allocations = pack["baseline"]["allocations"]
    cells = {(c["ad_id"], c["scope_id"]): c for c in pack["cells"]}

    comparisons = [analyzed_entry(req, cmp_) for cmp_ in pack["comparisons"]]

    parts = []
    for a in allocations:
        c = cells[(a["ad_variant_id"], a["scope"]["scope_id"])]
        region = scope_place(c["scope"])
        p, s = c["primary"], c["secondary"]
        if req.objective == "cost_per_outcome":
            primary = f"{money(p['value'])} per qualifying outcome"
        elif req.objective == "net_value":
            primary = f"{money(p['value'])} net value on {money(c['spend_usd'])} of spend"
        else:
            primary = f"{c['qualifying_outcomes']} confirmed outcomes on {money(c['spend_usd'])} of spend"
        projected = " projected (worst case)" if s["status"] == "projected" else ""
        parts.append(f"Fund {a['ad_variant_id']} in {region} with {money(a['allocation_usd'])}: {primary}, "
                     f"{clean(s['value'])}%{projected} against a limit of {limit_phrase(s['operator'], s['limit'])}.")
    blocked = [c for c in pack["cells"] if c["scope"]["eligible"] == 1 and not c["fundable"]]
    if blocked:
        reasons = "; ".join(f"{c['ad_id']} in {scope_place(c['scope'])} ({', '.join(c['blockers'])})" for c in blocked[:4])
        parts.append(f"Not funded: {reasons}.")
    if not allocations:
        parts.insert(0, "No placement has a confirmed result that meets the secondary limit within an open cap, so nothing is booked.")
    left = pack["baseline"]["unallocated_budget_usd"]
    mode = pack["baseline"]["mode"]
    if left and mode == "single_block":
        parts.append(f"{money(left)} stays unallocated because the booking is one indivisible block at its signed price.")
    elif left and mode == "fixed_options":
        parts.append(f"{money(left)} stays unallocated because the booking options are fixed and cannot be prorated.")
    elif left:
        parts.append(f"{money(left)} stays unallocated because the remaining caps or evidence do not support more spend.")
    return {"directives": dv.non_default(), "allocations": [{"ad_variant_id": a["ad_variant_id"], "scope_id": a["scope"]["scope_id"],
                                               "allocation_usd": a["allocation_usd"]} for a in allocations],
            "creative_recommendations": [], "comparisons": comparisons, "extra_evidence": [], "rationale": " ".join(parts)}
