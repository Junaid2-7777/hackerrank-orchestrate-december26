"""Deterministic evidence table and allocation for one request.

A "cell" is one ad variant in one client scope. The engine computes each
cell's primary and secondary metric at the cutoff, works out the spend cap
that applies to it, and books the best qualifying cells greedily.

Request-specific terms that only appear in the question text (per-ad unit
values, a shared cap, a minimum outcome count, a creative that fails a slot
requirement) enter through `Directives`.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from .data import Request, Store, _id_key
from .metrics import PRIMARY_UNITS, clean, meets, outcome_state, primary_value, secondary_state


@dataclass
class Directives:
    """Adjustments the planner derived from the question or from creative inspection."""

    unit_values: dict[str, float] = field(default_factory=dict)       # ad_id -> USD per qualifying outcome
    subtract_incentive: bool = True
    min_confirmed_outcomes: int | None = None
    shared_caps: list[dict] = field(default_factory=list)             # {"ad_ids": [...], "cap_usd": x, "reason": str}
    exclude: list[dict] = field(default_factory=list)                 # {"ad_id": str, "scope_id": str|None, "reason": str}
    cap_overrides: list[dict] = field(default_factory=list)           # {"ad_id", "scope_id", "cap_usd", "reason"}
    report_overrides: dict[str, str] = field(default_factory=dict)    # delivery_id -> outcome report_id

    @classmethod
    def from_dict(cls, raw: dict | None) -> "Directives":
        raw = raw or {}
        return cls(
            unit_values={str(k): float(v) for k, v in (raw.get("unit_values") or {}).items()},
            subtract_incentive=bool(raw.get("subtract_incentive", True)),
            min_confirmed_outcomes=(int(raw["min_confirmed_outcomes"]) if raw.get("min_confirmed_outcomes") is not None else None),
            shared_caps=[{"ad_ids": [str(a) for a in c.get("ad_ids", [])], "cap_usd": float(c["cap_usd"]),
                          "reason": str(c.get("reason", ""))} for c in (raw.get("shared_caps") or [])],
            exclude=[{"ad_id": str(e["ad_id"]), "scope_id": e.get("scope_id"), "reason": str(e.get("reason", ""))}
                     for e in (raw.get("exclude") or [])],
            cap_overrides=[{"ad_id": str(c["ad_id"]), "scope_id": str(c["scope_id"]), "cap_usd": float(c["cap_usd"]),
                            "reason": str(c.get("reason", ""))} for c in (raw.get("cap_overrides") or [])],
            report_overrides={str(k): str(v) for k, v in (raw.get("report_overrides") or {}).items()},
        )

    def to_dict(self) -> dict:
        return {
            "unit_values": self.unit_values, "subtract_incentive": self.subtract_incentive,
            "min_confirmed_outcomes": self.min_confirmed_outcomes, "shared_caps": self.shared_caps,
            "exclude": self.exclude, "cap_overrides": self.cap_overrides, "report_overrides": self.report_overrides,
        }


def limit_states(store: Store, req: Request, scope_id: str, ad_id: str) -> list[dict]:
    """Ad limits visible at the cutoff, each tagged current, superseded or future.

    The limit in force is the visible one with the latest effective date on or
    before the cutoff. Earlier ones are superseded. Later ones are not yet in force.
    """
    rows = sorted(
        (l for l in store.limits_by_scope.get(scope_id, []) if l["ad_id"] == ad_id and l["reported_on"] <= req.as_of),
        key=lambda l: (l["effective_on"], l["reported_on"], _id_key(l["limit_id"])),
    )
    in_force = [l for l in rows if l["effective_on"] <= req.as_of]
    out = []
    for l in rows:
        if l["effective_on"] > req.as_of:
            state = "future"
        elif in_force and l is in_force[-1]:
            state = "current"
        else:
            state = "superseded"
        out.append({**l, "state": state})
    return out


def _combine(statuses: list[str]) -> str:
    for s in ("unavailable", "pending"):
        if s in statuses:
            return s
    return "confirmed"


def build_cells(store: Store, req: Request, directives: Directives | None = None) -> list[dict]:
    """One row per (ad, scope) that has delivery in any of the case's scopes."""
    dv = directives or Directives()
    cells: dict[tuple[str, str], dict] = {}
    for scope in store.case_scopes(req.case_id):
        for d in sorted(store.deliveries_by_scope.get(scope["scope_id"], []), key=lambda d: _id_key(d["delivery_id"])):
            key = (d["ad_id"], scope["scope_id"])
            cell = cells.setdefault(key, {"ad_id": d["ad_id"], "scope_id": scope["scope_id"], "scope": scope, "deliveries": []})
            cell["deliveries"].append({
                "delivery": d,
                "outcome": outcome_state(store, req, d["delivery_id"], dv.report_overrides.get(d["delivery_id"])),
                "secondary": secondary_state(store, req, d["delivery_id"]),
            })
    out = []
    for cell in cells.values():
        dl = cell["deliveries"]
        spend = sum(x["delivery"]["spend_usd"] for x in dl)
        o_status = _combine([x["outcome"]["status"] for x in dl])
        s_status = _combine([x["secondary"]["status"] for x in dl])
        outcomes = sum(x["outcome"]["count"] for x in dl) if o_status == "confirmed" else None
        num = den = s_value = ok = None
        if s_status == "confirmed":
            num = sum(x["secondary"]["numerator"] for x in dl)
            den = sum(x["secondary"]["denominator"] for x in dl)
            s_value = num / den * 100.0
            ok = meets(req.secondary_operator, req.secondary_limit_pct, num, den)
        p_value = primary_value(req, spend, outcomes, dv.unit_values.get(cell["ad_id"]), dv.subtract_incentive)
        p_status = o_status
        if o_status == "confirmed" and p_value is None:
            p_status = "unavailable"   # zero outcomes for a cost, or no unit value for net value
        cell.update({
            "spend_usd": spend,
            "qualifying_outcomes": outcomes,
            "outcome_status": o_status,
            "primary": {"name": req.objective, "value": p_value, "unit": PRIMARY_UNITS[req.objective], "status": p_status},
            "secondary": {"name": req.secondary_metric, "value": s_value, "unit": "percent", "status": s_status,
                          "operator": req.secondary_operator, "limit": req.secondary_limit_pct, "meets_limit": ok,
                          "numerator": num, "denominator": den},
            "limits": limit_states(store, req, cell["scope_id"], cell["ad_id"]),
        })
        cell["cap_usd"], cell["cap_sources"] = _cell_cap(cell, dv)
        cell["fundable"], cell["blockers"] = _fundable(cell, dv)
        out.append(cell)
    out.sort(key=lambda c: (_id_key(c["scope_id"]), _id_key(c["ad_id"])))
    return out


def historical_cost_per_outcome(cell: dict) -> float | None:
    n = cell["qualifying_outcomes"]
    return cell["spend_usd"] / n if n else None


def _cell_cap(cell: dict, dv: Directives) -> tuple[float, list[str]]:
    """Largest spend the scope cap and the ad limit in force allow for this cell."""
    for o in dv.cap_overrides:
        if o["ad_id"] == cell["ad_id"] and o["scope_id"] == cell["scope_id"]:
            return o["cap_usd"], ["directive"]
    cap, sources = math.inf, []
    scope = cell["scope"]
    if scope["max_spend_usd"] is not None:
        cap, sources = scope["max_spend_usd"], [scope["scope_id"]]
    for lim in cell["limits"]:
        if lim["state"] != "current":
            continue
        bounds = []
        if lim["max_spend_usd"] is not None:
            bounds.append(lim["max_spend_usd"])
        cpo = historical_cost_per_outcome(cell)
        if lim["remaining_capacity"] is not None:
            if lim["remaining_capacity"] == 0:
                bounds.append(0.0)
            elif cpo is not None:
                bounds.append(math.floor(lim["remaining_capacity"] * cpo))
        for b in bounds:
            if b < cap:
                cap, sources = b, [lim["limit_id"]]
    return cap, sources


def _fundable(cell: dict, dv: Directives) -> tuple[bool, list[str]]:
    blockers = []
    if cell["scope"]["eligible"] != 1:
        blockers.append("scope not eligible")
    if cell["primary"]["status"] != "confirmed":
        blockers.append(f"primary {cell['primary']['status']}")
    if cell["secondary"]["status"] != "confirmed":
        blockers.append(f"secondary {cell['secondary']['status']}")
    elif cell["secondary"]["meets_limit"] is not True:
        blockers.append("secondary limit missed")
    if cell["cap_usd"] <= 0:
        blockers.append("spend cap is zero")
    if dv.min_confirmed_outcomes is not None and (cell["qualifying_outcomes"] or 0) < dv.min_confirmed_outcomes:
        blockers.append(f"fewer than {dv.min_confirmed_outcomes} confirmed outcomes")
    for e in dv.exclude:
        if e["ad_id"] == cell["ad_id"] and e.get("scope_id") in (None, "", cell["scope_id"]):
            blockers.append(f"excluded: {e['reason']}" if e["reason"] else "excluded")
    return (not blockers), blockers


def efficiency(req: Request, cell: dict) -> float:
    """Higher is better. Ranks cells for the greedy booking."""
    p = cell["primary"]["value"]
    if p is None:
        return -math.inf
    if req.objective == "cost_per_outcome":
        return -p
    return p / cell["spend_usd"] if cell["spend_usd"] else p


def allocate(req: Request, cells: list[dict], directives: Directives | None = None) -> list[dict]:
    """Greedy booking: best fundable cell first, within ad caps, scope caps, shared caps and the budget.

    Once the best cell in a scope has used the scope's cap nothing else fits
    there, so a second ad is booked in a scope only when an ad-level limit
    stops the leader short of the scope cap.
    """
    dv = directives or Directives()
    remaining = float(req.budget_usd)
    scope_left: dict[str, float] = {}
    shared_left = [c["cap_usd"] for c in dv.shared_caps]
    ranked = sorted((c for c in cells if c["fundable"]),
                    key=lambda c: (-efficiency(req, c), _id_key(c["scope_id"]), _id_key(c["ad_id"])))
    allocations = []
    for cell in ranked:
        if req.objective == "net_value" and (cell["primary"]["value"] or 0) <= 0:
            continue
        sid = cell["scope_id"]
        if sid not in scope_left:
            cap = cell["scope"]["max_spend_usd"]
            scope_left[sid] = math.inf if cap is None else cap
        groups = [i for i, c in enumerate(dv.shared_caps) if cell["ad_id"] in c["ad_ids"]]
        amount = min([remaining, scope_left[sid], cell["cap_usd"]] + [shared_left[i] for i in groups])
        if amount <= 0 or not math.isfinite(amount):
            continue
        allocations.append({"ad_variant_id": cell["ad_id"], "scope": {"scope_id": sid}, "allocation_usd": clean(amount)})
        remaining -= amount
        scope_left[sid] -= amount
        for i in groups:
            shared_left[i] -= amount
    return allocations


def metric_row(cell: dict) -> dict:
    """decision_metrics_json entry for a cell."""
    p, s = cell["primary"], cell["secondary"]
    return {
        "ad_variant_id": cell["ad_id"],
        "scope": {"scope_id": cell["scope_id"]},
        "spend_usd": clean(cell["spend_usd"]),
        "qualifying_outcomes": cell["qualifying_outcomes"],
        "primary": {"name": p["name"], "value": clean(p["value"]), "unit": p["unit"], "status": p["status"]},
        "secondary": {"name": s["name"], "value": clean(s["value"]), "unit": "percent", "status": s["status"],
                      "operator": s["operator"], "limit": clean(s["limit"]), "meets_limit": s["meets_limit"],
                      "numerator": s["numerator"], "denominator": s["denominator"]},
    }
