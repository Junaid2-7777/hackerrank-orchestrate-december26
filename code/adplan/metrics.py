"""Metric arithmetic from the supplied reports, cut off at the request's as_of."""
from __future__ import annotations

import re

from .data import Request, Store, _id_key

OPS = {
    "<=": lambda v, lim: v <= lim,
    ">=": lambda v, lim: v >= lim,
    "<": lambda v, lim: v < lim,
    ">": lambda v, lim: v > lim,
}

PRIMARY_UNITS = {
    "cost_per_outcome": "USD",
    "net_value": "USD",
    "max_confirmed_outcomes": "count",
}

# Snapshot definitions that describe an operational or planning view, not the
# signed qualifying count. They never replace a signed snapshot.
NON_QUALIFYING = re.compile(r"dashboard|operational|provisional|planning|placeholder|rolling", re.I)


def clean(value: float | None, digits: int = 2):
    """Round for output and drop a trailing .0 only when the value is integral."""
    if value is None:
        return None
    r = round(float(value) + 0.0, digits)
    return int(r) if r == int(r) else r


def meets(operator: str, limit_pct: float, numerator: int, denominator: int) -> bool:
    """Compare on exact counts so rounding never flips a pass or a fail."""
    return OPS[operator](numerator * 100.0, limit_pct * denominator)


def at_limit(operator: str, limit_pct: float, numerator: int | None, denominator: int | None) -> bool:
    """The result equals the limit exactly (on counts), which meets an inclusive "<=" or ">=" limit."""
    if operator not in ("<=", ">=") or numerator is None or not denominator:
        return False
    return abs(numerator * 100.0 - limit_pct * denominator) < 1e-9


def visible(rows: list[dict], as_of: str, id_field: str = "report_id") -> list[dict]:
    return sorted((r for r in rows if r["reported_on"] <= as_of), key=lambda r: (r["reported_on"], _id_key(r[id_field])))


def hidden(rows: list[dict], as_of: str) -> list[dict]:
    return [r for r in rows if r["reported_on"] > as_of]


def is_operational(definition: str | None) -> bool:
    if not definition or definition.lower().startswith("signed"):
        return False
    return bool(NON_QUALIFYING.search(definition))


def outcome_state(store: Store, req: Request, delivery_id: str, override_report_id: str | None = None) -> dict:
    """Snapshot of the qualifying outcome that governs one delivery at the cutoff.

    Default choice: the latest visible snapshot of the success event, ignoring
    operational or dashboard exports when a signed or plain snapshot exists.
    An override that names no visible snapshot of the success event for this
    delivery is not applied, and is recorded in "override_ignored" so the
    verifier can say so instead of dropping it silently.
    """
    rows = [r for r in store.outcomes_by_delivery.get(delivery_id, []) if r["event"] == req.success_event]
    vis = visible(rows, req.as_of)
    n_hidden = len(hidden(rows, req.as_of))
    if not vis:
        return {"status": "unavailable", "count": None, "report_id": None, "settles_on": None, "reported_on": None,
                "definition": None, "snapshots": [], "hidden_after_cutoff": n_hidden, "override_ignored": override_report_id or None}
    signed = [r for r in vis if not is_operational(r["measurement_definition"])]
    chosen = (signed or vis)[-1]
    ignored = None
    if override_report_id:
        match = [r for r in vis if r["report_id"] == override_report_id]
        if match:
            chosen = match[0]
        else:
            ignored = override_report_id
    snapshots = [{
        "report_id": r["report_id"], "count": r["count"], "reported_on": r["reported_on"], "settles_on": r["settles_on"],
        "definition": r["measurement_definition"], "selected": r is chosen,
        "operational": is_operational(r["measurement_definition"]),
    } for r in vis]
    return {
        "status": "pending" if chosen["count"] is None else "confirmed",
        "count": chosen["count"],
        "report_id": chosen["report_id"],
        "reported_on": chosen["reported_on"],
        "settles_on": chosen["settles_on"],
        "definition": chosen["measurement_definition"],
        "snapshots": snapshots,
        "hidden_after_cutoff": n_hidden,
        "override_ignored": ignored,
    }


def secondary_state(store: Store, req: Request, delivery_id: str) -> dict:
    """Latest visible snapshot of the request's secondary metric for one delivery."""
    all_rows = store.secondary_by_delivery.get(delivery_id, [])
    rows = [r for r in all_rows if r["metric"] == req.secondary_metric]
    other = [{"report_id": r["report_id"], "metric": r["metric"], "numerator": r["numerator"],
              "denominator": r["denominator"], "reported_on": r["reported_on"]}
             for r in visible([r for r in all_rows if r["metric"] != req.secondary_metric], req.as_of)]
    vis = visible(rows, req.as_of)
    base = {"operator": req.secondary_operator, "limit": req.secondary_limit_pct, "other_metrics": other,
            "hidden_after_cutoff": len(hidden(rows, req.as_of))}
    if not vis:
        return {**base, "status": "unavailable", "value": None, "numerator": None, "denominator": None,
                "report_id": None, "settles_on": None, "reported_on": None, "window_days": None,
                "meets_limit": None, "snapshots": []}
    last = vis[-1]
    num, den = last["numerator"], last["denominator"]
    if num is None:
        status, value, ok = "pending", None, None
    elif not den:
        status, value, ok = "unavailable", None, None
    else:
        status, value, ok = "confirmed", num / den * 100.0, meets(req.secondary_operator, req.secondary_limit_pct, num, den)
    snapshots = [{"report_id": r["report_id"], "numerator": r["numerator"], "denominator": r["denominator"],
                  "window_days": r["window_days"], "reported_on": r["reported_on"], "settles_on": r["settles_on"],
                  "selected": r is last} for r in vis]
    return {**base, "status": status, "value": value, "numerator": num, "denominator": den,
            "report_id": last["report_id"], "reported_on": last["reported_on"], "settles_on": last["settles_on"],
            "window_days": last["window_days"], "meets_limit": ok, "snapshots": snapshots}


def primary_value(req: Request, spend: float, outcomes: int | None, unit_value: float | None = None,
                  subtract_incentive: bool = True) -> float | None:
    if outcomes is None:
        return None
    if req.objective == "cost_per_outcome":
        return spend / outcomes if outcomes > 0 else None
    if req.objective == "net_value":
        value = unit_value if unit_value is not None else req.outcome_value_usd
        if value is None:
            return None
        incentive = (req.incentive_cost_usd or 0.0) if subtract_incentive else 0.0
        return outcomes * (value - incentive) - spend
    if req.objective == "max_confirmed_outcomes":
        return float(outcomes)
    raise ValueError(f"unknown objective {req.objective}")


def funnel_states(store: Store, req: Request, delivery_id: str) -> list[dict]:
    """Latest visible snapshot of every event other than the success event."""
    by_event: dict[str, list[dict]] = {}
    for r in store.outcomes_by_delivery.get(delivery_id, []):
        if r["event"] != req.success_event:
            by_event.setdefault(r["event"], []).append(r)
    out = []
    for event, rows in sorted(by_event.items()):
        vis = visible(rows, req.as_of)
        if vis:
            last = vis[-1]
            out.append({"event": event, "stage": last["stage"], "count": last["count"], "report_id": last["report_id"],
                        "reported_on": last["reported_on"], "definition": last["measurement_definition"]})
    return out
