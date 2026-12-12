"""Deterministic evidence table and allocation for one request.

A "cell" is one ad variant in one client scope. The engine computes each
cell's primary and secondary metric at the cutoff, works out the spend cap
that applies to it, and books the best qualifying cells greedily.

Request-specific terms that only appear in the question text (per-ad unit
values, a shared cap, a minimum outcome count, a creative that fails a slot
requirement) enter through `Directives`: from the model, or parsed from the
request by `terms.py` and merged in by `evidence.build_pack`.
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field

from .data import Request, Store, _id_key
from .metrics import PRIMARY_UNITS, clean, meets, outcome_state, primary_value, secondary_state

# Directive amounts are dollars or counts for one request. Anything larger is a malformed value, not a term.
MAX_DIRECTIVE_NUMBER = 1e9


def _decoded(value, what: str):
    """Models sometimes send a nested object as a JSON string. Decode it, or say which field is wrong."""
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            raise ValueError(f"{what} must be JSON, got the string {text[:80]!r}") from None
    return value


def _mapping(value, what: str) -> dict:
    value = _decoded(value, what)
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError(f"{what} must be an object, got {type(value).__name__}")
    return value


def _entries(value, what: str) -> list:
    value = _decoded(value, what)
    if value is None:
        return []
    if isinstance(value, dict):
        return [value]
    if not isinstance(value, list):
        raise ValueError(f"{what} must be a list, got {type(value).__name__}")
    return value


def _number(value, what: str) -> float:
    if isinstance(value, str):
        try:
            value = float(value.strip().replace("$", "").replace(",", ""))
        except ValueError:
            raise ValueError(f"{what} must be a number, got {value!r}") from None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{what} must be a number, got {value!r}")
    value = float(value)
    if not math.isfinite(value) or abs(value) > MAX_DIRECTIVE_NUMBER:
        raise ValueError(f"{what} must be a finite number, got {value!r}")
    return value


def _ident(value, what: str) -> str:
    if isinstance(value, str) and value.strip():
        return value.strip()
    raise ValueError(f"{what} must be a record ID string, got {value!r}")


def _ident_list(value, what: str) -> list[str]:
    value = _decoded(value, what) if isinstance(value, str) and value.strip().startswith("[") else value
    if isinstance(value, str):                       # "ad_135, ad_136"
        value = [v for v in re.split(r"[\s,;+]+", value) if v]
    if not isinstance(value, list) or not value:
        raise ValueError(f"{what} must be a non-empty list of IDs, got {value!r}")
    return [_ident(v, what) for v in value]


def _flag(value, what: str, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    if isinstance(value, str) and value.strip().lower() in ("true", "false", "yes", "no", "1", "0"):
        return value.strip().lower() in ("true", "yes", "1")
    raise ValueError(f"{what} must be true or false, got {value!r}")


def _text(value) -> str:
    return "" if value is None else str(value)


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
    def from_dict(cls, raw: dict | str | None) -> "Directives":
        """Parse directives from a tool call.

        Takes the object, or the same object as a JSON string. A field with the
        wrong type, or a number that is not finite, raises ValueError naming the
        field, so the model gets an error it can fix instead of a crash.
        """
        raw = _mapping(raw, "directives")
        unit_values = {_ident(k, "unit_values key"): _number(v, f"unit_values[{k!r}]")
                       for k, v in _mapping(raw.get("unit_values"), "unit_values").items()}
        minimum = raw.get("min_confirmed_outcomes")
        shared_caps = []
        for i, c in enumerate(_entries(raw.get("shared_caps"), "shared_caps")):
            c = _mapping(c, f"shared_caps[{i}]")
            if c.get("cap_usd") is None:
                raise ValueError(f"shared_caps[{i}] needs cap_usd")
            shared_caps.append({"ad_ids": _ident_list(c.get("ad_ids"), f"shared_caps[{i}].ad_ids"),
                                "cap_usd": _number(c["cap_usd"], f"shared_caps[{i}].cap_usd"), "reason": _text(c.get("reason"))})
        exclude = []
        for i, e in enumerate(_entries(raw.get("exclude"), "exclude")):
            if isinstance(e, str):                   # a bare ad ID
                e = {"ad_id": e}
            e = _mapping(e, f"exclude[{i}]")
            scope = e.get("scope_id")
            exclude.append({"ad_id": _ident(e.get("ad_id"), f"exclude[{i}].ad_id"),
                            "scope_id": None if scope in (None, "") else _ident(scope, f"exclude[{i}].scope_id"),
                            "reason": _text(e.get("reason"))})
        cap_overrides = []
        for i, c in enumerate(_entries(raw.get("cap_overrides"), "cap_overrides")):
            c = _mapping(c, f"cap_overrides[{i}]")
            if c.get("cap_usd") is None:
                raise ValueError(f"cap_overrides[{i}] needs cap_usd")
            cap_overrides.append({"ad_id": _ident(c.get("ad_id"), f"cap_overrides[{i}].ad_id"),
                                  "scope_id": _ident(c.get("scope_id"), f"cap_overrides[{i}].scope_id"),
                                  "cap_usd": _number(c["cap_usd"], f"cap_overrides[{i}].cap_usd"), "reason": _text(c.get("reason"))})
        return cls(
            unit_values=unit_values,
            subtract_incentive=_flag(raw.get("subtract_incentive"), "subtract_incentive", True),
            min_confirmed_outcomes=None if minimum in (None, "") else int(_number(minimum, "min_confirmed_outcomes")),
            shared_caps=shared_caps,
            exclude=exclude,
            cap_overrides=cap_overrides,
            report_overrides={_ident(k, "report_overrides key"): _ident(v, f"report_overrides[{k!r}]")
                              for k, v in _mapping(raw.get("report_overrides"), "report_overrides").items()},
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
