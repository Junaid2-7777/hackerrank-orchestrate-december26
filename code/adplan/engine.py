"""Deterministic evidence table and allocation for one request.

A "cell" is one ad variant in one client scope. The engine computes each
cell's primary and secondary metric at the cutoff, works out the spend cap
that applies to it, and books the best qualifying cells greedily.

Request-specific terms that only appear in the question text (per-ad unit
values, a shared cap, a minimum outcome count, a creative that fails a slot
requirement, a worst-case secondary, fixed booking options) enter through
`Directives`: from the model, or parsed from the request by `terms.py` and
merged in by `evidence.build_pack`.

Booking has three modes (`plan_booking`):

- greedy: the default, best fundable cell first
- single block: the fundable cells are indivisible blocks and at most one may be bought; the block with the best
  projected result is booked at exactly its signed price
- fixed options: the question offers fixed option sets that cannot be prorated; the feasible set with the best
  projected result is booked exactly

Exact ties that the booking breaks only by ID order are reported, never hidden.
"""
from __future__ import annotations

import itertools
import json
import math
import re
from dataclasses import dataclass, field

from .data import Request, Store, _id_key
from .metrics import PRIMARY_UNITS, clean, meets, outcome_state, primary_value, secondary_state

# Directive amounts are dollars or counts for one request. Anything larger is a malformed value, not a term.
MAX_DIRECTIVE_NUMBER = 1e9
# Two cells whose ranking metrics differ by less than this are tied: only the ID order separates them.
TIE_TOLERANCE = 1e-9
# Dollar tolerance for an amount that must equal a quoted price.
AMOUNT_EPS = 0.005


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


def _count(value, what: str) -> int:
    number = _number(value, what)
    if number < 0 or number != int(number):
        raise ValueError(f"{what} must be a whole number of at least 0, got {value!r}")
    return int(number)


def _usd(value, what: str) -> float:
    """A cap or a unit value in dollars: finite and not negative."""
    number = _number(value, what)
    if number < 0:
        raise ValueError(f"{what} must not be negative, got {value!r}")
    return number


def _secondary_overrides(value) -> dict[str, dict]:
    out = {}
    for k, v in _mapping(value, "secondary_overrides").items():
        key = _ident(k, "secondary_overrides key")
        v = _mapping(v, f"secondary_overrides[{k!r}]")
        num = _count(v.get("numerator"), f"secondary_overrides[{k!r}].numerator")
        den = _count(v.get("denominator"), f"secondary_overrides[{k!r}].denominator")
        if den == 0 or num > den:
            raise ValueError(f"secondary_overrides[{k!r}] needs 0 <= numerator <= denominator and a denominator above 0")
        out[key] = {"numerator": num, "denominator": den, "basis": _text(v.get("basis"))}
    return out


# Every key a directives object may carry. The model's tool schema offers the first seven; cap_overrides is read
# only so old traces replay (it can only lower a cap), and fixed_options is only ever parsed from the question.
MODEL_DIRECTIVE_KEYS = ("unit_values", "subtract_incentive", "min_confirmed_outcomes", "shared_caps", "exclude",
                        "report_overrides", "secondary_overrides")
DIRECTIVE_KEYS = MODEL_DIRECTIVE_KEYS + ("cap_overrides", "fixed_options")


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
    # delivery_id -> {"numerator", "denominator", "basis"}: a projected secondary for a delivery whose selected
    # secondary is still pending, such as the worst case of a fixed cohort the question describes.
    secondary_overrides: dict[str, dict] = field(default_factory=dict)
    # Fixed booking options read from the question by terms.py (never sent by the model):
    # {"options": [{"name", "lines": [{"ad_id", "scope_id", "allocation_usd", "outcomes", "secondary_numerator",
    #  "secondary_denominator"}]}], "market_cap_pct": float | None, "source_id": case_id}
    fixed_options: dict = field(default_factory=dict)

    @classmethod
    def from_dict(cls, raw: dict | str | None) -> "Directives":
        """Parse directives from a tool call.

        Takes the object, or the same object as a JSON string. A field with the
        wrong type, a number that is not finite, a negative cap or unit value, or
        a key that is not a directive (a misspelt "exclusions") raises ValueError
        naming the field, so the model gets an error it can fix instead of a crash
        or a directive that is silently dropped.
        """
        raw = _mapping(raw, "directives")
        unknown = sorted(str(k) for k in raw if k not in DIRECTIVE_KEYS)
        if unknown:
            raise ValueError(f"unknown directive key(s) {', '.join(repr(k) for k in unknown)}; the directive keys are "
                             f"{', '.join(MODEL_DIRECTIVE_KEYS)}")
        unit_values = {_ident(k, "unit_values key"): _usd(v, f"unit_values[{k!r}]")
                       for k, v in _mapping(raw.get("unit_values"), "unit_values").items()}
        minimum = raw.get("min_confirmed_outcomes")
        shared_caps = []
        for i, c in enumerate(_entries(raw.get("shared_caps"), "shared_caps")):
            c = _mapping(c, f"shared_caps[{i}]")
            if c.get("cap_usd") is None:
                raise ValueError(f"shared_caps[{i}] needs cap_usd")
            shared_caps.append({"ad_ids": _ident_list(c.get("ad_ids"), f"shared_caps[{i}].ad_ids"),
                                "cap_usd": _usd(c["cap_usd"], f"shared_caps[{i}].cap_usd"), "reason": _text(c.get("reason"))})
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
                                  "cap_usd": _usd(c["cap_usd"], f"cap_overrides[{i}].cap_usd"), "reason": _text(c.get("reason"))})
        if _decoded(raw.get("fixed_options"), "fixed_options"):
            raise ValueError("fixed_options is read from the question by the harness; leave it out")
        return cls(
            unit_values=unit_values,
            subtract_incentive=_flag(raw.get("subtract_incentive"), "subtract_incentive", True),
            min_confirmed_outcomes=None if minimum in (None, "") else int(_number(minimum, "min_confirmed_outcomes")),
            shared_caps=shared_caps,
            exclude=exclude,
            cap_overrides=cap_overrides,
            report_overrides={_ident(k, "report_overrides key"): _ident(v, f"report_overrides[{k!r}]")
                              for k, v in _mapping(raw.get("report_overrides"), "report_overrides").items()},
            secondary_overrides=_secondary_overrides(raw.get("secondary_overrides")),
        )

    def to_dict(self) -> dict:
        return {
            "unit_values": self.unit_values, "subtract_incentive": self.subtract_incentive,
            "min_confirmed_outcomes": self.min_confirmed_outcomes, "shared_caps": self.shared_caps,
            "exclude": self.exclude, "cap_overrides": self.cap_overrides, "report_overrides": self.report_overrides,
            "secondary_overrides": self.secondary_overrides, "fixed_options": self.fixed_options,
        }

    def non_default(self) -> dict:
        """The fields that differ from the default rules, as to_dict writes them. Compared per key with the defaults,
        so min_confirmed_outcomes 1 is kept (1 == True would drop it in a filter on falsy or True values)."""
        base = Directives().to_dict()
        return {k: v for k, v in self.to_dict().items() if v != base[k]}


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
    for s in ("unavailable", "pending", "projected"):
        if s in statuses:
            return s
    return "confirmed"


def _secondary(store: Store, req: Request, delivery_id: str, dv: Directives) -> dict:
    """The delivery's secondary at the cutoff. A pending result with a secondary override becomes `projected`:
    the override's counts, compared with the limit on exact counts. A settled result is never overridden."""
    state = secondary_state(store, req, delivery_id)
    override = dv.secondary_overrides.get(delivery_id)
    if override is None or state["status"] != "pending":
        return state
    num, den = override["numerator"], override["denominator"]
    return {**state, "status": "projected", "numerator": num, "denominator": den, "value": num / den * 100.0,
            "meets_limit": meets(req.secondary_operator, req.secondary_limit_pct, num, den),
            "override": override.get("basis") or "secondary override"}


def _block_price(lim: dict) -> float | None:
    """The signed price of an indivisible block, when the limit's reason says it is one: the limit's max spend,
    or the "$N total" its reason quotes."""
    from .terms import block_quote, is_block_limit  # terms imports this module, so the import waits until a call

    if not is_block_limit(lim["reason"]):
        return None
    return lim["max_spend_usd"] if lim["max_spend_usd"] is not None else block_quote(lim["reason"])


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
                "secondary": _secondary(store, req, d["delivery_id"], dv),
            })
    out = []
    for cell in cells.values():
        dl = cell["deliveries"]
        spend = sum(x["delivery"]["spend_usd"] for x in dl)
        o_status = _combine([x["outcome"]["status"] for x in dl])
        s_status = _combine([x["secondary"]["status"] for x in dl])
        outcomes = sum(x["outcome"]["count"] for x in dl) if o_status == "confirmed" else None
        num = den = s_value = ok = None
        if s_status in ("confirmed", "projected"):
            num = sum(x["secondary"]["numerator"] for x in dl)
            den = sum(x["secondary"]["denominator"] for x in dl)
            s_value = num / den * 100.0
            ok = meets(req.secondary_operator, req.secondary_limit_pct, num, den)
        p_value = primary_value(req, spend, outcomes, dv.unit_values.get(cell["ad_id"]), dv.subtract_incentive)
        p_status = o_status
        if o_status == "confirmed" and p_value is None:
            p_status = "unavailable"   # zero outcomes for a cost, or no unit value for net value
        secondary = {"name": req.secondary_metric, "value": s_value, "unit": "percent", "status": s_status,
                     "operator": req.secondary_operator, "limit": req.secondary_limit_pct, "meets_limit": ok,
                     "numerator": num, "denominator": den}
        if s_status == "projected":
            secondary["override"] = "; ".join(dict.fromkeys(x["secondary"]["override"] for x in dl if x["secondary"].get("override")))
        cell.update({
            "spend_usd": spend,
            "qualifying_outcomes": outcomes,
            "outcome_status": o_status,
            "primary": {"name": req.objective, "value": p_value, "unit": PRIMARY_UNITS[req.objective], "status": p_status},
            "secondary": secondary,
            "limits": limit_states(store, req, cell["scope_id"], cell["ad_id"]),
        })
        cell["cap_usd"], cell["cap_sources"] = _cell_cap(cell, dv)
        cell["block_usd"] = next((p for lim in cell["limits"] if lim["state"] == "current"
                                  for p in [_block_price(lim)] if p is not None), None)
        cell["fundable"], cell["blockers"] = _fundable(req, cell, dv)
        out.append(cell)
    out.sort(key=lambda c: (_id_key(c["scope_id"]), _id_key(c["ad_id"])))
    return out


def historical_cost_per_outcome(cell: dict) -> float | None:
    n = cell["qualifying_outcomes"]
    return cell["spend_usd"] / n if n else None


def block_projection(cell: dict) -> int | None:
    """Outcomes an indivisible block projects: its price over the cell's historical spend, times the cell's
    confirmed outcomes, rounded down (the rule the block questions state)."""
    block, n, spend = cell.get("block_usd"), cell["qualifying_outcomes"], cell["spend_usd"]
    if block is None or n is None or not spend:
        return None
    return math.floor(block * n / spend + 1e-9)


def _cell_cap(cell: dict, dv: Directives) -> tuple[float, list[str]]:
    """Largest spend the scope cap and the ad limit in force allow for this cell. A cap override can only lower
    that cap: no directive raises a signed limit or opens a zero cap."""
    cap, sources = record_cap(cell)
    for o in dv.cap_overrides:
        if o["ad_id"] == cell["ad_id"] and o["scope_id"] == cell["scope_id"] and o["cap_usd"] < cap:
            cap, sources = o["cap_usd"], ["directive"]
    return cap, sources


def record_cap(cell: dict) -> tuple[float, list[str]]:
    """The cell's cap from the records alone: the scope cap and the bounds of the ad limit in force."""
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


def _fundable(req: Request, cell: dict, dv: Directives) -> tuple[bool, list[str]]:
    blockers = []
    p, s = cell["primary"], cell["secondary"]
    if cell["scope"]["eligible"] != 1:
        blockers.append("scope not eligible")
    if p["status"] != "confirmed":
        blockers.append(f"primary {p['status']}")
    elif req.objective == "net_value" and (p["value"] or 0) <= 0:
        # A booking cannot beat its history here: projected net value is at most (budget / spend) x historical net.
        blockers.append("net value is not positive")
    if s["status"] == "projected" and s.get("override"):
        if s["meets_limit"] is not True:
            blockers.append("projected secondary limit missed")
    elif s["status"] != "confirmed":
        blockers.append(f"secondary {s['status']}")
    elif s["meets_limit"] is not True:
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


def _label(ad_id: str, scope_id: str) -> str:
    return f"{ad_id}@{scope_id}"


def _alloc_key(allocations: list[dict]) -> list[tuple]:
    return sorted((a["ad_variant_id"], a["scope"]["scope_id"], a["allocation_usd"]) for a in allocations)


def allocate(req: Request, cells: list[dict], directives: Directives | None = None) -> list[dict]:
    """The booking under the default rules and `directives`: see `plan_booking`."""
    return plan_booking(req, cells, directives)["allocations"]


def plan_booking(req: Request, cells: list[dict], directives: Directives | None = None) -> dict:
    """{"mode", "allocations", "ties"}: the booking and every exact tie that only the ID order decided.

    - fixed options, when the question's fixed booking options were parsed (`fixed_options`)
    - single block, when the fundable cells are indivisible blocks of which at most one may be bought
    - greedy otherwise
    """
    dv = directives or Directives()
    if dv.fixed_options.get("options"):
        return _book_fixed_options(req, cells, dv)
    if single_block_mode(req, cells):
        return _book_single_block(req, cells, dv)
    ranked = _ranked(req, cells)
    allocations = _greedy(req, ranked, dv)
    return {"mode": "greedy", "allocations": allocations, "ties": _greedy_ties(req, ranked, dv, allocations)}


def _greedy(req: Request, ranked: list[dict], dv: Directives) -> list[dict]:
    """Greedy booking: best fundable cell first, within ad caps, scope caps, shared caps and the budget.

    Once the best cell in a scope has used the scope's cap nothing else fits
    there, so a second ad is booked in a scope only when an ad-level limit
    stops the leader short of the scope cap. An indivisible block is booked at
    exactly its price or not at all.
    """
    remaining = float(req.budget_usd)
    scope_left: dict[str, float] = {}
    shared_left = [c["cap_usd"] for c in dv.shared_caps]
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
        if cell.get("block_usd") is not None:
            if amount + AMOUNT_EPS < cell["block_usd"]:
                continue
            amount = cell["block_usd"]
        if amount <= 0 or not math.isfinite(amount):
            continue
        allocations.append({"ad_variant_id": cell["ad_id"], "scope": {"scope_id": sid}, "allocation_usd": clean(amount)})
        remaining -= amount
        scope_left[sid] -= amount
        for i in groups:
            shared_left[i] -= amount
    return allocations


def _ranked(req: Request, cells: list[dict]) -> list[dict]:
    return sorted((c for c in cells if c["fundable"]), key=lambda c: (-efficiency(req, c), _id_key(c["scope_id"]), _id_key(c["ad_id"])))


def acceptable_bookings(req: Request, cells: list[dict], directives: Directives | None = None) -> list[list[dict]]:
    """The booking `plan_booking` gives, then every booking an exact tie allows instead: the same rules with one run of
    equally ranked cells taken in another order (greedy), another of the equally projected blocks (single block), or
    another of the equally projected option sets (fixed options). The ID order picked the first; any of them follows
    the records, so a plan may book any of them."""
    dv = directives or Directives()
    base = plan_booking(req, cells, dv)
    out = [base["allocations"]]
    if base["ties"]:
        if base["mode"] == "fixed_options":
            scored = [(s, o) for o in fixed_option_sets(req, cells, dv) if o["feasible"]
                      for s in [_option_score(req, o, dv)] if s is not None]
            best = max(s for s, _ in scored)
            out += [option_set_allocations(o) for s, o in scored if abs(s - best) < TIE_TOLERANCE]
        elif base["mode"] == "single_block":
            by_label = {_label(c["ad_id"], c["scope_id"]): c for c in cells}
            out += [[{"ad_variant_id": c["ad_id"], "scope": {"scope_id": c["scope_id"]}, "allocation_usd": clean(c["block_usd"])}]
                    for tie in base["ties"] for c in (by_label[label] for label in tie["cells"])]
        else:
            ranked = _ranked(req, cells)
            effs = [efficiency(req, c) for c in ranked]
            i = 0
            while i < len(ranked):
                j = i + 1
                while j < len(ranked) and abs(effs[j] - effs[i]) < TIE_TOLERANCE:
                    j += 1
                if j - i > 1:
                    run = ranked[i:j]
                    orders = itertools.permutations(run) if len(run) <= 4 else [run[::-1]]
                    out += [_greedy(req, ranked[:i] + list(order) + ranked[j:], dv) for order in orders]
                i = j
    unique: dict[tuple, list[dict]] = {}
    for allocations in out:
        unique.setdefault(tuple(_alloc_key(allocations)), allocations)
    return list(unique.values())


def _tie(req: Request, tied: list[dict], value, allocations: list[dict]) -> dict:
    booked = {(a["ad_variant_id"], a["scope"]["scope_id"]) for a in allocations}
    return {"cells": [_label(c["ad_id"], c["scope_id"]) for c in tied], "metric": req.objective, "value": clean(value),
            "booked": [_label(c["ad_id"], c["scope_id"]) for c in tied if (c["ad_id"], c["scope_id"]) in booked]}


def _greedy_ties(req: Request, ranked: list[dict], dv: Directives, allocations: list[dict]) -> list[dict]:
    """Runs of equally ranked cells whose order changes the booking: reversing the run books something else, so
    the booking rests on ID order alone. Equal cells that are all booked in full either way are not ties."""
    effs = [efficiency(req, c) for c in ranked]
    base = _alloc_key(allocations)
    ties, i = [], 0
    while i < len(ranked):
        j = i + 1
        while j < len(ranked) and abs(effs[j] - effs[i]) < TIE_TOLERANCE:
            j += 1
        if j - i > 1:
            flipped = ranked[:i] + ranked[i:j][::-1] + ranked[j:]
            if _alloc_key(_greedy(req, flipped, dv)) != base:
                run = ranked[i:j]
                tie = _tie(req, run, run[0]["primary"]["value"], allocations)
                if len({clean(c["primary"]["value"]) for c in run}) > 1:
                    # Equal per historical dollar, different totals: the ranking metric is the per-dollar figure.
                    tie["metric"], tie["value"] = f"{req.objective} per historical dollar", clean(effs[i])
                ties.append(tie)
        i = j
    return ties


# -- indivisible blocks ----------------------------------------------------------


def single_block_mode(req: Request, cells: list[dict]) -> bool:
    """At most one indivisible block may be bought: some fundable cell is a block, and the question says
    "at most one (complete) block" or every fundable cell is a block."""
    from .terms import single_block_requested  # terms imports this module

    fundable = [c for c in cells if c["fundable"]]
    if not any(c.get("block_usd") is not None for c in fundable):
        return False
    return single_block_requested(req) or all(c.get("block_usd") is not None for c in fundable)


def _fits(req: Request, cell: dict, amount: float, dv: Directives) -> bool:
    caps = [req.budget_usd, cell["cap_usd"]]
    if cell["scope"]["max_spend_usd"] is not None:
        caps.append(cell["scope"]["max_spend_usd"])
    caps += [c["cap_usd"] for c in dv.shared_caps if cell["ad_id"] in c["ad_ids"]]
    return all(amount <= cap + AMOUNT_EPS for cap in caps)


def block_score(req: Request, cell: dict, dv: Directives) -> float | None:
    """How good one block is for the objective (higher is better), from its rounded-down projection:
    projected outcomes, minus the projected cost per outcome, or the projected net value. None when the
    block projects nothing usable (no outcome, or a net value that is not positive)."""
    n = block_projection(cell)
    if not n:
        return None
    block = cell["block_usd"]
    if req.objective == "max_confirmed_outcomes":
        return float(n)
    if req.objective == "cost_per_outcome":
        return -block / n
    net = primary_value(req, block, n, dv.unit_values.get(cell["ad_id"]), dv.subtract_incentive)
    return net if net is not None and net > 0 else None


def _book_single_block(req: Request, cells: list[dict], dv: Directives) -> dict:
    """Book exactly one block, the best by its projection, at exactly its price. Blocks that do not fit the
    budget, the scope cap, the cell cap or a shared cap are out."""
    scored = []
    for c in cells:
        if c["fundable"] and c.get("block_usd") is not None and _fits(req, c, c["block_usd"], dv):
            score = block_score(req, c, dv)
            if score is not None:
                scored.append((score, c))
    if not scored:
        return {"mode": "single_block", "allocations": [], "ties": []}
    best = max(s for s, _ in scored)
    top = sorted((c for s, c in scored if abs(s - best) < TIE_TOLERANCE), key=lambda c: (_id_key(c["scope_id"]), _id_key(c["ad_id"])))
    pick = top[0]
    allocations = [{"ad_variant_id": pick["ad_id"], "scope": {"scope_id": pick["scope_id"]}, "allocation_usd": clean(pick["block_usd"])}]
    ties = [_tie(req, top, best if req.objective != "cost_per_outcome" else -best, allocations)] if len(top) > 1 else []
    return {"mode": "single_block", "allocations": allocations, "ties": ties}


# -- fixed booking options -------------------------------------------------------


def fixed_option_sets(req: Request, cells: list[dict], dv: Directives) -> list[dict]:
    """Every purchasable set of the question's fixed booking options, with its projection and feasibility.

    Each option is bought at most once, and options that share a line (the same ad in the same scope, such as a
    bundle that overlaps a standalone buy) are not combined. A set is feasible when every line is a fundable
    cell, the amounts fit the cell caps, scope caps, shared caps and the budget, the combined projected
    secondary (summed numerators over summed denominators) meets the request's limit, and each market meets any
    per-market cap the question adds.
    """
    fo = dv.fixed_options
    options = fo.get("options") or []
    by_cell = {(c["ad_id"], c["scope_id"]): c for c in cells}
    scope_caps = {c["scope_id"]: c["scope"]["max_spend_usd"] for c in cells}
    out = []
    for size in range(1, len(options) + 1):
        for combo in itertools.combinations(range(len(options)), size):
            lines = [line for i in combo for line in options[i]["lines"]]
            if len({(line["ad_id"], line["scope_id"]) for line in lines}) != len(lines):
                continue
            why = []
            for line in lines:
                cell = by_cell.get((line["ad_id"], line["scope_id"]))
                if cell is None or not cell["fundable"]:
                    why.append(f"{_label(line['ad_id'], line['scope_id'])} is not fundable")
                elif line["allocation_usd"] > cell["cap_usd"] + AMOUNT_EPS:
                    why.append(f"{_label(line['ad_id'], line['scope_id'])} ${clean(line['allocation_usd'])} is over its "
                               f"${clean(cell['cap_usd'])} cap")
            for sid in dict.fromkeys(line["scope_id"] for line in lines):
                spent = sum(line["allocation_usd"] for line in lines if line["scope_id"] == sid)
                cap = scope_caps.get(sid)
                if cap is not None and spent > cap + AMOUNT_EPS:
                    why.append(f"{sid} gets ${clean(spent)}, over its ${clean(cap)} scope cap")
                if fo.get("market_cap_pct") is not None:
                    m_num = sum(line["secondary_numerator"] for line in lines if line["scope_id"] == sid)
                    m_den = sum(line["secondary_denominator"] for line in lines if line["scope_id"] == sid)
                    if not m_den or not meets("<=", fo["market_cap_pct"], m_num, m_den):
                        why.append(f"{sid} projects {m_num}/{m_den}, over the {clean(fo['market_cap_pct'])}% per-market cap")
            for shared in dv.shared_caps:
                used = sum(line["allocation_usd"] for line in lines if line["ad_id"] in shared["ad_ids"])
                if used > shared["cap_usd"] + AMOUNT_EPS:
                    why.append(f"{'+'.join(shared['ad_ids'])} get ${clean(used)}, over their ${clean(shared['cap_usd'])} shared cap")
            spend = sum(line["allocation_usd"] for line in lines)
            if spend > req.budget_usd + AMOUNT_EPS:
                why.append(f"${clean(spend)} is over the ${clean(req.budget_usd)} budget")
            num = sum(line["secondary_numerator"] for line in lines)
            den = sum(line["secondary_denominator"] for line in lines)
            if not den or not meets(req.secondary_operator, req.secondary_limit_pct, num, den):
                why.append(f"the combined projected secondary {num}/{den} misses the "
                           f"{req.secondary_operator} {clean(req.secondary_limit_pct)}% limit")
            out.append({"names": [options[i]["name"] for i in combo], "lines": lines, "spend_usd": clean(spend),
                        "outcomes": sum(line["outcomes"] for line in lines), "secondary_numerator": num,
                        "secondary_denominator": den, "feasible": not why, "why_not": why})
    return out


def option_set_allocations(option_set: dict) -> list[dict]:
    return [{"ad_variant_id": line["ad_id"], "scope": {"scope_id": line["scope_id"]}, "allocation_usd": clean(line["allocation_usd"])}
            for line in sorted(option_set["lines"], key=lambda l: (_id_key(l["scope_id"]), _id_key(l["ad_id"])))]


def _option_score(req: Request, option_set: dict, dv: Directives) -> float | None:
    """How good a feasible option set is for the objective (higher is better), from its projected counts."""
    n, spend = option_set["outcomes"], option_set["spend_usd"]
    if n <= 0:
        return None
    if req.objective == "max_confirmed_outcomes":
        return float(n)
    if req.objective == "cost_per_outcome":
        return -spend / n
    net = -spend
    for line in option_set["lines"]:
        value = dv.unit_values.get(line["ad_id"], req.outcome_value_usd)
        if value is None:
            return None
        net += line["outcomes"] * (value - ((req.incentive_cost_usd or 0.0) if dv.subtract_incentive else 0.0))
    return net if net > 0 else None


def _book_fixed_options(req: Request, cells: list[dict], dv: Directives) -> dict:
    """Book the feasible option set with the best projection, exactly as offered."""
    scored = [(s, o) for o in fixed_option_sets(req, cells, dv) if o["feasible"]
              for s in [_option_score(req, o, dv)] if s is not None]
    if not scored:
        return {"mode": "fixed_options", "allocations": [], "ties": []}
    best = max(s for s, _ in scored)
    top = [o for s, o in scored if abs(s - best) < TIE_TOLERANCE]
    ties = []
    if len(top) > 1:
        ties.append({"cells": [" + ".join(o["names"]) for o in top], "metric": req.objective,
                     "value": clean(-best if req.objective == "cost_per_outcome" else best), "booked": [" + ".join(top[0]["names"])]})
    return {"mode": "fixed_options", "allocations": option_set_allocations(top[0]), "ties": ties}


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
