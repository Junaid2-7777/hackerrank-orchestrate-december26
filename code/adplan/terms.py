"""Terms the request states in words: rules written into the question or into a limit in force.

`auto_directives` reads the templated ones into the same `Directives` the model can send. `evidence.build_pack`
merges them with the model's directives, so the metric table, the baseline booking, the verifier, the offline
fallback and the evaluator's reference all apply them whether or not the model repeats them.

Parsed today:

- a shared cap on two ads, keeping the amount in force at the cutoff (latest effective date on or before as_of)
- per-ad contribution terms published in the question, when they are effective by the cutoff
- a contribution per qualifying order written into a limit in force

Each regex matches one dataset template and nothing else; text it does not match is left to the model.
"""
from __future__ import annotations

import dataclasses
import re
from dataclasses import dataclass, field

from .data import Request, Store, _id_key
from .engine import Directives, limit_states
from .metrics import clean

SHARED_CAP_COVERS = re.compile(r"The shared cap covers (ad_\d+) and (ad_\d+) together")
SHARED_CAP_DATED = re.compile(r"shared cap published and effective on (\d{4}-\d{2}-\d{2}) (?:was|is) \$([\d,]+(?:\.\d+)?)")
QUESTION_UNIT_VALUES = re.compile(r"published and effective on (\d{4}-\d{2}-\d{2}) are \$([\d.,]+) per qualifying unit "
                                  r"for (ad_\w+) and \$([\d.,]+) for (ad_\w+)")
ALREADY_NET = "already reflect"
LIMIT_CONTRIBUTION = re.compile(r"Contribution is \$(\d+(?:\.\d+)?) per qualifying (?:order|unit)")
BEFORE_INCENTIVE = "before the per-order incentive"


def _amount(text: str) -> float:
    return float(text.rstrip(".,").replace(",", ""))


def _usd(value: float) -> str:
    """Dollars as evidence.money writes them ($110, $9.20), without importing evidence, which imports this module."""
    v = clean(value)
    return f"${v:,}" if isinstance(v, int) else f"${v:,.2f}"


@dataclass
class AutoTerms:
    """Directives parsed from the request, plus what was parsed and anything that could not be applied."""

    directives: Directives = field(default_factory=Directives)
    sets_subtract_incentive: bool = False      # the subtract_incentive in `directives` was stated, not defaulted
    terms: list[dict] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        """The pack's `auto_terms`: only the fields a term set, the parsed terms and the flags. JSON-safe."""
        dv = self.directives
        directives = {k: v for k, v in (("unit_values", dv.unit_values), ("shared_caps", dv.shared_caps),
                                        ("exclude", dv.exclude)) if v}
        if self.sets_subtract_incentive:
            directives["subtract_incentive"] = dv.subtract_incentive
        return {"directives": directives, "terms": self.terms, "flags": self.flags}


def _shared_cap(req: Request, auto: AutoTerms) -> None:
    covers = SHARED_CAP_COVERS.search(req.question)
    if not covers:
        return
    ad_ids = list(covers.groups())
    dated = sorted((d, _amount(a)) for d, a in SHARED_CAP_DATED.findall(req.question))
    in_force = [x for x in dated if x[0] <= req.as_of]
    if not in_force:
        auto.flags.append(f"The question names a shared cap for {' and '.join(ad_ids)} but no amount in force at the cutoff "
                          "could be read from it; read the question for the cap.")
        return
    effective_on, cap = in_force[-1]
    auto.directives.shared_caps.append({"ad_ids": ad_ids, "cap_usd": cap,
                                        "reason": f"shared cap in force at the cutoff, effective {effective_on} (question)"})
    auto.terms.append({"kind": "shared_cap", "ad_ids": ad_ids, "cap_usd": cap, "effective_on": effective_on,
                       "superseded": [{"cap_usd": a, "effective_on": d} for d, a in in_force[:-1]],
                       "not_yet_in_force": [{"cap_usd": a, "effective_on": d} for d, a in dated if d > req.as_of],
                       "source_id": req.case_id})


def _question_unit_values(req: Request, auto: AutoTerms, subtract: list[tuple[bool, str]]) -> None:
    m = QUESTION_UNIT_VALUES.search(req.question)
    if not m:
        return
    effective_on, first, ad_first, second, ad_second = m.groups()
    if effective_on > req.as_of:
        auto.flags.append(f"The question's contribution terms for {ad_first} and {ad_second} take effect on {effective_on}, "
                          "after the cutoff, so they are not applied.")
        return
    values = {ad_first: _amount(first), ad_second: _amount(second)}
    auto.directives.unit_values.update(values)
    net = ALREADY_NET in req.question
    if net:
        subtract.append((False, "the question says the amounts already reflect returns and credits"))
    auto.terms.append({"kind": "unit_values", "unit_values": values, "effective_on": effective_on,
                       "already_net": net, "source_id": req.case_id})


def _limit_contributions(store: Store, req: Request, auto: AutoTerms, subtract: list[tuple[bool, str]]) -> None:
    found: dict[str, list[dict]] = {}
    for scope in store.case_scopes(req.case_id):
        sid = scope["scope_id"]
        for ad_id in sorted({l["ad_id"] for l in store.limits_by_scope.get(sid, [])}, key=_id_key):
            for lim in limit_states(store, req, sid, ad_id):
                m = LIMIT_CONTRIBUTION.search(lim["reason"] or "") if lim["state"] == "current" else None
                if m:
                    found.setdefault(ad_id, []).append({"kind": "limit_contribution", "ad_id": ad_id, "scope_id": sid,
                                                        "unit_value": _amount(m.group(1)), "source_id": lim["limit_id"],
                                                        "before_incentive": BEFORE_INCENTIVE in lim["reason"]})
    for ad_id in sorted(found, key=_id_key):
        entries = found[ad_id]
        values = {e["unit_value"] for e in entries}
        sources = ", ".join(e["source_id"] for e in entries)
        if len(values) > 1:
            auto.flags.append(f"Limits in force give {ad_id} different contributions ({sources}); none is applied.")
            continue
        value = values.pop()
        if ad_id in auto.directives.unit_values:
            if auto.directives.unit_values[ad_id] != value:
                auto.flags.append(f"{sources} gives {ad_id} a contribution of {_usd(value)}, which differs from the question's "
                                  f"{_usd(auto.directives.unit_values[ad_id])}; the question's term is applied.")
            continue
        auto.directives.unit_values[ad_id] = value
        auto.terms.extend(entries)
        if any(e["before_incentive"] for e in entries):
            subtract.append((True, f"{sources} states the contribution before the per-order incentive"))


def auto_directives(store: Store, req: Request) -> AutoTerms:
    """Directives that follow from the request's own text, with the terms behind them."""
    auto = AutoTerms()
    subtract: list[tuple[bool, str]] = []
    _shared_cap(req, auto)
    _question_unit_values(req, auto, subtract)
    _limit_contributions(store, req, auto, subtract)
    settings = {s for s, _ in subtract}
    if len(settings) == 1:
        auto.directives.subtract_incentive = settings.pop()
        auto.sets_subtract_incentive = True
    elif settings:
        auto.flags.append("The terms disagree on whether to subtract the incentive (" + "; ".join(why for _, why in subtract)
                          + "); the default (subtract) applies unless a directive says otherwise.")
    return auto


def merge(auto: AutoTerms, model: Directives) -> tuple[Directives, list[str]]:
    """The directives a pack applies: the model's, with every parsed term in force over the model's value for it.

    - unit values: the parsed value wins for its ad
    - shared caps: a parsed cap replaces a model cap on the same set of ads
    - exclusions: the union
    - subtract_incentive: the parsed setting only when a term states it

    Also returns one line per model value that a parsed term replaced.
    """
    a = auto.directives
    replaced = []
    unit_values = dict(model.unit_values)
    for ad_id, value in a.unit_values.items():
        if ad_id in unit_values and unit_values[ad_id] != value:
            replaced.append(f"unit value for {ad_id}: {_usd(unit_values[ad_id])} replaced by the parsed {_usd(value)}")
        unit_values[ad_id] = value
    parsed_sets = {frozenset(c["ad_ids"]) for c in a.shared_caps}
    shared_caps = []
    for c in model.shared_caps:
        if frozenset(c["ad_ids"]) in parsed_sets:
            parsed = next(p for p in a.shared_caps if frozenset(p["ad_ids"]) == frozenset(c["ad_ids"]))
            if c["cap_usd"] != parsed["cap_usd"]:
                replaced.append(f"shared cap for {'+'.join(c['ad_ids'])}: {_usd(c['cap_usd'])} replaced by the parsed "
                                f"{_usd(parsed['cap_usd'])}")
            continue
        shared_caps.append(c)
    shared_caps += a.shared_caps
    exclude = list(model.exclude)
    for e in a.exclude:
        if not any(x["ad_id"] == e["ad_id"] and x.get("scope_id") == e.get("scope_id") for x in exclude):
            exclude.append(e)
    subtract = a.subtract_incentive if auto.sets_subtract_incentive else model.subtract_incentive
    # The default is True, so only a model's False is known to be sent; a True may be the default and is not listed.
    if auto.sets_subtract_incentive and subtract and not model.subtract_incentive:
        replaced.append("subtract_incentive false replaced by the parsed true (the terms state the contribution before the incentive)")
    # Every field merge does not handle keeps the model's value, including fields added to Directives later.
    merged = dataclasses.replace(model, unit_values=unit_values, subtract_incentive=subtract, shared_caps=shared_caps,
                                 exclude=exclude)
    return merged, replaced
