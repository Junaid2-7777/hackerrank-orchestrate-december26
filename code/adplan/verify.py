"""Turn a planner submission into an output row and check it against the records.

`assemble` is the only place that writes numbers into a plan: decision
metrics, unallocated budget, comparison arm results and test-budget fields
are recomputed here from the dataset, never taken from the model.

It also completes the row without asking the model again: every completed
comparison visible at the cutoff gets an analyzed entry, every record a
creative recommendation rests on is cited, and the rationale is put into
client wording (limits in words, regions instead of scope IDs).

The model's directives are checked against the records before they are used
(`validate_directives`): IDs must belong to the case, a report override must
name a signed, visible snapshot of that delivery's qualifying event, a unit
value must be a figure the request states for that ad, an exclusion that
changes the booking must rest on a requirement the records state
(`exclusion_problem`), a minimum outcome count or an unparsed shared cap that
changes it must be a figure the request states, and nothing may contradict a
term parsed from the request. The allocations must then be the booking those directives give, or
one an exact tie allows (`booking_departure`): leaving a cell out of the
allocations is an exclusion too.

Problems come in three kinds. Blocking problems (allocations, eligibility,
caps, budget, directives, unknown comparisons, empty fields) always reject the
plan. Repairable problems (a citation or creative source the case cannot
resolve, an empty citation detail) reject it once; on the next submission the
offending entries are dropped and recorded in "dropped_refs". Prose problems
(a record ID in the text that is not citable for the case) reject it until the
last attempt, when the sentence that names the ID is removed and recorded in
"dropped_text".
"""
from __future__ import annotations

import dataclasses
import json
import math
import re

from . import offline
from .data import Request, Store, _id_key
from .engine import (Directives, acceptable_bookings, build_cells, fixed_option_sets, option_set_allocations, plan_booking,
                     record_cap, single_block_mode)
from .evidence import build_pack, comparison_detail, decision_metrics, limit_phrase, money, place, record_detail, standard_refs
from .metrics import at_limit, clean, is_operational, outcome_state
from .terms import (NUMBER_WORDS, _calendar_date, add_days, limit_requirements, option_cost, option_fits_deadline,
                    question_requirements, requested_deliverables, says_subtract_incentive, stated_unit_values)

OUTPUT_COLUMNS = [
    "case_id", "allocations_json", "unallocated_budget_usd", "decision_metrics_json",
    "creative_recommendations_json", "comparisons_json", "evidence_refs_json", "rationale",
]

EPS = 0.005


def dumps(value) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def resolve_source(store: Store, req: Request, source_id: str) -> tuple[bool, str]:
    """Is `source_id` a real record that belongs to this case and is visible at the cutoff?"""
    sid = (source_id or "").strip()
    case_scopes = {s["scope_id"] for s in store.case_scopes(req.case_id)}
    case_deliveries = {d["delivery_id"] for d in store.case_deliveries(req.case_id)}
    campaign_ads = {a["ad_id"] for a in store.ads_by_campaign.get(req.campaign_id, [])}
    peer_deliveries = {d["delivery_id"] for a in store.peer_ads(req.campaign_id) for d in store.deliveries_by_ad.get(a["ad_id"], [])}
    ok_deliveries = case_deliveries | peer_deliveries
    if sid == req.case_id:
        return True, "request"
    if sid == req.campaign_id or sid == store.briefs.get(req.campaign_id, {}).get("path"):
        return True, "brief"
    if sid.startswith("scope_"):
        if sid in case_scopes or any(store.deliveries[d]["scope_id"] == sid for d in peer_deliveries):
            return True, "scope"
        return False, f"{sid} is not a scope of this case"
    if sid.startswith("ad-limit_"):
        for scope_id in case_scopes:
            for l in store.limits_by_scope.get(scope_id, []):
                if l["limit_id"] == sid:
                    return (True, "limit") if l["reported_on"] <= req.as_of else (False, f"{sid} was reported after the cutoff")
        return False, f"{sid} is not a limit of this case"
    if sid.startswith("ad_"):
        return (True, "ad") if sid in campaign_ads else (False, f"{sid} is not an ad of {req.campaign_id}")
    if sid.startswith("delivery_"):
        return (True, "delivery") if sid in ok_deliveries else (False, f"{sid} is not a delivery of this case")
    for prefix, table in (("outcome-report_", store.outcomes_by_delivery), ("secondary-report_", store.secondary_by_delivery)):
        if sid.startswith(prefix):
            for did in ok_deliveries:
                for r in table.get(did, []):
                    if r["report_id"] == sid:
                        return (True, "report") if r["reported_on"] <= req.as_of else (False, f"{sid} was reported after the cutoff")
            return False, f"{sid} is not a report of this case"
    if sid.startswith("video-segment_"):
        for did in ok_deliveries:
            for g in store.segments_by_delivery.get(did, []):
                if g["segment_report_id"] == sid:
                    return (True, "segment") if g["reported_on"] <= req.as_of else (False, f"{sid} was reported after the cutoff")
        return False, f"{sid} is not a video segment of this case"
    if sid.startswith("ab-test_"):
        rows = [r for r in store.ab_by_comparison.get(sid, []) if r["delivery_id"] in case_deliveries]
        if not rows:
            return False, f"{sid} is not a comparison of this case"
        return (True, "comparison") if min(r["reported_on"] for r in rows) <= req.as_of else (False, f"{sid} was reported after the cutoff")
    return False, f"{sid} is not a known record ID"


def _str_list(value) -> list[str] | None:
    if isinstance(value, str):
        return [value]
    if isinstance(value, list) and all(isinstance(v, (str, int, float)) for v in value):
        return [str(v) for v in value]
    return None


# Tool arguments come from the model. These helpers coerce the shapes a model plausibly sends (a JSON
# string for a list, one object for a list, a one-item list for an ID) and never raise on the rest:
# a malformed value becomes a problem the model can fix, not an exception that ends the case.

def _as_list(value, what: str) -> tuple[list, list[str]]:
    if value is None:
        return [], []
    if isinstance(value, str):
        try:
            value = json.loads(value) if value.strip() else []
        except json.JSONDecodeError:
            return [], [f"{what} must be a list, got the string {value[:80]!r}"]
    if isinstance(value, dict):
        return [value], []
    if isinstance(value, list):
        return value, []
    return [], [f"{what} must be a list, got {type(value).__name__}"]


def _as_id(value) -> str | None:
    """A record ID as a string. None stays None so a null ad_variant_id keeps its meaning."""
    if value is None:
        return None
    if isinstance(value, list) and len(value) == 1:
        return _as_id(value[0])
    return str(value).strip()


def _as_text(value) -> str:
    if value is None:
        return ""
    if isinstance(value, list):
        return " ".join(_as_text(v) for v in value)
    return str(value)


def _amount(value, what: str) -> float:
    if isinstance(value, str):
        value = value.strip().replace("$", "").replace(",", "")
    if isinstance(value, bool) or value is None:
        raise ValueError(f"{what} must be a number, got {value!r}")
    amount = float(value)
    if not math.isfinite(amount):
        raise ValueError(f"{what} must be a finite number, got {value!r}")
    return amount


def _short(value, limit: int = 160) -> str:
    text = repr(value)
    return text if len(text) <= limit else text[:limit] + "..."


# -- the model's directives, checked against the records -------------------------------------------------


def _number_in(text: str, value) -> bool:
    """`value` is written in `text` as a number of its own ("228", "1,453"), not inside a longer number or an ID."""
    if value is None:
        return False
    return any(abs(v - float(value)) < 1e-9 for v in numbers_in(text))


def _amounts(values) -> str:
    return ", ".join(money(v) for v in sorted(values)) or "none"


def _stated_amounts(req: Request, pack: dict) -> set[float]:
    """The figures the question and the limits in force state, and the limits' own amounts."""
    found = numbers_in(req.question)
    for c in pack["cells"]:
        for lim in c["limits"]:
            if lim["state"] == "current":
                found |= numbers_in(lim["reason"])
                if lim["max_spend_usd"] is not None:
                    found.add(float(lim["max_spend_usd"]))
    return found


def _states_count(text: str, n: int) -> bool:
    """`n` is written in `text` as a number or a number word."""
    word = next((w for w, i in NUMBER_WORDS.items() if i == n), None)
    return _number_in(text, n) or bool(word and re.search(rf"\b{word}\b", text, re.I))


def _booking_without(store: Store, req: Request, pack: dict, without: Directives) -> str | None:
    """The booking under `without` (the pack's directives less one of the model's), when it differs from the pack's
    booking; None when that directive moves no money."""
    alt = plan_booking(req, build_cells(store, req, without), without)["allocations"]
    mine, other = _per_cell(pack["baseline"]["allocations"]), _per_cell(alt)
    if all(abs(mine.get(k, 0.0) - other.get(k, 0.0)) <= EPS for k in set(mine) | set(other)):
        return None
    return _booking_text(alt)


def validate_directives(store: Store, req: Request, pack: dict, dv: Directives) -> list[str]:
    """What is wrong with the model's own directives `dv`, given the pack built with them. Empty when every
    directive is grounded in the records.

    - IDs: every ad, scope and delivery a directive names belongs to the case (a report override may also name a
      delivery of one of the case's completed comparisons)
    - report_overrides: the report belongs to that delivery, counts the qualifying event, was reported by the
      cutoff, is not an operational export, and is not older than the snapshot the default rules select unless the
      question names its ID or its count
    - unit_values: equal to a term parsed from the request when there is one; otherwise a figure the request
      states for that ad (stated_unit_values) or the request's own outcome value
    - subtract_incentive false: not when the terms say the value comes before the incentive or to subtract it
    - shared caps and secondary overrides: never contradict a parsed term; a secondary override needs a pending
      secondary and a cohort size the question states; a shared cap no term parsed that moves money states a figure
      the question or a limit in force gives
    - min_confirmed_outcomes: when it moves money, a count the question states
    - exclusions: when they move money, a requirement the records state (`exclusion_problem`)
    - cap_overrides (old traces only): a case cell, and never above the cap the records give
    """
    problems: list[str] = []
    cells = pack["cells"]
    cell_keys = {(c["ad_id"], c["scope_id"]) for c in cells}
    cell_ads = {c["ad_id"] for c in cells}
    case_scopes = {s["scope_id"] for s in pack["scopes"]}
    auto = pack["auto_terms"]["directives"]

    def known_ad(ad: str, what: str) -> bool:
        if ad in cell_ads:
            return True
        problems.append(f"{what} names {ad}, which has no delivery in this case's scopes")
        return False

    # unit values
    auto_units = auto.get("unit_values", {})
    for ad, value in dv.unit_values.items():
        if not known_ad(ad, "unit_values"):
            continue
        if ad in auto_units:
            if abs(value - auto_units[ad]) > EPS:
                problems.append(f"unit_values gives {ad} {money(value)}, but the terms parsed from the request give "
                                f"{money(auto_units[ad])}; send {money(auto_units[ad])} or leave it out")
            continue
        stated = stated_unit_values(store, req, ad)
        allowed = stated | ({float(req.outcome_value_usd)} if req.outcome_value_usd is not None else set())
        if not any(abs(value - a) <= EPS for a in allowed):
            where = (f"the figures stated for {ad} are {_amounts(stated)}" if stated else
                     f"no figure is stated for {ad}, so leave it out" + (f" and the request's {money(req.outcome_value_usd)} "
                                                                         "outcome value applies" if req.outcome_value_usd is not None else ""))
            problems.append(f"unit_values gives {ad} {money(value)}, which is not a figure the question or a limit in force "
                            f"states for {ad} ({where})")
    # subtract_incentive
    if not dv.subtract_incentive and req.incentive_cost_usd and auto.get("subtract_incentive") is not False:
        if auto.get("subtract_incentive") is True or says_subtract_incentive(store, req):
            problems.append("subtract_incentive is false, but the terms state the value before the per-outcome incentive "
                            "or say to subtract it; leave subtract_incentive out")
    # shared caps
    auto_caps = {frozenset(c["ad_ids"]): c for c in auto.get("shared_caps", [])}
    for c in dv.shared_caps:
        for ad in c["ad_ids"]:
            known_ad(ad, "shared_caps")
        parsed = auto_caps.get(frozenset(c["ad_ids"]))
        if parsed is not None and abs(c["cap_usd"] - parsed["cap_usd"]) > EPS:
            problems.append(f"the shared cap for {'+'.join(c['ad_ids'])} in force at the cutoff is {money(parsed['cap_usd'])} "
                            f"(parsed from the question), not {money(c['cap_usd'])}; send {money(parsed['cap_usd'])} or leave it out")
        elif parsed is None and not any(abs(c["cap_usd"] - v) <= EPS for v in _stated_amounts(req, pack)):
            # Like an exclusion, a cap the records do not state may not move money off a cell.
            same = frozenset(c["ad_ids"])
            others = [x for x in pack["directives"].shared_caps
                      if not (frozenset(x["ad_ids"]) == same and abs(x["cap_usd"] - c["cap_usd"]) <= EPS)]
            moved = _booking_without(store, req, pack, dataclasses.replace(pack["directives"], shared_caps=others))
            if moved is not None:
                problems.append(f"shared_caps gives {'+'.join(c['ad_ids'])} a cap of {money(c['cap_usd'])}, which is not a figure "
                                f"the question or a limit in force states, and it changes the booking (without it the booking is "
                                f"{moved}). A shared cap is one the records state for those ads together; leave it out.")
    # minimum confirmed outcomes
    n = dv.min_confirmed_outcomes
    if n is not None and not _states_count(req.question, n):
        moved = _booking_without(store, req, pack, dataclasses.replace(pack["directives"], min_confirmed_outcomes=None))
        if moved is not None:
            problems.append(f"min_confirmed_outcomes {n} is not a count the question states, and it changes the booking (without "
                            f"it the booking is {moved}). Send the minimum the question states, or leave it out.")
    # exclusions
    for e in dv.exclude:
        if not known_ad(e["ad_id"], "exclude"):
            continue
        sid = e.get("scope_id")
        if sid and sid not in case_scopes:
            problems.append(f"exclude names {sid}, which is not a scope of {req.case_id}")
        elif sid and (e["ad_id"], sid) not in cell_keys:
            problems.append(f"exclude names {e['ad_id']} in {sid}, where it has no delivery, so it changes nothing")
        else:
            why = exclusion_problem(store, req, pack, dv, e)
            if why:
                problems.append(why)
    # cap overrides (no longer offered to the model; read for old traces)
    by_cell = {(c["ad_id"], c["scope_id"]): c for c in cells}
    for o in dv.cap_overrides:
        cell = by_cell.get((o["ad_id"], o["scope_id"]))
        if cell is None:
            problems.append(f"cap_overrides names {o['ad_id']} in {o['scope_id']}, which is not a cell of this case")
            continue
        cap, sources = record_cap(cell)
        if o["cap_usd"] > cap + EPS:
            problems.append(f"cap_overrides can only lower a cap: {o['ad_id']} @ {o['scope_id']} is capped at {money(cap)} "
                            f"({', '.join(sources) or 'no record'}), and {money(o['cap_usd'])} would raise it")
    # report overrides
    case_deliveries = {x["delivery"]["delivery_id"] for c in cells for x in c["deliveries"]}
    cmp_deliveries = {did for cmp_ in pack["comparisons"] for arm in cmp_["arms"] for did in arm["delivery_ids"]}
    for did, rid in dv.report_overrides.items():
        if did not in case_deliveries | cmp_deliveries:
            problems.append(f"report_overrides names {did}, which is not a delivery of this case or of its completed comparisons")
            continue
        report = next((r for r in store.outcomes_by_delivery.get(did, []) if r["report_id"] == rid), None)
        if report is None:
            problems.append(f"report_overrides gives {did} {rid}, which is not an outcome report of {did}")
        elif report["event"] != req.success_event:
            problems.append(f"report_overrides gives {did} {rid}, which counts {report['event']}, not the qualifying {req.success_event}")
        elif report["reported_on"] > req.as_of:
            problems.append(f"report_overrides gives {did} {rid}, which was reported after the cutoff")
        elif is_operational(report["measurement_definition"]):
            problems.append(f"report_overrides gives {did} {rid}, an operational export; it never replaces the signed qualifying count")
        else:
            default = outcome_state(store, req, did)
            older = (report["reported_on"], _id_key(rid)) < (default["reported_on"] or "", _id_key(default["report_id"] or rid))
            if rid != default["report_id"] and older and not (rid in req.question or _number_in(req.question, report["count"])):
                problems.append(f"report_overrides gives {did} {rid}, which is older than {default['report_id']}, the latest signed "
                                f"snapshot at the cutoff; an older snapshot governs only when the question names it")
    named = " ".join(problems)
    for c in cells:
        for x in c["deliveries"]:
            did, ignored = x["delivery"]["delivery_id"], x["outcome"].get("override_ignored")
            if ignored and did not in named:
                problems.append(f"report_overrides gives {did} {ignored}, which is not a visible snapshot of its qualifying event")
    # secondary overrides
    auto_secondary = auto.get("secondary_overrides", {})
    question_numbers = numbers_in(req.question)
    for did, o in dv.secondary_overrides.items():
        if did not in case_deliveries:
            problems.append(f"secondary_overrides names {did}, which is not a delivery of this case")
            continue
        parsed = auto_secondary.get(did)
        if parsed is not None:
            if (o["numerator"], o["denominator"]) != (parsed["numerator"], parsed["denominator"]):
                problems.append(f"secondary_overrides gives {did} {o['numerator']}/{o['denominator']}, but the question's worst case "
                                f"is {parsed['numerator']}/{parsed['denominator']}; send that or leave it out")
            continue
        state = next(x["secondary"] for c in cells for x in c["deliveries"] if x["delivery"]["delivery_id"] == did)
        if state["status"] != "projected":
            problems.append(f"secondary_overrides names {did}, whose selected secondary report is settled or missing; only a "
                            "pending result can be projected")
        elif float(o["denominator"]) not in question_numbers:
            problems.append(f"secondary_overrides gives {did} a denominator of {o['denominator']}, which the question does not "
                            "state; a projected secondary needs the cohort the question fixes")
    return problems


# -- exclusions: a fundable cell leaves the booking only for a requirement the records state ----------------------

LIMIT_ID = re.compile(r"\bad-limit_\d+\b")
CITED_RECORD = re.compile(r"\b(?:ad-limit|video-segment)_\d+\b")
# Wording that judges the secondary result against its limit. The request's secondary_operator and
# secondary_limit_pct decide that on exact counts, so a cell they pass is never excluded for it.
# "Inclusive", "exclusive" and "strict" count only beside a word for the limit: on their own they are creative and
# test words too ("app-exclusive drops", "mutually exclusive audiences", "the slot strictly requires").
LIMIT_READING = re.compile(r"\bexactly at\b|\b(?:at|on|right at|sits? (?:at|on)|equal to|equals) the (?:limit|floor|ceiling|cap|"
                           r"threshold|boundary|minimum|maximum)\b|\bboundary\b|\bborderline\b|\boperator\b|"
                           r"\b(?:inclusive|exclusive|strict)(?:ly)?\b[^.]{0,40}\b(?:limit|bound|comparison|inequality|cutoff|"
                           r"minimum|maximum)\b|\b(?:limit|bound|comparison|inequality|cutoff)\b[^.]{0,40}\b(?:inclusive|exclusive|"
                           r"strict)(?:ly)?\b|\bstrictly (?:above|below|greater|less|more|over|under|higher|lower)\b|"
                           r"\btreat\w*\b[^.]{0,60}\bas (?:a )?(?:rejection|fail\w*|miss\w*)|\bfloor\b|"
                           r"\bceiling\b|\bthreshold\b|\bcushion\b|\bmargin\b|\bbuffer\b|\bheadroom\b|\btoo close\b", re.I)
# A creative element: what an exclusion of a cell exactly at the limit has to be about.
CREATIVE_ELEMENT = re.compile(r"\b(?:video|frames?|footage|image|still|photo|picture|render|copy|caption|headline|cta|button|slot|"
                              r"segments?|crop|script|pdf|edition|artwork|visual|shot|scene|opening|logo|text|wording|language|"
                              r"asset|media|creative|device|address|storefront|cover|card|title|label|sku|hero|cut|window|"
                              r"shows?|visible)\b", re.I)
# Closures and eligibility: the scopes already apply them through their caps and eligibility.
CLOSURE = re.compile(r"\bclosed\b|\bnot eligible\b|\bineligible\b|\bno (?:budget|money|room|slots?|appointments?)\b|"
                     r"\bout of (?:slots?|stock|inventory|budget|money|room|appointments?|capacity)\b|\bstopped\b|\$0\b|\bzero cap\b",
                     re.I)
GENERIC_METRIC_WORDS = frozenset({"rate", "share", "pct", "percent"})


def _plain_words(text) -> list[str]:
    return re.findall(r"[a-z0-9]+", str(text or "").lower())


def quotes(reason: str, text: str, run: int = 5) -> bool:
    """`reason` repeats `run` consecutive words of `text` (all of it when it is shorter), ignoring case and punctuation."""
    have = _plain_words(text)
    if not have:
        return False
    said = f" {' '.join(_plain_words(reason))} "
    n = min(run, len(have))
    return any(f" {' '.join(have[i:i + n])} " in said for i in range(len(have) - n + 1))


def _label(ad_id: str, scope_id: str) -> str:
    return f"{ad_id} @ {scope_id}"


def _booking_text(allocations: list[dict]) -> str:
    return ", ".join(f"{_label(a['ad_variant_id'], a['scope']['scope_id'])} {money(a['allocation_usd'])}" for a in allocations) or "nothing"


def _overlaps(x: dict, e: dict) -> bool:
    """Two exclusions remove a cell in common: the same ad, and the same scope or no scope on either."""
    return x["ad_id"] == e["ad_id"] and (not x.get("scope_id") or not e.get("scope_id") or x["scope_id"] == e["scope_id"])


def _model_checks(pack: dict, booking: dict) -> tuple[set[str], dict[str, tuple[str, set[str]]]]:
    """What the parsed terms leave to the model, and what they settle.

    Returns (cells a check leaves open: the variants of a signed handoff no check settled, the cells a placement
    requirement matches equally, the cells of an exact tie; label -> (why, the limit IDs it rests on), for each cell a
    parsed term found to pass its requirement). Labels are "ad@scope" as terms.py writes them."""
    open_, settled = set(), {}
    for t in pack["auto_terms"]["terms"]:
        if t["kind"] == "handoff":
            if not t.get("decided"):
                open_ |= set(t.get("cells", []))
            else:
                for label, v in t.get("verdicts", {}).items():
                    if v["passes"]:
                        settled[label] = (f"the signed handoff ({t['source_id']}) is settled from the records: {v['detail']}",
                                          set(LIMIT_ID.findall(t["source_id"])))
        elif t["kind"] == "placement":
            if not t.get("winner"):
                open_ |= set(t.get("cells", []))
            else:
                for label in set(t.get("cells", [])) - set(t.get("excluded", [])):
                    settled[label] = (f"the question's placement approval ({t['requirement']}) is settled from the catalog: "
                                      f"{label} matches it best", set())
    for tie in booking.get("ties", []):
        open_ |= set(tie["cells"])
    return open_, settled


def _limit_source(cells: list[dict], scope_id: str, reason: str) -> str | None:
    """The limit in force in that scope that states a requirement on the creative and that `reason` cites by ID or
    quotes from one of its requirement sentences."""
    cited = set(LIMIT_ID.findall(reason))
    for c in cells:
        if c["scope_id"] != scope_id:
            continue
        for lim in c["limits"]:
            sentences = limit_requirements(lim["reason"]) if lim["state"] == "current" else []
            if sentences and (lim["limit_id"] in cited or any(quotes(reason, s) for s in sentences)):
                return lim["limit_id"]
    return None


def _question_source(req: Request, cell: dict, reason: str) -> str | None:
    """The question sentence worded as a requirement that rules the cell out: one that names its ad and rules it
    out, or one `reason` quotes (five words in a row) that names no other ad. "Require at least N confirmed outcomes"
    rules out only a cell with fewer."""
    for r in question_requirements(req):
        if r["ad_ids"] and cell["ad_id"] not in r["ad_ids"]:
            continue
        if r["rules_out"]:
            return r["sentence"]
        if not quotes(reason, r["sentence"]):
            continue
        if r["min_outcomes"] is not None and (cell["qualifying_outcomes"] or 0) >= r["min_outcomes"]:
            continue
        return r["sentence"]
    return None


def _names_other_metric(reason: str, cell: dict) -> bool:
    """`reason` is about another metric reported for the cell (a separate audit the question may require), not the
    request's secondary metric."""
    low = reason.lower()
    for x in cell["deliveries"]:
        for m in x["secondary"].get("other_metrics", []):
            words = [w for w in m["metric"].split("_") if len(w) >= 3 and w not in GENERIC_METRIC_WORDS]
            if words and all(w[:5] in low for w in words):
                return True
    return False


def _repeats_result(reason: str, req: Request, sec: dict) -> bool:
    """`reason` quotes the cell's own secondary counts or rate, or the limit as a percentage."""
    if re.search(rf"\b{sec['numerator']}\s*(?:/|of|out of)\s*{sec['denominator']}\b", reason):
        return True
    rates = [float(v) for v in re.findall(r"(\d+(?:\.\d+)?)\s*%", reason)]
    return any(abs(v - sec["value"]) < 0.05 or abs(v - req.secondary_limit_pct) < 1e-9 for v in rates)


def _limit_reading(req: Request, cell: dict, reason: str, model_check: bool = False) -> bool:
    """`reason` re-judges a secondary result the request's operator passes: it talks about the limit, the floor, the
    operator or the boundary, repeats the result, or (for a result exactly at the limit) names no creative element.
    A reason that cites a limit or a video segment, or names another metric of the cell, is about something else.

    With `model_check` (the parsed terms leave the cell to the model: a CREATIVE CHECK, an ADDRESS CHECK, a tie), a
    reason that names a creative element is the creative judgment the check asks for, and a result at the limit
    needs no creative word: only explicit limit wording or the result itself counts as re-judging it."""
    sec = cell["secondary"]
    if not reason or sec["meets_limit"] is not True or sec["numerator"] is None or CITED_RECORD.search(reason):
        return False
    if _names_other_metric(reason, cell):
        return False
    creative = CREATIVE_ELEMENT.search(reason)
    if model_check and creative:
        return False
    if LIMIT_READING.search(reason) or _repeats_result(reason, req, sec):
        return True
    return (not model_check and not creative
            and at_limit(req.secondary_operator, req.secondary_limit_pct, sec["numerator"], sec["denominator"]))


def _short_reason(reason: str) -> str:
    return reason if len(reason) <= 160 else reason[:157] + "..."


def exclusion_problem(store: Store, req: Request, pack: dict, dv: Directives, e: dict) -> str | None:
    """Why the model's exclusion `e` cannot be applied, or None when it can. `pack` is built with the model's
    directives `dv`, of which `e` is one.

    An exclusion that changes nothing is accepted: a parsed term already excludes the cell, or the cell gets no money
    in the booking without `e` (the parsed terms and the model's other directives still applied). One that takes
    money from a cell must rest on a requirement the records state for that cell:

    - a check the parsed terms leave to the model: a CREATIVE CHECK (the variants of a signed handoff no check
      settled, a placement requirement the catalog matches equally), an ADDRESS CHECK, or an exact tie
    - a limit in force in that scope that states a requirement on the creative, cited by ID or quoted
    - a question sentence worded as a requirement, quoted, or one that names the ad and rules it out

    Never grounds: a phrase that describes an ad, someone's view of a rule, a closure or eligibility fact (the scopes
    apply those), or the secondary result, which the request's own operator and limit decide on exact counts. A cell a
    parsed term found to pass its requirement cannot be excluded for it either.
    """
    ad, sid, reason = e["ad_id"], e.get("scope_id") or None, " ".join(str(e.get("reason") or "").split())
    auto_ex = pack["auto_terms"]["directives"].get("exclude", [])
    if sid and any(x["ad_id"] == ad and x.get("scope_id") == sid for x in auto_ex):
        return None
    rest = [x for x in dv.exclude if not _overlaps(x, e)]
    rest += [x for x in auto_ex if not any(x["ad_id"] == y["ad_id"] and x.get("scope_id") == y.get("scope_id") for y in rest)]
    without = dataclasses.replace(pack["directives"], exclude=rest)
    cells = build_cells(store, req, without)
    booking = plan_booking(req, cells, without)
    funded = {(a["ad_variant_id"], a["scope"]["scope_id"]): a["allocation_usd"] for a in booking["allocations"]}
    binding = [c for c in cells if c["ad_id"] == ad and c["scope_id"] == (sid or c["scope_id"])
               and funded.get((c["ad_id"], c["scope_id"]), 0) > 0]
    if not binding:
        return None
    open_, settled = _model_checks(pack, booking)
    address_check = any(f.startswith("ADDRESS CHECK:") for f in pack["auto_terms"]["flags"])
    without_text = _booking_text(booking["allocations"])
    if len(rest) > len(auto_ex):
        without_text += " under your other exclusions"
    quoted = f"\"{_short_reason(reason)}\"" if reason else "no reason"
    for cell in binding:
        label, amount = _label(cell["ad_id"], cell["scope_id"]), funded[(cell["ad_id"], cell["scope_id"])]
        key = f"{cell['ad_id']}@{cell['scope_id']}"
        whole = "" if sid else f" (it names no scope_id, so it removes {ad} from every scope)"
        model_check = key in open_ or (address_check and cell["scope"]["eligible"] == 1)
        limit_src, question_src = _limit_source(cells, cell["scope_id"], reason), _question_source(req, cell, reason)
        # A reason that cites or quotes a creative requirement of a limit in force is about the creative, like one
        # that cites the limit's ID; a question sentence is checked for limit wording first, since a view of the
        # limit is told in the question.
        if not limit_src and _limit_reading(req, cell, reason, model_check):
            s = cell["secondary"]
            return (f"exclude drops {label} for its secondary result ({quoted}), but {s['name']} {s['numerator']}/{s['denominator']} = "
                    f"{clean(s['value'])}% meets the request's limit (secondary_operator {req.secondary_operator}, "
                    f"secondary_limit_pct {clean(req.secondary_limit_pct)}: {limit_phrase(req.secondary_operator, req.secondary_limit_pct)}, "
                    "and a result equal to the limit meets it). The limit is the request's own operator and value; a view of it "
                    "that the question attributes to someone does not change it, so answer that view in the rationale. Remove "
                    f"the exclusion (the booking is then {without_text}).")
        if key in settled:
            why, sources = settled[key]
            if question_src or (limit_src and limit_src not in sources):
                continue
            return (f"exclude drops {label}{whole}, which the booking funds with {money(amount)} without it, but {why}; "
                    "an exclusion cannot overrule a term parsed from the request. Remove it (the booking is then "
                    f"{without_text}), or cite another requirement that rules the cell out.")
        if model_check or limit_src or question_src:
            continue
        region = cell["scope"].get("region") or cell["scope"].get("country") or cell["scope_id"]
        named = sorted({s["region"] for s in pack["scopes"] if s.get("region") and s["region"] != region
                        and re.search(rf"\b{re.escape(s['region'])}\b", reason, re.I)})
        if named or CLOSURE.search(reason):
            scopes = "; ".join(f"{s['scope_id']} ({s['region']}) "
                               + ("not eligible" if s["eligible"] != 1 else f"cap {money(s['max_spend_usd'])}" if s["max_spend_usd"] is not None else "no cap")
                               for s in pack["scopes"] if s.get("region") in named)
            return (f"exclude drops {label} in {place(region)}{whole}, which the booking funds with {money(amount)} without it. Its "
                    f"reason ({quoted}) is a closure or eligibility fact"
                    + (f" about {' and '.join(named)}, which the scopes already apply ({scopes})" if named else
                       ", and the scopes' eligibility and caps already apply those")
                    + f". Closures need no directive: remove the exclusion (the booking is then {without_text}).")
        return (f"exclude drops {label}{whole}, which the booking funds with {money(amount)} without it, and its reason ({quoted}) "
                "is not a requirement the records state: no limit in force in that scope states one it fails, no sentence of "
                "the question worded as a requirement rules it out, and the parsed terms leave no creative check, address check "
                "or tie open for it. A phrase that names or describes an ad says which ad the client means; it does not rule out "
                "the others, and the booking follows the metric table. Remove the exclusion (the booking is then "
                f"{without_text}), or put the requirement in reason: the limit ID in force, or the question sentence quoted "
                "word for word, and scope it to that cell.")
    return None


# -- the allocations agree with the booking the directives give ------------------------------------------------

# Flags that say a term was stated but could not be read; the baseline booking is then not the whole story.
UNSETTLED_FLAG = re.compile(r"could not be read|none is applied|disagree|do not add up|yourself|read the question", re.I)


def _per_cell(allocations: list[dict]) -> dict[tuple[str, str], float]:
    out: dict[tuple[str, str], float] = {}
    for a in allocations:
        key = (a["ad_variant_id"], a["scope"]["scope_id"])
        out[key] = out.get(key, 0.0) + float(a["allocation_usd"])
    return out


def booking_departure(req: Request, pack: dict, allocations: list[dict]) -> str | None:
    """What separates the allocations from the booking the metric table gives under the parsed terms and the plan's
    directives (pack["baseline"]), or None when they are that booking or one an exact tie allows instead
    (engine.acceptable_bookings). Leaving a fundable cell out, cutting it, or funding a lower-ranked cell instead is an
    exclusion, and goes through a directive the verifier can check."""
    mine = _per_cell(allocations)
    options = acceptable_bookings(req, pack["cells"], pack["directives"])
    for option in options:
        other = _per_cell(option)
        if all(abs(mine.get(k, 0.0) - other.get(k, 0.0)) <= EPS for k in set(mine) | set(other)):
            return None
    base = _per_cell(options[0])
    cells = {(c["ad_id"], c["scope_id"]): c for c in pack["cells"]}
    diffs, at = [], []
    for k in sorted(set(mine) | set(base), key=lambda k: (_id_key(k[1]), _id_key(k[0]))):
        got, want = mine.get(k, 0.0), base.get(k, 0.0)
        if abs(got - want) <= EPS:
            continue
        diffs.append(f"{_label(*k)} gets {money(got)} where the booking gives it {money(want)}")
        s = cells[k]["secondary"] if k in cells else None
        if want > got and s and s["meets_limit"] and at_limit(req.secondary_operator, req.secondary_limit_pct, s["numerator"], s["denominator"]):
            at.append(f"{_label(*k)} is at the limit: {s['name']} {s['numerator']}/{s['denominator']} = {clean(s['value'])}% meets "
                      f"{limit_phrase(req.secondary_operator, req.secondary_limit_pct)}, since a result equal to the limit meets it")
    if pack["baseline"]["mode"] == "fixed_options":
        for o in fixed_option_sets(req, pack["cells"], pack["directives"]):
            num, den = o["secondary_numerator"], o["secondary_denominator"]
            if (o["feasible"] and _per_cell(option_set_allocations(o)) == base
                    and at_limit(req.secondary_operator, req.secondary_limit_pct, num, den)):
                at.append(f"{' + '.join(o['names'])} is at the limit: its combined projected secondary {num}/{den} = "
                          f"{clean(num / den * 100)}% meets {limit_phrase(req.secondary_operator, req.secondary_limit_pct)}, "
                          "since a result equal to the limit meets it")
    ties =" or ".join(_booking_text(o) for o in options[1:])
    return (f"the allocations depart from the booking the metric table gives under the parsed terms and your directives: "
            f"{'; '.join(diffs)}. That booking is {_booking_text(options[0])}" + (f" (or, for the exact tie, {ties})" if ties else "")
            + ". " + "".join(f"{a}. " for a in at)
            + "A fundable cell is left out or cut, or a lower-ranked one funded instead, only through a directive that says why: "
            "directives.exclude for a cell that a requirement in a limit in force or a sentence of the question rules out (cite "
            "the limit ID or quote the sentence), or the directive for a term the question states (min_confirmed_outcomes, "
            "unit_values, shared_caps). Otherwise book that booking; recompute_plan shows the booking your directives give.")


# -- record IDs written in the plan's text ---------------------------------------------------------------

RECORD_ID = re.compile(r"\b(?:ad-limit|outcome-report|secondary-report|video-segment|ab-test|delivery|scope|case|ad)_\d+\b")


def pack_ids(store: Store, pack: dict) -> set[str]:
    """IDs the pack shows that resolve_source does not cover: the deliveries of completed comparisons (a refill
    outside the case's scopes), their scopes and selected reports, and the peer ads."""
    ids: set[str] = set()
    for cmp_ in pack["comparisons"]:
        for arm in cmp_["arms"]:
            ids |= set(arm["delivery_ids"]) | set(arm["outcome_report_ids"]) | set(arm["secondary_report_ids"])
            ids |= {store.deliveries[d]["scope_id"] for d in arm["delivery_ids"] if d in store.deliveries}
    ids |= {p["ad"]["ad_id"] for p in pack["peers"]}
    return ids


def prose_id_problem(store: Store, req: Request, extra: set[str], token: str) -> str | None:
    """Why a record ID written in the plan's text cannot be cited for this case, or None when it can."""
    if token in extra:
        return None
    ok, why = resolve_source(store, req, token)
    return None if ok else why


def _sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]


def check_prose(store: Store, req: Request, pack: dict, submission: dict, strip: bool) -> tuple[dict, list[str], list[str]]:
    """Record IDs in the rationale, the comparisons' findings, decision rules, varied and held_fixed lists, and the
    creative recommendations' text that the case cannot cite (another case's record, one reported after the cutoff).

    Returns (submission, problems, dropped_text). With `strip`, nothing is a problem: each sentence or list item that
    names such an ID is removed from a copy of the submission and recorded in dropped_text instead.
    """
    extra = pack_ids(store, pack)
    problems: list[str] = []
    dropped: list[str] = []
    out = dict(submission)

    def bad_ids(text: str) -> dict[str, str]:
        found = {}
        for token in dict.fromkeys(RECORD_ID.findall(text)):
            why = prose_id_problem(store, req, extra, token)
            if why:
                found[token] = why
        return found

    def text_field(value, where: str):
        text = _as_text(value)
        bad = bad_ids(text)
        if not bad:
            return value
        if not strip:
            problems.extend(f"{where}: {why}; remove it or name a record from the pack" for why in bad.values())
            return value
        keep = []
        for s in _sentences(text):
            (dropped if any(t in s for t in bad) else keep).append(s)
        return " ".join(keep)

    def list_field(value, where: str):
        items = _str_list(value)
        if items is None:
            return value
        kept = []
        for item in items:
            bad = bad_ids(item)
            if bad and strip:
                dropped.append(item)
                continue
            if bad:
                problems.extend(f"{where}: {why}; remove it or name a record from the pack" for why in bad.values())
            kept.append(item)
        return kept if strip else value

    if "rationale" in submission:
        out["rationale"] = text_field(submission.get("rationale"), "the rationale")
    items, errors = _as_list(submission.get("comparisons"), "comparisons")
    if not errors and items:
        comparisons = []
        for item in items:
            if isinstance(item, dict):
                item = dict(item)
                label = f"comparison {item.get('comparison_id') or item.get('status') or ''}".strip()
                for key in ("finding", "decision_rule"):
                    if key in item:
                        item[key] = text_field(item[key], f"the {label} {key.replace('_', ' ')}")
                for key in ("varied", "held_fixed"):
                    if key in item:
                        item[key] = list_field(item[key], f"the {label} {key.replace('_', ' ')} list")
            comparisons.append(item)
        out["comparisons"] = comparisons
    items, errors = _as_list(submission.get("creative_recommendations"), "creative_recommendations")
    if not errors and items:
        recs = []
        for item in items:
            if isinstance(item, dict):
                item = dict(item)
                for key in ("element", "proposed_change", "reference", "reason"):
                    if key in item:
                        item[key] = text_field(item[key], f"the creative recommendation's {key.replace('_', ' ')}")
            recs.append(item)
        out["creative_recommendations"] = recs
    return out, problems, dropped


def check_allocations(req: Request, pack: dict, allocations: list[dict]) -> list[str]:
    """Hard constraints on the booking: eligibility, evidence, caps, budget."""
    problems = []
    dv: Directives = pack["directives"]
    cells = {(c["ad_id"], c["scope_id"]): c for c in pack["cells"]}
    scopes = {s["scope_id"]: s for s in pack["scopes"]}
    per_scope: dict[str, float] = {}
    per_cell: dict[tuple[str, str], float] = {}
    total = 0.0
    for a in allocations:
        ad, sid, amount = a["ad_variant_id"], a["scope"]["scope_id"], float(a["allocation_usd"])
        if sid not in scopes:
            problems.append(f"{sid} is not a scope of {req.case_id}")
            continue
        if scopes[sid]["eligible"] != 1:
            problems.append(f"{sid} is not eligible, so {ad} cannot be funded there")
        if amount <= 0 or not math.isfinite(amount):
            problems.append(f"allocation for {ad} @ {sid} must be a positive amount")
            continue
        cell = cells.get((ad, sid))
        if cell is None:
            problems.append(f"{ad} has no delivery evidence in {sid}")
        elif not cell["fundable"]:
            problems.append(f"{ad} @ {sid} is not fundable: {'; '.join(cell['blockers'])}")
        per_scope[sid] = per_scope.get(sid, 0.0) + amount
        per_cell[(ad, sid)] = per_cell.get((ad, sid), 0.0) + amount
        total += amount
    for (ad, sid), amount in per_cell.items():
        cell = cells.get((ad, sid))
        if cell is not None and amount > cell["cap_usd"] + EPS:
            problems.append(f"{ad} @ {sid} gets ${clean(amount)} but its cap is ${clean(cell['cap_usd'])} ({', '.join(cell['cap_sources'])})")
    for sid, amount in per_scope.items():
        cap = scopes[sid]["max_spend_usd"]
        if cap is not None and amount > cap + EPS:
            problems.append(f"{sid} gets ${clean(amount)} in total but its scope cap is ${clean(cap)}")
    for shared in dv.shared_caps:
        used = sum(v for (ad, _), v in per_cell.items() if ad in shared["ad_ids"])
        if used > shared["cap_usd"] + EPS:
            problems.append(f"{shared['ad_ids']} get ${clean(used)} together but share a cap of ${clean(shared['cap_usd'])}")
    if total > req.budget_usd + EPS:
        problems.append(f"allocations total ${clean(total)} but the budget is ${clean(req.budget_usd)}")
    problems += _check_blocks(req, pack, per_cell)
    if dv.fixed_options.get("options") and per_cell:
        problems += _check_fixed_options(req, pack, per_cell)
    return problems


def _check_blocks(req: Request, pack: dict, per_cell: dict[tuple[str, str], float]) -> list[str]:
    """An indivisible block is booked at exactly its signed price or not at all, and at most one block when the
    request allows only one."""
    problems, blocks = [], []
    cells = {(c["ad_id"], c["scope_id"]): c for c in pack["cells"]}
    for (ad, sid), amount in per_cell.items():
        cell = cells.get((ad, sid))
        if cell is None or cell.get("block_usd") is None:
            continue
        blocks.append(f"{ad} @ {sid}")
        if abs(amount - cell["block_usd"]) > EPS:
            problems.append(f"{ad} @ {sid} is an indivisible block: book exactly {money(cell['block_usd'])} or nothing, "
                            f"not {money(amount)}")
    if len(blocks) > 1 and single_block_mode(req, pack["cells"]):
        problems.append(f"at most one complete block may be booked, but the plan books {len(blocks)}: {', '.join(blocks)}")
    return problems


def _check_fixed_options(req: Request, pack: dict, per_cell: dict[tuple[str, str], float]) -> list[str]:
    """With fixed booking options the allocations must be exactly one purchasable set of them, and a feasible one."""
    sets = fixed_option_sets(req, pack["cells"], pack["directives"])
    booked = sorted((ad, sid, round(amount, 2)) for (ad, sid), amount in per_cell.items())
    for s in sets:
        if sorted((l["ad_id"], l["scope_id"], round(float(l["allocation_usd"]), 2)) for l in s["lines"]) == booked:
            if s["feasible"]:
                return []
            return [f"the fixed option set {' + '.join(s['names'])} is not feasible: {'; '.join(s['why_not'])}"]
    offered = "; ".join(f"{' + '.join(s['names'])} (" + ", ".join(f"{l['ad_id']} @ {l['scope_id']} {money(l['allocation_usd'])}"
                                                               for l in s["lines"]) + ")" for s in sets if s["feasible"])
    return ["the question's booking options are fixed and cannot be prorated: book exactly one feasible option set "
            f"({offered or 'none is feasible'}) or nothing"]


def normalize_allocations(raw) -> tuple[list[dict], list[str]]:
    items, problems = _as_list(raw, "allocations")
    out = []
    for a in items:
        try:
            if not isinstance(a, dict):
                raise ValueError("each allocation must be an object with ad_variant_id, scope_id and allocation_usd")
            scope = a.get("scope")
            ad = _as_id(a.get("ad_variant_id") or a.get("ad_id"))
            sid = _as_id(a.get("scope_id") or (scope.get("scope_id") if isinstance(scope, dict) else scope))
            amount = _amount(a.get("allocation_usd"), "allocation_usd")
            if not ad or not sid:
                raise ValueError("missing ad_variant_id or scope_id")
            out.append({"ad_variant_id": ad, "scope": {"scope_id": sid}, "allocation_usd": clean(amount)})
        except (TypeError, ValueError, AttributeError, OverflowError) as exc:
            problems.append(f"bad allocation entry {_short(a)}: {exc}")
    return out, problems


def _arm_result(req: Request, a: dict) -> dict:
    result = {
        "arm_id": a["arm_id"], "delivery_ids": a["delivery_ids"], "ad_variant_ids": a["ad_ids"], "spend_usd": a["spend_usd"],
        "qualifying_outcomes": a["qualifying_outcomes"], "outcome_status": a["outcome_status"],
        "cost_per_outcome_usd": a["cost_per_outcome_usd"], "primary": {"name": a["primary_name"], "value": a["primary_value"]},
        "secondary": {"name": req.secondary_metric, "numerator": a["secondary_numerator"], "denominator": a["secondary_denominator"],
                      "value": a["secondary_value_pct"], "status": a["secondary_status"], "meets_limit": a["meets_limit"]},
    }
    if len(a["delivery_ids"]) > 1:
        # The headline figures above pool only these deliveries; the others are reported apart with their own figures.
        result["pooled_delivery_ids"] = a["pooled_delivery_ids"]
        result["excluded_deliveries"] = a["excluded_deliveries"]
    return result


MAX_TEST_DAYS = 3660      # a day count beyond ten years is not a test schedule (and would overflow a date)


def _whole_days(value) -> int | None:
    try:
        number = _amount(value, "days")
    except (TypeError, ValueError, OverflowError):
        return None
    return int(number) if 0 <= number <= MAX_TEST_DAYS and number == int(number) else None


def _test_fields(req: Request, pack: dict, entry: dict, unallocated: float, soft: list[str]) -> None:
    """Set the cost and feasibility fields of a proposed test from the records, never from the model.

    - one price parsed from the request: estimated_cost_usd = the arms times the media per arm plus the fees
      (or the slot's total), replacing the model's figure
    - several priced options (named slots): the model's estimated_cost_usd picks one; a figure that matches none
      is kept as sent and noted as a soft problem
    - with a cost: available_for_test_usd is the unallocated budget and fits_budget = cost <= unallocated; without
      one, both fields are dropped
    - timing: the chosen option's start date, delivery days and review days, or the model's own, give result_date
      (start as day zero plus full delivery days plus full review days); with the date the question needs the
      result by, fits_deadline is recomputed from it
    """
    terms = pack.get("test_terms") or {}
    options, deadline = terms.get("options") or [], terms.get("deadline")
    arms = len(entry.get("arms") or []) or 2
    chosen = None
    if len(options) == 1:
        chosen = options[0]
        entry["estimated_cost_usd"] = clean(option_cost(chosen, arms))
    elif options:
        priced = "; ".join(f"{o['name'] or o['source_id']} {money(option_cost(o, arms))}" for o in options)
        if "estimated_cost_usd" in entry:
            match = [o for o in options if abs(option_cost(o, arms) - entry["estimated_cost_usd"]) <= EPS]
            if len(match) == 1:
                chosen = match[0]
            else:
                soft.append(f"the proposed test's estimated_cost_usd {money(entry['estimated_cost_usd'])} matches none of the "
                            f"priced test options ({priced}); set it to the price of the option you propose")
        else:
            soft.append(f"the request prices {len(options)} test options ({priced}); set estimated_cost_usd on the proposed "
                        "test to the price of the option you propose")
    if "estimated_cost_usd" in entry:
        entry["available_for_test_usd"] = clean(unallocated)
        entry["fits_budget"] = entry["estimated_cost_usd"] <= unallocated + EPS
    else:
        entry.pop("available_for_test_usd", None)
        entry.pop("fits_budget", None)

    if chosen is not None and (chosen["needed_per_arm"] is not None or chosen["start_date"] or chosen["review_days"] is not None):
        for key, value in (("sample_size_per_arm", chosen["needed_per_arm"]), ("available_per_arm", chosen["available_per_arm"]),
                           ("start_date", chosen["start_date"]), ("delivery_days", chosen["delivery_days"]),
                           ("review_days", chosen["review_days"]), ("result_date", chosen["result_date"])):
            if value is not None:
                entry[key] = value
            else:
                entry.pop(key, None)
        fits = option_fits_deadline(chosen, deadline)
    else:
        sent = [k for k in ("start_date", "delivery_days", "review_days") if k in entry]
        start = _calendar_date(str(entry["start_date"]), req.as_of) if "start_date" in entry else None
        delivery, review = _whole_days(entry.get("delivery_days")), _whole_days(entry.get("review_days"))
        fits = None
        if start and delivery is not None and review is not None:
            entry.update({"start_date": start, "delivery_days": delivery, "review_days": review,
                          "result_date": add_days(start, delivery + review)})
            fits = entry["result_date"] <= deadline if deadline else None
        elif sent:
            soft.append("the proposed test's timing needs start_date (YYYY-MM-DD), delivery_days and review_days as whole "
                        "numbers to be checked; fits_deadline was kept as sent")
    if fits is not None:
        entry["fits_deadline"] = fits


def normalize_comparisons(store: Store, req: Request, pack: dict, raw, unallocated: float,
                          soft: list[str] | None = None) -> tuple[list[dict], list[str]]:
    """The comparisons the model sent, checked and completed from the records. Problems reject the plan; notes in
    `soft` (when given) do not."""
    soft = [] if soft is None else soft
    known = {c["comparison_id"]: c for c in pack["comparisons"]}
    items, problems = _as_list(raw, "comparisons")
    out = []
    for item in items:
        if not isinstance(item, dict):
            problems.append(f"comparison entry must be an object: {_short(item)}")
            continue
        entry = {k: v for k, v in item.items() if v is not None or k == "comparison_id"}
        status = entry.get("status")
        if status not in ("analyzed", "proposed"):
            problems.append(f"comparison status must be 'analyzed' or 'proposed', got {status!r}")
            continue
        for key in ("arms", "varied", "held_fixed"):
            lst = _str_list(entry.get(key))
            if not lst:
                problems.append(f"{status} comparison needs a non-empty list of strings for '{key}'")
            entry[key] = lst or []
        if status == "analyzed":
            cid = entry["comparison_id"] = _as_id(entry.get("comparison_id"))
            if cid not in known:
                problems.append(f"analyzed comparison_id {cid!r} is not a completed comparison of this case (known: {sorted(known)})")
                continue
            recorded = [a["arm_id"] for a in known[cid]["arms"]]
            entry["arms"] = recorded
            if not str(entry.get("finding", "")).strip():
                problems.append(f"analyzed comparison {cid} needs a 'finding'")
            entry["arm_results"] = [_arm_result(req, a) for a in known[cid]["arms"]]
        else:
            entry["comparison_id"] = None
            if not str(entry.get("decision_rule", "")).strip():
                problems.append("proposed comparison needs a 'decision_rule' covering the primary and the secondary metric")
            if "estimated_cost_usd" in entry:
                try:
                    entry["estimated_cost_usd"] = clean(_amount(entry["estimated_cost_usd"], "estimated_cost_usd"))
                except (TypeError, ValueError, OverflowError):
                    entry.pop("estimated_cost_usd")
                    if len((pack.get("test_terms") or {}).get("options") or []) != 1:     # one parsed price: set below
                        problems.append("estimated_cost_usd must be a finite number")
            _test_fields(req, pack, entry, unallocated, soft)
        out.append(entry)
    return out, problems


def add_missing_analyzed(store: Store, req: Request, pack: dict, comparisons: list[dict],
                         unallocated: float) -> tuple[list[dict], list[str]]:
    """Every completed comparison visible at the cutoff is reported: one the plan leaves out gets the deterministic
    analyzed entry (offline.analyzed_entry), placed after the plan's own analyzed entries. Never a problem, so it
    never costs the model a submit attempt. Returns the comparisons and the IDs added."""
    have = {c.get("comparison_id") for c in comparisons if c.get("status") == "analyzed"}
    missing = [cmp_ for cmp_ in pack["comparisons"] if cmp_["comparison_id"] not in have]
    if not missing:
        return comparisons, []
    added, _ = normalize_comparisons(store, req, pack, [offline.analyzed_entry(req, cmp_) for cmp_ in missing], unallocated)
    at = max((i + 1 for i, c in enumerate(comparisons) if c.get("status") == "analyzed"), default=0)
    return comparisons[:at] + added + comparisons[at:], [c["comparison_id"] for c in added]


def normalize_creative(store: Store, req: Request, raw) -> tuple[list[dict], list[str]]:
    campaign_ads = {a["ad_id"] for a in store.ads_by_campaign.get(req.campaign_id, [])}
    items, problems = _as_list(raw, "creative_recommendations")
    out = []
    for item in items:
        if not isinstance(item, dict):
            problems.append(f"creative recommendation must be an object: {_short(item)}")
            continue
        entry = {k: v for k, v in item.items() if v is not None or k == "ad_variant_id"}
        entry["ad_variant_id"] = _as_id(entry.get("ad_variant_id"))
        if "source_id" in entry:
            entry["source_id"] = _as_id(entry["source_id"])
        if entry["ad_variant_id"] is not None and entry["ad_variant_id"] not in campaign_ads:
            problems.append(f"creative recommendation names {entry['ad_variant_id']}, which is not an ad of {req.campaign_id}")
        for key in ("element", "proposed_change"):
            if not str(entry.get(key, "")).strip():
                problems.append(f"creative recommendation needs '{key}'")
        out.append(entry)
    return out, problems


def assemble(store: Store, req: Request, submission: dict, drop_bad_refs: bool = False, strip_prose: bool = False) -> dict:
    """Build the output row for a submission and list what is wrong with it.

    result["problems"] lists everything that rejects the plan, made of result["blocking"], result["repairable"]
    and result["prose_problems"]. With `drop_bad_refs`, repairable entries (a citation or creative source the
    case cannot resolve, a citation without detail) are dropped instead and listed in result["dropped_refs"].
    With `strip_prose`, each sentence that names a record ID the case cannot cite is removed instead and listed in
    result["dropped_text"]. result["directives_valid"] is True when the model's directives parse and pass
    validate_directives.
    """
    blocking: list[str] = []
    repairable: list[str] = []
    dropped_refs: list[dict] = []
    if not isinstance(submission, dict):
        blocking.append(f"the plan must be a JSON object, got {type(submission).__name__}")
        submission = {}
    directives_valid = True
    try:
        dv = Directives.from_dict(submission.get("directives"))
    except (KeyError, TypeError, ValueError, AttributeError, OverflowError) as exc:
        blocking.append(f"bad directives: {exc}")
        dv = Directives()
        directives_valid = False
    pack = build_pack(store, req, dv)
    bad = validate_directives(store, req, pack, dv)
    if bad:
        directives_valid = False
        blocking += [f"directives: {p}" for p in bad]
    submission, prose, dropped_text = check_prose(store, req, pack, submission, strip_prose)

    def repair(problem: str, source_id, why: str) -> None:
        if drop_bad_refs:
            dropped_refs.append({"source_id": source_id, "why": why})
        else:
            repairable.append(problem)

    allocations, p = normalize_allocations(submission.get("allocations"))
    blocking += p
    blocking += check_allocations(req, pack, allocations)
    spent = sum(a["allocation_usd"] for a in allocations)
    unallocated = clean(req.budget_usd - spent)

    soft: list[str] = []
    # Checked only against directives that passed: a rejected directive already says what to change. When the request
    # states a term the parser could not read, the booking is a guide, so a departure is a note, not a rejection.
    departure = booking_departure(req, pack, allocations) if directives_valid and not p else None
    if departure:
        (soft if any(UNSETTLED_FLAG.search(f) for f in pack["auto_terms"]["flags"]) else blocking).append(departure)
    comparisons, p = normalize_comparisons(store, req, pack, submission.get("comparisons"), unallocated, soft)
    blocking += p
    comparisons, auto_added = add_missing_analyzed(store, req, pack, comparisons, unallocated)
    creative, p = normalize_creative(store, req, submission.get("creative_recommendations"))
    blocking += p

    refs = standard_refs(pack, allocations)
    seen = {r["source_id"] for r in refs}
    items, p = _as_list(submission.get("extra_evidence"), "extra_evidence")
    for problem in p:
        repair(problem, None, problem)
    for item in items:
        if not isinstance(item, dict):
            problem = f"extra_evidence entries must be objects with source_id and detail, got {_short(item)}"
            repair(problem, _short(item, 80), "not an object with source_id and detail")
            continue
        sid, detail = _as_id(item.get("source_id")) or "", _as_text(item.get("detail")).strip()
        ok, why = resolve_source(store, req, sid)
        if not ok:
            repair(f"evidence reference rejected: {why}", sid, why)
            continue
        if not detail:
            repair(f"evidence reference {sid} needs a 'detail'", sid, "no detail")
            continue
        if sid in seen:
            for r in refs:
                if r["source_id"] == sid:
                    r["detail"] = merged_detail(r["detail"], detail, record_numbers(store, req, pack, sid))
        else:
            refs.append({"source_id": sid, "detail": detail})
            seen.add(sid)
    known = {c["comparison_id"]: c for c in pack["comparisons"]}
    for c in comparisons:
        if c["status"] == "analyzed" and c["comparison_id"] not in seen and c["comparison_id"] in known:
            refs.append({"source_id": c["comparison_id"], "detail": comparison_detail(known[c["comparison_id"]])})
            seen.add(c["comparison_id"])
    for c in creative:
        src = c.get("source_id")
        if src and src not in seen:
            ok, why = resolve_source(store, req, src)
            if ok:
                refs.append({"source_id": src, "detail": record_detail(store, pack, src, c.get("reference"))
                             or _creative_claim(c)})
                seen.add(src)
            elif drop_bad_refs:
                c.pop("source_id")
                dropped_refs.append({"source_id": src, "why": why})
            else:
                repairable.append(f"creative recommendation source rejected: {why}")
                continue
        ad = c.get("ad_variant_id")
        if ad and ad not in seen and resolve_source(store, req, ad)[0]:
            refs.append({"source_id": ad, "detail": record_detail(store, pack, ad, c.get("reference")) or _creative_claim(c)})
            seen.add(ad)

    rationale = tidy_rationale(store, " ".join(_as_text(submission.get("rationale")).split()))
    if not rationale:
        blocking.append("rationale is empty")

    row = {
        "case_id": req.case_id,
        "allocations_json": dumps(allocations),
        "unallocated_budget_usd": str(unallocated),
        "decision_metrics_json": dumps(decision_metrics(pack)),
        "creative_recommendations_json": dumps(creative),
        "comparisons_json": dumps(comparisons),
        "evidence_refs_json": dumps(refs),
        "rationale": rationale,
    }
    # "directives" stays the model's own, so a trace replays exactly what the model sent; the terms parsed from the
    # request are applied by build_pack on every replay and reported apart under "auto_terms".
    # "auto_added_comparisons": completed comparisons the plan left out, added as deterministic analyzed entries.
    # "soft_problems": things worth fixing that do not reject the plan (a test price that matches no offered option,
    # timing that could not be read).
    return {"row": row, "problems": blocking + repairable + prose, "blocking": blocking, "repairable": repairable,
            "prose_problems": prose, "dropped_refs": dropped_refs, "dropped_text": dropped_text, "pack": pack,
            "allocations": allocations, "comparisons": comparisons, "creative": creative, "rationale": rationale,
            "unallocated": unallocated, "directives": dv.to_dict(), "directives_valid": directives_valid,
            "auto_terms": pack["auto_terms"], "auto_added_comparisons": auto_added, "soft_problems": soft}


# -- completeness: one soft nudge before acceptance ----------------------------------------------------------

_AMOUNT = r"\$\s?(\d[\d,]*(?:\.\d+)?)"
UNALLOCATED_BEFORE = re.compile(_AMOUNT + r"\s+(?:(?:of\s+(?:the\s+)?(?:budget|balance|\$[\d,.]+)|is|are|stays?|remains?|left|kept|goes|"
                                r"will\s+(?:stay|remain|be)|would\s+(?:stay|remain|be)|to\s+be|as)\s+){0,3}(?:unallocated|unspent|unbooked)\b", re.I)
UNALLOCATED_AFTER = re.compile(r"\b(?:unallocated|unspent)(?:\s+(?:budget|balance|amount|funds|money))?\s*(?:is|of|at|:|=|stays\s+at|"
                               r"remains\s+at|comes\s+to|totals?)\s*" + _AMOUNT, re.I)
NOTHING_UNALLOCATED = re.compile(r"\b(?:nothing|no\s+(?:money|budget|dollars?))\s+(?:is\s+|stays\s+|remains\s+)?(?:left\s+)?unallocated\b"
                                 r"|\bleaves?\s+nothing\s+unallocated\b", re.I)


def unallocated_mentions(text: str) -> list[float]:
    """Amounts a rationale states as unallocated: "$15 stays unallocated", "leaving $15 unallocated", "unallocated
    balance of $15", or "nothing is left unallocated" (0)."""
    text = str(text or "")
    found = [float(m.group(1).replace(",", "")) for m in UNALLOCATED_BEFORE.finditer(text)]
    found += [float(m.group(1).replace(",", "")) for m in UNALLOCATED_AFTER.finditer(text)]
    found += [0.0 for _ in NOTHING_UNALLOCATED.finditer(text)]
    return found


def rationale_unallocated_mismatch(text: str, unallocated: float) -> list[float]:
    """Stated unallocated amounts that disagree with the computed one. A whole-dollar amount within 50 cents of it
    is a rounding, not a disagreement."""
    out = []
    for amount in unallocated_mentions(text):
        if abs(amount - unallocated) <= 0.01 or (amount == int(amount) and abs(amount - unallocated) < 0.5):
            continue
        out.append(amount)
    return out


def soft_checks(store: Store, req: Request, result: dict) -> list[str]:
    """What an otherwise acceptable plan still seems to miss. Sent to the model once, as a nudge that does not
    count as a failed attempt; the next submission is accepted whatever it changes.

    - the question asks for a proposed test (terms.requested_deliverables), or prices one without a condition (the
      pack's parsed test terms), and the plan has none
    - a proposed test has no creative recommendation for the ad under test
    - a creative recommendation gives a reference but no source_id
    - the rationale states an unallocated amount that differs from the computed one
    - the soft problems assemble found (a test price that matches no offered option, unreadable timing)
    """
    notes = list(result["soft_problems"])
    proposed = [c for c in result["comparisons"] if c.get("status") == "proposed"]
    creative = result["creative"]
    asks = requested_deliverables(req)
    asked = asks["test"]
    if asked and not proposed:
        notes.append(f"the question asks for a proposed test (\"{asked}\"): add one proposed comparison with a decision_rule "
                     "on the primary metric and the secondary limit, and a creative_recommendation for the ad under test with a "
                     "reference and its source_id")
    elif result["pack"].get("test_terms") and not asks["conditional"] and not proposed:
        notes.append("the request prices a test (see the parsed test pricing and timing): add one proposed comparison with "
                     "estimated_cost_usd and a decision_rule on the primary metric and the secondary limit, and a "
                     "creative_recommendation for the ad under test with a reference and its source_id, even when it does "
                     "not fit the budget or the date")
    campaign_ads = {a["ad_id"] for a in store.ads_by_campaign.get(req.campaign_id, [])}
    recommended = {r.get("ad_variant_id") for r in creative}
    for c in proposed:
        text = " ".join(list(c.get("arms", [])) + list(c.get("varied", [])) + list(c.get("held_fixed", [])) + [str(c.get("decision_rule", ""))])
        named = [a for a in dict.fromkeys(re.findall(r"\bad_\d+\b", text)) if a in campaign_ads]
        if not creative or (named and not recommended & set(named)):
            target = " or ".join(named) if named else "the ad under test"
            notes.append(f"the proposed test has no matching creative_recommendation: add one for {target} with a reference "
                         "(timestamp range, image detail or copy line) and its source_id")
            break
    for r in creative:
        if str(r.get("reference", "")).strip() and not r.get("source_id"):
            notes.append(f"the creative recommendation for {r.get('ad_variant_id') or 'the new creative'} gives a reference but "
                         "no source_id; set source_id to the record that supports it (a video segment, the ad or a limit)")
    wrong = rationale_unallocated_mismatch(result["rationale"], result["unallocated"])
    if wrong:
        notes.append(f"the rationale says {money(wrong[0])} is unallocated, but the plan leaves {money(result['unallocated'])} "
                     "(the budget minus the allocations; a proposed test's cost is reported in its comparison and never deducted)")
    return notes


def test_budget_notes(result: dict) -> list[str]:
    """For the nudge: what each priced proposed test costs against the money the plan leaves unallocated."""
    out = []
    for c in result["comparisons"]:
        if c.get("status") == "proposed" and "estimated_cost_usd" in c:
            verdict = "fits" if c.get("fits_budget") else "does not fit"
            out.append(f"the proposed test costs {money(c['estimated_cost_usd'])} against the {money(result['unallocated'])} this plan "
                       f"leaves unallocated, so it {verdict} the budget; the rationale should say the same")
    return out


test_budget_notes.__test__ = False      # not a pytest test, although its name starts with "test"


# -- salvage from a rejected plan --------------------------------------------------------------------------


def salvage(store: Store, req: Request, pack: dict, submission) -> tuple[list[dict], list[dict]]:
    """The parts of a rejected submission that do not depend on its allocations and are valid on their own: each
    comparison that normalizes without a problem, and each creative recommendation whose fields and source are
    valid, in both cases with no record ID in their text that the case cannot cite. Returned as sent."""
    if not isinstance(submission, dict):
        return [], []
    unallocated = pack["baseline"]["unallocated_budget_usd"]
    comparisons, creative = [], []
    items, errors = _as_list(submission.get("comparisons"), "comparisons")
    for item in [] if errors else items:
        if not isinstance(item, dict):
            continue
        _, prose, _ = check_prose(store, req, pack, {"comparisons": [item]}, False)
        _, problems = normalize_comparisons(store, req, pack, [item], unallocated)
        if not prose and not problems:
            comparisons.append(item)
    items, errors = _as_list(submission.get("creative_recommendations"), "creative_recommendations")
    for item in [] if errors else items:
        if not isinstance(item, dict):
            continue
        _, prose, _ = check_prose(store, req, pack, {"creative_recommendations": [item]}, False)
        entries, problems = normalize_creative(store, req, [item])
        source = entries[0].get("source_id") if entries else None
        if not prose and not problems and (not source or resolve_source(store, req, source)[0]):
            creative.append(item)
    return comparisons, creative


def salvaged_submission(store: Store, req: Request, base: dict, rejected) -> tuple[dict, dict]:
    """The fallback submission `base` (offline.submission: the baseline booking and its templated rationale) with
    what `salvage` keeps from the rejected submission: the model's analyzed entries replace the templated ones for
    the same comparison, its proposed tests and creative recommendations are added. The rationale stays the
    templated one, because the model's was written for other allocations."""
    pack = build_pack(store, req, Directives.from_dict(base.get("directives")))
    comparisons, creative = salvage(store, req, pack, rejected)
    if not comparisons and not creative:
        return base, {}
    mine = {_as_id(c.get("comparison_id")) for c in comparisons if c.get("status") == "analyzed"}
    merged = [c for c in base["comparisons"] if c.get("comparison_id") not in mine] + comparisons
    out = {**base, "comparisons": merged, "creative_recommendations": list(base.get("creative_recommendations") or []) + creative}
    info = {"comparisons": [c.get("comparison_id") or "proposed" for c in comparisons], "creative_recommendations": len(creative)}
    return out, info


# -- citation details and rationale wording -------------------------------------------------------------

NUMBER = re.compile(r"(?<![\w.])\d[\d,]*(?:\.\d+)?")


def numbers_in(text) -> set[float]:
    """The numbers written in a text ("$1,234.50" -> 1234.5), ignoring digits inside record IDs such as ad_200."""
    out = set()
    for m in NUMBER.findall(str(text or "")):
        try:
            out.add(round(float(m.replace(",", "").rstrip(".")), 2))
        except ValueError:
            pass
    return out


def _values(rows) -> set[float]:
    out: set[float] = set()
    for row in rows:
        for v in row.values():
            if isinstance(v, bool) or v is None:
                continue
            if isinstance(v, (int, float)):
                out.add(round(float(v), 2))
            else:
                out |= numbers_in(v)
    return out


def record_numbers(store: Store, req: Request, pack: dict, sid: str) -> set[float]:
    """Every number the record behind `sid` carries, in its fields or its text."""
    rows: list[dict] = []
    deliveries = {d["delivery_id"] for d in store.case_deliveries(req.case_id)}
    deliveries |= {d["delivery_id"] for a in store.peer_ads(req.campaign_id) for d in store.deliveries_by_ad.get(a["ad_id"], [])}
    if sid == req.case_id:
        rows = [vars(req)]
    elif sid in store.scopes:
        rows = [store.scopes[sid]]
    elif sid in store.ads:
        rows = [store.ads[sid]]
    elif sid in store.deliveries:
        rows = [store.deliveries[sid]]
    elif sid.startswith("ad-limit_"):
        rows = [l for s in store.case_scopes(req.case_id) for l in store.limits_by_scope.get(s["scope_id"], []) if l["limit_id"] == sid]
    elif sid.startswith(("outcome-report_", "secondary-report_")):
        table = store.outcomes_by_delivery if sid.startswith("outcome") else store.secondary_by_delivery
        rows = [r for did in deliveries for r in table.get(did, []) if r["report_id"] == sid]
    elif sid.startswith("video-segment_"):
        rows = [g for did in deliveries for g in store.segments_by_delivery.get(did, []) if g["segment_report_id"] == sid]
    elif sid.startswith("ab-test_"):
        rows = list(store.ab_by_comparison.get(sid, []))
        rows += [{k: v for k, v in arm.items() if not isinstance(v, (list, dict))}
                 for c in pack["comparisons"] if c["comparison_id"] == sid for arm in c["arms"]]
    return _values(rows)


def merged_detail(standard: str, model: str, record: set[float]) -> str:
    """The detail of a record the harness already cites, after the model sent its own detail for it.

    The standard detail stays. The model's text is appended (after "; ", ending with a period) only when it adds
    numbers the standard detail does not state and every one of them is a number the record itself carries, so a
    citation never repeats a fact or carries a figure the record does not support."""
    model = model.strip()
    if not model or model in standard:
        return standard
    new = numbers_in(model) - numbers_in(standard)
    if not new or not new <= record:
        return standard
    return f"{standard.rstrip().rstrip('.')}; {model.rstrip('.')}."


def _creative_claim(c: dict) -> str:
    """Fallback detail for a creative recommendation's source: the element and the reference it names."""
    element = str(c.get("element") or "creative").strip()
    reference = str(c.get("reference") or "").strip()
    return f"Supports the {element} recommendation" + (f": {reference}." if reference else ".")


SCOPE_ID = re.compile(r"(?:\s*@\s*|(\bthe\s+))?\b(scope_\d+)\b", re.I)


def tidy_rationale(store: Store, text: str) -> str:
    """Client wording for a rationale: "<=" and ">=" (or "≤" and "≥") in words, and scope IDs as the regions they
    stand for."""
    text = re.sub(r"\s*(?:<=|≤)\s*", " at or below ", text)
    text = re.sub(r"\s*(?:>=|≥)\s*", " at least ", text)

    def region(m: re.Match) -> str:
        scope = store.scopes.get(m.group(2))
        if scope is None:
            return m.group(0)
        name = scope.get("region") or scope.get("country")
        if m.group(1):                               # "the scope_17 cap" -> "the Northeast cap"
            return f"{m.group(1)}{name}"
        if "@" in m.group(0):                        # "ad_13 @ scope_110" -> "ad_13 in Seattle"
            return f" in {place(name)}"
        return place(name)

    text = SCOPE_ID.sub(region, text)
    text = re.sub(r"([(\[])\s+", r"\1", text)
    return " ".join(text.split())
