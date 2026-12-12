"""Per-case evidence pack: everything the planner may cite, cut off at as_of.

`build_pack` is the retrieval step; it also applies the terms `terms.py`
parses from the request. `render_pack` turns it into the compact text the
model reads. `standard_refs` produces the citations that follow mechanically
from the records used in the metric table.
"""
from __future__ import annotations

import datetime as dt
import re

from .data import Request, Store, _id_key
from .engine import Directives, block_projection, block_score, build_cells, efficiency, fixed_option_sets, metric_row, plan_booking
from .metrics import at_limit, clean, funnel_states, meets, primary_value, visible
from .terms import (FLAG_TAGS, _current_limits, auto_directives, merge, option_cost, option_fits_deadline, requested_deliverables,
                    test_terms)

MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

# Compound modifiers the worked samples hyphenate ("Seven-day uninstall rate", "no-show", "two-channel",
# "First-order delivery failure rate", "test-mode checkout", "in-store purchase").
HYPHENATED = re.compile(r"\b(seven|no|two|first|test|in) (day|show|channel|order|mode|store)\b", re.I)
HYPHEN_PAIRS = {("seven", "day"), ("no", "show"), ("two", "channel"), ("first", "order"), ("test", "mode"), ("in", "store")}
# Regions the samples write with "the": "Eligible placement in the Northeast", "ran in the West Coast".
REGIONS_WITH_ARTICLE = {"Northeast", "West Coast", "Midwest", "United States"}


def month_day(iso: str | None) -> str:
    if not iso:
        return "unknown date"
    d = dt.date.fromisoformat(iso[:10])
    return f"{MONTHS[d.month - 1]} {d.day}"


def words(snake: str) -> str:
    def hyphen(m: re.Match) -> str:
        return f"{m.group(1)}-{m.group(2)}" if (m.group(1).lower(), m.group(2).lower()) in HYPHEN_PAIRS else m.group(0)
    return HYPHENATED.sub(hyphen, snake.replace("_", " "))


def place(name: str | None) -> str:
    """A region as it reads after "in": "the Northeast", "Boston"."""
    name = name or "an unnamed region"
    return f"the {name}" if name in REGIONS_WITH_ARTICLE else name


def scope_place(scope: dict | None) -> str:
    scope = scope or {}
    return place(scope.get("region") or scope.get("country"))


def limit_phrase(operator: str, limit_pct: float) -> str:
    """A secondary limit in words: "at or below 10%", "at least 80%"."""
    text = {"<=": "at or below", ">=": "at least", "<": "below", ">": "above"}.get(operator, operator)
    return f"{text} {clean(limit_pct)}%"


def money(value: float | None) -> str:
    if value is None:
        return "n/a"
    v = clean(value)
    return f"${v:,}" if isinstance(v, int) else f"${v:,.2f}"


# A delivery of an arm that is not pooled into the arm's result, and why.
EXCLUDED_INELIGIBLE = "scope outside the assigned eligibility cohort"
EXCLUDED_OTHER_SCOPE = "scope differs from the arm's main delivery"


def _arm_results(store: Store, req: Request, rows: list[dict], dv: Directives) -> dict:
    """The result of one arm of a completed comparison.

    Every delivery of the arm gets its own row. The headline spend, outcomes and rates pool only the deliveries
    recorded in the scope of the arm's first delivery (by ID): a second batch on the same roster and scope is pooled,
    while a delivery recorded in another scope, such as a refill under the treatment label in a scope outside the
    assigned eligibility cohort, is listed in excluded_deliveries with its own figures and left out of the result.
    """
    from .metrics import outcome_state, secondary_state
    per = []
    for row in sorted(rows, key=lambda r: _id_key(r["delivery_id"])):
        d = store.deliveries[row["delivery_id"]]
        per.append({"delivery": d,
                    "outcome": outcome_state(store, req, d["delivery_id"], dv.report_overrides.get(d["delivery_id"])),
                    "secondary": secondary_state(store, req, d["delivery_id"]),
                    "eligible": (store.scopes.get(d["scope_id"]) or {}).get("eligible") == 1})
    main_scope = per[0]["delivery"]["scope_id"]
    deliveries = [x for x in per if x["delivery"]["scope_id"] == main_scope]
    spend = sum(x["delivery"]["spend_usd"] for x in deliveries)
    o_ok = all(x["outcome"]["status"] == "confirmed" for x in deliveries)
    s_ok = all(x["secondary"]["status"] == "confirmed" for x in deliveries)
    outcomes = sum(x["outcome"]["count"] for x in deliveries) if o_ok else None
    num = sum(x["secondary"]["numerator"] for x in deliveries) if s_ok else None
    den = sum(x["secondary"]["denominator"] for x in deliveries) if s_ok else None
    ad_ids = sorted({x["delivery"]["ad_id"] for x in deliveries}, key=_id_key)
    unit_value = dv.unit_values.get(ad_ids[0]) if len(ad_ids) == 1 else None

    def row_of(x: dict) -> dict:
        d, o, s = x["delivery"], x["outcome"], x["secondary"]
        pooled = d["scope_id"] == main_scope
        scope = store.scopes.get(d["scope_id"]) or {}
        return {"delivery_id": d["delivery_id"], "scope_id": d["scope_id"], "region": scope.get("region") or scope.get("country"),
                "eligible": x["eligible"], "ad_id": d["ad_id"],
                "spend_usd": clean(d["spend_usd"]), "qualifying_outcomes": o["count"] if o["status"] == "confirmed" else None,
                "outcome_status": o["status"], "secondary_numerator": s["numerator"] if s["status"] == "confirmed" else None,
                "secondary_denominator": s["denominator"] if s["status"] == "confirmed" else None,
                "secondary_status": s["status"], "pooled": pooled,
                "reason": None if pooled else (EXCLUDED_OTHER_SCOPE if x["eligible"] else EXCLUDED_INELIGIBLE)}

    rows_out = [row_of(x) for x in per]
    return {
        "arm_id": rows[0]["arm_id"],
        "delivery_ids": [x["delivery"]["delivery_id"] for x in per],
        "pooled_delivery_ids": [r["delivery_id"] for r in rows_out if r["pooled"]],
        "excluded_deliveries": [{k: v for k, v in r.items() if k != "pooled"} for r in rows_out if not r["pooled"]],
        "deliveries": rows_out,
        "ad_ids": ad_ids,
        "scope_ids": [main_scope],
        "spend_usd": clean(spend),
        "qualifying_outcomes": outcomes,
        "outcome_status": "confirmed" if o_ok else next(x["outcome"]["status"] for x in deliveries if x["outcome"]["status"] != "confirmed"),
        "primary_name": req.objective,
        "primary_value": clean(primary_value(req, spend, outcomes, unit_value, dv.subtract_incentive)),
        "cost_per_outcome_usd": clean(spend / outcomes) if outcomes else None,
        "secondary_numerator": num,
        "secondary_denominator": den,
        "secondary_value_pct": clean(num / den * 100.0) if s_ok and den else None,
        "secondary_status": "confirmed" if s_ok else next(x["secondary"]["status"] for x in deliveries if x["secondary"]["status"] != "confirmed"),
        "meets_limit": meets(req.secondary_operator, req.secondary_limit_pct, num, den) if s_ok and den else None,
        "outcome_report_ids": [x["outcome"]["report_id"] for x in deliveries if x["outcome"]["report_id"]],
        "secondary_report_ids": [x["secondary"]["report_id"] for x in deliveries if x["secondary"]["report_id"]],
        "assignment_method": " / ".join(dict.fromkeys(r["assignment_method"] for r in rows)),
        "changed_element": " / ".join(dict.fromkeys(r["changed_element"] for r in rows)),
        "held_fixed": " / ".join(dict.fromkeys(r["held_fixed"] for r in rows)),
    }


def build_comparisons(store: Store, req: Request, dv: Directives) -> list[dict]:
    case_deliveries = {d["delivery_id"] for d in store.case_deliveries(req.case_id)}
    ids = sorted({a["comparison_id"] for did in case_deliveries for a in store.ab_by_delivery.get(did, [])}, key=_id_key)
    out = []
    for cid in ids:
        rows = [r for r in store.ab_by_comparison[cid] if r["reported_on"] <= req.as_of]
        hidden_rows = len(store.ab_by_comparison[cid]) - len(rows)
        if not rows:
            continue
        arms: dict[str, list[dict]] = {}
        for r in rows:
            arms.setdefault(r["arm_id"], []).append(r)
        out.append({
            "comparison_id": cid,
            "reported_on": max(r["reported_on"] for r in rows),
            "arms": [_arm_results(store, req, arms[a], dv) for a in sorted(arms)],
            "rows_hidden_after_cutoff": hidden_rows,
            "outside_case_deliveries": sorted({r["delivery_id"] for r in rows} - case_deliveries, key=_id_key),
        })
    return out


def build_pack(store: Store, req: Request, directives: Directives | None = None) -> dict:
    """The case's evidence under the model's `directives` merged with the terms parsed from the request.

    pack["directives"] is the merged set every check applies. pack["auto_terms"] records what was parsed, what
    could not be applied, and which of the model's values a parsed term replaced.
    """
    auto = auto_directives(store, req)
    dv, replaced = merge(auto, directives or Directives())
    cells = build_cells(store, req, dv)
    booking = plan_booking(req, cells, dv)
    allocations = booking["allocations"]
    scopes = store.case_scopes(req.case_id)
    case_ads = sorted({c["ad_id"] for c in cells}, key=_id_key)
    brief = store.briefs.get(req.campaign_id, {"path": None, "text": ""})

    deliveries = []
    for c in cells:
        for x in c["deliveries"]:
            d = x["delivery"]
            deliveries.append({
                **d,
                "outcome": x["outcome"],
                "secondary": x["secondary"],
                "funnel": funnel_states(store, req, d["delivery_id"]),
                "segments": visible(store.segments_by_delivery.get(d["delivery_id"], []), req.as_of, "segment_report_id"),
                "comparisons": sorted({(a["comparison_id"], a["arm_id"]) for a in store.ab_by_delivery.get(d["delivery_id"], [])
                                       if a["reported_on"] <= req.as_of}),
            })

    peers = []
    for ad in sorted(store.peer_ads(req.campaign_id), key=lambda a: _id_key(a["ad_id"])):
        runs = []
        for d in sorted(store.deliveries_by_ad.get(ad["ad_id"], []), key=lambda d: _id_key(d["delivery_id"])):
            if d["delivery_date"] > req.as_of:
                continue
            runs.append({
                **d,
                "scope": store.scopes.get(d["scope_id"]),
                "reports": visible(store.outcomes_by_delivery.get(d["delivery_id"], []), req.as_of),
                "secondary_reports": visible(store.secondary_by_delivery.get(d["delivery_id"], []), req.as_of),
            })
        peers.append({"ad": ad, "deliveries": runs})

    spent = sum(a["allocation_usd"] for a in allocations)
    return {
        "request": req,
        "directives": dv,
        "auto_terms": {**auto.to_dict(), "replaced": replaced},
        "brief": brief,
        "scopes": scopes,
        "cells": cells,
        "deliveries": deliveries,
        "comparisons": build_comparisons(store, req, dv),
        "ads": [store.ads[a] for a in case_ads],
        "peers": peers,
        # "ties": runs of equally ranked cells the booking separated by ID order alone (see engine.plan_booking).
        "baseline": {"allocations": allocations, "unallocated_budget_usd": clean(req.budget_usd - spent),
                     "mode": booking["mode"], "ties": booking["ties"]},
        # Price and timing of a proposed test stated in the question or a limit in force (terms.test_terms), or None.
        "test_terms": test_terms(req, _current_limits(store, req)),
    }


# -- rendering for the model ---------------------------------------------------


def _scope_line(s: dict) -> str:
    cap = "no scope cap" if s["max_spend_usd"] is None else f"scope cap {money(s['max_spend_usd'])}"
    elig = "ELIGIBLE" if s["eligible"] == 1 else "NOT ELIGIBLE"
    dims = ", ".join(str(v) for v in (s["country"], s["region"], s["platform"], s["channel"], s["device"], s["os"], s["language"], s["age_band"]) if v)
    return f"{s['scope_id']} [{elig}, {cap}] {dims} | audience: {s['audience']}"


def _fmt_seconds(ms: int) -> str:
    return f"{ms / 1000:.3f}".rstrip("0").rstrip(".") + "s"


def _rank_text(req: Request, cell: dict, mode: str, dv: Directives) -> str:
    """The key the booking ranks a fundable cell by, as the model should quote it."""
    if mode == "single_block":
        n = block_projection(cell)
        if req.objective == "max_confirmed_outcomes":
            return f"block projects {n} outcomes"
        if req.objective == "cost_per_outcome":
            return f"block projects {money(cell['block_usd'] / n)} per outcome" if n else "block projects no outcome"
        net = primary_value(req, cell["block_usd"], n, dv.unit_values.get(cell["ad_id"]), dv.subtract_incentive)
        return f"block projects net value {money(net)}"
    key = efficiency(req, cell)
    if req.objective == "cost_per_outcome":
        return f"cost per outcome {money(-key)}"
    if req.objective == "net_value":
        return f"net value per historical $ {clean(key)}"
    return f"confirmed outcomes per historical $ {clean(key, 4)}"


def booking_ranks(pack: dict) -> dict[tuple[str, str], tuple[int, str]]:
    """(ad, scope) -> (rank, key text) for the cells the booking ranks: every fundable cell in greedy mode (the order
    engine.plan_booking books them in), the fundable blocks by their projection in single-block mode, none with
    fixed options (the option sets are ranked instead)."""
    req: Request = pack["request"]
    mode, dv = pack["baseline"]["mode"], pack["directives"]
    fundable = [c for c in pack["cells"] if c["fundable"]]
    if mode == "single_block":
        scored = [(block_score(req, c, dv), c) for c in fundable if c.get("block_usd") is not None]
        order = [c for s, c in sorted(((s, c) for s, c in scored if s is not None),
                                      key=lambda t: (-t[0], _id_key(t[1]["scope_id"]), _id_key(t[1]["ad_id"])))]
    elif mode == "greedy":
        order = sorted(fundable, key=lambda c: (-efficiency(req, c), _id_key(c["scope_id"]), _id_key(c["ad_id"])))
    else:
        order = []
    return {(c["ad_id"], c["scope_id"]): (i + 1, _rank_text(req, c, mode, dv)) for i, c in enumerate(order)}


def render_cells(pack: dict) -> str:
    req: Request = pack["request"]
    lines = []
    ranks = booking_ranks(pack)
    ranked = sorted(pack["cells"], key=lambda c: (c["scope"]["eligible"] != 1, _id_key(c["scope_id"]), -efficiency(req, c)))
    for c in ranked:
        p, s = c["primary"], c["secondary"]
        cap = "none" if c["cap_usd"] == float("inf") else money(c["cap_usd"])
        if s["status"] == "confirmed":
            sec = f"{clean(s['value'])}% ({s['numerator']}/{s['denominator']})"
        elif s["status"] == "projected":
            sec = f"projected {clean(s['value'])}% ({s['numerator']}/{s['denominator']}, {s.get('override')})"
        else:
            sec = s["status"]
        verdict = "FUNDABLE" if c["fundable"] else "NOT FUNDABLE: " + "; ".join(c["blockers"])
        rank = ranks.get((c["ad_id"], c["scope_id"]))
        if rank:
            verdict += f" (rank #{rank[0]}, {rank[1]})"
        block = ""
        if c.get("block_usd") is not None:
            projected = block_projection(c)
            block = f" | BLOCK {money(c['block_usd'])} all-or-nothing, projected {'n/a' if projected is None else projected}"
        lines.append(
            f"{c['ad_id']} @ {c['scope_id']}: spend {money(c['spend_usd'])}, outcomes {c['qualifying_outcomes']} ({c['outcome_status']}), "
            f"{p['name']}={clean(p['value'])} ({p['status']}), {s['name']}={sec} limit {s['operator']} {clean(s['limit'])}% "
            f"meets={s['meets_limit']}, cell cap {cap} from {c['cap_sources'] or 'nothing'} -> {verdict}{block}"
        )
    return "\n".join(lines)


TERMS_HEADING = ("Terms parsed from the request (already applied to the metric table and the baseline booking; "
                 "you need not repeat them as directives, and a directive that contradicts one is rejected)")


def _incentive_phrase(pack: dict) -> str:
    req: Request = pack["request"]
    if not pack["directives"].subtract_incentive:
        return "the incentive is not subtracted"
    if req.incentive_cost_usd:
        return f"the {money(req.incentive_cost_usd)} per-outcome incentive is subtracted"
    return "the request gives no incentive to subtract"


def render_terms(pack: dict) -> list[str]:
    """One line per term parsed from the request, per term that could not be applied, and per model value a term
    replaced. Empty when the request states none of the parsed templates."""
    auto = pack["auto_terms"]
    lines = []
    for t in auto["terms"]:
        if t["kind"] == "shared_cap":
            older = [f"the {money(x['cap_usd'])} cap effective {month_day(x['effective_on'])} is superseded" for x in t["superseded"]]
            older += [f"the {money(x['cap_usd'])} cap effective {month_day(x['effective_on'])} is not in force yet" for x in t["not_yet_in_force"]]
            lines.append(f"- Shared cap in force for {'+'.join(t['ad_ids'])}: {money(t['cap_usd'])} "
                         f"(effective {month_day(t['effective_on'])}{''.join('; ' + o for o in older)}). Source: {t['source_id']} question.")
        elif t["kind"] == "unit_values":
            values = ", ".join(f"{ad} {money(v)}" for ad, v in t["unit_values"].items())
            phrase = _incentive_phrase(pack)
            note = f"They already reflect returns and credits, so {phrase}" if t["already_net"] else phrase[0].upper() + phrase[1:]
            lines.append(f"- Contribution per qualifying unit, signed terms effective {month_day(t['effective_on'])}: {values}. "
                         f"{note}. Source: {t['source_id']} question.")
        elif t["kind"] == "limit_contribution":
            before = ", stated before the per-order incentive" if t["before_incentive"] else ""
            lines.append(f"- Contribution for {t['ad_id']} @ {t['scope_id']}: {money(t['unit_value'])} per qualifying outcome "
                         f"({t['source_id']}, in force{before}); {_incentive_phrase(pack)}.")
        elif t["kind"] == "cross_check":
            lines.append(f"- {t['ad_id']} @ {t['scope_id']} is excluded: its limit in force ({t['source_id']}) opens \"Cross-check this "
                         "unit against the same placement sign-off\", which marks the unit that fails that sign-off.")
        elif t["kind"] == "placement" and t["winner"]:
            lines.append(f"- Placement approval requires the shipped creative to use {t['requirement']} (question): "
                         f"{t['winner']} matches it best in its copy, CTA and file name ({', '.join(t['matched'])}), so "
                         f"{', '.join(t['excluded'])} {'is' if len(t['excluded']) == 1 else 'are'} excluded.")
        elif t["kind"] == "handoff" and t["decided"]:
            verdicts = "; ".join(f"{label} {'passes' if v['passes'] else 'is excluded'}: {v['detail']}" for label, v in t["verdicts"].items())
            lines.append(f"- Signed handoff ({t['source_id']}): {t['requirement']} Settled from the records: {verdicts}.")
        elif t["kind"] == "single_block":
            lines.append("- Book at most one complete block at its signed amount (question). A block projects its price over the "
                         "cell's historical spend times its confirmed outcomes, rounded down; the baseline books the single block "
                         "with the best projection, at exactly its price.")
        elif t["kind"] == "fixed_options":
            lines += _fixed_option_lines(pack)
        elif t["kind"] == "worst_case_secondary":
            pct = clean(t["numerator"] / t["denominator"] * 100)
            best = clean(t["best_numerator"] / t["denominator"] * 100)
            verdict = "meets" if t["meets_limit"] else "misses"
            lines.append(f"- Worst-case secondary for {t['ad_id']} @ {t['scope_id']} ({t['delivery_id']}, {t['report_id']} pending): "
                         f"{t['numerator']}/{t['denominator']} = {pct}% (best case {t['best_numerator']}/{t['denominator']} = {best}%), "
                         f"which {verdict} the {_limit_text(pack)} limit. Applied as a projected secondary. Source: {t['source_id']} question.")
    lines += [f"- {f}" if f.startswith(FLAG_TAGS) else f"- CHECK: {f}" for f in auto["flags"]]
    lines += [f"- Your directive was replaced: {r}." for r in auto["replaced"]]
    return lines


def _limit_text(pack: dict) -> str:
    req: Request = pack["request"]
    return f"{req.secondary_operator} {clean(req.secondary_limit_pct)}%"


def _fixed_option_lines(pack: dict) -> list[str]:
    """The fixed options as offered, then every purchasable set with its projection and whether it is feasible."""
    fo = pack["directives"].fixed_options
    offered = []
    for o in fo["options"]:
        parts = " + ".join(f"{l['ad_id']} @ {l['scope_id']} {money(l['allocation_usd'])}" for l in o["lines"])
        outcomes = sum(l["outcomes"] for l in o["lines"])
        num = sum(l["secondary_numerator"] for l in o["lines"])
        den = sum(l["secondary_denominator"] for l in o["lines"])
        offered.append(f"{o['name']} = {parts}, {outcomes} projected outcomes, secondary {num}/{den}")
    cap = f"; every funded market must also stay at or below {clean(fo['market_cap_pct'])}%" if fo.get("market_cap_pct") is not None else ""
    lines = [f"- Fixed booking options (question; bought whole, each at most once, never prorated; options that share a line "
             f"do not combine{cap}): " + "; ".join(offered) + "."]
    booked = sorted((a["ad_variant_id"], a["scope"]["scope_id"], clean(a["allocation_usd"])) for a in pack["baseline"]["allocations"])
    for s in fixed_option_sets(pack["request"], pack["cells"], pack["directives"]):
        rate = f"{clean(s['secondary_numerator'] / s['secondary_denominator'] * 100)}%" if s["secondary_denominator"] else "n/a"
        mine = sorted((l["ad_id"], l["scope_id"], clean(l["allocation_usd"])) for l in s["lines"])
        verdict = "feasible" if s["feasible"] else "not feasible: " + "; ".join(s["why_not"])
        tag = " <- baseline" if pack["baseline"]["mode"] == "fixed_options" and mine == booked else ""
        lines.append(f"  {' + '.join(s['names'])}: {money(s['spend_usd'])}, {s['outcomes']} projected outcomes, secondary "
                     f"{s['secondary_numerator']}/{s['secondary_denominator']} = {rate} -> {verdict}{tag}")
    return lines


TEST_TERMS_HEADING = ("Test pricing and timing parsed from the request (on a proposed test the harness sets estimated_cost_usd "
                      "from these, available_for_test_usd and fits_budget from your booking's unallocated budget, and "
                      "fits_deadline with the timing when the question names the date the result is needed by)")


def _option_line(option: dict, unallocated: float, deadline: str | None) -> str:
    name = f"{option['name'].capitalize()} slot" if option["name"] else "Test price"
    if option["total_usd"] is not None:
        price = f"{money(option['total_usd'])} total for both arms"
    else:
        fee = f" + {money(option['fee_usd'])} one-time fee" if option["fee_usd"] else ""
        price = f"{money(option['per_arm_usd'])} media per arm{fee} = {money(option_cost(option))} for 2 arms"
    cost = option_cost(option)
    budget = "fits" if cost <= unallocated + 0.005 else f"does not fit (short by {money(cost - unallocated)})"
    parts = [f"- {name} ({option['source_id']}): {price}. Against the {money(unallocated)} this booking leaves unallocated it {budget}."]
    if option["needed_per_arm"] is not None:
        avail = "" if option["available_per_arm"] is None else f", {option['available_per_arm']} available per arm"
        rate = "" if option["per_day_per_arm"] is None else f", {option['per_day_per_arm']} per arm per day"
        days = (" -> cannot reach the sample" if option["inventory_short"] else
                "" if option["delivery_days"] is None else f" -> {option['delivery_days']} delivery day(s)")
        parts.append(f"Each arm needs {option['needed_per_arm']}{avail}{rate}{days}.")
    if option["result_date"]:
        parts.append(f"Start {month_day(option['start_date'])} (day zero) + {option['delivery_days']} delivery + "
                     f"{option['review_days']} review day(s) = result {month_day(option['result_date'])}.")
    fits = option_fits_deadline(option, deadline)
    if fits is not None:
        parts.append(f"Result needed by {month_day(deadline)} (question): {'fits' if fits else 'does not fit'} the deadline.")
    return " ".join(parts)


def render_test_terms(pack: dict) -> list[str]:
    """One line per way the request prices a proposed test, with its cost, timing and feasibility under the booking
    in `pack`. Empty when the request prices no test."""
    terms = pack.get("test_terms")
    if not terms:
        return []
    unallocated = pack["baseline"]["unallocated_budget_usd"]
    lines = [_option_line(o, unallocated, terms["deadline"]) for o in terms["options"]]
    if len(terms["options"]) > 1:
        prices = " or ".join(f"{money(option_cost(o))} ({o['name'] or o['source_id']})" for o in terms["options"])
        lines.append(f"- The options are alternatives: set estimated_cost_usd on the proposed test to the price of the one you "
                     f"choose ({prices}), and the harness fills in that option's timing.")
    return lines


def render_ties(pack: dict) -> list[str]:
    """One line per tie the baseline broke by ID order alone."""
    lines = []
    for t in pack["baseline"].get("ties", []):
        booked = " and ".join(t["booked"]) or "neither"
        lines.append(f"TIE broken by id order only: {' vs '.join(t['cells'])} (equal {words(t['metric'])} {t['value']}); the baseline "
                     f"books {booked} only because of the id order. Decide from the creative requirement.")
    return lines


def cta_rate(segment: dict) -> float | None:
    """CTA clicks per 100 playbacks at the segment's start, or None when nothing started."""
    starts = segment["playbacks_at_start"]
    return clean(segment["cta_clicks"] / starts * 100) if starts else None


def render_segments(segments: list[dict]) -> str:
    """A delivery's segments with their CTA clicks per 100 starts; the highest rate is marked when there are several."""
    rates = [cta_rate(g) for g in segments]
    usable = [r for r in rates if r is not None]
    best = max(usable) if len(usable) > 1 else None
    parts = []
    for g, rate in zip(segments, rates):
        text = (f"{g['segment_report_id']} {_fmt_seconds(g['segment_start_ms'])}-{_fmt_seconds(g['segment_end_ms'])} "
                f"playbacks {g['playbacks_at_start']}->{g['playbacks_at_end']} cta_clicks {g['cta_clicks']} "
                f"(CTA per 100 starts {'n/a' if rate is None else rate})")
        if best is not None and rate == best:
            text += " <- highest CTA rate"
        parts.append(text)
    return "; ".join(parts)


def render_brief(text: str) -> str:
    """The brief with its headings demoted two levels, so its own "# Budget" sections sit inside the pack's
    "## Campaign brief" section instead of beside the pack's sections."""
    return re.sub(r"^(#+)(?=\s)", r"##\1", text.strip(), flags=re.M)


def budget_line(pack: dict) -> str:
    req: Request = pack["request"]
    return (f"The request's budget_usd ({money(req.budget_usd)}) governs this decision; a total budget or testing allowance in the "
            f"brief is campaign context. A proposed test is paid from what the rollout leaves unallocated (the baseline leaves "
            f"{money(pack['baseline']['unallocated_budget_usd'])}), and its cost is never deducted from unallocated_budget_usd.")


def checklist(pack: dict) -> list[str]:
    """What this request needs in the plan, read from the records and the question: the completed comparisons to
    report, a requested or conditional test, priced test options, special booking modes, ties and creative checks.
    The agent appends it to the user prompt; it is never in the system prompt, which stays the same for every case."""
    req: Request = pack["request"]
    items = []
    if pack["comparisons"]:
        ids = ", ".join(c["comparison_id"] for c in pack["comparisons"])
        items.append(f"Report each completed comparison with status \"analyzed\" and a finding: {ids}.")
    asks = requested_deliverables(req)
    if asks["test"]:
        items.append(f"The question asks for a proposed test (\"{asks['test']}\"). Add one proposed comparison (null comparison_id, "
                     "one varied element, an explicit held_fixed list, a decision_rule on the primary metric and the secondary "
                     "limit) and a creative_recommendation for the ad under test with a reference (timestamp range, image detail "
                     "or copy line) and its source_id.")
    for s in asks["conditional"]:
        items.append(f"The question asks for a test only under a condition (\"{s}\"). Check the condition against the records, "
                     "follow the branch that applies, and say which one did.")
    if pack.get("test_terms"):
        heading = TEST_TERMS_HEADING.split(' (')[0]
        if asks["test"] or asks["conditional"]:
            items.append(f"The request prices the test (see \"{heading}\"): give a proposed test estimated_cost_usd, and say in "
                         "the rationale whether it fits the money left unallocated.")
        else:
            items.append(f"The request prices a test (see \"{heading}\"): add one proposed comparison with estimated_cost_usd "
                         "and a creative_recommendation for the ad under test, even when it does not fit, and say in the "
                         "rationale whether it fits the money left unallocated and the date.")
    blocks = [f"{c['ad_id']} @ {c['scope_id']} {money(c['block_usd'])}" for c in pack["cells"] if c["fundable"] and c.get("block_usd") is not None]
    if blocks:
        items.append(f"Indivisible blocks: {', '.join(blocks)}. Book a block at exactly its price or not at all.")
    if pack["baseline"]["mode"] == "fixed_options":
        items.append("Fixed booking options: book exactly one feasible option set as offered, or nothing.")
    for t in pack["baseline"].get("ties", []):
        items.append(f"Tie broken only by ID order: {' vs '.join(t['cells'])}. Decide it from the question and the creatives.")
    for tag in dict.fromkeys(f.split(":")[0] for f in pack["auto_terms"]["flags"] if f.startswith(FLAG_TAGS)):
        items.append(f"{tag} (see the parsed terms): inspect what it names and settle it before booking.")
    edge = [f"{c['ad_id']} @ {c['scope_id']} {c['secondary']['numerator']}/{c['secondary']['denominator']}" for c in pack["cells"]
            if c["fundable"] and at_limit(req.secondary_operator, req.secondary_limit_pct, c["secondary"]["numerator"], c["secondary"]["denominator"])]
    if edge:
        items.append(f"At the limit: {', '.join(edge)} = {req.secondary_limit_pct:g}% exactly. secondary_operator "
                     f"{req.secondary_operator} includes equality, so {'it meets' if len(edge) == 1 else 'they meet'} the limit and "
                     f"{'stays' if len(edge) == 1 else 'stay'} fundable. A view in the question of how someone treats the boundary "
                     "does not change the request's operator: answer it in the rationale.")
    if req.objective == "net_value" and req.outcome_value_usd is None:
        missing = sorted({c["ad_id"] for c in pack["cells"] if c["scope"]["eligible"] == 1 and c["outcome_status"] == "confirmed"
                          and c["primary"]["status"] == "unavailable"}, key=_id_key)
        if missing:
            items.append(f"No outcome value is given and {', '.join(missing)} {'has' if len(missing) == 1 else 'have'} no unit value: "
                         "pass directives.unit_values only with a figure the question or a limit in force states for that ad.")
    if asks["test"] or asks["conditional"] or pack.get("test_terms"):
        items.append(f"unallocated_budget_usd is the budget minus the rollout allocations (the baseline leaves "
                     f"{money(pack['baseline']['unallocated_budget_usd'])}); a proposed test's cost is reported in its comparison "
                     "and never deducted from it.")
    items.append("submit_plan does not remember recompute_plan: send every directive you rely on in submit_plan's directives "
                 "({} when the default rules and the parsed terms are all you need).")
    return [f"- {item}" for item in items]


BOOKING_RULES = {
    "greedy": "greedy: best fundable cell first, within caps and budget",
    "single_block": "one complete block: the block with the best rounded-down projection, at exactly its signed price",
    "fixed_options": "fixed options: the feasible option set with the best projection, exactly as offered",
}


def render_pack(pack: dict) -> str:
    req: Request = pack["request"]
    out: list[str] = []
    out.append("## Campaign brief (" + str(pack["brief"]["path"]) + ")")
    out.append(render_brief(pack["brief"]["text"]))
    out.append(f"({budget_line(pack)})")
    out.append("\n## Scopes for this case")
    out.extend(_scope_line(s) for s in pack["scopes"])

    out.append("\n## Ad limits visible at the cutoff (state: current = in force, superseded, future = not yet in force)")
    any_limit = False
    for c in pack["cells"]:
        for l in c["limits"]:
            any_limit = True
            cap = "n/a" if l["max_spend_usd"] is None else money(l["max_spend_usd"])
            out.append(f"{l['limit_id']} [{l['state']}] {l['ad_id']} @ {l['scope_id']}: max spend {cap}, remaining capacity {l['remaining_capacity']}, "
                       f"effective {l['effective_on']}, reported {l['reported_on']} | {l['reason']}")
    if not any_limit:
        out.append("(none)")

    out.append("\n## Deliveries and their reports (only records reported on or before the cutoff)")
    for d in pack["deliveries"]:
        vs = "" if d["video_starts"] is None else f", video starts {d['video_starts']}"
        out.append(f"{d['delivery_id']}: {d['ad_id']} @ {d['scope_id']} on {d['delivery_date']}, impressions {d['impressions']}, clicks {d['clicks']}, "
                   f"interactions {d['interactions']}{vs}, spend {money(d['spend_usd'])}")
        o = d["outcome"]
        for snap in o["snapshots"]:
            tag = "SELECTED" if snap["selected"] else ("operational export, not the signed count" if snap["operational"] else "earlier snapshot")
            count = "pending" if snap["count"] is None else snap["count"]
            settles = f", settles {snap['settles_on']}" if snap["settles_on"] else ""
            definition = f" | {snap['definition']}" if snap["definition"] else ""
            out.append(f"  outcome {snap['report_id']} [{tag}] {req.success_event} = {count}, reported {snap['reported_on']}{settles}{definition}")
        if not o["snapshots"]:
            out.append("  outcome: no report of the qualifying event is visible at the cutoff")
        if o["hidden_after_cutoff"]:
            out.append(f"  ({o['hidden_after_cutoff']} later outcome snapshot(s) exist after the cutoff and are withheld)")
        for f in d["funnel"]:
            definition = f" | {f['definition']}" if f["definition"] else ""
            out.append(f"  {f['stage']} {f['report_id']} {f['event']} = {f['count']}, reported {f['reported_on']}{definition}")
        s = d["secondary"]
        for snap in s["snapshots"]:
            tag = "SELECTED" if snap["selected"] else "earlier snapshot"
            val = "pending" if snap["numerator"] is None else f"{snap['numerator']}/{snap['denominator']}"
            settles = f", settles {snap['settles_on']}" if snap["settles_on"] else ""
            out.append(f"  secondary {snap['report_id']} [{tag}] {req.secondary_metric} = {val} over {snap['window_days']} days, reported {snap['reported_on']}{settles}")
        if not s["snapshots"]:
            out.append(f"  secondary: no {req.secondary_metric} report is visible at the cutoff")
        if s["hidden_after_cutoff"]:
            out.append(f"  ({s['hidden_after_cutoff']} later secondary snapshot(s) exist after the cutoff and are withheld)")
        for m in s["other_metrics"]:
            out.append(f"  other metric {m['report_id']} {m['metric']} = {m['numerator']}/{m['denominator']} (not the requested secondary metric)")
        for cid, arm in d["comparisons"]:
            out.append(f"  in completed comparison {cid} as {arm}")
        if d["segments"]:
            out.append(f"  video segments (offsets from the start of the original video): {render_segments(d['segments'])}")

    terms = render_terms(pack)
    if terms:
        out.append(f"\n## {TERMS_HEADING}")
        out.extend(terms)

    out.append("\n## Metric table computed from the SELECTED snapshots (one line per ad and scope)")
    out.append(render_cells(pack))

    out.append("\n## Completed comparisons (each arm pools only the deliveries in its main delivery's scope; a delivery "
               "recorded in another scope is listed as EXCLUDED with its own figures)")
    if not pack["comparisons"]:
        out.append("(none recorded for this case)")
    for cmp_ in pack["comparisons"]:
        out.append(f"{cmp_['comparison_id']} (reported {cmp_['reported_on']})")
        for arm in cmp_["arms"]:
            sec = (f"{arm['secondary_value_pct']}% ({arm['secondary_numerator']}/{arm['secondary_denominator']}) meets={arm['meets_limit']}"
                   if arm["secondary_status"] == "confirmed" else arm["secondary_status"])
            excluded = [x["delivery_id"] for x in arm["excluded_deliveries"]]
            pooled = f"deliveries {arm['pooled_delivery_ids']}" + (f" (pooled; {', '.join(excluded)} excluded)" if excluded else "")
            out.append(f"  {arm['arm_id']}: {pooled}, ads {arm['ad_ids']}, spend {money(arm['spend_usd'])}, "
                       f"outcomes {arm['qualifying_outcomes']} ({arm['outcome_status']}), cost per outcome {arm['cost_per_outcome_usd']}, "
                       f"{arm['primary_name']} {arm['primary_value']}, secondary {sec}")
            if len(arm["deliveries"]) > 1:
                for x in arm["deliveries"]:
                    outcomes = x["qualifying_outcomes"] if x["outcome_status"] == "confirmed" else x["outcome_status"]
                    secondary = (f"{x['secondary_numerator']}/{x['secondary_denominator']}" if x["secondary_status"] == "confirmed"
                                 else x["secondary_status"])
                    verdict = "POOLED" if x["pooled"] else f"EXCLUDED: {x['reason']}"
                    out.append(f"    {x['delivery_id']} @ {x['scope_id']} [{'ELIGIBLE' if x['eligible'] else 'NOT ELIGIBLE'}]: "
                               f"spend {money(x['spend_usd'])}, outcomes {outcomes}, secondary {secondary} -> {verdict}")
            out.append(f"    assignment: {arm['assignment_method']}")
            out.append(f"    changed: {arm['changed_element']}")
            out.append(f"    held fixed: {arm['held_fixed']}")

    tests = render_test_terms(pack)
    if tests:
        out.append(f"\n## {TEST_TERMS_HEADING}")
        out.extend(tests)

    out.append("\n## Creatives (use inspect_creative to see the image or video frames)")
    for ad in pack["ads"]:
        media = (ad["media_path"] or "").replace("\n", " ; ") or "none (text only)"
        out.append(f"{ad['ad_id']} [{ad['brand']}] CTA: {ad['cta']} | media: {media}\n  copy: {ad['ad_copy']}")

    out.append("\n## Peer ads (ideas only; benchmark only if goal, audience and window are comparable)")
    if not pack["peers"]:
        out.append("(none)")
    for peer in pack["peers"]:
        ad = peer["ad"]
        media = (ad["media_path"] or "").replace("\n", " ; ") or "none"
        out.append(f"{ad['ad_id']} [{ad['brand']}] CTA: {ad['cta']} | media: {media}\n  copy: {ad['ad_copy']}")
        for d in peer["deliveries"]:
            sc = d["scope"] or {}
            out.append(f"  {d['delivery_id']} @ {d['scope_id']} ({sc.get('region')}, {sc.get('audience')}, {sc.get('channel')}) on {d['delivery_date']}: "
                       f"impressions {d['impressions']}, clicks {d['clicks']}, spend {money(d['spend_usd'])}")
            for r in d["reports"]:
                definition = f" | {r['measurement_definition']}" if r["measurement_definition"] else ""
                out.append(f"    {r['stage']} {r['report_id']} {r['event']} = {r['count']}, reported {r['reported_on']}{definition}")
            for r in d["secondary_reports"]:
                out.append(f"    secondary {r['report_id']} {r['metric']} = {r['numerator']}/{r['denominator']} over {r['window_days']} days")

    base = pack["baseline"]
    # A placement or handoff requirement that no check settled is only a flag; it does not change the booking.
    applied = [t for t in pack["auto_terms"]["terms"] if t["kind"] not in ("placement", "handoff") or t.get("winner") or t.get("decided")]
    rules = "the default rules and the parsed terms" if applied else "the default rules"
    out.append(f"\n## Baseline booking from {rules} ({BOOKING_RULES[base['mode']]})")
    out.append(f"allocations: {base['allocations']}; unallocated {money(base['unallocated_budget_usd'])}")
    out.extend(render_ties(pack))
    return "\n".join(out)


# -- citations ----------------------------------------------------------------


def objective_phrase(req: Request) -> str:
    event = words(req.success_event)
    if req.objective == "cost_per_outcome":
        return f"Lower cost per {event}"
    if req.objective == "net_value":
        return f"Maximize net value from {event}"
    return f"Maximize confirmed results for {event}"


def standard_refs(pack: dict, allocations: list[dict]) -> list[dict]:
    """Citations for the records the metric table and the booking rest on."""
    req: Request = pack["request"]
    refs = [{"source_id": req.case_id,
             "detail": f"{objective_phrase(req)}. The budget is {money(req.budget_usd)} and the evidence cutoff is {month_day(req.as_of)}. "
                       f"{words(req.secondary_metric).capitalize()} must be {req.secondary_operator} {clean(req.secondary_limit_pct)}%."}]
    funded = {(a["ad_variant_id"], a["scope"]["scope_id"]) for a in allocations}
    metric = words(req.secondary_metric).capitalize()
    for scope in pack["scopes"]:
        if scope["eligible"] != 1:
            continue
        cap = "No scope spend cap." if scope["max_spend_usd"] is None else f"Spend cap {money(scope['max_spend_usd'])}."
        refs.append({"source_id": scope["scope_id"], "detail": f"Eligible placement in {scope_place(scope)}. {cap}"})
        for c in pack["cells"]:
            if c["scope_id"] != scope["scope_id"]:
                continue
            region = scope["region"] or scope["country"]
            for x in c["deliveries"]:
                o, s = x["outcome"], x["secondary"]
                if o["report_id"]:
                    if o["status"] == "confirmed":
                        detail = f"{region} qualifying outcome report for {c['ad_id']}: {o['count']} confirmed."
                    else:
                        detail = f"{region} qualifying outcome for {c['ad_id']} is pending. Expected {month_day(o['settles_on'])}."
                    refs.append({"source_id": o["report_id"], "detail": detail})
                if s["report_id"]:
                    if s["status"] == "confirmed":
                        detail = f"{metric} was {s['numerator']} of {s['denominator']} over {s['window_days']} days for {c['ad_id']}."
                    elif s["status"] == "projected":
                        detail = (f"{metric} is pending for {c['ad_id']} (expected {month_day(s['settles_on'])}); "
                                  f"projected at {s['numerator']} of {s['denominator']}, the {s['override']}.")
                    elif s["status"] == "pending":
                        detail = f"{metric} is pending for {c['ad_id']}. Expected {month_day(s['settles_on'])}."
                    else:
                        detail = f"{metric} has no usable value for {c['ad_id']}."
                    refs.append({"source_id": s["report_id"], "detail": detail})
            for lim in c["limits"]:
                if lim["state"] == "current":
                    refs.append({"source_id": lim["limit_id"], "detail": lim["reason"]})
    for c in pack["cells"]:
        if (c["ad_id"], c["scope_id"]) in funded:
            for x in c["deliveries"]:
                refs.append({"source_id": x["delivery"]["delivery_id"], "detail": delivery_detail(x["delivery"], c["scope"])})
    return refs


def delivery_detail(d: dict, scope: dict | None) -> str:
    return f"{d['ad_id']} ran in {scope_place(scope)} on {month_day(d['delivery_date'])} and spent {money(d['spend_usd'])}."


# Sentences of an arm's changed_element that describe the arm rather than the change.
_NOT_A_CHANGE = re.compile(r"^(?:This is the|The caption opens with|The button reads|The ad has no CTA label|Arm [A-Z] contains the change"
                           r"|Use the (?:served )?ad catalog|The incumbent retains)")


def _sentences(text: str) -> list[str]:
    """Split a record's text into sentences without breaking inside a quoted “…” caption."""
    quotes: list[str] = []

    def hold(m: re.Match) -> str:
        quotes.append(m.group(0))
        return f"\x00{len(quotes) - 1}\x00"

    masked = re.sub(r"“[^”]*”", hold, text)
    parts = re.split(r"(?<=[.\x00])\s+(?=[A-Z])", masked)
    return [re.sub(r"\x00(\d+)\x00", lambda m: quotes[int(m.group(1))], p).strip() for p in parts if p.strip()]


def change_summary(cmp_: dict) -> str:
    """What the comparison changed, in the record's own words: the treatment arm's sentences that name the change
    ("The attachment changed from video to text only", "Added an opening line to the existing ad copy")."""
    for arm in reversed(cmp_["arms"]):
        text = arm["changed_element"].split(" / ")[0]
        sentences = [s.rstrip(".") for s in _sentences(text)]
        found = [s for s in sentences if not _NOT_A_CHANGE.match(s)]
        if found:
            found = list(dict.fromkeys(found))
            # Later sentences continue the first after "; ": "…presentation; the traffic handoff also reports…".
            return "; ".join([found[0]] + [s[0].lower() + s[1:] if s[1:2].islower() else s for s in found[1:]])
    return cmp_["arms"][-1]["changed_element"].split(" / ")[0].strip().rstrip(".")


def _arm_brief(arm: dict) -> str:
    ads = ", ".join(arm["ad_ids"])
    if arm["outcome_status"] != "confirmed":
        result = f"outcomes {arm['outcome_status']}"
    elif arm["cost_per_outcome_usd"] is None:
        result = f"{arm['qualifying_outcomes']} outcomes on {money(arm['spend_usd'])}"
    else:
        result = f"{arm['qualifying_outcomes']} outcomes at {money(arm['cost_per_outcome_usd'])} each"
    excluded = [x["delivery_id"] for x in arm["excluded_deliveries"]]
    note = f" ({', '.join(excluded)} excluded)" if excluded else ""
    return f"{arm['arm_id']} {ads}: {result}{note}"


def comparison_detail(cmp_: dict) -> str:
    """The citation for a completed comparison: what changed, then each arm's ad, outcomes and cost per outcome
    (pooled deliveries only)."""
    return f"{change_summary(cmp_)}. " + "; ".join(_arm_brief(a) for a in cmp_["arms"]) + "."


def _media_kind(ad: dict) -> str:
    paths = [p.strip().lower() for p in (ad.get("media_path") or "").splitlines() if p.strip()]
    if not paths:
        return "text-only"
    kinds = {"video" if p.endswith((".mp4", ".mov", ".webm", ".m4v")) else "PDF" if p.endswith(".pdf") else "image" for p in paths}
    if kinds == {"image"} and len(paths) > 1:
        return f"{len(paths)}-image"
    return " and ".join(sorted(kinds))


def _normalized(text: str) -> str:
    return " ".join(re.sub(r"[“”\"‘’']", "", text or "").split()).lower()


def ad_detail(ad: dict, reference: str | None = None) -> str:
    """The citation for an ad: the copy line a recommendation quotes, or the ad's brand, media and CTA."""
    ref = (reference or "").strip().strip("“”\"").strip()
    if ref and len(ref) > 3 and _normalized(ref) in _normalized(f"{ad.get('ad_copy') or ''} {ad.get('cta') or ''}"):
        return f"{ad['brand']} copy line: “{ref}”" + ("" if ref.endswith((".", "!", "?", "…")) else ".")
    cta = f" with the CTA “{ad['cta']}”" if ad.get("cta") else " with no CTA label"
    return f"{ad['brand']} {_media_kind(ad)} ad{cta}."


def segment_detail(seg: dict) -> str:
    """The citation for a video segment, as the worked samples write one."""
    def sec(ms: int) -> str:
        return f"{ms / 1000:.3f}".rstrip("0").rstrip(".")
    return (f"{sec(seg['segment_start_ms'])}–{sec(seg['segment_end_ms'])}s in {seg['delivery_id']}: {seg['playbacks_at_start']:,} starts, "
            f"{seg['playbacks_at_end']:,} reaching the end, {seg['cta_clicks']} CTA clicks.")


def record_detail(store: Store, pack: dict, source_id: str, reference: str | None = None) -> str | None:
    """A deterministic citation detail for a record a creative recommendation rests on, or None for a kind of
    record this does not describe. The caller has already checked that the ID is citable for the case."""
    if source_id.startswith("video-segment_"):
        seg = next((g for rows in store.segments_by_delivery.values() for g in rows if g["segment_report_id"] == source_id), None)
        return segment_detail(seg) if seg else None
    if source_id.startswith("ad_") and source_id in store.ads:
        return ad_detail(store.ads[source_id], reference)
    if source_id.startswith("delivery_") and source_id in store.deliveries:
        d = store.deliveries[source_id]
        return delivery_detail(d, store.scopes.get(d["scope_id"]))
    if source_id.startswith("ab-test_"):
        cmp_ = next((c for c in pack["comparisons"] if c["comparison_id"] == source_id), None)
        return comparison_detail(cmp_) if cmp_ else None
    if source_id.startswith("ad-limit_"):
        lim = next((l for c in pack["cells"] for l in c["limits"] if l["limit_id"] == source_id), None)
        return lim["reason"] if lim and lim["reason"] else None
    return None


def decision_metrics(pack: dict) -> list[dict]:
    return [metric_row(c) for c in pack["cells"] if c["scope"]["eligible"] == 1]
