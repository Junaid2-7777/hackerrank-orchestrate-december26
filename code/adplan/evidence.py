"""Per-case evidence pack: everything the planner may cite, cut off at as_of.

`build_pack` is the retrieval step; it also applies the terms `terms.py`
parses from the request. `render_pack` turns it into the compact text the
model reads. `standard_refs` produces the citations that follow mechanically
from the records used in the metric table.
"""
from __future__ import annotations

import datetime as dt

from .data import Request, Store, _id_key
from .engine import Directives, allocate, build_cells, efficiency, metric_row
from .metrics import clean, funnel_states, meets, primary_value, visible
from .terms import auto_directives, merge

MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def month_day(iso: str | None) -> str:
    if not iso:
        return "unknown date"
    d = dt.date.fromisoformat(iso[:10])
    return f"{MONTHS[d.month - 1]} {d.day}"


def words(snake: str) -> str:
    return snake.replace("_", " ")


def money(value: float | None) -> str:
    if value is None:
        return "n/a"
    v = clean(value)
    return f"${v:,}" if isinstance(v, int) else f"${v:,.2f}"


def _arm_results(store: Store, req: Request, rows: list[dict], dv: Directives) -> dict:
    """Pooled primary and secondary result for one arm of a completed comparison."""
    from .metrics import outcome_state, secondary_state
    deliveries = []
    for row in sorted(rows, key=lambda r: _id_key(r["delivery_id"])):
        d = store.deliveries[row["delivery_id"]]
        deliveries.append({"delivery": d,
                           "outcome": outcome_state(store, req, d["delivery_id"], dv.report_overrides.get(d["delivery_id"])),
                           "secondary": secondary_state(store, req, d["delivery_id"])})
    spend = sum(x["delivery"]["spend_usd"] for x in deliveries)
    o_ok = all(x["outcome"]["status"] == "confirmed" for x in deliveries)
    s_ok = all(x["secondary"]["status"] == "confirmed" for x in deliveries)
    outcomes = sum(x["outcome"]["count"] for x in deliveries) if o_ok else None
    num = sum(x["secondary"]["numerator"] for x in deliveries) if s_ok else None
    den = sum(x["secondary"]["denominator"] for x in deliveries) if s_ok else None
    ad_ids = sorted({x["delivery"]["ad_id"] for x in deliveries}, key=_id_key)
    unit_value = dv.unit_values.get(ad_ids[0]) if len(ad_ids) == 1 else None
    return {
        "arm_id": rows[0]["arm_id"],
        "delivery_ids": [x["delivery"]["delivery_id"] for x in deliveries],
        "ad_ids": ad_ids,
        "scope_ids": sorted({x["delivery"]["scope_id"] for x in deliveries}, key=_id_key),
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
    allocations = allocate(req, cells, dv)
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
        "baseline": {"allocations": allocations, "unallocated_budget_usd": clean(req.budget_usd - spent)},
    }


# -- rendering for the model ---------------------------------------------------


def _scope_line(s: dict) -> str:
    cap = "no scope cap" if s["max_spend_usd"] is None else f"scope cap {money(s['max_spend_usd'])}"
    elig = "ELIGIBLE" if s["eligible"] == 1 else "NOT ELIGIBLE"
    dims = ", ".join(str(v) for v in (s["country"], s["region"], s["platform"], s["channel"], s["device"], s["os"], s["language"], s["age_band"]) if v)
    return f"{s['scope_id']} [{elig}, {cap}] {dims} | audience: {s['audience']}"


def _fmt_seconds(ms: int) -> str:
    return f"{ms / 1000:.3f}".rstrip("0").rstrip(".") + "s"


def render_cells(pack: dict) -> str:
    req: Request = pack["request"]
    lines = []
    ranked = sorted(pack["cells"], key=lambda c: (c["scope"]["eligible"] != 1, _id_key(c["scope_id"]), -efficiency(req, c)))
    for c in ranked:
        p, s = c["primary"], c["secondary"]
        cap = "none" if c["cap_usd"] == float("inf") else money(c["cap_usd"])
        sec = f"{clean(s['value'])}% ({s['numerator']}/{s['denominator']})" if s["status"] == "confirmed" else s["status"]
        verdict = "FUNDABLE" if c["fundable"] else "NOT FUNDABLE: " + "; ".join(c["blockers"])
        lines.append(
            f"{c['ad_id']} @ {c['scope_id']}: spend {money(c['spend_usd'])}, outcomes {c['qualifying_outcomes']} ({c['outcome_status']}), "
            f"{p['name']}={clean(p['value'])} ({p['status']}), {s['name']}={sec} limit {s['operator']} {clean(s['limit'])}% "
            f"meets={s['meets_limit']}, cell cap {cap} from {c['cap_sources'] or 'nothing'} -> {verdict}"
        )
    return "\n".join(lines)


TERMS_HEADING = ("Terms parsed from the request (already applied to the metric table and the baseline booking; "
                 "you need not repeat them as directives, and a directive for the same term is replaced by the parsed value)")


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
    lines += [f"- CHECK: {f}" for f in auto["flags"]]
    lines += [f"- Your directive was replaced: {r}." for r in auto["replaced"]]
    return lines


def render_pack(pack: dict) -> str:
    req: Request = pack["request"]
    out: list[str] = []
    out.append("## Campaign brief (" + str(pack["brief"]["path"]) + ")")
    out.append(pack["brief"]["text"].strip())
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
            segs = "; ".join(
                f"{g['segment_report_id']} {_fmt_seconds(g['segment_start_ms'])}-{_fmt_seconds(g['segment_end_ms'])} "
                f"playbacks {g['playbacks_at_start']}->{g['playbacks_at_end']} cta_clicks {g['cta_clicks']}"
                for g in d["segments"])
            out.append(f"  video segments (offsets from the start of the original video): {segs}")

    terms = render_terms(pack)
    if terms:
        out.append(f"\n## {TERMS_HEADING}")
        out.extend(terms)

    out.append("\n## Metric table computed from the SELECTED snapshots (one line per ad and scope)")
    out.append(render_cells(pack))

    out.append("\n## Completed comparisons")
    if not pack["comparisons"]:
        out.append("(none recorded for this case)")
    for cmp_ in pack["comparisons"]:
        out.append(f"{cmp_['comparison_id']} (reported {cmp_['reported_on']})")
        for arm in cmp_["arms"]:
            sec = (f"{arm['secondary_value_pct']}% ({arm['secondary_numerator']}/{arm['secondary_denominator']}) meets={arm['meets_limit']}"
                   if arm["secondary_status"] == "confirmed" else arm["secondary_status"])
            out.append(f"  {arm['arm_id']}: deliveries {arm['delivery_ids']}, ads {arm['ad_ids']}, spend {money(arm['spend_usd'])}, "
                       f"outcomes {arm['qualifying_outcomes']} ({arm['outcome_status']}), cost per outcome {arm['cost_per_outcome_usd']}, "
                       f"{arm['primary_name']} {arm['primary_value']}, secondary {sec}")
            out.append(f"    assignment: {arm['assignment_method']}")
            out.append(f"    changed: {arm['changed_element']}")
            out.append(f"    held fixed: {arm['held_fixed']}")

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
    rules = "the default rules and the parsed terms" if pack["auto_terms"]["terms"] else "the default rules"
    out.append(f"\n## Baseline booking from {rules} (greedy: best fundable cell first, within caps and budget)")
    out.append(f"allocations: {base['allocations']}; unallocated {money(base['unallocated_budget_usd'])}")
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
        refs.append({"source_id": scope["scope_id"], "detail": f"Eligible placement in {scope['region'] or scope['country']}. {cap}"})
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
            region = c["scope"]["region"] or c["scope"]["country"]
            for x in c["deliveries"]:
                d = x["delivery"]
                refs.append({"source_id": d["delivery_id"],
                             "detail": f"{c['ad_id']} ran in {region} on {month_day(d['delivery_date'])} and spent {money(d['spend_usd'])}."})
    return refs


def decision_metrics(pack: dict) -> list[dict]:
    return [metric_row(c) for c in pack["cells"] if c["scope"]["eligible"] == 1]
