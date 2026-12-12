"""Turn a planner submission into an output row and check it against the records.

`assemble` is the only place that writes numbers into a plan: decision
metrics, unallocated budget, comparison arm results and test-budget fields
are recomputed here from the dataset, never taken from the model.
"""
from __future__ import annotations

import json
import math

from .data import Request, Store
from .engine import Directives
from .evidence import build_pack, decision_metrics, standard_refs
from .metrics import clean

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
    return problems


def normalize_allocations(raw) -> tuple[list[dict], list[str]]:
    out, problems = [], []
    for a in raw or []:
        try:
            ad = a.get("ad_variant_id") or a.get("ad_id")
            sid = a.get("scope_id") or (a.get("scope") or {}).get("scope_id")
            amount = float(a.get("allocation_usd"))
            if not ad or not sid:
                raise ValueError("missing ad_variant_id or scope_id")
            out.append({"ad_variant_id": str(ad), "scope": {"scope_id": str(sid)}, "allocation_usd": clean(amount)})
        except (TypeError, ValueError, AttributeError) as exc:
            problems.append(f"bad allocation entry {a!r}: {exc}")
    return out, problems


def normalize_comparisons(store: Store, req: Request, pack: dict, raw, unallocated: float) -> tuple[list[dict], list[str]]:
    known = {c["comparison_id"]: c for c in pack["comparisons"]}
    out, problems = [], []
    for item in raw or []:
        if not isinstance(item, dict):
            problems.append(f"comparison entry must be an object: {item!r}")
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
            cid = entry.get("comparison_id")
            if cid not in known:
                problems.append(f"analyzed comparison_id {cid!r} is not a completed comparison of this case (known: {sorted(known)})")
                continue
            recorded = [a["arm_id"] for a in known[cid]["arms"]]
            entry["arms"] = recorded
            if not str(entry.get("finding", "")).strip():
                problems.append(f"analyzed comparison {cid} needs a 'finding'")
            entry["arm_results"] = [{
                "arm_id": a["arm_id"], "delivery_ids": a["delivery_ids"], "ad_variant_ids": a["ad_ids"], "spend_usd": a["spend_usd"],
                "qualifying_outcomes": a["qualifying_outcomes"], "outcome_status": a["outcome_status"],
                "cost_per_outcome_usd": a["cost_per_outcome_usd"], "primary": {"name": a["primary_name"], "value": a["primary_value"]},
                "secondary": {"name": req.secondary_metric, "numerator": a["secondary_numerator"], "denominator": a["secondary_denominator"],
                              "value": a["secondary_value_pct"], "status": a["secondary_status"], "meets_limit": a["meets_limit"]},
            } for a in known[cid]["arms"]]
        else:
            entry["comparison_id"] = None
            if not str(entry.get("decision_rule", "")).strip():
                problems.append("proposed comparison needs a 'decision_rule' covering the primary and the secondary metric")
            if "estimated_cost_usd" in entry:
                try:
                    cost = float(entry["estimated_cost_usd"])
                    entry["estimated_cost_usd"] = clean(cost)
                    entry["available_for_test_usd"] = clean(unallocated)
                    entry["fits_budget"] = cost <= unallocated + EPS
                except (TypeError, ValueError):
                    problems.append("estimated_cost_usd must be a number")
        out.append(entry)
    return out, problems


def normalize_creative(store: Store, req: Request, raw) -> tuple[list[dict], list[str]]:
    campaign_ads = {a["ad_id"] for a in store.ads_by_campaign.get(req.campaign_id, [])}
    out, problems = [], []
    for item in raw or []:
        if not isinstance(item, dict):
            problems.append(f"creative recommendation must be an object: {item!r}")
            continue
        entry = {k: v for k, v in item.items() if v is not None or k == "ad_variant_id"}
        entry.setdefault("ad_variant_id", None)
        if entry["ad_variant_id"] is not None and entry["ad_variant_id"] not in campaign_ads:
            problems.append(f"creative recommendation names {entry['ad_variant_id']}, which is not an ad of {req.campaign_id}")
        for key in ("element", "proposed_change"):
            if not str(entry.get(key, "")).strip():
                problems.append(f"creative recommendation needs '{key}'")
        out.append(entry)
    return out, problems


def assemble(store: Store, req: Request, submission: dict) -> dict:
    """Build the output row for a submission and list what is wrong with it."""
    problems: list[str] = []
    try:
        dv = Directives.from_dict(submission.get("directives"))
    except (KeyError, TypeError, ValueError) as exc:
        problems.append(f"bad directives: {exc}")
        dv = Directives()
    pack = build_pack(store, req, dv)

    allocations, p = normalize_allocations(submission.get("allocations"))
    problems += p
    problems += check_allocations(req, pack, allocations)
    spent = sum(a["allocation_usd"] for a in allocations)
    unallocated = clean(req.budget_usd - spent)

    comparisons, p = normalize_comparisons(store, req, pack, submission.get("comparisons"), unallocated)
    problems += p
    creative, p = normalize_creative(store, req, submission.get("creative_recommendations"))
    problems += p

    refs = standard_refs(pack, allocations)
    seen = {r["source_id"] for r in refs}
    extra_ids = []
    for item in submission.get("extra_evidence") or []:
        sid, detail = str(item.get("source_id", "")).strip(), str(item.get("detail", "")).strip()
        ok, why = resolve_source(store, req, sid)
        if not ok:
            problems.append(f"evidence reference rejected: {why}")
            continue
        if not detail:
            problems.append(f"evidence reference {sid} needs a 'detail'")
            continue
        if sid in seen:
            for r in refs:
                if r["source_id"] == sid and detail not in r["detail"]:
                    r["detail"] = f"{r['detail']} {detail}"
        else:
            refs.append({"source_id": sid, "detail": detail})
            seen.add(sid)
        extra_ids.append(sid)
    for c in comparisons:
        if c["status"] == "analyzed" and c["comparison_id"] not in seen:
            refs.append({"source_id": c["comparison_id"], "detail": "Completed comparison used in the plan."})
            seen.add(c["comparison_id"])
    for c in creative:
        src = c.get("source_id")
        if src and src not in seen:
            ok, why = resolve_source(store, req, src)
            if not ok:
                problems.append(f"creative recommendation source rejected: {why}")

    rationale = " ".join(str(submission.get("rationale", "")).split())
    if not rationale:
        problems.append("rationale is empty")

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
    return {"row": row, "problems": problems, "pack": pack, "allocations": allocations,
            "unallocated": unallocated, "directives": dv.to_dict()}
