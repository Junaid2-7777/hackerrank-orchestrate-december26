"""Turn a planner submission into an output row and check it against the records.

`assemble` is the only place that writes numbers into a plan: decision
metrics, unallocated budget, comparison arm results and test-budget fields
are recomputed here from the dataset, never taken from the model.
"""
from __future__ import annotations

import json
import math

from .data import Request, Store
from .engine import Directives, fixed_option_sets, single_block_mode
from .evidence import build_pack, decision_metrics, money, standard_refs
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


def normalize_comparisons(store: Store, req: Request, pack: dict, raw, unallocated: float) -> tuple[list[dict], list[str]]:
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
                    cost = _amount(entry["estimated_cost_usd"], "estimated_cost_usd")
                    entry["estimated_cost_usd"] = clean(cost)
                    entry["available_for_test_usd"] = clean(unallocated)
                    entry["fits_budget"] = cost <= unallocated + EPS
                except (TypeError, ValueError, OverflowError):
                    problems.append("estimated_cost_usd must be a finite number")
        out.append(entry)
    return out, problems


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


def assemble(store: Store, req: Request, submission: dict) -> dict:
    """Build the output row for a submission and list what is wrong with it."""
    problems: list[str] = []
    if not isinstance(submission, dict):
        problems.append(f"the plan must be a JSON object, got {type(submission).__name__}")
        submission = {}
    try:
        dv = Directives.from_dict(submission.get("directives"))
    except (KeyError, TypeError, ValueError, AttributeError, OverflowError) as exc:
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
    items, p = _as_list(submission.get("extra_evidence"), "extra_evidence")
    problems += p
    for item in items:
        if not isinstance(item, dict):
            problems.append(f"extra_evidence entries must be objects with source_id and detail, got {_short(item)}")
            continue
        sid, detail = _as_id(item.get("source_id")) or "", _as_text(item.get("detail")).strip()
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

    rationale = " ".join(_as_text(submission.get("rationale")).split())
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
    # "directives" stays the model's own, so a trace replays exactly what the model sent; the terms parsed from the
    # request are applied by build_pack on every replay and reported apart under "auto_terms".
    return {"row": row, "problems": problems, "pack": pack, "allocations": allocations,
            "unallocated": unallocated, "directives": dv.to_dict(), "auto_terms": pack["auto_terms"]}
