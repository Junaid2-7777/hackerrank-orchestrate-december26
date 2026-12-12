"""Compare plans with the worked sample plans in dataset/sample_output.csv.

Usage (from the repo root):
    python code/evaluation/sample_check.py                # deterministic engine vs samples
    python code/evaluation/sample_check.py path/to/output.csv   # a generated CSV vs samples
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from adplan.data import Store  # noqa: E402
from adplan.evidence import build_pack, decision_metrics  # noqa: E402
from adplan.metrics import clean  # noqa: E402


def _alloc_set(allocations: list[dict]) -> set:
    return {(a["ad_variant_id"], a["scope"]["scope_id"], float(a["allocation_usd"])) for a in allocations}


def _metric_map(rows: list[dict]) -> dict:
    out = {}
    for m in rows:
        p, s = m["primary"], m["secondary"]
        out[(m["ad_variant_id"], m["scope"]["scope_id"])] = (
            None if p["value"] is None else round(float(p["value"]), 2), p["status"],
            None if s["value"] is None else round(float(s["value"]), 2), s["status"], s["meets_limit"],
        )
    return out


def compare(expected: dict, got: dict) -> list[str]:
    """Return a list of differences between an expected and a generated row."""
    diffs = []
    ea, ga = _alloc_set(json.loads(expected["allocations_json"])), _alloc_set(json.loads(got["allocations_json"]))
    if ea != ga:
        diffs.append(f"allocations expected {sorted(ea)} got {sorted(ga)}")
    if float(expected["unallocated_budget_usd"]) != float(got["unallocated_budget_usd"]):
        diffs.append(f"unallocated expected {expected['unallocated_budget_usd']} got {got['unallocated_budget_usd']}")
    em, gm = _metric_map(json.loads(expected["decision_metrics_json"])), _metric_map(json.loads(got["decision_metrics_json"]))
    for key in sorted(set(em) | set(gm)):
        if em.get(key) != gm.get(key):
            diffs.append(f"metric {key} expected {em.get(key)} got {gm.get(key)}")
    return diffs


def engine_row(store: Store, case_id: str) -> dict:
    """The deterministic plan for a case: build_pack's baseline, so the terms parsed from the request apply."""
    req = store.requests[case_id]
    pack = build_pack(store, req)
    allocations = pack["baseline"]["allocations"]
    spent = sum(a["allocation_usd"] for a in allocations)
    return {
        "case_id": case_id,
        "allocations_json": json.dumps(allocations),
        "unallocated_budget_usd": str(clean(req.budget_usd - spent)),
        "decision_metrics_json": json.dumps(decision_metrics(pack)),
    }


def main(argv: list[str]) -> int:
    store = Store()
    with open(store.dataset / "sample_output.csv", encoding="utf-8", newline="") as fh:
        expected = {r["case_id"]: r for r in csv.DictReader(fh)}
    if len(argv) > 1:
        with open(argv[1], encoding="utf-8", newline="") as fh:
            got = {r["case_id"]: r for r in csv.DictReader(fh)}
    else:
        got = {cid: engine_row(store, cid) for cid in expected}
    clean_cases = 0
    for cid, exp in expected.items():
        if cid not in got:
            print(f"{cid}: missing")
            continue
        diffs = compare(exp, got[cid])
        if diffs:
            print(f"{cid}:")
            for d in diffs:
                print(f"   {d}")
        else:
            clean_cases += 1
    print(f"{clean_cases}/{len(expected)} sample cases match on allocations, unallocated budget and decision metrics")
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main(sys.argv))
