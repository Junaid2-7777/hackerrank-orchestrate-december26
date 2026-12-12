"""Baseline regression harness.

`data/baseline_snapshot.json` holds the default-rule booking, `build_pack(store, req)["baseline"]`, of all
537 requests (500 scored and 37 samples) at commit 771a2a0, taken before any engine change from the review.
Every request must still book exactly that, except the cases in EXPECTED_CHANGES.

A package that is meant to move bookings adds each case it moves to EXPECTED_CHANGES with the booking it
must now produce. Any other move fails, and so does an entry that no longer moves anything.

    python code/tests/test_baselines.py      # list every case whose booking differs from the snapshot
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

CODE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_DIR))

from adplan.data import Store, _id_key  # noqa: E402
from adplan.evidence import build_pack  # noqa: E402

SNAPSHOT = Path(__file__).resolve().parent / "data" / "baseline_snapshot.json"

# case_id -> the booking the case must now produce. Each allocation is (ad_id, scope_id, usd), or (ad_id, usd)
# when the scope is not in question. An empty list means the case must book nothing.
# Keep one block per package, with a comment naming it.
EXPECTED_CHANGES: dict[str, list[tuple]] = {
    # P1: rules stated in the question or a limit's text become auto-directives (adplan/terms.py).
    # Shared cap in force at the cutoff (9): the less efficient ad is trimmed to the cap.
    "case_82": [("ad_135", "scope_1381", 72), ("ad_136", "scope_1382", 38)],
    "case_207": [("ad_131", "scope_1394", 70), ("ad_132", "scope_1395", 35)],
    "case_221": [("ad_139", "scope_1396", 75), ("ad_140", "scope_1397", 40)],
    "case_332": [("ad_46", "scope_1411", 70), ("ad_47", "scope_1412", 35)],
    "case_333": [("ad_72", "scope_1413", 85), ("ad_71", "scope_1414", 50)],
    "case_375": [("ad_113", "scope_1415", 82), ("ad_114", "scope_1416", 48)],
    "case_392": [("ad_24", "scope_1421", 80), ("ad_25", "scope_1422", 45)],
    "case_416": [("ad_107", "scope_1429", 80), ("ad_108", "scope_1430", 45)],
    "case_523": [("ad_85", "scope_1439", 70), ("ad_86", "scope_1440", 35)],
    # Per-ad contribution terms published in the question, already net of credits (6).
    "case_36": [("ad_09", "scope_1379", 125)],
    "case_44": [("ad_50", "scope_1380", 125)],
    "case_158": [("ad_123", "scope_1387", 155)],
    "case_296": [("ad_124", "scope_1402", 155)],
    "case_532": [("ad_11", "scope_1441", 125)],
    "case_569": [("ad_51", "scope_1444", 125)],
    # Contribution per qualifying order in the limit in force, before the incentive (9). case_470 stays empty.
    "case_59": [("ad_101", "scope_340", 135)],
    "case_145": [("ad_92", "scope_389", 125)],
    "case_245": [("ad_33", "scope_449", 150)],
    "case_282": [("ad_34", "scope_471", 150)],
    "case_291": [("ad_128", "scope_475", 160)],
    "case_343": [("ad_82", "scope_500", 160)],
    "case_346": [("ad_93", "scope_504", 125)],
    "case_518": [("ad_127", "scope_594", 160)],
    "case_626": [("ad_81", "scope_649", 160)],
    # P2: creative requirements decided from the records (adplan/terms.py). Unchanged on purpose: the decoy cases
    # case_75, 162, 303 and 570, the handoff cases case_388 and 579, and the unresolved ties case_157 and 257.
    # Cross-check decoy in the limit in force is excluded (8).
    "case_101": [("ad_102", "scope_1113", 135)],
    "case_103": [("ad_55", "scope_1115", 108)],
    "case_188": [("ad_34", "scope_1156", 118)],
    "case_236": [("ad_13", "scope_1179", 105)],
    "case_237": [("ad_23", "scope_1181", 135)],
    "case_513": [],                                       # the other unit misses the secondary limit (31/348 > 8%)
    "case_614": [("ad_21", "scope_1373", 116)],
    "case_625": [("ad_76", "scope_1375", 128)],
    # Placement approval in the question, matched against the catalog copy, CTA and file names (9).
    "case_61": [("ad_64", "scope_1087", 140)],
    "case_64": [("ad_132", "scope_1089", 120)],
    "case_171": [("ad_68", "scope_1151", 145)],
    "case_267": [("ad_47", "scope_1194", 120)],
    "case_304": [("ad_124", "scope_1227", 155)],
    "case_326": [("ad_61", "scope_1240", 135)],
    "case_407": [("ad_51", "scope_1279", 125)],
    "case_452": [("ad_72", "scope_1297", 150)],
    "case_516": [("ad_11", "scope_1325", 125)],
    # Signed trafficking handoff settled by slot length, body-copy script or PDF edition (3).
    "case_249": [("ad_192", "scope_792", 130)],
    "case_455": [("ad_217", "scope_1301", 120)],
    "case_241": [("ad_211", "scope_1186", 140)],
    # P3: special booking modes (adplan/engine.py plan_booking).
    # One indivisible block, the best rounded-down projection, at exactly its signed price (10).
    "case_54": [("ad_41", "scope_336", 150)],
    "case_63": [("ad_28", "scope_345", 131)],
    "case_197": [("ad_76", "scope_417", 142)],
    "case_247": [("ad_132", "scope_451", 107)],
    "case_307": [("ad_42", "scope_480", 151)],
    "case_308": [("ad_131", "scope_482", 112)],
    "case_440": [("ad_29", "scope_556", 138)],
    "case_477": [("ad_12", "scope_568", 116)],
    "case_520": [("ad_13", "scope_596", 123)],
    "case_586": [("ad_75", "scope_638", 139)],
    # Fixed booking options that cannot be prorated (2). case_442's 12% per-market cap rules out the Seattle
    # option, so the bundle wins. case_293 has no per-market cap: Seattle video plus Boston text (each bought once,
    # no shared line) projects 20 orders at a combined 4/40 = 10%, within the account-wide 10% limit and the $120
    # budget, which beats the bundle's 17. The review plan listed the bundle for case_293 as well.
    "case_293": [("ad_13", "scope_291", 60), ("ad_12", "scope_292", 60)],
    "case_442": [("ad_13", "scope_293", 42), ("ad_12", "scope_294", 58)],
    # Worst case of the question's fixed audit cohort, 2/100 = 2% (1). case_643's worst case is 3%, so it stays ad_107.
    "case_642": [("ad_191", "scope_1462", 140)],
}


def load_snapshot() -> dict[str, dict]:
    data = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    data.pop("_meta", None)
    return data


def current_bookings(store: Store, case_ids=None) -> dict[str, dict]:
    out = {}
    for req in store.scored + store.samples:
        if case_ids is not None and req.case_id not in case_ids:
            continue
        base = build_pack(store, req)["baseline"]
        allocations = sorted(([a["ad_variant_id"], a["scope"]["scope_id"], a["allocation_usd"]] for a in base["allocations"]),
                             key=lambda t: (_id_key(t[1]), _id_key(t[0])))
        out[req.case_id] = {"allocations": allocations, "unallocated": base["unallocated_budget_usd"]}
    return out


def _key(allocations) -> list[tuple]:
    return sorted((str(a[0]), str(a[1]), round(float(a[2]), 2)) if len(a) == 3 else (str(a[0]), round(float(a[1]), 2))
                  for a in allocations)


def matches_expected(actual: list, expected: list[tuple]) -> bool:
    """Compare a booking with an EXPECTED_CHANGES entry, by (ad, scope, usd) or by (ad, usd) when the entry omits scopes."""
    if expected and all(len(e) == 2 for e in expected):
        return _key([(a[0], a[2]) for a in actual]) == _key(expected)
    return _key(actual) == _key(expected)


def describe(booking: dict) -> str:
    parts = [f"{ad}@{scope} ${usd}" for ad, scope, usd in booking["allocations"]]
    return (" + ".join(parts) or "nothing") + f" (unallocated ${booking['unallocated']})"


def diff(snapshot: dict[str, dict], current: dict[str, dict]) -> list[str]:
    """One line per case that is not where it should be."""
    lines = []
    for cid in sorted(snapshot, key=_id_key):
        before, now = snapshot[cid], current[cid]
        if cid in EXPECTED_CHANGES:
            if not matches_expected(now["allocations"], EXPECTED_CHANGES[cid]):
                lines.append(f"{cid}: expected {EXPECTED_CHANGES[cid]}, books {describe(now)} (snapshot {describe(before)})")
        elif _key(now["allocations"]) != _key(before["allocations"]) or now["unallocated"] != before["unallocated"]:
            lines.append(f"{cid}: unexpected change from {describe(before)} to {describe(now)}")
    return lines


@pytest.fixture(scope="module")
def store() -> Store:
    return Store()


@pytest.fixture(scope="module")
def snapshot() -> dict[str, dict]:
    return load_snapshot()


@pytest.fixture(scope="module")
def current(store) -> dict[str, dict]:
    return current_bookings(store)


def test_snapshot_covers_every_request(store, snapshot):
    assert len(snapshot) == 537
    assert set(snapshot) == {r.case_id for r in store.scored + store.samples}
    assert set(EXPECTED_CHANGES) <= set(snapshot)


def test_bookings_move_only_where_expected(snapshot, current):
    problems = diff(snapshot, current)
    assert not problems, f"{len(problems)} case(s) off their expected booking:\n" + "\n".join(problems[:60])


def test_every_expected_change_moves_the_booking(snapshot):
    stale = [cid for cid, booking in EXPECTED_CHANGES.items() if matches_expected(snapshot[cid]["allocations"], booking)]
    assert not stale, f"EXPECTED_CHANGES entries that equal the snapshot (nothing moved): {stale}"


def main() -> int:
    store = Store()
    snapshot, current = load_snapshot(), current_bookings(store)
    moved = [cid for cid in sorted(snapshot, key=_id_key)
             if _key(current[cid]["allocations"]) != _key(snapshot[cid]["allocations"]) or current[cid]["unallocated"] != snapshot[cid]["unallocated"]]
    for cid in moved:
        tag = "expected" if cid in EXPECTED_CHANGES and matches_expected(current[cid]["allocations"], EXPECTED_CHANGES[cid]) else "UNEXPECTED"
        print(f"{cid} [{tag}]: {describe(snapshot[cid])} -> {describe(current[cid])}")
    missing = [cid for cid in EXPECTED_CHANGES if cid not in moved]
    print(f"{len(moved)} of {len(snapshot)} bookings differ from the snapshot; "
          f"{len(EXPECTED_CHANGES)} expected, {len(missing)} expected but unchanged {missing[:20]}")
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
