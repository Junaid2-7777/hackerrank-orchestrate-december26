"""Read-only access to the supplied dataset.

Everything is loaded into memory once (the whole dataset is under 3 MB of
rows). Records are plain dicts keyed by their column names. Date columns are
ISO strings, so string comparison is date comparison.
"""
from __future__ import annotations

import csv
import re
import sqlite3
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET = REPO_ROOT / "dataset"

TABLES = (
    "ab_tests",
    "ad_limits",
    "ads",
    "case_scopes",
    "delivery_report",
    "outcome_reports",
    "secondary_reports",
    "video_segment_metrics",
)


def _num(text: str | None) -> float | None:
    if text is None or str(text).strip() == "":
        return None
    return float(text)


@dataclass(frozen=True)
class Request:
    case_id: str
    campaign_id: str
    question: str
    as_of: str
    decision_deadline: str
    budget_usd: float
    objective: str
    success_event: str
    outcome_value_usd: float | None
    incentive_cost_usd: float | None
    secondary_metric: str
    secondary_operator: str
    secondary_limit_pct: float

    @classmethod
    def from_row(cls, row: dict) -> "Request":
        return cls(
            case_id=row["case_id"],
            campaign_id=row["campaign_id"],
            question=row["question"],
            as_of=row["as_of"],
            decision_deadline=row["decision_deadline"],
            budget_usd=float(row["budget_usd"]),
            objective=row["objective"],
            success_event=row["success_event"],
            outcome_value_usd=_num(row.get("outcome_value_usd")),
            incentive_cost_usd=_num(row.get("incentive_cost_usd")),
            secondary_metric=row["secondary_metric"],
            secondary_operator=row["secondary_operator"],
            secondary_limit_pct=float(row["secondary_limit_pct"]),
        )


def _read_table(dataset: Path, name: str) -> list[dict]:
    con = sqlite3.connect(f"file:{(dataset / (name + '.sqlite')).as_posix()}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    try:
        return [dict(r) for r in con.execute(f'SELECT * FROM "{name}"')]
    finally:
        con.close()


def _id_key(record_id: str) -> tuple[str, int]:
    prefix, _, num = record_id.rpartition("_")
    return (prefix, int(num)) if num.isdigit() else (record_id, 0)


class Store:
    """All supplied records, indexed for per-case retrieval."""

    def __init__(self, dataset: Path | str = DEFAULT_DATASET):
        self.dataset = Path(dataset)
        t = {name: _read_table(self.dataset, name) for name in TABLES}

        self.ads: dict[str, dict] = {a["ad_id"]: a for a in t["ads"]}
        self.ads_by_campaign: dict[str, list[dict]] = defaultdict(list)
        for a in t["ads"]:
            self.ads_by_campaign[a["campaign_id"]].append(a)

        self.scopes: dict[str, dict] = {s["scope_id"]: s for s in t["case_scopes"]}
        self.scopes_by_case: dict[str, list[dict]] = defaultdict(list)
        for s in t["case_scopes"]:
            if s["case_id"]:
                self.scopes_by_case[s["case_id"]].append(s)

        self.deliveries: dict[str, dict] = {d["delivery_id"]: d for d in t["delivery_report"]}
        self.deliveries_by_scope: dict[str, list[dict]] = defaultdict(list)
        self.deliveries_by_ad: dict[str, list[dict]] = defaultdict(list)
        for d in t["delivery_report"]:
            self.deliveries_by_scope[d["scope_id"]].append(d)
            self.deliveries_by_ad[d["ad_id"]].append(d)

        self.outcomes_by_delivery: dict[str, list[dict]] = defaultdict(list)
        for o in t["outcome_reports"]:
            self.outcomes_by_delivery[o["delivery_id"]].append(o)
        self.secondary_by_delivery: dict[str, list[dict]] = defaultdict(list)
        for o in t["secondary_reports"]:
            self.secondary_by_delivery[o["delivery_id"]].append(o)
        self.segments_by_delivery: dict[str, list[dict]] = defaultdict(list)
        for g in t["video_segment_metrics"]:
            self.segments_by_delivery[g["delivery_id"]].append(g)
        for rows in self.segments_by_delivery.values():
            rows.sort(key=lambda g: (g["segment_start_ms"], g["segment_end_ms"]))

        self.limits_by_scope: dict[str, list[dict]] = defaultdict(list)
        for lim in t["ad_limits"]:
            self.limits_by_scope[lim["scope_id"]].append(lim)

        self.ab_by_delivery: dict[str, list[dict]] = defaultdict(list)
        self.ab_by_comparison: dict[str, list[dict]] = defaultdict(list)
        for a in t["ab_tests"]:
            self.ab_by_delivery[a["delivery_id"]].append(a)
            self.ab_by_comparison[a["comparison_id"]].append(a)

        self.briefs: dict[str, dict] = {}
        for path in sorted((self.dataset / "campaign_briefs").glob("*.md")):
            text = path.read_text(encoding="utf-8")
            m = re.search(r"\*\*Campaign ID\*\*\s*`([^`]+)`", text)
            if m:
                self.briefs[m.group(1)] = {"path": f"campaign_briefs/{path.name}", "text": text}

        self.scored = self._read_requests("marketing_requests.csv")
        self.samples = self._read_requests("sample_marketing_requests.csv")
        self.requests: dict[str, Request] = {r.case_id: r for r in self.scored + self.samples}

    def _read_requests(self, name: str) -> list[Request]:
        with open(self.dataset / name, encoding="utf-8", newline="") as fh:
            return [Request.from_row(r) for r in csv.DictReader(fh)]

    # -- per-case retrieval -------------------------------------------------

    def case_scopes(self, case_id: str) -> list[dict]:
        return sorted(self.scopes_by_case.get(case_id, []), key=lambda s: _id_key(s["scope_id"]))

    def case_deliveries(self, case_id: str) -> list[dict]:
        out = []
        for s in self.case_scopes(case_id):
            out.extend(self.deliveries_by_scope.get(s["scope_id"], []))
        return sorted(out, key=lambda d: _id_key(d["delivery_id"]))

    def peer_ads(self, campaign_id: str) -> list[dict]:
        return [a for a in self.ads_by_campaign.get(campaign_id, []) if a["ad_source"] == "peer"]

    def media_paths(self, ad_id: str) -> list[Path]:
        raw = self.ads[ad_id]["media_path"] or ""
        return [self.dataset / p.strip() for p in raw.splitlines() if p.strip()]
