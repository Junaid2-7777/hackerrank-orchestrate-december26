"""Read-only access to the supplied dataset.

Everything is loaded into memory once (the whole dataset is under 3 MB of
rows). Records are plain dicts keyed by their column names. Date columns are
ISO strings, so string comparison is date comparison.

The dataset is `dataset/` beside the `code/` folder (the challenge checkout's
layout), or the folder named by ADPLAN_DATASET.
"""
from __future__ import annotations

import csv
import os
import re
import sqlite3
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET = REPO_ROOT / "dataset"
DATASET_ENV = "ADPLAN_DATASET"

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
REQUEST_FILES = ("marketing_requests.csv", "sample_marketing_requests.csv")
REQUIRED_FILES = tuple(f"{name}.sqlite" for name in TABLES) + REQUEST_FILES


class DatasetError(FileNotFoundError):
    """The supplied dataset is not where the solution looks for it."""


def dataset_dir() -> Path:
    """ADPLAN_DATASET when it is set, else `dataset/` beside the `code/` folder."""
    chosen = os.environ.get(DATASET_ENV, "").strip()
    return Path(chosen).expanduser() if chosen else DEFAULT_DATASET


def check_dataset(dataset: Path) -> None:
    """Raise DatasetError naming the folder and the missing files, instead of a bare sqlite or CSV error later."""
    missing = [name for name in REQUIRED_FILES if not (dataset / name).is_file()]
    if not (dataset / "campaign_briefs").is_dir():
        missing.append("campaign_briefs/")
    if not missing:
        return
    shown = ", ".join(missing[:4]) + (f" and {len(missing) - 4} more" if len(missing) > 4 else "")
    origin = f"{DATASET_ENV} points to" if os.environ.get(DATASET_ENV, "").strip() else "Looked for the dataset in"
    raise DatasetError(
        f"{origin} {dataset}, which is missing {shown}. Run from the challenge checkout with this code in "
        f"code/ next to dataset/ (unzip code.zip as code/ there), or set {DATASET_ENV} to the folder that holds "
        "marketing_requests.csv and the .sqlite tables.")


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
    path = dataset / (name + ".sqlite")
    try:
        con = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)
    except sqlite3.OperationalError as exc:
        raise DatasetError(f"Cannot open {path}: {exc}") from exc
    con.row_factory = sqlite3.Row
    try:
        return [dict(r) for r in con.execute(f'SELECT * FROM "{name}"')]
    except sqlite3.OperationalError as exc:
        raise DatasetError(f"Cannot read table {name} from {path}: {exc}") from exc
    finally:
        con.close()


def _id_key(record_id: str) -> tuple[str, int]:
    prefix, _, num = record_id.rpartition("_")
    return (prefix, int(num)) if num.isdigit() else (record_id, 0)


class Store:
    """All supplied records, indexed for per-case retrieval."""

    def __init__(self, dataset: Path | str | None = None):
        self.dataset = Path(dataset) if dataset is not None else dataset_dir()
        check_dataset(self.dataset)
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
