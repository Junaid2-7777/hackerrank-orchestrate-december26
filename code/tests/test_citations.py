"""Row hygiene (P7): creative sources and recommended ads are cited, a model detail never runs on into a standard
citation, the standard details read like the worked samples, and the rationale uses words and regions."""
from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

import pytest

CODE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_DIR))

from adplan import offline  # noqa: E402
from adplan.data import Store  # noqa: E402
from adplan.evidence import words  # noqa: E402
from adplan.verify import assemble, merged_detail, tidy_rationale  # noqa: E402


@pytest.fixture(scope="module")
def store() -> Store:
    return Store()


def refs_of(result: dict) -> dict[str, str]:
    return {r["source_id"]: r["detail"] for r in json.loads(result["row"]["evidence_refs_json"])}


# ---- creative sources ---------------------------------------------------------------------------------------


def test_creative_source_and_ad_are_cited(store):
    req = store.requests["case_01"]
    plan = offline.submission(store, req)
    plan["creative_recommendations"] = [{"ad_variant_id": "ad_13", "element": "video opening", "reference": "00:03–00:04",
                                         "proposed_change": "Open with the phone shot.", "source_id": "video-segment_02"}]
    result = assemble(store, req, plan)
    assert result["problems"] == []
    refs = refs_of(result)
    assert refs["video-segment_02"] == "3–4s in delivery_03: 690 starts, 580 reaching the end, 36 CTA clicks."
    assert refs["ad_13"] == "Starbucks video ad with the CTA “Install Now”."
    # source_id stays in the recommendation, as in the samples.
    assert json.loads(result["row"]["creative_recommendations_json"])[0]["source_id"] == "video-segment_02"


def test_a_quoted_copy_line_is_the_ads_citation(store):
    req = store.requests["case_636"]
    plan = offline.submission(store, req)
    line = "Run the assigned steps and check the result in your practice organization."
    plan["creative_recommendations"] = [{"ad_variant_id": "ad_139", "element": "second sentence of the copy", "reference": line,
                                         "proposed_change": "Spell out the expected-output check.", "source_id": "ad_139"}]
    refs = refs_of(assemble(store, req, plan))
    assert refs["ad_139"].endswith(f"copy line: “{line}”")


def test_the_models_own_citation_is_kept(store):
    req = store.requests["case_01"]
    plan = offline.submission(store, req)
    plan["extra_evidence"] = [{"source_id": "video-segment_02", "detail": "Phone shot and “Order ahead in the app” at 00:03–00:04"}]
    plan["creative_recommendations"] = [{"ad_variant_id": "ad_13", "element": "video opening", "reference": "00:03–00:04",
                                         "proposed_change": "Open with the phone shot.", "source_id": "video-segment_02"}]
    cited = json.loads(assemble(store, req, plan)["row"]["evidence_refs_json"])
    assert [r["detail"] for r in cited if r["source_id"] == "video-segment_02"] == [plan["extra_evidence"][0]["detail"]]


def test_an_unknown_creative_source_is_still_rejected(store):
    req = store.requests["case_01"]
    plan = offline.submission(store, req)
    plan["creative_recommendations"] = [{"ad_variant_id": "ad_13", "element": "opening", "proposed_change": "x",
                                         "source_id": "video-segment_999999"}]
    result = assemble(store, req, plan)
    assert any("creative recommendation source rejected" in p for p in result["problems"])
    assert "video-segment_999999" not in refs_of(result)


# ---- model details on records the harness already cites --------------------------------------------------------


def test_model_detail_never_runs_on_into_a_standard_citation(store):
    req = store.requests["case_01"]
    plan = offline.submission(store, req)
    standard = refs_of(assemble(store, req, plan))
    impressions = store.deliveries["delivery_02"]["impressions"]
    plan["extra_evidence"] = [
        {"source_id": "ad-limit_01", "detail": "Boston text is capped at $55"},                # restates the record
        {"source_id": "outcome-report_02", "detail": "Video produced 12 qualifying Boston orders"},
        {"source_id": "outcome-report_08", "detail": "Shows 99 confirmed orders."},          # a figure the record does not carry
        {"source_id": "delivery_02", "detail": f"It reached {impressions:,} impressions"},   # a new figure the record carries
    ]
    refs = refs_of(assemble(store, req, plan))
    for sid in ("ad-limit_01", "outcome-report_02", "outcome-report_08"):
        assert refs[sid] == standard[sid]
    assert refs["delivery_02"] == f"{standard['delivery_02'].rstrip('.')}; It reached {impressions:,} impressions."


def test_merged_detail_rules():
    assert merged_detail("Cap $55.", "Capped at $55", {55.0}) == "Cap $55."
    assert merged_detail("Cap $55.", "Spent $41 so far", {55.0}) == "Cap $55."
    assert merged_detail("Cap $55.", "Spent $41 so far.", {55.0, 41.0}) == "Cap $55; Spent $41 so far."
    assert merged_detail("Cap $55.", "ad_200 is capped", {55.0}) == "Cap $55."          # digits inside an ID are not figures


# ---- standard wording ----------------------------------------------------------------------------------------------


@pytest.mark.parametrize("snake, text", [
    ("seven_day_uninstall_rate", "seven-day uninstall rate"),
    ("qualified_demo_no_show_rate", "qualified demo no-show rate"),
    ("first_confirmed_two_channel_cross_post", "first confirmed two-channel cross post"),
    ("first_order_delivery_failure_rate", "first-order delivery failure rate"),
    ("first_completed_assigned_test_mode_checkout", "first completed assigned test-mode checkout"),
    ("verified_eligible_in_store_purchase", "verified eligible in-store purchase"),
    ("first_fulfilled_attributed_app_order", "first fulfilled attributed app order"),
])
def test_words_hyphenate_compound_modifiers(snake, text):
    assert words(snake) == text


def test_regions_take_the_article(store):
    req = store.requests["case_11"]
    refs = refs_of(assemble(store, req, offline.submission(store, req)))
    assert refs["scope_17"] == "Eligible placement in the Northeast. Spend cap $78."
    assert refs["delivery_170"] == "ad_47 ran in the Northeast on Jul 25 and spent $56."


def test_sample_citations_match_more_often(store):
    with open(store.dataset / "sample_output.csv", encoding="utf-8", newline="") as fh:
        samples = {r["case_id"]: r for r in csv.DictReader(fh)}
    shared = exact = 0
    for cid, row in samples.items():
        req = store.requests[cid]
        got = refs_of(assemble(store, req, offline.submission(store, req)))
        for r in json.loads(row["evidence_refs_json"]):
            if r["source_id"] in got:
                shared += 1
                exact += got[r["source_id"]] == r["detail"]
    assert shared == 712 and exact >= 126            # 99 before the scope and delivery wording and the hyphen map


# ---- rationale -------------------------------------------------------------------------------------------------------


def test_offline_rationale_uses_words_and_regions(store):
    req = store.requests["case_58"]
    rationale = assemble(store, req, offline.submission(store, req))["row"]["rationale"]
    assert rationale == ("Fund ad_131 in Texas with $120: $11.20 per qualifying outcome, 8.89% against a limit of at or below 10%. "
                         "Not funded: ad_184 in Texas (primary pending).")
    for req in store.scored:
        text = assemble(store, req, offline.submission(store, req))["row"]["rationale"]
        assert not re.search(r"scope_\d|<=|>=", text), (req.case_id, text)


def test_model_rationale_is_put_in_client_wording(store):
    assert tidy_rationale(store, "Fund ad_13 @ scope_110 (<=10%); the scope_17 cap binds; scope_17 needs >= 3 orders.") == \
        "Fund ad_13 in Boston (at or below 10%); the Northeast cap binds; the Northeast needs at least 3 orders."
    assert tidy_rationale(store, "scope_99999999 stays as written.") == "scope_99999999 stays as written."
    assert tidy_rationale(store, "Uninstalls 4% ≤ 10% and orders ≥ 3.") == "Uninstalls 4% at or below 10% and orders at least 3."
    req = store.requests["case_01"]
    plan = offline.submission(store, req)
    plan["rationale"] = "Use Boston text (scope_110): uninstalls 4% <= 10%."
    assert assemble(store, req, plan)["row"]["rationale"] == "Use Boston text (Boston): uninstalls 4% at or below 10%."
