# Data model

Everything is under `dataset/`. Each SQLite file holds one table named after the file. Counts were measured on 2026-12-12 across the 500 scored and 37 sample cases together.

## Join path

```text
marketing_requests.case_id ──► case_scopes.case_id          (1 to 4 scopes per case)
case_scopes.scope_id       ──► delivery_report.scope_id     (1 to 20 deliveries per case)
delivery_report.ad_id      ──► ads.ad_id                    (copy, CTA, media, campaign or peer)
delivery_report.delivery_id──► outcome_reports, secondary_reports,
                               video_segment_metrics, ab_tests
(scope_id, ad_id)          ──► ad_limits
marketing_requests.campaign_id ──► campaign_briefs/*.md  (match on the "Campaign ID" line)
                               ──► ads.campaign_id       (campaign ads and their peer ads)
```

Sample and scored `case_id`s do not overlap. All 537 cases have scopes.

## Tables

### case_scopes (1,239 rows)

`scope_id, case_id, country, region, audience, platform, channel, device, os, language, age_band, eligible, max_spend_usd`

- Client scopes have a `case_id` and `eligible` 0 or 1 (468 ineligible, 726 eligible).
- 45 peer scopes have `case_id`, `eligible` and `max_spend_usd` all NULL.
- 80 eligible scopes have no `max_spend_usd`, so the scope itself sets no cap.

### delivery_report (2,155 rows)

`delivery_id, scope_id, delivery_date, impressions, clicks, interactions, video_starts, spend_usd, ad_id`

- One row per ad, scope and delivery date. `video_starts` is NULL for non-video ads.
- No delivery is dated after its case's `as_of`.

### ads (221 rows)

`ad_id, campaign_id, ad_copy, cta, media_path, ad_source, brand`

- `ad_source` is `campaign` (207) or `peer` (14). Peer ads carry the client `campaign_id` they relate to.
- `media_path` is relative to `dataset/`. Empty for 8 text-only ads. 92 are `.mp4`. Carousels list several image paths separated by newlines.

### outcome_reports (4,571 rows)

`report_id, delivery_id, event, stage, count, reported_on, settles_on, measurement_definition`

- `stage` is `funnel` (intermediate steps such as installs) or `outcome` (the qualifying event).
- Pending rows have `count` NULL and a `settles_on` date (62 rows, all `outcome`).
- 167 `(delivery_id, event)` pairs have several snapshots. Use the latest with `reported_on <= as_of`.
- 54 rows are reported after the case's `as_of`. Exclude them.

### secondary_reports (2,193 rows)

`report_id, delivery_id, metric, numerator, denominator, window_days, reported_on, settles_on`

- Rate = numerator / denominator x 100. 77 rows have a NULL numerator (pending). No zero denominators today, but handle them as `unavailable`.
- 76 `(delivery_id, metric)` pairs have several snapshots. 71 rows are reported after `as_of`.
- 30 rows carry a metric that is not the request's `secondary_metric`. Match on the metric name.

### ad_limits (792 rows)

`limit_id, scope_id, ad_id, max_spend_usd, remaining_capacity, effective_on, reported_on, reason`

- `max_spend_usd` caps spend for that ad in that scope (21 rows are 0, a block). `remaining_capacity` (18 rows) caps fulfillable outcomes.
- 116 rows are reported after `as_of`. 184 have `effective_on` after `as_of`.
- `reason` is free text and often explains a creative or operations constraint worth citing.

### ab_tests (210 rows, 98 comparisons)

`comparison_id, arm_id, delivery_id, assignment_method, changed_element, held_fixed, reported_on`

- Primary key is `(comparison_id, arm_id, delivery_id)`. 14 arms span several deliveries, so pooling has to be justified.
- `assignment_method`, `changed_element` and `held_fixed` are prose. Read them to judge whether assignment was randomized and whether one element was isolated.
- No comparison is reported after its case's `as_of`.

### video_segment_metrics (594 rows, 270 deliveries)

`segment_report_id, delivery_id, segment_start_ms, segment_end_ms, playbacks_at_start, playbacks_at_end, cta_clicks, reported_on`

- Millisecond offsets from the start of the linked original video.

## Evidence source IDs

Cite the record's own ID in `evidence_refs_json`: `case_NN`, `scope_NN`, `delivery_NN`, `outcome-report_NN`, `secondary-report_NN`, `ad-limit_NN`, `ab-test_NN`, `video-segment_NN`, `ad_NN`.

## Worked example (sample case_01, Starbucks, as_of 2026-06-05, budget $180)

- Boston `scope_110`: video `ad_13` costs $6 per order but has 12% uninstalls, over the 10% limit. Text `ad_12` costs $9 and passes at 4%. `ad-limit_01` caps the text ad at $55.
- Seattle `scope_29`: video passes at 3.33% and $6 per order. The text ad's uninstall report settles after the decision deadline, so it is `pending`. Scope cap is $110.
- Plan: $55 to `ad_12` in Boston, $110 to `ad_13` in Seattle, $15 unallocated.
