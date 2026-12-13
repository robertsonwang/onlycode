# SQL: Report Burst Gaps
Difficulty: Medium

Dialect: **Google BigQuery (GoogleSQL)**. This sandbox runs your query against DuckDB. A `TIMESTAMP_DIFF(ts1, ts2, unit)` helper is pre-registered to match BigQuery's signature (`TIMESTAMP_DIFF` isn't built into DuckDB natively).

One table, `reports`:

| column | type |
| --- | --- |
| report_id | INTEGER |
| content_id | INTEGER |
| reporter_id | INTEGER |
| reason | VARCHAR |
| reported_ts | TIMESTAMP |

The same piece of content is often reported multiple times in quick succession — a "burst" — which is itself a signal worth tracking separately from the raw report count.

Write a query that returns, for every report **except the first one filed against its content**:
- `report_id`
- `content_id`
- `gap_hours` — hours since the *immediately preceding* report on the same `content_id` (ordered by `reported_ts`, breaking ties by `report_id`)
- `is_burst` — `TRUE` if `gap_hours <= 1`, else `FALSE`

A content item's first report has nothing to compare against and should not appear in the output at all.

Sort by `content_id` ascending, then `reported_ts` ascending.

## Traps to avoid
- This needs `LAG(reported_ts) OVER (PARTITION BY content_id ORDER BY reported_ts ASC, report_id ASC)` — partitioned per content, not computed globally across all reports.
- Without the `report_id` tiebreaker, two reports with an identical `reported_ts` would have an ambiguous "previous" report.
- Don't forget to filter out the first report per content (`LAG` returns `NULL` for it) — it has no gap to report.

## Notes
- The editor only takes a raw SQL query. It's run against a throwaway DuckDB database built from the test's table data, and the result rows are compared against the expected output.
- Pattern: time windows/bucketing, using `LAG` to compare each row to the immediately preceding one within the same entity (not a global day-over-day comparison).
