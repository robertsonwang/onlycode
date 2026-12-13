# SQL: Reviewer Idle Gaps
Difficulty: Medium

Dialect: **Google BigQuery (GoogleSQL)**. This sandbox runs your query against DuckDB. A `TIMESTAMP_DIFF(ts1, ts2, unit)` helper is pre-registered to match BigQuery's signature.

One table, `moderation_actions`:

| column | type |
| --- | --- |
| action_id | INTEGER |
| content_id | INTEGER |
| reviewer_id | INTEGER |
| decision | VARCHAR |
| policy | VARCHAR |
| action_ts | TIMESTAMP |

Trust & Safety wants a sense of each reviewer's pacing: how long do they typically go between actions? A reviewer who's constantly active looks different from one who works in occasional bursts.

Write a query that returns, for each `reviewer_id` **who has taken at least two actions**:
- `reviewer_id`
- `avg_gap_hours` — the average number of hours between each of their consecutive actions (ordered by `action_ts`), rounded to 2 decimal places

A reviewer with only one action in the data has no gap to measure and should not appear in the output at all.

Sort by `reviewer_id` ascending.

## Traps to avoid
- Compute the gap between each action and the *immediately preceding action by the same reviewer* with `LAG(action_ts) OVER (PARTITION BY reviewer_id ORDER BY action_ts ASC)` — this is a per-reviewer sequential comparison, not a comparison against some global average.
- A reviewer's first action has no preceding action (`LAG` returns `NULL`) — exclude it from the average rather than treating a missing gap as `0`.
- `AVG()` over the per-row gaps, not `(MAX(action_ts) - MIN(action_ts)) / COUNT(*)` — the latter only works if actions are evenly spaced, which they aren't guaranteed to be.

## Notes
- The editor only takes a raw SQL query. It's run against a throwaway DuckDB database built from the test's table data, and the result rows are compared against the expected output.
- Pattern: time windows/bucketing, using `LAG` to compute per-row gaps before aggregating them.
