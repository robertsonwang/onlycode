# SQL: Classifier Score Trend
Difficulty: Medium

Dialect: **Google BigQuery (GoogleSQL)**. This sandbox runs your query against DuckDB, which supports `LAG` natively.

One table, `classifier_flags`:

| column | type |
| --- | --- |
| content_id | INTEGER |
| model_version | VARCHAR |
| score | DOUBLE |
| flagged_ts | TIMESTAMP |

The same content can be re-scored over time (by a newer model version, or the same one re-running). Trust & Safety wants to know whether a model's confidence in a piece of content is trending up, down, or holding steady across re-scores.

Write a query that returns, for every flag **except the first one on its content**:
- `content_id`
- `model_version`
- `score`
- `prev_score` — the `score` of the immediately preceding flag on the same content (ordered by `flagged_ts`)
- `trend` — `'increasing'` if `score > prev_score`, `'decreasing'` if `score < prev_score`, `'same'` if equal

A content item's first flag has nothing to compare against and should not appear in the output.

Sort by `content_id` ascending, then `flagged_ts` ascending.

## Traps to avoid
- `LAG(score) OVER (PARTITION BY content_id ORDER BY flagged_ts ASC)` — partition by content, not globally; otherwise you'd compare one content item's score to a different content item's unrelated previous flag.
- A `CASE WHEN score > prev_score ... WHEN score < prev_score ... ELSE 'same' END` correctly handles the "equal" case — don't just binary-split into increasing/decreasing and accidentally misclassify a tie.
- The first flag per content must be excluded, not given a `trend` of `NULL` or `'same'` — filter `prev_score IS NOT NULL`.

## Notes
- The editor only takes a raw SQL query. It's run against a throwaway DuckDB database built from the test's table data, and the result rows are compared against the expected output.
- Pattern: time windows/bucketing, using `LAG` to compare consecutive values within the same entity and classify the change.
