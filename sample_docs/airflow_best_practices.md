# Airflow Best Practices

These notes collect practical rules for writing Apache Airflow DAGs that are reliable in production.

## Make tasks idempotent

An idempotent task produces the same result no matter how many times it runs for the same data interval. Airflow retries failed tasks and operators often re-run backfills, so idempotency is essential. The usual pattern is delete-then-insert (or MERGE) on the partition that belongs to the run's data interval, instead of blindly appending rows. Use the templated values `data_interval_start` and `data_interval_end` rather than `datetime.now()`, so a backfill for last Tuesday processes last Tuesday's data.

## Keep XComs small

XComs are stored in the Airflow metadata database. Passing large DataFrames through XCom slows the scheduler and can bloat the database. Write intermediate data to object storage such as S3 or to a staging folder in Parquet format, and pass only the file path or key through XCom.

## Retries and timeouts

Set `retries` and `retry_delay` in `default_args` so transient failures (network blips, API rate limits) recover automatically. Add `execution_timeout` to tasks that call external systems so a hung request does not block a worker slot forever. Exponential backoff with `retry_exponential_backoff=True` is kind to rate-limited APIs.

## Avoid top-level code

The scheduler parses every DAG file frequently. Database queries, API calls or heavy imports at the top level of a DAG file run on every parse and slow down scheduling. Put that work inside tasks.

## Catchup and backfills

`catchup=False` stops Airflow from creating a run for every missed interval since `start_date` when a DAG is first enabled. When historical data is needed, run an explicit backfill instead, which is easier to control.

## Data quality gates

Add a validation task between transform and load. If null ratios, uniqueness or value ranges fail, raise an exception so bad data never reaches the warehouse, and alert the team through Slack or email callbacks.
