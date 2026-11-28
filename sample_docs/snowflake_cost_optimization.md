# Snowflake Cost Optimization

Snowflake bills compute through virtual warehouses (charged in credits per second while running, with a 60-second minimum each time a warehouse resumes) and bills storage separately. Most savings come from controlling warehouse runtime.

## Right-size warehouses

Each step up in warehouse size doubles the credits per hour. Start small (X-Small or Small) and scale up only when a query is genuinely compute-bound. A larger warehouse that finishes a query in half the time costs the same, so measure before resizing.

## Auto-suspend and auto-resume

Set `AUTO_SUSPEND` to a low value such as 60 seconds for ETL and ad-hoc warehouses so they stop billing soon after the last query. Keep `AUTO_RESUME = TRUE` so users do not need to start them manually. BI warehouses that serve dashboards may use a slightly longer suspend time to keep the cache warm.

## Separate workloads

Give ETL jobs, BI dashboards and data science their own warehouses. This prevents one workload from slowing another and makes cost attribution by team straightforward. Multi-cluster warehouses help when many concurrent users queue on the same warehouse.

## Resource monitors

Create resource monitors with credit quotas at the account or warehouse level. They can notify administrators at a threshold such as 80 percent and suspend the warehouse at 100 percent, which prevents surprise bills from runaway queries.

## Query and storage hygiene

Select only the columns you need instead of `SELECT *`, because Snowflake stores data in columns and reading fewer columns scans less data. Clustering keys on very large tables improve partition pruning for common filters. Reduce Time Travel retention on staging tables and use transient tables for data that can be rebuilt, which lowers storage cost because transient tables have no Fail-safe period.
