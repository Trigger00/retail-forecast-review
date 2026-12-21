-- Import results/predictions.csv as forecasts. The query runs in SQLite or DuckDB.
WITH candidates AS (
    SELECT week, sku, actual, 'mean4' AS model, mean4 AS prediction FROM forecasts WHERE split='test'
    UNION ALL SELECT week, sku, actual, 'year_ago', year_ago FROM forecasts WHERE split='test'
    UNION ALL SELECT week, sku, actual, 'elastic', elastic FROM forecasts WHERE split='test'
    UNION ALL SELECT week, sku, actual, 'xgb', xgb FROM forecasts WHERE split='test'
), errors AS (
    SELECT *, prediction - actual AS delta FROM candidates
)
SELECT model, COUNT(*) AS scored_rows, SUM(actual) AS total_units,
       100.0 * SUM(ABS(delta)) / NULLIF(SUM(actual),0) AS wape,
       AVG(ABS(delta)) AS mae,
       100.0 * SUM(delta) / NULLIF(SUM(actual),0) AS bias,
       SUM(CASE WHEN delta < 0 THEN -2 * delta ELSE delta END) AS loss_2_to_1
FROM errors GROUP BY model ORDER BY wape;
