-- =====================================================================
-- Sample SQL queries for the Istanbul real estate database
--
-- Run all of them:   psql -d emlak -f sql/sample_queries.sql
-- Each query shows one way the project uses the database: reading the raw and cleaned data,
-- checking model results, and reading the price history and the price index.
-- The ER diagram of these tables is in figures/er_diagram.png.
-- =====================================================================


-- 1) Data pipeline: how many rows each cleaning step removed or changed
SELECT step_no, step, action, rows_affected, rows_remaining
FROM cleaning_summary
ORDER BY step_no;


-- 2) Market overview by district (3-table JOIN + GROUP BY + HAVING)
--    Median sale price per gross m² and number of listings, top 10 most expensive districts
SELECT d.name                                                      AS district,
       COUNT(*)                                                    AS listings,
       ROUND(PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY l.price / l.gross_m2)::numeric) AS median_price_per_m2
FROM listings l
JOIN neighborhoods n ON n.neighborhood_id = l.neighborhood_id
JOIN districts     d ON d.district_id     = n.district_id
GROUP BY d.name
HAVING COUNT(*) >= 100
ORDER BY median_price_per_m2 DESC
LIMIT 10;


-- 3) Gross rental yield by district: yearly rent / price (only listings with a declared rent)
SELECT district,
       COUNT(*)                                                                 AS listings_with_rent,
       ROUND(100 * PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY 12 * rent / price)::numeric, 2) AS median_yield_pct
FROM v_listings
WHERE rent IS NOT NULL
GROUP BY district
HAVING COUNT(*) >= 50
ORDER BY median_yield_pct DESC
LIMIT 10;


-- 4) Model comparison: latest run of every model, test-set metrics (DISTINCT ON)
SELECT target, model_name, rmse, mae, ROUND(mape, 2) AS mape_pct, r2, trained_at
FROM (
    SELECT DISTINCT ON (m.target, m.model_name)
           m.target, m.model_name, x.rmse, x.mae, x.mape, x.r2, m.trained_at
    FROM models m
    JOIN metrics x ON x.model_id = m.model_id
    WHERE x.split = 'test'
    ORDER BY m.target, m.model_name, m.trained_at DESC
) latest
ORDER BY target, rmse;


-- 5) Best model per target: lowest validation RMSE, latest run of each model (DISTINCT ON + window function RANK)
SELECT target, model_name, validation_rmse, hyperparameters
FROM (
    SELECT latest.*, RANK() OVER (PARTITION BY target ORDER BY validation_rmse) AS rnk
    FROM (
        SELECT DISTINCT ON (m.target, m.model_name)
               m.target, m.model_name, x.rmse AS validation_rmse, m.hyperparameters
        FROM models m
        JOIN metrics x ON x.model_id = m.model_id
        WHERE x.split = 'validation'
        ORDER BY m.target, m.model_name, m.trained_at DESC
    ) latest
) ranked
WHERE rnk = 1;


-- 6) Where does the best price model make the biggest errors? Test-set error by district
--    (predictions -> listings -> neighborhoods -> districts)
WITH best_price_model AS (
    SELECT m.model_id
    FROM models m
    JOIN metrics x ON x.model_id = m.model_id
    WHERE m.target = 'price' AND x.split = 'validation'
      AND EXISTS (SELECT 1 FROM predictions p WHERE p.model_id = m.model_id AND p.source = 'test')
    ORDER BY x.rmse
    LIMIT 1
)
SELECT d.name                                                         AS district,
       COUNT(*)                                                       AS test_listings,
       ROUND(AVG(ABS(p.predicted - p.actual) / p.actual) * 100, 1)    AS mape_pct
FROM predictions p
JOIN best_price_model b ON b.model_id = p.model_id
JOIN listings      l ON l.listing_id      = p.listing_id
JOIN neighborhoods n ON n.neighborhood_id = l.neighborhood_id
JOIN districts     d ON d.district_id     = n.district_id
WHERE p.source = 'test'
GROUP BY d.name
HAVING COUNT(*) >= 30
ORDER BY mape_pct DESC
LIMIT 10;


-- 7) Latest estimates made in the Streamlit app (reading the JSONB inputs column)
SELECT p.predicted_at, m.target, m.model_name, p.predicted,
       p.inputs ->> 'district'            AS district,
       (p.inputs ->> 'gross_m2')::int     AS gross_m2
FROM predictions p
JOIN models m ON m.model_id = p.model_id
WHERE p.source = 'app'
ORDER BY p.predicted_at DESC
LIMIT 10;


-- 8) Price history: districts with the largest median price per m² increase, 2020 -> 2022 (view)
SELECT district, median_2020, median_2022, change_pct, listings_2020, listings_2022
FROM v_district_price_change
ORDER BY change_pct DESC
LIMIT 10;


-- 9) House price index: yearly averages, nominal vs real (after inflation)
SELECT EXTRACT(YEAR FROM period)::int       AS year,
       ROUND(AVG(kfe_2023), 1)              AS nominal_index,
       ROUND(AVG(real_index), 1)            AS real_index
FROM price_index
GROUP BY year
ORDER BY year;


-- 10) Real index: peak month and change since the peak (subquery + LAG window function)
SELECT period,
       real_index,
       ROUND(100 * (real_index / MAX(real_index) OVER () - 1), 1)            AS pct_below_peak,
       ROUND(100 * (real_index / LAG(real_index, 12) OVER (ORDER BY period) - 1), 1) AS yearly_change_pct
FROM price_index
ORDER BY period DESC
LIMIT 12;


-- 11) Trend models: error per forecast horizon, best model first (latest run of each)
SELECT horizon, model_name, ROUND(mape, 2) AS mape_pct, ROUND(rmse, 2) AS rmse,
       RANK() OVER (PARTITION BY horizon ORDER BY mape) AS rank_in_horizon
FROM (
    SELECT DISTINCT ON (model_name, horizon) model_name, horizon, mape, rmse
    FROM trend_metrics
    ORDER BY model_name, horizon, trained_at DESC
) latest
ORDER BY horizon, rank_in_horizon;


-- 12) LSTM forecast for the next months (nominal and real index)
SELECT period, ROUND(real_index, 1) AS real_index, ROUND(kfe_2023, 1) AS nominal_index
FROM trend_forecasts
WHERE model_name = 'LSTM' AND source = 'future'
ORDER BY period;
