-- =====================================================================
-- Istanbul house price index and its forecasts (LSTM module)
--
-- Flow:  data/tcmb_kfe_tufe.xlsx (CBRT EVDS) -> price_index (load_price_index.py)
--        price_index -> Naive / Momentum / ARIMA / LSTM (train_lstm.py) -> trend_metrics / trend_forecasts
--
-- These tables are separate from schema.sql: load_data.py does NOT drop them.
-- load_price_index.py runs this file, so it rebuilds only these three tables.
-- =====================================================================

DROP TABLE IF EXISTS trend_forecasts, trend_metrics, price_index CASCADE;

-- Monthly index values. Both series are rebased so that their 2023 average = 100.
CREATE TABLE price_index (
    period       DATE PRIMARY KEY,                -- first day of the month
    kfe          NUMERIC(10,2) NOT NULL,          -- Istanbul House Price Index (TP.KFE.TR10), as published (2023=100)
    cpi          NUMERIC(10,2) NOT NULL,          -- Consumer Price Index (TP.GENENDEKS.T1), as published (2003=100)
    kfe_2023     NUMERIC(10,4) NOT NULL,          -- kfe rebased: 2023 average = 100
    cpi_2023     NUMERIC(10,4) NOT NULL,          -- cpi rebased: 2023 average = 100
    real_index   NUMERIC(10,4) NOT NULL           -- 100 * kfe_2023 / cpi_2023 (house prices after inflation)
);

-- Test-set error of each model per forecast horizon (index level)
CREATE TABLE trend_metrics (
    metric_id        SERIAL PRIMARY KEY,
    model_name       VARCHAR(20) NOT NULL,        -- Naive, Momentum, ARIMA, LSTM
    horizon          SMALLINT NOT NULL,           -- months ahead: 1, 3 or 6
    test_start       DATE NOT NULL,               -- first test month that can be forecast h months ahead
    test_end         DATE NOT NULL,
    rmse             NUMERIC(10,4),               -- in real-index points
    mae              NUMERIC(10,4),               -- in real-index points
    mape             NUMERIC(8,4),                -- %
    hyperparameters  JSONB,
    train_seconds    NUMERIC(10,2),
    trained_at       TIMESTAMP NOT NULL DEFAULT now()
);

-- Test-set predictions (source = 'test') and future months (source = 'future')
CREATE TABLE trend_forecasts (
    forecast_id   SERIAL PRIMARY KEY,
    model_name    VARCHAR(20) NOT NULL,
    period        DATE NOT NULL,
    source        VARCHAR(6) NOT NULL CHECK (source IN ('test', 'future')),
    real_index    NUMERIC(10,4) NOT NULL,         -- predicted real index
    kfe_2023      NUMERIC(10,4),                  -- predicted nominal index (future: assumes recent inflation continues)
    actual_real   NUMERIC(10,4),                  -- true value (test only)
    created_at    TIMESTAMP NOT NULL DEFAULT now()
);
CREATE INDEX idx_trend_forecasts_model ON trend_forecasts(model_name, source);
