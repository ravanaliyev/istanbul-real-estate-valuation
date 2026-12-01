-- =====================================================================
-- Istanbul Real Estate Valuation & Rent Prediction - Database Schema
-- PostgreSQL 14+
--
-- Flow:  HouseData.csv -> raw_listings -> (cleaning) -> districts / neighborhoods / listings (+ cleaning_summary)
--        listings -> (model training) -> models / metrics / predictions
--        istanbul_house_prices_202x.csv -> raw_listings_2020 -> district_price_history (load_history.py)
--
-- NOTE: load_data.py runs this file, so it empties EVERY table (including model results
--       and price history). Run load_history.py again after load_data.py.
-- =====================================================================

DROP VIEW  IF EXISTS v_listings, v_district_price_change;
DROP TABLE IF EXISTS district_price_history, raw_listings_2020,
                     predictions, metrics, models, cleaning_summary, listings, neighborhoods, districts, raw_listings CASCADE;

-- ---------------------------------------------------------------------
-- 1) Raw data: the CSV exactly as it is (every column stored as text)
-- ---------------------------------------------------------------------
CREATE TABLE raw_listings (
    source_row                 INTEGER PRIMARY KEY,   -- row number in the CSV
    district                   TEXT,
    price                      TEXT,
    address                    TEXT,
    ad_update_date             TEXT,
    category                   TEXT,
    gross_square_meters        TEXT,
    building_age               TEXT,
    number_floors_of_building  TEXT,
    using_status               TEXT,
    eligibility_for_investment TEXT,
    build_status               TEXT,
    title_status               TEXT,
    item_status                TEXT,
    number_of_bathrooms        TEXT,
    number_of_wcs              TEXT,
    ad_creation_date           TEXT,
    type                       TEXT,
    net_square_meters          TEXT,
    number_of_rooms            TEXT,
    floor_location             TEXT,
    heating_type               TEXT,
    credit_eligibility         TEXT,
    inside_the_site            TEXT,
    structure_type             TEXT,
    mortgage_status            TEXT,
    swap                       TEXT,
    balcony                    TEXT,
    price_status               TEXT,
    rental_income              TEXT,
    number_of_balconies        TEXT,
    balcony_type               TEXT,
    hall_square_meters         TEXT,
    wc_square_meters           TEXT,
    is_it_video_navigable      TEXT,
    subscription               TEXT,
    bathroom_square_meters     TEXT,
    balcony_square_meters      TEXT,
    loaded_at                  TIMESTAMP NOT NULL DEFAULT now()
);

-- ---------------------------------------------------------------------
-- 2) Location tables
-- ---------------------------------------------------------------------
CREATE TABLE districts (
    district_id  SERIAL PRIMARY KEY,
    name         VARCHAR(50) NOT NULL UNIQUE
);

CREATE TABLE neighborhoods (
    neighborhood_id  SERIAL PRIMARY KEY,
    district_id      INTEGER NOT NULL REFERENCES districts(district_id),
    name             VARCHAR(100) NOT NULL,
    UNIQUE (district_id, name)
);

-- ---------------------------------------------------------------------
-- 3) Cleaned listings (the table the models are trained on)
-- ---------------------------------------------------------------------
CREATE TABLE listings (
    listing_id           SERIAL PRIMARY KEY,
    source_row           INTEGER NOT NULL UNIQUE REFERENCES raw_listings(source_row),
    neighborhood_id      INTEGER NOT NULL REFERENCES neighborhoods(neighborhood_id),
    property_type        VARCHAR(20) NOT NULL,              -- Daire (apartment) / Residence
    price                NUMERIC(14,2) NOT NULL CHECK (price > 0),
    rent                 NUMERIC(10,2) CHECK (rent > 0),    -- declared monthly rental income (NULL if missing)
    gross_m2             INTEGER NOT NULL CHECK (gross_m2 > 0),
    net_m2               INTEGER CHECK (net_m2 > 0),
    rooms                NUMERIC(3,1),                      -- decimal for values like 3.5+1
    living_rooms         SMALLINT,
    bathrooms            SMALLINT,
    building_age         SMALLINT,                          -- age ranges mapped to their midpoint
    building_floors      SMALLINT,
    floor                SMALLINT,                          -- basement < 0, ground floor = 0
    floor_label          VARCHAR(30),                       -- original text (e.g. Çatı Dubleks)
    heating_type         VARCHAR(30),
    furnishing           VARCHAR(20),
    usage_status         VARCHAR(30),                       -- Boş / Kiracı Oturuyor / Mülk Sahibi Oturuyor
    construction_status  VARCHAR(30),                       -- Sıfır / İkinci El / Yapım Aşamasında
    title_status         VARCHAR(30),
    structure_type       VARCHAR(30),
    in_complex           BOOLEAN,                           -- inside a gated complex (site)
    loan_eligible        BOOLEAN,                           -- 'Bilinmiyor' (unknown) -> NULL
    swap                 BOOLEAN,
    listed_date          DATE,
    updated_date         DATE
);

CREATE INDEX idx_listings_neighborhood ON listings(neighborhood_id);

-- One row per cleaning step: what was done and how many rows it affected (for the report)
CREATE TABLE cleaning_summary (
    step_no         SMALLINT PRIMARY KEY,
    step            VARCHAR(40) NOT NULL,      -- e.g. exact_duplicate, near_duplicate, price_out_of_range
    description     TEXT NOT NULL,
    action          VARCHAR(10) NOT NULL CHECK (action IN ('loaded', 'dropped', 'set_null')),
    rows_affected   INTEGER NOT NULL,
    rows_remaining  INTEGER NOT NULL,
    logged_at       TIMESTAMP NOT NULL DEFAULT now()
);
CREATE INDEX idx_neighborhoods_district ON neighborhoods(district_id);

-- ---------------------------------------------------------------------
-- 4) Model registry, metrics and predictions
-- ---------------------------------------------------------------------
CREATE TABLE models (
    model_id         SERIAL PRIMARY KEY,
    model_name       VARCHAR(50) NOT NULL,                  -- Ridge, Lasso, LightGBM, CatBoost
    target           VARCHAR(10) NOT NULL CHECK (target IN ('price', 'rent')),
    hyperparameters  JSONB,
    train_seconds    NUMERIC(10,2),
    trained_at       TIMESTAMP NOT NULL DEFAULT now()
);

CREATE TABLE metrics (
    metric_id    SERIAL PRIMARY KEY,
    model_id     INTEGER NOT NULL REFERENCES models(model_id) ON DELETE CASCADE,
    split        VARCHAR(12) NOT NULL CHECK (split IN ('train', 'validation', 'test')),
    rmse         NUMERIC(16,2),
    mae          NUMERIC(16,2),
    mape         NUMERIC(8,4),
    r2           NUMERIC(8,4),
    recorded_at  TIMESTAMP NOT NULL DEFAULT now()
);

CREATE TABLE predictions (
    prediction_id  BIGSERIAL PRIMARY KEY,
    model_id       INTEGER NOT NULL REFERENCES models(model_id) ON DELETE CASCADE,
    listing_id     INTEGER REFERENCES listings(listing_id),   -- NULL for predictions made in the app
    source         VARCHAR(12) NOT NULL CHECK (source IN ('test', 'app')),
    inputs         JSONB,                                    -- features the user entered in the app
    predicted      NUMERIC(14,2) NOT NULL,
    actual         NUMERIC(14,2),                            -- true value (test set only)
    predicted_at   TIMESTAMP NOT NULL DEFAULT now()
);

CREATE INDEX idx_predictions_model ON predictions(model_id);

-- ---------------------------------------------------------------------
-- 5) Joined view used for model training
-- ---------------------------------------------------------------------
CREATE VIEW v_listings AS
SELECT l.*,
       n.name AS neighborhood,
       d.name AS district
FROM listings l
JOIN neighborhoods n ON n.neighborhood_id = l.neighborhood_id
JOIN districts     d ON d.district_id     = n.district_id;

-- ---------------------------------------------------------------------
-- 6) Price history: 2020 listings and district-level price per m² over time
--    (filled by load_history.py)
-- ---------------------------------------------------------------------
CREATE TABLE raw_listings_2020 (
    source_row         INTEGER PRIMARY KEY,   -- row number in the CSV
    district           TEXT,
    neighborhood       TEXT,
    price              TEXT,                  -- e.g. ' 850.000 TL' (dot = thousands separator)
    ad_date            TEXT,                  -- dd.mm.yyyy
    gross_m2           TEXT,
    net_m2             TEXT,
    number_of_rooms    TEXT,
    building_age       TEXT,
    floor_location     TEXT,
    number_of_floors   TEXT,
    heating            TEXT,
    bathrooms          TEXT,
    balcony            TEXT,
    furnished          TEXT,
    using_status       TEXT,
    available_for_loan TEXT,
    from_who           TEXT,
    swap               TEXT,
    pick_up_date       TEXT,
    loaded_at          TIMESTAMP NOT NULL DEFAULT now()
);

CREATE TABLE district_price_history (
    district_id          INTEGER NOT NULL REFERENCES districts(district_id),
    period               VARCHAR(7) NOT NULL,          -- data snapshot, e.g. '2020-01', '2022-02'
    median_price_per_m2  NUMERIC(12,2) NOT NULL,       -- TL per gross m²
    listing_count        INTEGER NOT NULL,
    source               VARCHAR(30) NOT NULL,         -- table the figure was computed from
    PRIMARY KEY (district_id, period)
);

-- District price change between the two periods.
-- Only districts with at least 50 listings in BOTH periods are compared.
CREATE VIEW v_district_price_change AS
SELECT d.name                                   AS district,
       a.median_price_per_m2                    AS median_2020,
       b.median_price_per_m2                    AS median_2022,
       ROUND(100 * (b.median_price_per_m2 / a.median_price_per_m2 - 1), 1) AS change_pct,
       a.listing_count                          AS listings_2020,
       b.listing_count                          AS listings_2022
FROM district_price_history a
JOIN district_price_history b ON b.district_id = a.district_id AND b.period = '2022-02'
JOIN districts d              ON d.district_id = a.district_id
WHERE a.period = '2020-01'
  AND a.listing_count >= 50
  AND b.listing_count >= 50;
