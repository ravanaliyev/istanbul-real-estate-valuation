-- =====================================================================
-- Istanbul Real Estate Valuation & Rent Prediction - Database Schema
-- PostgreSQL 14+
--
-- Flow:  HouseData.csv -> raw_listings -> (cleaning) -> districts / neighborhoods / listings (+ cleaning_log)
--        listings -> (model training) -> models / metrics / predictions
-- =====================================================================

DROP VIEW  IF EXISTS v_listings;
DROP TABLE IF EXISTS predictions, metrics, models, cleaning_log, listings, neighborhoods, districts, raw_listings CASCADE;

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

-- Every row removed and every value set to NULL during cleaning, with the reason (for the report)
CREATE TABLE cleaning_log (
    log_id         SERIAL PRIMARY KEY,
    source_row     INTEGER NOT NULL REFERENCES raw_listings(source_row),
    step           VARCHAR(40) NOT NULL,      -- e.g. exact_duplicate, near_duplicate, price_out_of_range
    action         VARCHAR(10) NOT NULL CHECK (action IN ('dropped', 'set_null')),
    column_name    VARCHAR(40),               -- only for set_null
    old_value      TEXT,                      -- the removed / nulled value
    duplicate_of   INTEGER REFERENCES raw_listings(source_row),  -- the row that was kept (duplicates only)
    logged_at      TIMESTAMP NOT NULL DEFAULT now()
);

CREATE INDEX idx_cleaning_log_step ON cleaning_log(step);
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
