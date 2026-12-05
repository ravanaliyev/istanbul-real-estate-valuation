# Istanbul Real Estate Valuation & Rent Prediction

A regression-based system that estimates the fair market value and monthly rent of apartments in Istanbul.
Raw listings are stored in PostgreSQL, cleaned inside the database pipeline, and used to train and compare
several models (Ridge, Lasso, LightGBM, CatBoost). Model metrics and predictions are written back to the database
and shown in a Streamlit app.

> Prices reflect market conditions in early 2022 (listings from late 2021 to February 2022).

![Streamlit app](figures/app_predict.png)

## Key results

- **Sale price:** tuned LightGBM, test R² **0.885**, MAPE **20.1%** (22,491 listings, 4 models compared).
- **Monthly rent:** tuned CatBoost, test R² **0.614**, MAPE **21.8%** (5,216 listings with a declared rent; rent data is smaller and noisier).
- **Explainability (SHAP):** district, neighborhood and area drive both price and rent; homes with a tenant get about 7% lower predicted rent.
- **Price change 2020 → 2022:** median price per m² rose **+184%** (+186% like-for-like).
- **Price trend (LSTM vs Naive / Momentum / ARIMA):** the LSTM is best one month ahead (MAPE 1.39%), but no model clearly beats a random walk.

**Tech stack:** Python, PostgreSQL (SQLAlchemy, psycopg2), pandas, scikit-learn, LightGBM, CatBoost, SHAP,
statsmodels, PyTorch, Streamlit.

## Data

All three files are in the `data/` folder.

- `HouseData.csv`: Istanbul for-sale listings (late 2021 – February 2022), including the declared rental income.
  Source: [House Price Dataset](https://www.kaggle.com/datasets/aselasel/house-price-dataset) (Kaggle).
- `istanbul_house_prices_202x.csv`: Istanbul for-sale listings (December 2019 – January 2020), used only for district-level price change.
  Source: [Istanbul House Prices 202x](https://www.kaggle.com/datasets/ugurhandasdemir/istanbul-house-prices-202x-csv) (Kaggle).
- `tcmb_kfe_tufe.xlsx`: CBRT EVDS export (evds2.tcmb.gov.tr), monthly Istanbul House Price Index and CPI from January 2010.

The rent model is trained on listings where the seller declared a rental income (`RentalIncome`). Some of these values
reflect an existing rental contract and some are the seller's own estimate.

## Setup (macOS)

1. Install **Postgres.app** (postgresapp.com), open it and click **Initialize**.
2. Clone the repository:
   ```bash
   git clone https://github.com/ravanaliyev/istanbul-real-estate-valuation.git
   ```
3. In a terminal, from the project root (all commands below are run from there):
   ```bash
   cd istanbul-real-estate-valuation
   python3 -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
   python src/load_data.py
   python src/load_history.py
   python src/train_models.py
   python src/tune_models.py      # hyperparameter search, ~10 minutes
   python src/explain_models.py   # SHAP figures
   python src/load_price_index.py # house price index (CBRT EVDS)
   python src/train_lstm.py       # Naive / ARIMA / LSTM trend forecast, ~10 seconds (see note below)
   streamlit run src/app.py       # web app at http://localhost:8501
   ```

   If LightGBM fails with `Library not loaded: libomp.dylib`, install OpenMP: `brew install libomp`.

   `train_lstm.py` needs PyTorch. On Intel Macs PyTorch only goes up to version 2.2.2 (Python ≤ 3.12), so it runs
   in its own environment there: install Python 3.12 from python.org, `python3.12 -m venv venv-lstm`,
   `venv-lstm/bin/pip install -r requirements-lstm.txt`, then `venv-lstm/bin/python src/train_lstm.py`.

   Start the app from the project root, so Streamlit finds the theme in `.streamlit/config.toml`.

`load_data.py` creates the `emlak` database if it does not exist, builds the tables from scratch and loads the data.
**Every run drops and recreates all tables**, including stored model results and price history,
so run `python src/load_history.py` again after it.

`load_history.py` loads the 2020 listings and computes the district-level price change (see below).
It only replaces its own tables and can be re-run at any time.

`load_price_index.py` and `train_lstm.py` use their own tables (`sql/schema_price_index.sql`);
`load_data.py` does not drop them.

If you are not using Postgres.app (different user name or password):
```bash
export DATABASE_URL="postgresql+psycopg2://user:password@localhost:5432/emlak"
```

## Project structure

```
istanbul-real-estate-valuation/
├── data/                  source files (2022 listings, 2020 listings, CBRT price indices)
├── sql/                   schema.sql: tables, views and constraints; schema_price_index.sql: trend tables;
│                          sample_queries.sql: example queries
├── src/
│   ├── config.py          database URL and project folders, shared by every script
│   ├── load_data.py       loads and cleans HouseData.csv (recreates all tables)
│   ├── load_history.py    loads the 2020 listings, district price change
│   ├── train_models.py    trains Ridge, Lasso, LightGBM, CatBoost for price and rent
│   ├── tune_models.py     hyperparameter search
│   ├── explain_models.py  SHAP figures
│   ├── load_price_index.py  loads the Istanbul house price index and CPI (CBRT EVDS)
│   ├── train_lstm.py      Naive / Momentum / ARIMA / LSTM forecast of the price index
│   ├── app.py             Streamlit app
│   └── ui_style.py        app styling
├── figures/               ER diagram, SHAP figures, price trend chart and app screenshot (PNG)
├── models/                saved best models (created by the training scripts, not in git)
├── .streamlit/            app theme (config.toml)
├── README.md
└── requirements.txt
```

## Tables

![ER diagram](figures/er_diagram.png)

The ER diagram shows every table, its primary and foreign keys and the views. It is generated from `figures/er_diagram.dot` with Graphviz: `dot -Tpng -Gdpi=150 figures/er_diagram.dot -o figures/er_diagram.png`.
Example queries (joins, window functions, JSONB, views) are in `sql/sample_queries.sql`: `psql -d emlak -f sql/sample_queries.sql`.

| Table           | Contents |
|-----------------|----------|
| `raw_listings`  | The CSV exactly as it is, all columns as text (25,155 rows) |
| `districts`     | 39 districts |
| `neighborhoods` | 730 neighborhoods (each linked to a district) |
| `listings`      | Cleaned apartment and residence listings (22,491 rows, 5,216 with rent) |
| `cleaning_summary` | One row per cleaning step: what was done and how many rows it affected |
| `models`        | Every trained model: name, target (price / rent), hyperparameters |
| `metrics`       | RMSE / MAE / MAPE / R² of each model per data split, with timestamp |
| `predictions`   | Predictions from the test set and from the app, with timestamp |
| `v_listings`    | View: listings + neighborhood and district names (used for model training) |
| `raw_listings_2020` | The 2020 CSV as text (first 18 columns + pick-up date, 27,843 rows) |
| `district_price_history` | Median price per m² and listing count per district and period |
| `v_district_price_change` | View: 2020 vs 2022 change per district (districts with ≥ 50 listings in both periods) |
| `price_index`   | Monthly Istanbul house price index, CPI and real index (2010-01 onwards, 2023 average = 100) |
| `trend_metrics` | Test-set RMSE / MAE / MAPE of the Naive, Momentum, ARIMA and LSTM trend models, 1, 3 and 6 months ahead |
| `trend_forecasts` | Their test-set predictions and 6-month forecasts |

## Cleaning rules

- 171 exact duplicate listings were removed.
- 362 re-posted listings were removed: identical in every field except the listing / update dates. The most recently updated copy was kept.
- Only **apartments** (`Daire`) and **residences** were kept (villas, whole buildings, waterside mansions etc. were removed).
- Price must be between 100 thousand and 100 million TL, gross area between 30 and 1,000 m².
- The most extreme 0.5% of price per m² on each side were treated as outliers and removed.
- Rent outside 500 – 100,000 TL was set to NULL; the listing still stays in the price model.
- Net m² larger than gross m², or below 15 m², was set to NULL.
- Rent was set to NULL when the yearly rent exceeds 20% of the price (13 listings; the median is about 4%, so these are likely typos).
- Building age ranges were mapped to their midpoint (5-10 → 7, 21 and above → 25).
- Floor labels were converted to numbers: basement < 0, entrance and garden floors = 0, roof floor = number of floors in the building.

Each step and the number of rows it affected are stored in `cleaning_summary`:

```sql
SELECT step_no, description, action, rows_affected, rows_remaining
FROM cleaning_summary ORDER BY step_no;
```

| # | Step | Action | Rows | Remaining |
|--:|---|---|---:|---:|
| 0 | Raw listings loaded from the CSV | loaded | 25,155 | 25,155 |
| 1 | Exact duplicate listings | dropped | 171 | 24,984 |
| 2 | Same listing posted with different dates (latest copy kept) | dropped | 362 | 24,622 |
| 3 | Not an apartment or residence | dropped | 1,853 | 22,769 |
| 4 | Price outside 100 thousand – 100 million TL | dropped | 33 | 22,736 |
| 5 | Gross area outside 30 – 1,000 m² | dropped | 19 | 22,717 |
| 6 | Price per m² outside 2,619 – 108,000 TL | dropped | 226 | 22,491 |
| 7 | Net m² larger than gross m² or below 15 m² | set to NULL | 49 | 22,491 |
| 8 | Rent outside 500 – 100,000 TL | set to NULL | 167 | 22,491 |
| 9 | Yearly rent above 20% of the price | set to NULL | 13 | 22,491 |

Category values (e.g. `usage_status`, `heating_type`) are kept in Turkish, exactly as they appear in the source data.

## Models

`train_models.py` reads `v_listings` from the database and trains four models for each of two targets:
**price** (all 22,491 listings) and **monthly rent** (the 5,216 listings with a declared rent).

- **Same split for every model:** 70% train / 15% validation / 15% test, stratified by district, `random_state=42`.
- **Log target:** models learn `log1p(target)`; predictions are converted back with `expm1`, and all metrics are in TL.
- **Features:** area (gross / net m²), rooms, living rooms, bathrooms, building age, number of floors, floor,
  property type, heating, furnishing, usage status (empty / tenant / owner), construction status, title status,
  structure type, gated complex, loan eligibility, swap, district and neighborhood. The price is *not* a feature of the rent model.
- **Ridge / Lasso:** log of area, scaled numbers, one-hot categories, target-encoded neighborhood.
- **LightGBM / CatBoost:** native categorical features, early stopping on the validation set.
- Every model is stored in `models`, its train / validation / test metrics in `metrics` and its test-set predictions in `predictions`.
  The best model per target (lowest validation RMSE) is saved to `models/`.

First results (test set, before hyperparameter tuning):

| Target | Model | RMSE (TL) | MAE (TL) | MAPE | R² |
|---|---|---:|---:|---:|---:|
| Price | Ridge | 1,931,243 | 697,115 | 27.0% | 0.788 |
| Price | Lasso | 1,957,631 | 699,766 | 27.1% | 0.783 |
| Price | **LightGBM** | **1,474,841** | **537,155** | **20.6%** | **0.877** |
| Price | CatBoost | 1,605,110 | 581,337 | 21.6% | 0.854 |
| Rent | Ridge | 2,284 | 1,155 | 23.4% | 0.605 |
| Rent | Lasso | 2,271 | 1,150 | 23.4% | 0.609 |
| Rent | LightGBM | 2,417 | 1,167 | 22.3% | 0.557 |
| Rent | CatBoost | 2,277 | **1,104** | **21.8%** | 0.607 |

```sql
SELECT m.target, m.model_name, x.split, x.rmse, x.mae, x.mape, x.r2
FROM models m JOIN metrics x USING (model_id)
WHERE x.split = 'test'
ORDER BY m.target, x.rmse;
```

## Hyperparameter tuning

`tune_models.py` searches on the same split. Every candidate is trained on the training set and scored on the
validation set (`PredefinedSplit`, RMSE on the log scale). The test set is only used once, after the search.

- **Ridge / Lasso:** `GridSearchCV` over `alpha`
- **LightGBM:** `RandomizedSearchCV`, 30 random combinations (trees, learning rate, leaves, sampling, regularisation)
- **CatBoost:** the same random search, 12 combinations (written out with `ParameterSampler`, because
  scikit-learn 1.9 cannot clone CatBoost models)

Tuned models are stored as e.g. `LightGBM (tuned)` next to the baseline runs.

| Target | Model | Test MAPE baseline → tuned | Test R² baseline → tuned |
|---|---|---:|---:|
| Price | Ridge | 27.0% → 27.0% | 0.788 → 0.788 |
| Price | Lasso | 27.1% → 27.0% | 0.783 → 0.788 |
| Price | **LightGBM** | 20.6% → **20.1%** | 0.877 → **0.885** |
| Price | CatBoost | 21.6% → 21.7% | 0.854 → 0.845 |
| Rent | Ridge | 23.4% → 23.3% | 0.605 → 0.612 |
| Rent | Lasso | 23.4% → 23.3% | 0.609 → 0.608 |
| Rent | LightGBM | 22.3% → 22.5% | 0.557 → 0.587 |
| Rent | CatBoost | 21.8% → 21.8% | 0.607 → 0.614 |

Tuning gives small gains: the baseline settings were already reasonable, and the rent data is small and noisy.
Tuned LightGBM is the saved model for both targets (lowest validation RMSE).

## Explainability (SHAP)

`explain_models.py` refits the best tuned tree model of each target and explains its test-set predictions with SHAP.
Since the models predict log(TL), a SHAP value *s* is roughly a (e<sup>s</sup> − 1) × 100% change in the prediction.

- **Price:** district, neighborhood and gross area matter most, followed by heating type, bathrooms and building age.
- **Rent:** neighborhood, district and area again lead. **Usage status** has a clear effect: with all other features
  as they are, homes with a tenant get about **7% lower** predicted rent, while empty and owner-occupied homes get
  about 2–3% higher. The declared rent of empty homes is partly the seller's own estimate, so this shows the effect
  of usage status on declared rent, not necessarily on market rent.

| | |
|---|---|
| ![Price SHAP](figures/shap_summary_price.png) | ![Rent usage status](figures/rent_usage_status_effect.png) |

## Web app

`streamlit run src/app.py` (from the project root) opens a web app with six tabs:

| Tab | What it shows | Database source |
|---|---|---|
| Predict | Price and monthly rent estimate for a new home (district → neighborhood, size, building details) | writes to `predictions` (`source = 'app'`, inputs as JSONB, timestamp) |
| Prediction history | The latest estimates made in the app | `predictions` + `models` |
| Price change 2020–2022 | Change in median price per m² per district | `v_district_price_change` |
| Model comparison | RMSE / MAE / MAPE / R² of every model for each split, with hyperparameters | `models` + `metrics` |
| Explainability | SHAP figures, including the effect of usage status on rent | `figures/` |
| Price trend - LSTM | Istanbul house price index, test predictions and 6-month forecast of each model, errors 1 / 3 / 6 months ahead | `price_index`, `trend_metrics`, `trend_forecasts` |

The Predict tab also shows an approximate value at today's prices: the estimate multiplied by the change in the
Istanbul house price index since February 2022 (Istanbul-wide, not adjusted for district or home type).

```sql
-- Every estimate made in the app, newest first
SELECT p.predicted_at, m.target, m.model_name, p.predicted, p.inputs->>'district' AS district
FROM predictions p JOIN models m USING (model_id)
WHERE p.source = 'app'
ORDER BY p.predicted_at DESC;
```

## Price change 2020 → 2022

`load_history.py` cleans the 2020 listings (exact duplicates removed, price 50 thousand – 100 million TL,
gross area 30 – 1,000 m², extreme 0.5% of price per m² on each side removed) and compares them with the cleaned 2022 listings.

| Check | Result |
|---|---|
| Median price per m², all listings | 3,640 TL → 10,353 TL (**+184%**) |
| Like-for-like: same district + number of rooms + building-age group | **+186%** |
| Districts compared (≥ 50 listings in both periods) | 35 (Adalar, Beykoz, Çatalca, Şile excluded) |
| Rank correlation of district prices, 2020 vs 2022 (Spearman) | 0.90 |

The like-for-like figure is close to the raw one, so the increase is not caused by a different mix of homes.
For comparison, the CBRT (TCMB) House Price Index for Istanbul rose roughly 2.3–2.7× over the same period;
listing prices tend to react faster than appraisal values. The two datasets come from different sources,
so this is an approximate comparison. Single-district figures are more sensitive to the housing mix
(e.g. Zeytinburnu: 21% of its 2022 listings are residences).

```sql
SELECT * FROM v_district_price_change ORDER BY change_pct DESC;
```

## Price trend forecast (LSTM)

A separate time-series module forecasts the Istanbul house price index month by month.

- **Data:** CBRT (TCMB) EVDS, monthly, January 2010 – October 2026: Istanbul House Price Index
  (`TP.KFE.TR10`, published as 2023 = 100) and the Consumer Price Index (`TP.GENENDEKS.T1`, 2003 = 100).
  Both are rebased to **2023 average = 100**. The **real index** = 100 × KFE ÷ CPI (house prices after inflation).
- **Target:** monthly log change of the real index. The level keeps trending; its changes are close to stationary.
- **Split:** first 80% of the months for training (2010-02 – 2023-05), last 20% for testing (2023-06 – 2026-10),
  in time order. The LSTM scaler is fitted on the training months only; the last 15% of them are used for early stopping.
- **Models:**
  - **Naive:** next month's index = this month's index (random walk)
  - **Momentum:** this month's change repeats next month
  - **ARIMA** (`statsmodels`): ARIMA(p, 0, q) on the changes, (p, q) chosen by AIC on the training months
  - **LSTM** (PyTorch): the last 12 monthly changes → next change; 32 hidden units, dropout 0.2, Adam, early stopping
- **Test:** every target month is forecast 1, 3 and 6 months ahead, each time using only the months up to the
  forecast origin (multi-month forecasts feed each predicted change back in). All horizons are scored on the same
  36 target months (November 2023 – October 2026). Errors are measured on the index level.

| Model | MAPE 1 month | MAPE 3 months | MAPE 6 months |
|---|---:|---:|---:|
| LSTM | **1.39%** | 2.65% | 5.90% |
| Naive | 1.42% | 2.54% | **4.91%** |
| ARIMA (1,0,1) | 1.46% | **2.39%** | 5.78% |
| Momentum | 2.05% | 4.50% | 9.53% |

No model is clearly better than the naive forecast. LSTM is best one month ahead and ARIMA three months ahead,
but the gaps are small: with other random seeds the LSTM's 6-month error ranges from 5.4% to 5.9%, and if the first
test months (the sharp fall after the May 2023 peak) are included, Naive is also best one month ahead (1.45% vs
LSTM 1.50%). Six months ahead "no change" wins: the models carry past trends forward and the error grows.
With about 200 monthly values and a test period (2023–2026) that behaves differently from the training period
(the 2021–2023 boom), the real index is hard to predict better than a random walk. All models expect the real
index to stay roughly flat for the next six months. The future nominal index assumes inflation stays at its
average of the last 12 months.

![Price trend](figures/price_trend_forecast.png)

```sql
SELECT model_name, horizon, mape, mae, rmse FROM trend_metrics ORDER BY horizon, mape;
```

## License

The code is released under the [MIT License](LICENSE). The data files in `data/` come from third-party sources
(Kaggle datasets and CBRT EVDS, linked in [Data](#data)); their rights remain with the original owners.
