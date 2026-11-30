# Istanbul Real Estate Valuation & Rent Prediction

A regression-based system that estimates the fair market value and monthly rent of apartments in Istanbul.
Raw listings are stored in PostgreSQL, cleaned inside the database pipeline, and used to train and compare
several models (Ridge, Lasso, LightGBM, CatBoost). Model metrics and predictions are written back to the database
and shown in a Streamlit app.

> Prices reflect market conditions in early 2022 (listings from late 2021 to February 2022).

## Setup (macOS)

1. Install **Postgres.app** (postgresapp.com), open it and click **Initialize**.
2. Make sure the project folder contains:
   ```
   emlak/
   ├── HouseData.csv
   ├── schema.sql
   ├── load_data.py
   └── requirements.txt
   ```
3. In a terminal:
   ```bash
   cd emlak
   python3 -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
   python load_data.py
   ```

`load_data.py` creates the `emlak` database if it does not exist, builds the tables from scratch and loads the data.
**Every run drops and recreates all tables**, including stored model results.

If you are not using Postgres.app (different user name or password):
```bash
export DATABASE_URL="postgresql+psycopg2://user:password@localhost:5432/emlak"
```

## Tables

| Table           | Contents |
|-----------------|----------|
| `raw_listings`  | The CSV exactly as it is, all columns as text (25,155 rows) |
| `districts`     | 39 districts |
| `neighborhoods` | 730 neighborhoods (each linked to a district) |
| `listings`      | Cleaned apartment and residence listings (22,491 rows, 5,229 with rent) |
| `cleaning_log`  | Every row removed and every value set to NULL during cleaning, with the reason |
| `models`        | Every trained model: name, target (price / rent), hyperparameters |
| `metrics`       | RMSE / MAE / MAPE / R² of each model per data split, with timestamp |
| `predictions`   | Predictions from the test set and from the app, with timestamp |
| `v_listings`    | View: listings + neighborhood and district names (used for model training) |

## Cleaning rules

- 171 exact duplicate listings were removed.
- 362 re-posted listings were removed: identical in every field except the listing / update dates. The most recently updated copy was kept.
- Only **apartments** (`Daire`) and **residences** were kept (villas, whole buildings, waterside mansions etc. were removed).
- Price must be between 100 thousand and 100 million TL, gross area between 30 and 1,000 m².
- The most extreme 0.5% of price per m² on each side were treated as outliers and removed.
- Rent outside 500 – 100,000 TL was set to NULL; the listing still stays in the price model.
- Net m² larger than gross m², or below 15 m², was set to NULL.
- Building age ranges were mapped to their midpoint (5-10 → 7, 21 and above → 25).
- Floor labels were converted to numbers: basement < 0, entrance and garden floors = 0, roof floor = number of floors in the building.

Each removed row and each nulled value is recorded in `cleaning_log` together with the step that removed it
(and, for duplicates, the row that was kept). Summary:

```sql
SELECT step, action, COUNT(*) FROM cleaning_log GROUP BY step, action ORDER BY MIN(log_id);
```

| Step | Action | Rows |
|---|---|---:|
| exact_duplicate | dropped | 171 |
| near_duplicate (re-posted listing) | dropped | 362 |
| not_apartment | dropped | 1,853 |
| price_out_of_range | dropped | 33 |
| gross_m2_out_of_range | dropped | 19 |
| price_per_m2_outlier | dropped | 226 |
| net_m2_implausible | set to NULL | 49 |
| rent_out_of_range | set to NULL | 167 |

Category values (e.g. `usage_status`, `heating_type`) are kept in Turkish, exactly as they appear in the source data.

## Data

- `HouseData.csv`: Istanbul for-sale listings (late 2021 – February 2022), including the declared rental income.
- `istanbul_house_prices_202x.csv`: Istanbul for-sale listings (December 2019 – January 2020), used only for district-level price change.

The rent model is trained on listings where the seller declared a rental income (`RentalIncome`). Some of these values
reflect an existing rental contract and some are the seller's own estimate.
