"""
istanbul_house_prices_202x.csv -> PostgreSQL -> district price change 2020 vs 2022

1. Write the 2020 CSV as-is (first 18 columns + pick-up date) into `raw_listings_2020`.
2. Read it back FROM THE DATABASE, clean it and compute the median price per m² per district.
3. Compute the same figure for 2022 from the cleaned `listings` table.
4. Write both periods into `district_price_history`.
   The view `v_district_price_change` compares districts with >= 50 listings in both periods.
5. Print checks for the report: overall change, like-for-like change, rank correlation.

Run `load_data.py` first: this script needs the `districts` and `listings` tables.
It only replaces the rows of its own two tables, so it can be run again at any time.

Usage:
    python load_history.py
    python load_history.py --csv path/istanbul_house_prices_202x.csv
"""

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sqlalchemy import create_engine, text

DB_URL = os.getenv("DATABASE_URL", "postgresql+psycopg2://localhost:5432/emlak")
BASE_DIR = Path(__file__).resolve().parent

# CSV column -> raw_listings_2020 column (the first 18 columns of the CSV)
RAW_COLUMNS = {
    "District": "district", "Neighborhood": "neighborhood", "Price": "price",
    "Adrtisement Date": "ad_date", "m² (Gross)": "gross_m2", "m² (Net)": "net_m2",
    "Number of rooms": "number_of_rooms", "Building Age": "building_age",
    "Floor location": "floor_location", "Number of floors": "number_of_floors",
    "Heating": "heating", "Number of bathrooms": "bathrooms", "Balcony": "balcony",
    "Furnished": "furnished", "Using status": "using_status",
    "Available for Loan": "available_for_loan", "From who": "from_who", "Swap": "swap",
}

PERIOD_2020 = "2020-01"   # ads from December 2019 - January 2020
PERIOD_2022 = "2022-02"   # listings collected up to February / March 2022

# 2020 cleaning thresholds (2022 data is already cleaned by load_data.py)
PRICE_RANGE = (50_000, 100_000_000)        # TL
GROSS_M2_RANGE = (30, 1000)
PRICE_PER_M2_QUANTILES = (0.005, 0.995)    # drop the extreme 0.5% on each side
MIN_LISTINGS = 50                          # per district, in both periods


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------
def age_group_2020(value: str) -> str | None:
    """'0' -> 'new', '3' -> '1-4', '5-10 between' -> '5-10', '31  and more than' -> '21+'"""
    if pd.isna(value):
        return None
    first = int(value.split("-")[0].split()[0])
    return age_group(first)


def age_group(age: float) -> str | None:
    """Common building-age groups for both periods (2022 data only has '21 and above')."""
    if pd.isna(age):
        return None
    if age == 0:
        return "new"
    if age <= 4:
        return "1-4"
    if age <= 10:
        return "5-10"
    if age <= 15:
        return "11-15"
    if age <= 20:
        return "16-20"
    return "21+"


def clean_2020(raw: pd.DataFrame) -> pd.DataFrame:
    n0 = len(raw)
    content_cols = [c for c in raw.columns if c not in ("source_row", "loaded_at")]
    raw = raw.drop_duplicates(subset=content_cols)
    n1 = len(raw)

    df = pd.DataFrame({
        "district": raw["district"].str.strip(),
        # ' 850.000 TL' -> 850000
        "price": pd.to_numeric(raw["price"].str.replace(r"[^\d]", "", regex=True), errors="coerce"),
        "gross_m2": pd.to_numeric(raw["gross_m2"], errors="coerce"),
        "rooms": pd.to_numeric(raw["number_of_rooms"].str.extract(r"^(\d+)")[0], errors="coerce"),
        "age_group": raw["building_age"].apply(age_group_2020),
    })
    df = df[df["price"].between(*PRICE_RANGE) & df["gross_m2"].between(*GROSS_M2_RANGE)]
    n2 = len(df)

    df["price_per_m2"] = df["price"] / df["gross_m2"]
    low, high = df["price_per_m2"].quantile(PRICE_PER_M2_QUANTILES)
    df = df[df["price_per_m2"].between(low, high)]

    print("\n2020 cleaning summary")
    print("-" * 56)
    print(f"{'Raw listings':<44}{n0:>10,}")
    print(f"{'After removing exact duplicates':<44}{n1:>10,}")
    print(f"{'Price / gross m² out of range removed':<44}{n2:>10,}")
    print(f"{f'Price per m² within {low:,.0f}-{high:,.0f} TL':<44}{len(df):>10,}")
    print("-" * 56)
    return df


def district_medians(df: pd.DataFrame, period: str, source: str) -> pd.DataFrame:
    g = df.groupby("district")["price_per_m2"]
    return pd.DataFrame({
        "period": period,
        "median_price_per_m2": g.median().round(2),
        "listing_count": g.size(),
        "source": source,
    }).reset_index()


def like_for_like_change(a: pd.DataFrame, b: pd.DataFrame, min_cell: int = 5) -> float:
    """
    Price change with the housing mix held constant: compare the median price per m² of the
    same district + number of rooms + building-age group in both periods, then average the
    log ratios weighted by the 2022 listing count.
    """
    keys = ["district", "rooms", "age_group"]
    ga = a.groupby(keys)["price_per_m2"].agg(["median", "size"])
    gb = b.groupby(keys)["price_per_m2"].agg(["median", "size"])
    cells = ga.add_suffix("_a").join(gb.add_suffix("_b"), how="inner")
    cells = cells[(cells["size_a"] >= min_cell) & (cells["size_b"] >= min_cell)]
    log_ratio = np.log(cells["median_b"] / cells["median_a"])
    return float(np.exp(np.average(log_ratio, weights=cells["size_b"])) - 1)


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=BASE_DIR / "istanbul_house_prices_202x.csv")
    args = ap.parse_args()
    engine = create_engine(DB_URL)

    # 1) CSV -> raw_listings_2020 (semicolon separated, UTF-8 with BOM)
    csv = pd.read_csv(args.csv, sep=";", encoding="utf-8-sig", dtype=str)
    raw = csv[list(RAW_COLUMNS)].rename(columns=RAW_COLUMNS)
    raw["pick_up_date"] = csv.iloc[:, -1]
    raw.insert(0, "source_row", range(len(raw)))
    with engine.begin() as c:
        c.execute(text("DELETE FROM district_price_history"))
        c.execute(text("DELETE FROM raw_listings_2020"))
        raw.to_sql("raw_listings_2020", c, if_exists="append", index=False, method="multi", chunksize=2000)
    print(f"raw_listings_2020: {len(raw):,} rows loaded.")

    # 2) Read back from the database and clean
    a = clean_2020(pd.read_sql("SELECT * FROM raw_listings_2020 ORDER BY source_row", engine))

    # 3) 2022 data from the cleaned listings
    b = pd.read_sql("SELECT district, price, gross_m2, rooms, building_age FROM v_listings", engine)
    b["price_per_m2"] = b["price"].astype(float) / b["gross_m2"]
    b["age_group"] = b["building_age"].apply(age_group)

    # 4) District medians -> district_price_history
    district_id = dict(pd.read_sql("SELECT name, district_id FROM districts", engine).values)
    unknown = set(a["district"]) - set(district_id)
    if unknown:
        raise SystemExit(f"Districts in the 2020 data that are not in `districts`: {sorted(unknown)}")

    history = pd.concat([district_medians(a, PERIOD_2020, "raw_listings_2020"),
                         district_medians(b, PERIOD_2022, "listings")])
    history["district_id"] = history.pop("district").map(district_id)
    with engine.begin() as c:
        history.to_sql("district_price_history", c, if_exists="append", index=False)
    print(f"district_price_history: {len(history)} rows ({history['period'].value_counts().to_dict()})")

    # 5) Checks for the report
    change = pd.read_sql("SELECT * FROM v_district_price_change ORDER BY change_pct DESC", engine)
    med_a, med_b = a["price_per_m2"].median(), b["price_per_m2"].median()
    excluded = sorted(set(district_id) - set(change["district"]))

    print("\nPrice change 2020 -> 2022")
    print("-" * 56)
    print(f"Median price per m², all listings:   {med_a:,.0f} -> {med_b:,.0f} TL  ({med_b / med_a - 1:+.0%})")
    print(f"Like-for-like (district+rooms+age):  {like_for_like_change(a, b):+.0%}")
    print(f"Districts compared (>= {MIN_LISTINGS} listings in both periods): {len(change)}")
    print(f"Excluded: {', '.join(excluded)}")
    # Spearman = Pearson correlation of the ranks
    spearman = change["median_2020"].rank().corr(change["median_2022"].rank())
    print(f"Rank correlation of district prices (Spearman): {spearman:.2f}")
    print("\nTop 5 / bottom 5 districts by change:")
    cols = ["district", "median_2020", "median_2022", "change_pct"]
    print(pd.concat([change.head(5), change.tail(5)])[cols].to_string(index=False))
    print("\nDone. Full table:  SELECT * FROM v_district_price_change;")


if __name__ == "__main__":
    main()
