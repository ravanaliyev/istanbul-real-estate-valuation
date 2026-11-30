"""
HouseData.csv -> PostgreSQL

1. Run schema.sql (all tables are recreated from scratch).
2. Write the CSV as-is into `raw_listings`.
3. Read the raw data back FROM THE DATABASE and clean it.
4. Write the clean data into `districts`, `neighborhoods` and `listings`,
   and the number of rows affected by each cleaning step into `cleaning_summary`.

Usage:
    python load_data.py                         # HouseData.csv in the same folder
    python load_data.py --csv path/HouseData.csv

The connection string is read from the DATABASE_URL environment variable.
If it is not set, the Postgres.app default is used (your macOS user, no password).
"""

import argparse
import ast
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url

DB_URL = os.getenv("DATABASE_URL", "postgresql+psycopg2://localhost:5432/emlak")
BASE_DIR = Path(__file__).resolve().parent

# CSV column name -> raw_listings column name
RAW_COLUMNS = {
    "district": "district", "price": "price", "address": "address",
    "AdUpdateDate": "ad_update_date", "Category": "category",
    "GrossSquareMeters": "gross_square_meters", "BuildingAge": "building_age",
    "NumberFloorsofBuilding": "number_floors_of_building", "UsingStatus": "using_status",
    "EligibilityForInvestment": "eligibility_for_investment", "BuildStatus": "build_status",
    "TitleStatus": "title_status", "ItemStatus": "item_status",
    "NumberOfBathrooms": "number_of_bathrooms", "NumberOfWCs": "number_of_wcs",
    "AdCreationDate": "ad_creation_date", "Type": "type",
    "NetSquareMeters": "net_square_meters", "NumberOfRooms": "number_of_rooms",
    "FloorLocation": "floor_location", "HeatingType": "heating_type",
    "CreditEligibility": "credit_eligibility", "InsideTheSite": "inside_the_site",
    "StructureType": "structure_type", "MortgageStatus": "mortgage_status", "Swap": "swap",
    "Balcony": "balcony", "PriceStatus": "price_status", "RentalIncome": "rental_income",
    "NumberOfBalconies": "number_of_balconies", "BalconyType": "balcony_type",
    "HallSquareMeters": "hall_square_meters", "WCSquareMeters": "wc_square_meters",
    "IsItVideoNavigable?": "is_it_video_navigable", "Subscription": "subscription",
    "BathroomSquareMeters": "bathroom_square_meters", "BalconySquareMeters": "balcony_square_meters",
}

# Turkish month names used in the dates of the source data
MONTHS = {"Ocak": 1, "Şubat": 2, "Mart": 3, "Nisan": 4, "Mayıs": 5, "Haziran": 6,
          "Temmuz": 7, "Ağustos": 8, "Eylül": 9, "Ekim": 10, "Kasım": 11, "Aralık": 12}

# Building age ranges -> midpoint ("Yeni" = new, "Ve Üzeri" = and above)
BUILDING_AGE = {"0 (Yeni)": 0, "1": 1, "2": 2, "3": 3, "4": 4, "5-10": 7, "11-15": 13,
                "16-20": 18, "20 Ve Üzeri": 25, "21 Ve Üzeri": 25}

# Cleaning thresholds
KEPT_TYPES = {"Daire", "Residence"}            # apartment, residence
PRICE_RANGE = (100_000, 100_000_000)           # TL
GROSS_M2_RANGE = (30, 1000)
RENT_RANGE = (500, 100_000)                    # TL / month
PRICE_PER_M2_QUANTILES = (0.005, 0.995)        # drop the extreme 0.5% on each side
MAX_RENT_YIELD = 0.20                          # yearly rent / price above this -> rent is a likely typo


# ----------------------------------------------------------------------
# Parsing helpers
# ----------------------------------------------------------------------
def parse_number(series: pd.Series, pattern: str, thousands_sep: str) -> pd.Series:
    """Take the number at the start of the text and remove the thousands separator."""
    s = series.str.extract(pattern)[0].str.replace(thousands_sep, "", regex=False)
    return pd.to_numeric(s, errors="coerce")


def parse_date(series: pd.Series) -> pd.Series:
    """'24 Şubat 2022' -> 2022-02-24"""
    p = series.str.split(" ", expand=True)
    return pd.to_datetime(
        dict(year=pd.to_numeric(p[2], errors="coerce"),
             month=p[1].map(MONTHS),
             day=pd.to_numeric(p[0], errors="coerce")),
        errors="coerce",
    ).dt.date


def split_rooms(value):
    """'3+1' -> (3, 1) | '3.5+1' -> (3.5, 1) | 'Stüdyo' -> (1, 0) | '8+ Oda' -> (8, None)"""
    if pd.isna(value):
        return (None, None)
    if value == "Stüdyo":  # studio flat
        return (1, 0)
    m = re.fullmatch(r"([\d.]+)\+(\d+)", value)
    if m:
        return (float(m.group(1)), int(m.group(2)))
    m = re.fullmatch(r"(\d+)\+? Oda", value)  # "Oda" = room
    if m:
        return (float(m.group(1)), 0 if "+" not in value else None)
    return (None, None)


def floor_number(value, building_floors):
    """Convert the floor label to a number: basement < 0, ground-level floors = 0."""
    if pd.isna(value):
        return None
    m = re.fullmatch(r"(\d+)\. Kat", value)                  # "3. Kat" = 3rd floor
    if m:
        return int(m.group(1))
    m = re.fullmatch(r"Kot (\d) \(-\d\)\. Kat", value)       # "Kot 2" = 2 levels below ground
    if m:
        return -int(m.group(1))
    m = re.fullmatch(r"(\d+)-(\d+)\. Kat", value)            # range -> midpoint
    if m:
        return (int(m.group(1)) + int(m.group(2))) // 2
    if value == "40+. Kat":
        return 40
    # entrance, raised entrance, garden floor, garden duplex, detached, villa type
    if value in {"Düz Giriş", "Yüksek Giriş", "Bahçe Katı", "Bahçe Dublex", "Müstakil", "Villa Tipi"}:
        return 0
    if "Bodrum" in value:                                     # basement
        return -1
    if value.startswith("Çatı"):                              # roof floor -> top floor
        return building_floors
    return None


def yes_no(series: pd.Series, yes: str, no: str) -> pd.Series:
    return series.map({yes: True, no: False})  # anything else -> NaN (NULL)


# ----------------------------------------------------------------------
# Cleaning
# ----------------------------------------------------------------------
def clean(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (clean listings, cleaning summary). The summary has one row per cleaning step."""
    summary = [{"step": "raw", "description": "Raw listings loaded from the CSV",
                "action": "loaded", "rows_affected": len(raw), "rows_remaining": len(raw)}]

    def record(step: str, description: str, action: str, n: int, remaining: int):
        summary.append({"step": step, "description": description, "action": action,
                        "rows_affected": int(n), "rows_remaining": int(remaining)})

    # 1) Exact duplicates: every column identical except source_row
    content_cols = [c for c in raw.columns if c not in ("source_row", "loaded_at")]
    dup = raw.duplicated(subset=content_cols)
    raw = raw[~dup]
    record("exact_duplicate", "Exact duplicate listings removed", "dropped", dup.sum(), len(raw))

    # 2) Near duplicates: the same listing re-posted, identical except the listing / update dates.
    #    The most recently updated copy is kept.
    date_cols = ["ad_creation_date", "ad_update_date"]
    raw = raw.assign(_updated=parse_date(raw["ad_update_date"]))
    raw = raw.sort_values(["_updated", "source_row"], ascending=[False, True], na_position="last")
    dup = raw.duplicated(subset=[c for c in content_cols if c not in date_cols])
    raw = raw[~dup].drop(columns="_updated").sort_values("source_row")
    record("near_duplicate", "Same listing posted with different dates removed (latest copy kept)",
           "dropped", dup.sum(), len(raw))

    # Address: ['Anasayfa', 'Satılık Daire', 'İstanbul Satılık Daire', 'Adalar Satılık Daire', 'Maden Mahallesi Satılık Daire']
    address = raw["address"].apply(ast.literal_eval)
    for_sale = r"\s+Satılık.*$"  # "Satılık" = for sale

    df = pd.DataFrame({"source_row": raw["source_row"].astype(int).values})
    df["property_type"] = address.str[1].str.replace("Satılık ", "", regex=False).values
    df["district"] = address.str[3].str.replace(for_sale, "", regex=True).str.strip().values
    df["neighborhood"] = address.str[4].str.replace(for_sale, "", regex=True).str.strip().values

    # Price: handles discount tags such as '700,000TLarrow_downward%16'
    df["price"] = parse_number(raw["price"], r"^([\d,]+)TL", ",").values
    df["rent"] = parse_number(raw["rental_income"], r"^([\d.]+) TL", ".").values
    df["gross_m2"] = parse_number(raw["gross_square_meters"], r"^([\d.]+) m2", ".").values
    df["net_m2"] = parse_number(raw["net_square_meters"], r"^([\d.]+) m2", ".").values

    rooms = raw["number_of_rooms"].apply(split_rooms)
    df["rooms"] = rooms.str[0].values
    df["living_rooms"] = rooms.str[1].values

    # "Yok" = none
    df["bathrooms"] = raw["number_of_bathrooms"].replace({"Yok": "0", "6+": "6"}).pipe(pd.to_numeric, errors="coerce").values
    df["building_age"] = raw["building_age"].map(BUILDING_AGE).values
    df["building_floors"] = pd.to_numeric(raw["number_floors_of_building"], errors="coerce").values
    df["floor_label"] = raw["floor_location"].values
    df["floor"] = [floor_number(f, b) for f, b in zip(df["floor_label"], df["building_floors"])]

    df["heating_type"] = raw["heating_type"].values
    df["furnishing"] = raw["item_status"].values
    df["usage_status"] = raw["using_status"].values
    df["construction_status"] = raw["build_status"].values
    df["title_status"] = raw["title_status"].values
    df["structure_type"] = raw["structure_type"].values
    df["in_complex"] = yes_no(raw["inside_the_site"], "Evet", "Hayır").values
    df["loan_eligible"] = yes_no(raw["credit_eligibility"], "Krediye Uygun", "Krediye Uygun Değil").values
    df["swap"] = yes_no(raw["swap"], "Var", "Yok").values
    df["listed_date"] = parse_date(raw["ad_creation_date"]).values
    df["updated_date"] = parse_date(raw["ad_update_date"]).values

    # --- Filters ---
    bad = ~df["property_type"].isin(KEPT_TYPES)
    df = df[~bad]
    record("not_apartment", "Not an apartment or residence (villa, building, etc.) removed",
           "dropped", bad.sum(), len(df))

    bad = ~df["price"].between(*PRICE_RANGE)
    df = df[~bad]
    record("price_out_of_range", "Price outside 100 thousand - 100 million TL removed", "dropped", bad.sum(), len(df))

    bad = ~df["gross_m2"].between(*GROSS_M2_RANGE)
    df = df[~bad]
    record("gross_m2_out_of_range", "Gross area outside 30 - 1,000 m² removed", "dropped", bad.sum(), len(df))

    price_per_m2 = df["price"] / df["gross_m2"]
    low, high = price_per_m2.quantile(PRICE_PER_M2_QUANTILES)
    bad = ~price_per_m2.between(low, high)
    df = df[~bad]
    record("price_per_m2_outlier", f"Price per m² outside {low:,.0f} - {high:,.0f} TL (extreme 0.5% each side) removed",
           "dropped", bad.sum(), len(df))

    # Implausible values -> NULL (the row is kept)
    bad = (df["net_m2"] > df["gross_m2"]) | (df["net_m2"] < 15)
    df.loc[bad, "net_m2"] = np.nan
    record("net_m2_implausible", "Net m² larger than gross m² or below 15 m² set to NULL", "set_null", bad.sum(), len(df))

    # Rent: the row always stays for the price model
    bad = df["rent"].notna() & ~df["rent"].between(*RENT_RANGE)
    df.loc[bad, "rent"] = np.nan
    record("rent_out_of_range", "Rent outside 500 - 100,000 TL set to NULL", "set_null", bad.sum(), len(df))

    bad = df["rent"] * 12 / df["price"] > MAX_RENT_YIELD
    df.loc[bad, "rent"] = np.nan
    record("rent_yield_too_high", f"Yearly rent above {MAX_RENT_YIELD:.0%} of the price (likely typo) set to NULL",
           "set_null", bad.sum(), len(df))

    summary = pd.DataFrame(summary)
    summary.insert(0, "step_no", range(len(summary)))
    print("\nCleaning summary")
    print("-" * 86)
    for r in summary.itertuples():
        print(f"{r.step_no:>2}  {r.description:<72}{r.rows_affected:>8,}")
    print("-" * 86)
    print(f"Listings kept: {len(df):,}   with rent information: {df['rent'].notna().sum():,}")
    return df.reset_index(drop=True), summary


# ----------------------------------------------------------------------
# Database
# ----------------------------------------------------------------------
def create_database_if_missing(url: str):
    u = make_url(url)
    admin = create_engine(u.set(database="postgres"), isolation_level="AUTOCOMMIT")
    with admin.connect() as c:
        exists = c.execute(text("SELECT 1 FROM pg_database WHERE datname = :d"), {"d": u.database}).scalar()
        if not exists:
            c.execute(text(f'CREATE DATABASE "{u.database}"'))
            print(f"Database '{u.database}' created.")
    admin.dispose()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=BASE_DIR / "HouseData.csv")
    args = ap.parse_args()

    create_database_if_missing(DB_URL)
    engine = create_engine(DB_URL)

    # 1) Schema
    with engine.begin() as c:
        c.exec_driver_sql((BASE_DIR / "schema.sql").read_text(encoding="utf-8"))
    print("Schema created.")

    # 2) CSV -> raw_listings
    csv = pd.read_csv(args.csv, dtype=str)
    csv = csv.rename(columns={"Unnamed: 0": "source_row", **RAW_COLUMNS})
    csv["source_row"] = csv["source_row"].astype(int)
    csv.to_sql("raw_listings", engine, if_exists="append", index=False, method="multi", chunksize=2000)
    print(f"raw_listings: {len(csv):,} rows loaded.")

    # 3) Read the raw data back from the database and clean it
    raw = pd.read_sql("SELECT * FROM raw_listings ORDER BY source_row", engine)
    cleaned, cleaning_summary = clean(raw)

    # 4) districts -> neighborhoods -> listings
    with engine.begin() as c:
        districts = pd.DataFrame({"name": sorted(cleaned["district"].unique())})
        districts.to_sql("districts", c, if_exists="append", index=False)
        district_id = dict(c.execute(text("SELECT name, district_id FROM districts")).all())

        nb = cleaned[["district", "neighborhood"]].drop_duplicates().rename(columns={"neighborhood": "name"})
        nb["district_id"] = nb.pop("district").map(district_id)
        nb.to_sql("neighborhoods", c, if_exists="append", index=False)
        neighborhood_id = {(d, n): i for i, d, n in
                           c.execute(text("SELECT neighborhood_id, district_id, name FROM neighborhoods"))}

        cleaned["neighborhood_id"] = [neighborhood_id[(district_id[d], n)]
                                      for d, n in zip(cleaned["district"], cleaned["neighborhood"])]
        listings = cleaned.drop(columns=["district", "neighborhood"])
        listings.to_sql("listings", c, if_exists="append", index=False, method="multi", chunksize=2000)
        cleaning_summary.to_sql("cleaning_summary", c, if_exists="append", index=False)

    with engine.connect() as c:
        for table in ["raw_listings", "districts", "neighborhoods", "listings"]:
            n = c.execute(text(f"SELECT COUNT(*) FROM {table}")).scalar()
            print(f"{table:<14}{n:>8,} rows")
    print("\nDone. For model training:  SELECT * FROM v_listings;")


if __name__ == "__main__":
    main()
