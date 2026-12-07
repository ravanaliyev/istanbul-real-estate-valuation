"""
Loads the Istanbul house price index (KFE) and CPI from the TCMB EVDS export into price_index.
Both are rebased to 2023 = 100, real index = 100 * KFE / CPI.
"""

import argparse
import warnings

import pandas as pd
from sqlalchemy import create_engine, text

from config import DATA_DIR, DB_URL, SQL_DIR

warnings.filterwarnings("ignore", message="Workbook contains no default style")

COLUMNS = {"TP_KFE_TR10": "kfe", "TP_GENENDEKS_T1": "cpi"}
BASE_YEAR = 2023


def read_evds(path) -> pd.DataFrame:
    raw = pd.read_excel(path, dtype={"Tarih": str})
    # drop the notes at the bottom of the sheet
    raw = raw[raw["Tarih"].str.fullmatch(r"\d{4}-\d{2}", na=False)]
    df = pd.DataFrame({"period": pd.to_datetime(raw["Tarih"], format="%Y-%m")})
    for src, dst in COLUMNS.items():
        df[dst] = pd.to_numeric(raw[src], errors="coerce")
    missing = df[df[["kfe", "cpi"]].isna().any(axis=1)]
    if len(missing):
        print(f"Dropped {len(missing)} month(s) with a missing value: "
              f"{', '.join(missing['period'].dt.strftime('%Y-%m'))}")
    df = df.dropna().sort_values("period").reset_index(drop=True)

    gaps = df["period"].diff().dt.days.dropna()
    if (gaps > 31).any():
        raise SystemExit("The series has missing months in the middle; download it again.")
    return df


def rebase(series: pd.Series, period: pd.Series, year: int = BASE_YEAR) -> pd.Series:
    return 100 * series / series[period.dt.year == year].mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xlsx", default=DATA_DIR / "tcmb_kfe_tufe.xlsx")
    args = ap.parse_args()

    df = read_evds(args.xlsx)
    df["kfe_2023"] = rebase(df["kfe"], df["period"])
    df["cpi_2023"] = rebase(df["cpi"], df["period"])
    df["real_index"] = 100 * df["kfe_2023"] / df["cpi_2023"]

    engine = create_engine(DB_URL)
    with engine.begin() as c:
        c.execute(text((SQL_DIR / "schema_price_index.sql").read_text()))
        df.round({"kfe_2023": 4, "cpi_2023": 4, "real_index": 4}).to_sql("price_index", c, if_exists="append", index=False)

    first, last = df.iloc[0], df.iloc[-1]
    print(f"price_index: {len(df)} months, {first['period']:%Y-%m} .. {last['period']:%Y-%m}")
    print(f"{'':10}{'KFE':>10}{'CPI':>10}{'Real':>10}   (2023 average = 100)")
    for r in (first, last):
        print(f"{r['period']:%Y-%m}    {r['kfe_2023']:>10.1f}{r['cpi_2023']:>10.1f}{r['real_index']:>10.1f}")
    print(f"Nominal house prices x{last['kfe'] / first['kfe']:.1f}, consumer prices x{last['cpi'] / first['cpi']:.1f}, "
          f"real house prices x{last['real_index'] / first['real_index']:.2f}")


if __name__ == "__main__":
    main()
