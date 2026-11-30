"""
HouseData.csv -> PostgreSQL

1. schema.sql çalıştırılır (tablolar sıfırdan oluşturulur).
2. CSV olduğu gibi `ham_ilanlar` tablosuna yazılır.
3. Ham veri VERİTABANINDAN geri okunur, temizlenir.
4. Temiz veri `ilceler`, `mahalleler`, `ilanlar` tablolarına yazılır.

Kullanım:
    python load_data.py                      # HouseData.csv aynı klasörde
    python load_data.py --csv yol/HouseData.csv

Bağlantı adresi DATABASE_URL ortam değişkeninden okunur. Verilmezse
Postgres.app varsayılanı kullanılır (Mac kullanıcı adınla, şifresiz).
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

# CSV sütun adı -> ham_ilanlar sütun adı
HAM_SUTUNLAR = {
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

AYLAR = {"Ocak": 1, "Şubat": 2, "Mart": 3, "Nisan": 4, "Mayıs": 5, "Haziran": 6,
         "Temmuz": 7, "Ağustos": 8, "Eylül": 9, "Ekim": 10, "Kasım": 11, "Aralık": 12}

BINA_YASI = {"0 (Yeni)": 0, "1": 1, "2": 2, "3": 3, "4": 4, "5-10": 7, "11-15": 13,
             "16-20": 18, "20 Ve Üzeri": 25, "21 Ve Üzeri": 25}

# Temizlik eşikleri
TUTULAN_TIPLER = {"Daire", "Residence"}
FIYAT_ARALIGI = (100_000, 100_000_000)       # TL
BRUT_M2_ARALIGI = (30, 1000)
KIRA_ARALIGI = (500, 100_000)                 # TL / ay
M2_FIYAT_YUZDELIK = (0.005, 0.995)            # m² fiyatında uç %0,5'leri at


# ----------------------------------------------------------------------
# Yardımcı ayrıştırıcılar
# ----------------------------------------------------------------------
def sayi_al(seri: pd.Series, desen: str, binlik: str) -> pd.Series:
    """Metnin başındaki sayıyı alır, binlik ayırıcıyı siler."""
    s = seri.str.extract(desen)[0].str.replace(binlik, "", regex=False)
    return pd.to_numeric(s, errors="coerce")


def tarih_al(seri: pd.Series) -> pd.Series:
    """'24 Şubat 2022' -> 2022-02-24"""
    p = seri.str.split(" ", expand=True)
    return pd.to_datetime(
        dict(year=pd.to_numeric(p[2], errors="coerce"),
             month=p[1].map(AYLAR),
             day=pd.to_numeric(p[0], errors="coerce")),
        errors="coerce",
    ).dt.date


def oda_ayir(deger):
    """'3+1' -> (3, 1) | '3.5+1' -> (3.5, 1) | 'Stüdyo' -> (1, 0) | '8+ Oda' -> (8, None)"""
    if pd.isna(deger):
        return (None, None)
    if deger == "Stüdyo":
        return (1, 0)
    m = re.fullmatch(r"([\d.]+)\+(\d+)", deger)
    if m:
        return (float(m.group(1)), int(m.group(2)))
    m = re.fullmatch(r"(\d+)\+? Oda", deger)
    if m:
        return (float(m.group(1)), 0 if "+" not in deger else None)
    return (None, None)


def kat_no(deger, bina_kat):
    """Kat bilgisini sayıya çevirir: bodrum/kot < 0, giriş katları = 0."""
    if pd.isna(deger):
        return None
    m = re.fullmatch(r"(\d+)\. Kat", deger)
    if m:
        return int(m.group(1))
    m = re.fullmatch(r"Kot (\d) \(-\d\)\. Kat", deger)
    if m:
        return -int(m.group(1))
    m = re.fullmatch(r"(\d+)-(\d+)\. Kat", deger)
    if m:
        return (int(m.group(1)) + int(m.group(2))) // 2
    if deger == "40+. Kat":
        return 40
    if deger in {"Düz Giriş", "Yüksek Giriş", "Bahçe Katı", "Bahçe Dublex", "Müstakil", "Villa Tipi"}:
        return 0
    if "Bodrum" in deger:
        return -1
    if deger.startswith("Çatı"):
        return bina_kat
    return None


def evet_hayir(seri: pd.Series, evet: str, hayir: str) -> pd.Series:
    return seri.map({evet: True, hayir: False})  # diğer her şey -> NaN (NULL)


# ----------------------------------------------------------------------
# Temizleme
# ----------------------------------------------------------------------
def temizle(ham: pd.DataFrame) -> pd.DataFrame:
    rapor = [("Ham ilan", len(ham))]

    # Birebir tekrar eden ilanlar (kaynak_no hariç tüm sütunlar aynı)
    icerik = [c for c in ham.columns if c not in ("kaynak_no", "yuklenme_zamani")]
    ham = ham.drop_duplicates(subset=icerik)
    rapor.append(("Tekrarlar atıldıktan sonra", len(ham)))

    # Adres: ['Anasayfa', 'Satılık Daire', 'İstanbul Satılık Daire', 'Adalar Satılık Daire', 'Maden Mahallesi Satılık Daire']
    adres = ham["address"].apply(ast.literal_eval)
    satilik = r"\s+Satılık.*$"

    df = pd.DataFrame({"kaynak_no": ham["kaynak_no"].astype(int).values})
    df["mulk_tipi"] = adres.str[1].str.replace("Satılık ", "", regex=False).values
    df["ilce"] = adres.str[3].str.replace(satilik, "", regex=True).str.strip().values
    df["mahalle"] = adres.str[4].str.replace(satilik, "", regex=True).str.strip().values

    # Fiyat: '700,000TLarrow_downward%16' gibi indirim etiketlerini dikkate alarak
    df["fiyat"] = sayi_al(ham["price"], r"^([\d,]+)TL", ",").values
    df["kira"] = sayi_al(ham["rental_income"], r"^([\d.]+) TL", ".").values
    df["brut_m2"] = sayi_al(ham["gross_square_meters"], r"^([\d.]+) m2", ".").values
    df["net_m2"] = sayi_al(ham["net_square_meters"], r"^([\d.]+) m2", ".").values

    odalar = ham["number_of_rooms"].apply(oda_ayir)
    df["oda_sayisi"] = odalar.str[0].values
    df["salon_sayisi"] = odalar.str[1].values

    df["banyo_sayisi"] = ham["number_of_bathrooms"].replace({"Yok": "0", "6+": "6"}).pipe(pd.to_numeric, errors="coerce").values
    df["bina_yasi"] = ham["building_age"].map(BINA_YASI).values
    df["bina_kat_sayisi"] = pd.to_numeric(ham["number_floors_of_building"], errors="coerce").values
    df["kat_bilgisi"] = ham["floor_location"].values
    df["kat_no"] = [kat_no(k, b) for k, b in zip(df["kat_bilgisi"], df["bina_kat_sayisi"])]

    df["isitma_tipi"] = ham["heating_type"].values
    df["esya_durumu"] = ham["item_status"].values
    df["kullanim_durumu"] = ham["using_status"].values
    df["yapi_durumu"] = ham["build_status"].values
    df["tapu_durumu"] = ham["title_status"].values
    df["yapi_tipi"] = ham["structure_type"].values
    df["site_icinde"] = evet_hayir(ham["inside_the_site"], "Evet", "Hayır").values
    df["krediye_uygun"] = evet_hayir(ham["credit_eligibility"], "Krediye Uygun", "Krediye Uygun Değil").values
    df["takas"] = evet_hayir(ham["swap"], "Var", "Yok").values
    df["ilan_tarihi"] = tarih_al(ham["ad_creation_date"]).values
    df["guncelleme_tarihi"] = tarih_al(ham["ad_update_date"]).values

    # --- Filtreler ---
    df = df[df["mulk_tipi"].isin(TUTULAN_TIPLER)]
    rapor.append(("Sadece Daire + Residence", len(df)))

    df = df[df["fiyat"].between(*FIYAT_ARALIGI) & df["brut_m2"].between(*BRUT_M2_ARALIGI)]
    rapor.append(("Fiyat ve brüt m² aralık dışı atıldı", len(df)))

    m2_fiyat = df["fiyat"] / df["brut_m2"]
    alt, ust = m2_fiyat.quantile(M2_FIYAT_YUZDELIK)
    df = df[m2_fiyat.between(alt, ust)]
    rapor.append((f"m² fiyatı {alt:,.0f}-{ust:,.0f} TL arası", len(df)))

    # Mantıksız net m² -> NULL (satırı atmıyoruz)
    df.loc[(df["net_m2"] > df["brut_m2"]) | (df["net_m2"] < 15), "net_m2"] = np.nan

    # Mantıksız kira -> NULL (fiyat modeli için satır kalır)
    df.loc[~df["kira"].between(*KIRA_ARALIGI), "kira"] = np.nan

    print("\nTemizleme özeti")
    print("-" * 56)
    for adim, n in rapor:
        print(f"{adim:<44}{n:>10,}")
    print(f"{'Kira bilgisi olan ilan':<44}{df['kira'].notna().sum():>10,}")
    print("-" * 56)
    return df.reset_index(drop=True)


# ----------------------------------------------------------------------
# Veritabanı işlemleri
# ----------------------------------------------------------------------
def veritabani_yoksa_olustur(url: str):
    u = make_url(url)
    yonetici = create_engine(u.set(database="postgres"), isolation_level="AUTOCOMMIT")
    with yonetici.connect() as c:
        var = c.execute(text("SELECT 1 FROM pg_database WHERE datname = :d"), {"d": u.database}).scalar()
        if not var:
            c.execute(text(f'CREATE DATABASE "{u.database}"'))
            print(f"'{u.database}' veritabanı oluşturuldu.")
    yonetici.dispose()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=BASE_DIR / "HouseData.csv")
    args = ap.parse_args()

    veritabani_yoksa_olustur(DB_URL)
    engine = create_engine(DB_URL)

    # 1) Şema
    with engine.begin() as c:
        c.exec_driver_sql((BASE_DIR / "schema.sql").read_text(encoding="utf-8"))
    print("Şema oluşturuldu.")

    # 2) CSV -> ham_ilanlar
    csv = pd.read_csv(args.csv, dtype=str)
    csv = csv.rename(columns={"Unnamed: 0": "kaynak_no", **HAM_SUTUNLAR})
    csv["kaynak_no"] = csv["kaynak_no"].astype(int)
    csv.to_sql("ham_ilanlar", engine, if_exists="append", index=False, method="multi", chunksize=2000)
    print(f"ham_ilanlar: {len(csv):,} satır yüklendi.")

    # 3) Ham veriyi veritabanından geri oku ve temizle
    ham = pd.read_sql("SELECT * FROM ham_ilanlar ORDER BY kaynak_no", engine)
    temiz = temizle(ham)

    # 4) ilceler -> mahalleler -> ilanlar
    with engine.begin() as c:
        ilceler = pd.DataFrame({"ad": sorted(temiz["ilce"].unique())})
        ilceler.to_sql("ilceler", c, if_exists="append", index=False)
        ilce_id = dict(c.execute(text("SELECT ad, ilce_id FROM ilceler")).all())

        mah = temiz[["ilce", "mahalle"]].drop_duplicates().rename(columns={"mahalle": "ad"})
        mah["ilce_id"] = mah.pop("ilce").map(ilce_id)
        mah.to_sql("mahalleler", c, if_exists="append", index=False)
        mahalle_id = {(i, a): m for m, i, a in c.execute(text("SELECT mahalle_id, ilce_id, ad FROM mahalleler"))}

        temiz["mahalle_id"] = [mahalle_id[(ilce_id[i], m)] for i, m in zip(temiz["ilce"], temiz["mahalle"])]
        ilanlar = temiz.drop(columns=["ilce", "mahalle"])
        ilanlar.to_sql("ilanlar", c, if_exists="append", index=False, method="multi", chunksize=2000)

    with engine.connect() as c:
        for tablo in ["ham_ilanlar", "ilceler", "mahalleler", "ilanlar"]:
            n = c.execute(text(f"SELECT COUNT(*) FROM {tablo}")).scalar()
            print(f"{tablo:<14}{n:>8,} satır")
    print("\nTamam. Model eğitimi için:  SELECT * FROM v_ilanlar;")


if __name__ == "__main__":
    main()
