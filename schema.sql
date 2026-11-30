-- =====================================================================
-- Gayrimenkul Değerleme ve Kira Tahmin Motoru - Veritabanı Şeması
-- PostgreSQL 14+
--
-- Akış:  HouseData.csv -> ham_ilanlar -> (temizleme) -> ilceler / mahalleler / ilanlar
--        ilanlar -> (model eğitimi) -> modeller / metrikler / tahminler
-- =====================================================================

DROP VIEW  IF EXISTS v_ilanlar;
DROP TABLE IF EXISTS tahminler, metrikler, modeller, ilanlar, mahalleler, ilceler, ham_ilanlar CASCADE;

-- ---------------------------------------------------------------------
-- 1) Ham veri: CSV'nin hiç değiştirilmemiş hali (tüm sütunlar metin)
-- ---------------------------------------------------------------------
CREATE TABLE ham_ilanlar (
    kaynak_no                  INTEGER PRIMARY KEY,   -- CSV'deki satır numarası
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
    yuklenme_zamani            TIMESTAMP NOT NULL DEFAULT now()
);

-- ---------------------------------------------------------------------
-- 2) Konum tabloları
-- ---------------------------------------------------------------------
CREATE TABLE ilceler (
    ilce_id  SERIAL PRIMARY KEY,
    ad       VARCHAR(50) NOT NULL UNIQUE
);

CREATE TABLE mahalleler (
    mahalle_id  SERIAL PRIMARY KEY,
    ilce_id     INTEGER NOT NULL REFERENCES ilceler(ilce_id),
    ad          VARCHAR(100) NOT NULL,
    UNIQUE (ilce_id, ad)
);

-- ---------------------------------------------------------------------
-- 3) Temizlenmiş ilanlar (modelin eğitildiği tablo)
-- ---------------------------------------------------------------------
CREATE TABLE ilanlar (
    ilan_id           SERIAL PRIMARY KEY,
    kaynak_no         INTEGER NOT NULL UNIQUE REFERENCES ham_ilanlar(kaynak_no),
    mahalle_id        INTEGER NOT NULL REFERENCES mahalleler(mahalle_id),
    mulk_tipi         VARCHAR(20) NOT NULL,              -- Daire / Residence
    fiyat             NUMERIC(14,2) NOT NULL CHECK (fiyat > 0),
    kira              NUMERIC(10,2) CHECK (kira > 0),    -- beyan edilen kira getirisi (yoksa NULL)
    brut_m2           INTEGER NOT NULL CHECK (brut_m2 > 0),
    net_m2            INTEGER CHECK (net_m2 > 0),
    oda_sayisi        NUMERIC(3,1),                      -- 3.5+1 gibi değerler için ondalıklı
    salon_sayisi      SMALLINT,
    banyo_sayisi      SMALLINT,
    bina_yasi         SMALLINT,                          -- aralıklar orta noktaya çevrildi
    bina_kat_sayisi   SMALLINT,
    kat_no            SMALLINT,                          -- bodrum/kot < 0, giriş = 0
    kat_bilgisi       VARCHAR(30),                       -- orijinal metin (Çatı Dubleks vb.)
    isitma_tipi       VARCHAR(30),
    esya_durumu       VARCHAR(20),
    kullanim_durumu   VARCHAR(30),                       -- Boş / Kiracı Oturuyor / Mülk Sahibi Oturuyor
    yapi_durumu       VARCHAR(30),                       -- Sıfır / İkinci El / Yapım Aşamasında
    tapu_durumu       VARCHAR(30),
    yapi_tipi         VARCHAR(30),
    site_icinde       BOOLEAN,
    krediye_uygun     BOOLEAN,                           -- 'Bilinmiyor' -> NULL
    takas             BOOLEAN,
    ilan_tarihi       DATE,
    guncelleme_tarihi DATE
);

CREATE INDEX idx_ilanlar_mahalle ON ilanlar(mahalle_id);
CREATE INDEX idx_mahalleler_ilce ON mahalleler(ilce_id);

-- ---------------------------------------------------------------------
-- 4) Model kayıtları, metrikler ve tahminler
-- ---------------------------------------------------------------------
CREATE TABLE modeller (
    model_id           SERIAL PRIMARY KEY,
    model_adi          VARCHAR(50) NOT NULL,             -- Ridge, Lasso, LightGBM, CatBoost
    hedef              VARCHAR(10) NOT NULL CHECK (hedef IN ('fiyat', 'kira')),
    hiperparametreler  JSONB,
    egitim_suresi_sn   NUMERIC(10,2),
    egitim_zamani      TIMESTAMP NOT NULL DEFAULT now()
);

CREATE TABLE metrikler (
    metrik_id     SERIAL PRIMARY KEY,
    model_id      INTEGER NOT NULL REFERENCES modeller(model_id) ON DELETE CASCADE,
    veri_bolumu   VARCHAR(12) NOT NULL CHECK (veri_bolumu IN ('egitim', 'dogrulama', 'test')),
    rmse          NUMERIC(16,2),
    mae           NUMERIC(16,2),
    mape          NUMERIC(8,4),
    r2            NUMERIC(8,4),
    kayit_zamani  TIMESTAMP NOT NULL DEFAULT now()
);

CREATE TABLE tahminler (
    tahmin_id     BIGSERIAL PRIMARY KEY,
    model_id      INTEGER NOT NULL REFERENCES modeller(model_id) ON DELETE CASCADE,
    ilan_id       INTEGER REFERENCES ilanlar(ilan_id),   -- arayüzden gelen tahminlerde NULL
    kaynak        VARCHAR(12) NOT NULL CHECK (kaynak IN ('test', 'arayuz')),
    girdi         JSONB,                                 -- arayüzde kullanıcının girdiği özellikler
    tahmin        NUMERIC(14,2) NOT NULL,
    gercek        NUMERIC(14,2),                         -- test setinde gerçek değer
    tahmin_zamani TIMESTAMP NOT NULL DEFAULT now()
);

CREATE INDEX idx_tahminler_model ON tahminler(model_id);

-- ---------------------------------------------------------------------
-- 5) Model eğitiminde kullanılacak birleşik görünüm
-- ---------------------------------------------------------------------
CREATE VIEW v_ilanlar AS
SELECT i.*,
       m.ad  AS mahalle,
       c.ad  AS ilce
FROM ilanlar i
JOIN mahalleler m ON m.mahalle_id = i.mahalle_id
JOIN ilceler    c ON c.ilce_id    = m.ilce_id;
