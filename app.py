"""
Streamlit app: Istanbul Real Estate Valuation & Rent Prediction

Tabs
    Predict             price + rent estimate for a new home; every estimate is saved to `predictions`
    Prediction history  estimates made in the app, read back from the database
    Price change        district price per m², 2020 vs 2022 (v_district_price_change)
    Model comparison    test / validation metrics of every trained model (models + metrics)
    Explainability      SHAP figures from explain_models.py

The interface is available in English and Turkish (language switch in the sidebar).
All UI text lives in the TEXT dictionary below.

Run:
    streamlit run app.py
"""

import json

import altair as alt
import joblib
import pandas as pd
import streamlit as st
from catboost import CatBoostRegressor
from sqlalchemy import create_engine, text

import train_models as tm
import ui_style as ui

st.set_page_config(page_title="Istanbul Real Estate Valuation", page_icon="🏠", layout="wide",
                   initial_sidebar_state="collapsed")
ui.apply()

# ----------------------------------------------------------------------
# Translations
# ----------------------------------------------------------------------
LANGUAGES = {"en": "English", "tr": "Türkçe"}

TEXT = {
    "eyebrow": {"en": "Istanbul · 2022 market", "tr": "İstanbul · 2022 piyasası"},
    "title": {"en": "Real Estate Valuation & Rent Prediction",
              "tr": "Gayrimenkul Değerleme ve Kira Tahmini"},
    "stat_listings": {"en": "listings in PostgreSQL", "tr": "PostgreSQL'deki ilan"},
    "stat_districts": {"en": "districts", "tr": "ilçe"},
    "stat_models": {"en": "models compared", "tr": "karşılaştırılan model"},
    "stat_error": {"en": "typical price error", "tr": "ortalama fiyat hatası"},
    "waiting": {"en": "Fill in the details and press the button", "tr": "Bilgileri girip butona basın"},
    "range": {"en": "Likely range {low:,.0f} – {high:,.0f} TL · {model}",
              "tr": "Olası aralık {low:,.0f} – {high:,.0f} TL · {model}"},
    "yield": {"en": "Gross rental yield", "tr": "Brüt kira getirisi"},
    "yield_sub": {"en": "yearly rent ÷ price", "tr": "yıllık kira ÷ fiyat"},
    "subtitle": {"en": "Estimate the fair market value and monthly rent of an Istanbul apartment with regression "
                       "models trained on real listings stored in PostgreSQL.",
                 "tr": "PostgreSQL'de saklanan gerçek ilanlarla eğitilmiş regresyon modelleriyle İstanbul'daki bir "
                       "dairenin adil piyasa değerini ve aylık kirasını tahmin edin."},
    "tabs": {"en": ["Predict", "Prediction history", "Price change 2020–2022", "Model comparison", "Explainability"],
             "tr": ["Tahmin", "Tahmin geçmişi", "Fiyat değişimi 2020–2022", "Model karşılaştırma", "Açıklanabilirlik"]},
    # Predict
    "market_note": {"en": "Estimates reflect **2022 market conditions** (listings from late 2021 – early 2022).",
                    "tr": "Tahminler **2022 piyasa koşullarına** göredir (2021 sonu – 2022 başı ilanları)."},
    "location": {"en": "Location", "tr": "Konum"},
    "size": {"en": "Size", "tr": "Büyüklük"},
    "building": {"en": "Building", "tr": "Bina"},
    "district": {"en": "District", "tr": "İlçe"},
    "neighborhood": {"en": "Neighborhood", "tr": "Mahalle"},
    "property_type": {"en": "Property type", "tr": "Mülk tipi"},
    "in_complex": {"en": "Inside a gated complex", "tr": "Site içinde"},
    "gross_m2": {"en": "Gross area (m²)", "tr": "Brüt alan (m²)"},
    "net_m2": {"en": "Net area (m², 0 = unknown)", "tr": "Net alan (m², 0 = bilinmiyor)"},
    "rooms": {"en": "Rooms", "tr": "Oda sayısı"},
    "living_rooms": {"en": "Living rooms", "tr": "Salon sayısı"},
    "layout": {"en": "Rooms + living rooms", "tr": "Oda + salon"},
    "layout_help": {"en": "As written in Turkish listings: 2+1 = 2 rooms and 1 living room. "
                          "Half rooms (e.g. 2.5+1) are small extra rooms.",
                    "tr": "İlanlardaki gibi: 2+1 = 2 oda ve 1 salon. Buçuklu değerler (ör. 2.5+1) küçük ek odadır."},
    "studio": {"en": "studio", "tr": "stüdyo"},
    "bathrooms": {"en": "Bathrooms", "tr": "Banyo sayısı"},
    "building_age": {"en": "Building age (years)", "tr": "Bina yaşı (yıl)"},
    "building_floors": {"en": "Floors in the building", "tr": "Binadaki kat sayısı"},
    "floor": {"en": "Floor (basement < 0, ground = 0)", "tr": "Bulunduğu kat (bodrum < 0, giriş = 0)"},
    "heating_type": {"en": "Heating", "tr": "Isıtma"},
    "more_details": {"en": "More details (optional)", "tr": "Diğer bilgiler (isteğe bağlı)"},
    "usage_status": {"en": "Usage status", "tr": "Kullanım durumu"},
    "furnishing": {"en": "Furnishing", "tr": "Eşya durumu"},
    "construction_status": {"en": "Construction status", "tr": "Yapı durumu"},
    "title_status": {"en": "Title status", "tr": "Tapu durumu"},
    "structure_type": {"en": "Structure type", "tr": "Yapı tipi"},
    "loan_eligible": {"en": "Eligible for a mortgage", "tr": "Krediye uygun"},
    "swap": {"en": "Open to swap", "tr": "Takas"},
    "estimate_button": {"en": "Estimate price and rent", "tr": "Fiyat ve kirayı tahmin et"},
    "est_price": {"en": "Estimated price", "tr": "Tahmini fiyat"},
    "est_rent": {"en": "Estimated monthly rent", "tr": "Tahmini aylık kira"},
    "price_per_m2": {"en": "Price per m²", "tr": "m² fiyatı"},
    "model": {"en": "Model", "tr": "Model"},
    "result_note": {
        "en": "The likely range uses the average test-set error (MAPE: about ±20% for price, ±22% for rent). "
              "Both estimates were saved to the `predictions` table with a timestamp.",
        "tr": "Olası aralık, test setindeki ortalama hataya göre hesaplanır (MAPE: fiyatta yaklaşık ±%20, kirada ±%22). "
              "İki tahmin de zaman damgasıyla `predictions` tablosuna kaydedildi."},
    # History
    "no_history": {"en": "No estimates yet. Make one in the **Predict** tab.",
                   "tr": "Henüz tahmin yok. **Tahmin** sekmesinden bir tahmin yapın."},
    "history_note": {"en": "{n} most recent estimates made in the app (each estimate saves one price and one rent row).",
                     "tr": "Arayüzde yapılan son {n} tahmin (her tahmin bir fiyat ve bir kira satırı kaydeder)."},
    "col_time": {"en": "Time", "tr": "Zaman"},
    "col_target": {"en": "Target", "tr": "Hedef"},
    "col_prediction": {"en": "Prediction (TL)", "tr": "Tahmin (TL)"},
    # Price change
    "no_history_data": {"en": "No price history yet. Run `python load_history.py`.",
                        "tr": "Fiyat geçmişi yok. `python load_history.py` komutunu çalıştırın."},
    "median_change": {"en": "Median change across districts", "tr": "İlçelerdeki medyan değişim"},
    "districts_compared": {"en": "Districts compared", "tr": "Karşılaştırılan ilçe"},
    "districts_help": {"en": "Districts with at least 50 listings in both periods",
                       "tr": "İki dönemde de en az 50 ilanı olan ilçeler"},
    "listings": {"en": "Listings", "tr": "İlan sayısı"},
    "change_title": {"en": "Change in median price per m², 2020 → 2022",
                     "tr": "Medyan m² fiyatındaki değişim, 2020 → 2022"},
    "change_axis": {"en": "Change (%)", "tr": "Değişim (%)"},
    "ppm2_title": {"en": "Median price per m² (TL)", "tr": "Medyan m² fiyatı (TL)"},
    "ppm2_axis": {"en": "TL per m²", "tr": "TL / m²"},
    "period": {"en": "Period", "tr": "Dönem"},
    "change_note": {"en": "Approximate comparison: the two periods come from different listing datasets. "
                          "Single-district changes also depend on which homes were listed (e.g. many new residences).",
                    "tr": "Yaklaşık karşılaştırma: iki dönem farklı ilan veri setlerinden geliyor. Tek ilçe "
                          "düzeyindeki değişim, hangi evlerin ilana çıktığına da bağlıdır (ör. çok sayıda yeni rezidans)."},
    # Models
    "no_models": {"en": "No models yet. Run `python train_models.py`.",
                  "tr": "Henüz model yok. `python train_models.py` komutunu çalıştırın."},
    "target": {"en": "Target", "tr": "Hedef"},
    "split": {"en": "Data split", "tr": "Veri bölümü"},
    "price": {"en": "Price", "tr": "Fiyat"},
    "rent": {"en": "Rent", "tr": "Kira"},
    "test": {"en": "Test", "tr": "Test"},
    "validation": {"en": "Validation", "tr": "Doğrulama"},
    "train": {"en": "Train", "tr": "Eğitim"},
    "chart": {"en": "Chart", "tr": "Grafik"},
    "training_s": {"en": "Training (s)", "tr": "Eğitim süresi (sn)"},
    "trained_at": {"en": "Trained at", "tr": "Eğitim zamanı"},
    "hyperparameters": {"en": "Hyperparameters", "tr": "Hiperparametreler"},
    "models_note": {"en": "All models use the same train / validation / test split (70 / 15 / 15, stratified by "
                          "district). Lower RMSE, MAE and MAPE are better; higher R² is better.",
                    "tr": "Tüm modeller aynı eğitim / doğrulama / test bölünmesini kullanır (70 / 15 / 15, ilçeye göre "
                          "tabakalı). RMSE, MAE ve MAPE ne kadar düşükse, R² ne kadar yüksekse o kadar iyi."},
    # Explainability
    "no_figures": {"en": "No figures yet. Run `python explain_models.py`.",
                   "tr": "Henüz grafik yok. `python explain_models.py` komutunu çalıştırın."},
    "shap_intro": {"en": "SHAP shows how much each feature pushes a single prediction up or down. "
                         "The models predict log(TL), so a SHAP value of 0.1 is roughly a 10% change.",
                   "tr": "SHAP, her özelliğin tek bir tahmini ne kadar yukarı veya aşağı ittiğini gösterir. "
                         "Modeller log(TL) tahmin ettiği için 0,1'lik bir SHAP değeri yaklaşık %10'luk bir etkidir."},
    "shap_importance": {"en": "Global feature importance (mean |SHAP|)",
                        "tr": "Genel özellik önemi (ortalama |SHAP|)"},
    "shap_summary": {"en": "Every test listing: red = high feature value",
                     "tr": "Her test ilanı: kırmızı = yüksek özellik değeri"},
    "usage_title": {"en": "Effect of usage status on rent", "tr": "Kullanım durumunun kiraya etkisi"},
    "usage_note": {"en": "With location and size unchanged, homes with a tenant get a lower predicted rent. "
                         "Rents are declared by sellers: for empty homes they are partly the seller's own estimate.",
                   "tr": "Konum ve büyüklük aynıyken kiracılı evlerde tahmini kira daha düşüktür. Kiralar ilan "
                         "sahiplerinin beyanıdır: boş evlerde kısmen satıcının kendi tahminidir."},
}

# Category values are stored in Turkish (as in the source data); English labels for the English UI
EN_LABELS = {
    "Daire": "Apartment", "Residence": "Residence",
    "Boş": "Empty", "Kiracı Oturuyor": "Tenant", "Mülk Sahibi Oturuyor": "Owner",
    "Eşyalı": "Furnished",
    "Sıfır": "Brand new", "İkinci El": "Second hand", "Yapım Aşamasında": "Under construction",
    "Kombi Doğalgaz": "Combi boiler (natural gas)", "Merkezi Doğalgaz": "Central (natural gas)",
    "Merkezi (Pay Ölçer)": "Central (metered)", "Yerden Isıtma": "Underfloor heating",
    "Kat Kaloriferi": "Floor radiator", "Doğalgaz Sobalı": "Gas stove", "Sobalı": "Stove",
    "Klimalı": "Air conditioning", "Isıtma Yok": "No heating", "Isı Pompası": "Heat pump",
    "Merkezi Fueloil": "Central (fuel oil)", "Kombi Fueloil": "Combi (fuel oil)",
    "Kombi Katı Yakıt": "Combi (solid fuel)", "Jeotermal": "Geothermal", "Güneş Enerjisi": "Solar",
    "Kat Mülkiyeti": "Condominium", "Kat İrtifakı": "Construction servitude", "Hisseli Tapu": "Shared title",
    "Arsa": "Land title", "Yok": "None",
    "Betonarme": "Reinforced concrete", "Çelik": "Steel", "Ahşap": "Wood", "Yığma": "Masonry",
    "Kütük": "Log", "Prefabrik": "Prefabricated",
    "True": "Yes", "False": "No", "Unknown": "Unknown",
}
TR_LABELS = {"Daire": "Daire", "True": "Evet", "False": "Hayır", "Unknown": "Bilinmiyor"}


def lang() -> str:
    return st.session_state.get("lang") or "en"   # None if the segmented control is cleared


def t(key: str, **kwargs):
    value = TEXT[key][lang()]
    return value.format(**kwargs) if kwargs else value


def label(value: str) -> str:
    return (EN_LABELS if lang() == "en" else TR_LABELS).get(value, value)


# ----------------------------------------------------------------------
# Data and models (cached)
# ----------------------------------------------------------------------
@st.cache_resource
def get_engine():
    return create_engine(tm.DB_URL)


@st.cache_resource
def load_model(target: str):
    meta = json.loads((tm.MODEL_DIR / f"{target}_best.json").read_text())
    path = tm.MODEL_DIR / meta["file"]
    if path.suffix == ".cbm":
        model = CatBoostRegressor()
        model.load_model(path)
    else:
        model = joblib.load(path)
    return model, meta


@st.cache_data
def load_options():
    """Possible values for every input, taken from the cleaned listings."""
    df = tm.load_listings(get_engine())
    options = {c: sorted(df[c].unique(), key=lambda v: (v == "Unknown", v)) for c in tm.CATEGORICAL}
    neighborhoods = (df[["district", "neighborhood"]].drop_duplicates()
                     .assign(name=lambda d: d["neighborhood"].str.split(" / ").str[1]))
    medians = df[tm.NUMERIC].median()
    # Room layouts as written in Turkish listings: "2+1" = 2 rooms + 1 living room (rooms, living_rooms)
    layouts = df.groupby(["rooms", "living_rooms"], dropna=False).size()
    options["layout"] = [(float(r), None if pd.isna(lv) else int(lv)) for (r, lv), n in layouts.items() if n >= 10]
    return options, neighborhoods, medians


def layout_label(layout: tuple) -> str:
    rooms, living = layout
    if living is None:
        return f"{rooms:g}+"
    text_ = f"{rooms:g}+{living}"
    return f"{text_} ({t('studio')})" if (rooms, living) == (1, 0) else text_


def query(sql: str, **params) -> pd.DataFrame:
    with get_engine().connect() as c:
        return pd.read_sql(text(sql), c, params=params)


def save_prediction(model_id: int, inputs: dict, predicted: float):
    with get_engine().begin() as c:
        c.execute(text("INSERT INTO predictions (model_id, source, inputs, predicted) "
                       "VALUES (:m, 'app', CAST(:i AS JSONB), :p)"),
                  {"m": model_id, "i": json.dumps(inputs, ensure_ascii=False), "p": round(predicted, 2)})


def select(key: str, options: list, default=None, container=st, format_func=None, **kwargs):
    """
    Selectbox whose label and shown values follow the language. The widget key includes the
    language (so the shown labels refresh on a switch); the chosen value is kept separately.
    """
    chosen = st.session_state.get(f"val_{key}", default)
    index = options.index(chosen) if chosen in options else 0
    value = container.selectbox(t(key), options, index=index, format_func=format_func or label,
                                key=f"in_{key}_{lang()}", **kwargs)
    st.session_state[f"val_{key}"] = value
    return value


# ----------------------------------------------------------------------
# Tabs
# ----------------------------------------------------------------------
def tab_predict():
    options, neighborhoods, medians = load_options()
    form, result = st.columns([3, 2], gap="large")

    with form:
        with st.container(border=True, key="panel_location"):
            st.subheader(t("location"))
            c1, c2 = st.columns(2)
            district = c1.selectbox(t("district"), options["district"], key="in_district")
            nb = neighborhoods[neighborhoods["district"] == district].sort_values("name")
            neighborhood = c2.selectbox(t("neighborhood"), nb["name"], key="in_neighborhood")
            property_type = select("property_type", options["property_type"], container=c1)
            in_complex = select("in_complex", options["in_complex"], container=c2)
        with st.container(border=True, key="panel_size"):
            st.subheader(t("size"))
            c1, c2 = st.columns(2)
            gross_m2 = c1.number_input(t("gross_m2"), 30, 1000, int(medians["gross_m2"]), step=5, key="in_gross")
            net_m2 = c2.number_input(t("net_m2"), 0, 1000, 0, step=5, key="in_net")
            layouts = options["layout"]
            rooms, living_rooms = select("layout", layouts, (2.0, 1), c1, format_func=layout_label,
                                         help=t("layout_help"))
            bathrooms = c2.number_input(t("bathrooms"), 0, 6, 1, key="in_bath")
        with st.container(border=True, key="panel_building"):
            st.subheader(t("building"))
            c1, c2 = st.columns(2)
            building_age = c1.number_input(t("building_age"), 0, 100, 10, key="in_age")
            building_floors = c2.number_input(t("building_floors"), 1, 70, 5, key="in_bfloors")
            floor = c1.number_input(t("floor"), -3, 70, 2, key="in_floor")
            heating_type = select("heating_type", options["heating_type"], "Kombi Doğalgaz", c2)

        with st.expander(t("more_details")):
            d1, d2 = st.columns(2)
            usage_status = select("usage_status", options["usage_status"], container=d1)
            furnishing = select("furnishing", options["furnishing"], container=d2)
            construction_status = select("construction_status", options["construction_status"], "Unknown", d1)
            title_status = select("title_status", options["title_status"], "Unknown", d2)
            structure_type = select("structure_type", options["structure_type"], "Unknown", d1)
            loan_eligible = select("loan_eligible", options["loan_eligible"], container=d2)
            swap = select("swap", options["swap"], "Unknown", d1)

        clicked = st.button(t("estimate_button"), type="primary")

    with result:
        ui.note(t("market_note"))
        if not clicked:
            ui.cards([(t("est_price"), "—", t("waiting"), "main"), (t("est_rent"), "—", t("waiting"), "accent")])
            return

        inputs = {
            "gross_m2": gross_m2, "net_m2": net_m2 or None, "rooms": rooms, "living_rooms": living_rooms,
            "bathrooms": bathrooms, "building_age": building_age, "building_floors": building_floors,
            "floor": floor, "property_type": property_type, "heating_type": heating_type,
            "furnishing": furnishing, "usage_status": usage_status, "construction_status": construction_status,
            "title_status": title_status, "structure_type": structure_type, "in_complex": in_complex,
            "loan_eligible": loan_eligible, "swap": swap, "district": district,
            "neighborhood": f"{district} / {neighborhood}",
        }
        X = pd.DataFrame([inputs])[tm.FEATURES]
        X[tm.NUMERIC] = X[tm.NUMERIC].astype(float)

        results = {}
        for target in ["price", "rent"]:
            model, meta = load_model(target)
            pred = float(tm.predict_tl(model, X)[0])
            save_prediction(meta["model_id"], inputs, pred)
            results[target] = (pred, meta)

        price, price_meta = results["price"]
        rent, rent_meta = results["rent"]
        yield_ = rent * 12 / price
        ui.cards([
            (t("est_price"), f"{price:,.0f} TL",
             t("range", low=price * 0.8, high=price * 1.2, model=price_meta["model_name"]), "main"),
            (t("est_rent"), f"{rent:,.0f} TL",
             t("range", low=rent * 0.78, high=rent * 1.22, model=rent_meta["model_name"]), "accent"),
        ])
        ui.cards([(t("price_per_m2"), f"{price / gross_m2:,.0f} TL", f"{district} · {neighborhood}", ""),
                  (t("yield"), f"{yield_:.1%}" if lang() == "en" else f"%{yield_ * 100:.1f}", t("yield_sub"), "")])
        st.caption(t("result_note"))


def tab_history():
    df = query("""
        SELECT p.predicted_at, m.target, m.model_name, p.predicted,
               p.inputs->>'district' AS district, p.inputs->>'neighborhood' AS neighborhood,
               (p.inputs->>'gross_m2')::int AS gross_m2, p.inputs->>'rooms' AS rooms
        FROM predictions p JOIN models m USING (model_id)
        WHERE p.source = 'app'
        ORDER BY p.predicted_at DESC
        LIMIT 200""")
    if df.empty:
        st.write(t("no_history"))
        return
    df["neighborhood"] = df["neighborhood"].str.split(" / ").str[1]
    df["target"] = df["target"].map(t)
    st.write(t("history_note", n=len(df)))
    st.dataframe(df, hide_index=True, width="stretch",
                 column_config={"predicted_at": st.column_config.DatetimeColumn(t("col_time"),
                                                                                format="YYYY-MM-DD HH:mm:ss"),
                                "target": t("col_target"), "model_name": t("model"),
                                "district": t("district"), "neighborhood": t("neighborhood"),
                                "gross_m2": t("gross_m2"), "rooms": t("rooms"),
                                "predicted": st.column_config.NumberColumn(t("col_prediction"), format="%,.0f")})
    st.code("SELECT * FROM predictions WHERE source = 'app' ORDER BY predicted_at DESC;", language="sql")


def tab_price_change():
    df = query("SELECT * FROM v_district_price_change ORDER BY change_pct DESC")
    if df.empty:
        st.warning(t("no_history_data"))
        return
    df = df.astype({"median_2020": float, "median_2022": float, "change_pct": float})
    totals = query("SELECT period, SUM(listing_count) AS n FROM district_price_history GROUP BY period")

    ui.cards([(t("median_change"), f"{df['change_pct'].median():+.0f}%", "2020 → 2022", "main"),
              (t("districts_compared"), str(len(df)), t("districts_help"), ""),
              (t("listings"), " / ".join(f"{int(n):,}" for n in totals.sort_values("period")["n"]), "2020 / 2022", "accent")])

    ui.section(t("change_title"))
    chart = alt.Chart(df).mark_bar().encode(
        x=alt.X("change_pct:Q", title=t("change_axis")),
        y=alt.Y("district:N", sort="-x", title=None),
        color=alt.Color("change_pct:Q", scale=alt.Scale(range=["#C9D8D3", ui.GREEN]), legend=None),
        tooltip=["district", alt.Tooltip("median_2020:Q", format=",.0f"),
                 alt.Tooltip("median_2022:Q", format=",.0f"), "change_pct"],
    ).properties(height=26 * len(df))
    st.altair_chart(chart, width="stretch")

    ui.section(t("ppm2_title"))
    long = df.melt(id_vars="district", value_vars=["median_2020", "median_2022"],
                   var_name="period", value_name="price_per_m2")
    long["period"] = long["period"].str[-4:]
    chart2 = alt.Chart(long).mark_bar().encode(
        y=alt.Y("district:N", sort=alt.EncodingSortField("price_per_m2", op="max", order="descending"), title=None),
        x=alt.X("price_per_m2:Q", title=t("ppm2_axis")),
        color=alt.Color("period:N", title=t("period"), scale=alt.Scale(range=["#C9B8A6", ui.TERRACOTTA])),
        yOffset="period:N",
        tooltip=["district", "period", alt.Tooltip("price_per_m2:Q", format=",.0f")],
    ).properties(height=34 * len(df))
    st.altair_chart(chart2, width="stretch")
    st.caption(t("change_note"))
    st.dataframe(df, hide_index=True, width="stretch")


def tab_models():
    df = query("""
        SELECT DISTINCT ON (m.target, m.model_name, x.split)
               m.target, m.model_name AS model, x.split, x.rmse, x.mae, x.mape, x.r2,
               m.train_seconds, m.trained_at, m.hyperparameters
        FROM models m JOIN metrics x USING (model_id)
        ORDER BY m.target, m.model_name, x.split, m.trained_at DESC""")
    if df.empty:
        st.warning(t("no_models"))
        return
    df[["rmse", "mae", "mape", "r2"]] = df[["rmse", "mae", "mape", "r2"]].astype(float)

    c1, c2 = st.columns(2)
    target = c1.radio(t("target"), ["price", "rent"], horizontal=True, format_func=t, key="m_target")
    split = c2.radio(t("split"), ["test", "validation", "train"], horizontal=True, format_func=t, key="m_split")
    view = df[(df["target"] == target) & (df["split"] == split)].sort_values("rmse")

    st.dataframe(view[["model", "rmse", "mae", "mape", "r2", "train_seconds", "trained_at"]],
                 hide_index=True, width="stretch",
                 column_config={"model": t("model"),
                                "rmse": st.column_config.NumberColumn("RMSE (TL)", format="%,.0f"),
                                "mae": st.column_config.NumberColumn("MAE (TL)", format="%,.0f"),
                                "mape": st.column_config.NumberColumn("MAPE (%)", format="%.1f"),
                                "r2": st.column_config.NumberColumn("R²", format="%.3f"),
                                "train_seconds": st.column_config.NumberColumn(t("training_s"), format="%.1f"),
                                "trained_at": st.column_config.DatetimeColumn(t("trained_at"),
                                                                              format="YYYY-MM-DD HH:mm")})

    names = {"mape": "MAPE (%)", "r2": "R²", "mae": "MAE (TL)", "rmse": "RMSE (TL)"}
    metric = st.selectbox(t("chart"), list(names), format_func=names.get, key="m_metric")
    chart = alt.Chart(view).mark_bar().encode(
        x=alt.X(f"{metric}:Q", title=names[metric]),
        y=alt.Y("model:N", sort="x" if metric != "r2" else "-x", title=None),
        color=alt.Color("model:N", legend=None),
        tooltip=["model", alt.Tooltip(f"{metric}:Q", format=",.3f")],
    ).properties(height=40 * len(view))
    st.altair_chart(chart, width="stretch")

    with st.expander(t("hyperparameters")):
        for r in view.itertuples():
            st.write(f"**{r.model}**")
            st.json(r.hyperparameters, expanded=False)
    st.caption(t("models_note"))


def tab_explain():
    figs = tm.BASE_DIR / "figures"
    if not any(figs.glob("*.png")):
        st.warning(t("no_figures"))
        return
    st.write(t("shap_intro"))
    target = st.radio(t("model"), ["price", "rent"], horizontal=True, format_func=t, key="shap_target")
    c1, c2 = st.columns(2)
    c1.image(str(figs / f"shap_importance_{target}.png"), caption=t("shap_importance"))
    c2.image(str(figs / f"shap_summary_{target}.png"), caption=t("shap_summary"))
    if target == "rent":
        ui.section(t("usage_title"))
        st.image(str(figs / "rent_usage_status_effect.png"))
        st.caption(t("usage_note"))


# ----------------------------------------------------------------------
_, lang_col = st.columns([5, 1])
lang_col.segmented_control("Language", list(LANGUAGES), format_func=LANGUAGES.get, key="lang",
                           default="en", label_visibility="collapsed")

ui.hero(t("eyebrow"), t("title"), t("subtitle"),
        [("22,491" if lang() == "en" else "22.491", t("stat_listings")), ("39", t("stat_districts")),
         ("8", t("stat_models")), ("±20%", t("stat_error"))])

tabs = st.tabs(t("tabs"))
with tabs[0]:
    tab_predict()
with tabs[1]:
    tab_history()
with tabs[2]:
    tab_price_change()
with tabs[3]:
    tab_models()
with tabs[4]:
    tab_explain()
