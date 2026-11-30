"""
Streamlit app: Istanbul Real Estate Valuation & Rent Prediction

Tabs
    Predict             price + rent estimate for a new home; every estimate is saved to `predictions`
    Prediction history  estimates made in the app, read back from the database
    Price change        district price per m², 2020 vs 2022 (v_district_price_change)
    Model comparison    test / validation metrics of every trained model (models + metrics)
    Explainability      SHAP figures from explain_models.py

Run:
    streamlit run app.py
"""

import json

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from catboost import CatBoostRegressor
from sqlalchemy import create_engine, text

import train_models as tm

st.set_page_config(page_title="Istanbul Real Estate Valuation", page_icon="🏠", layout="wide")

# Category values are stored in Turkish (as in the source data); show them in English
LABELS = {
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


def label(value: str) -> str:
    return LABELS.get(value, value)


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
    options = {c: sorted(df[c].unique(), key=lambda v: (v == "Unknown", label(v))) for c in tm.CATEGORICAL}
    neighborhoods = (df[["district", "neighborhood"]].drop_duplicates()
                     .assign(name=lambda d: d["neighborhood"].str.split(" / ").str[1]))
    medians = df[tm.NUMERIC].median()
    return options, neighborhoods, medians


def query(sql: str, **params) -> pd.DataFrame:
    with get_engine().connect() as c:
        return pd.read_sql(text(sql), c, params=params)


def save_prediction(model_id: int, inputs: dict, predicted: float):
    with get_engine().begin() as c:
        c.execute(text("INSERT INTO predictions (model_id, source, inputs, predicted) "
                       "VALUES (:m, 'app', CAST(:i AS JSONB), :p)"),
                  {"m": model_id, "i": json.dumps(inputs, ensure_ascii=False), "p": round(predicted, 2)})


# ----------------------------------------------------------------------
# Tabs
# ----------------------------------------------------------------------
def tab_predict():
    options, neighborhoods, medians = load_options()
    st.info("Estimates reflect **2022 market conditions** (listings from late 2021 – early 2022).")

    c1, c2, c3 = st.columns(3)
    with c1:
        st.subheader("Location")
        district = st.selectbox("District", options["district"])
        nb = neighborhoods[neighborhoods["district"] == district].sort_values("name")
        neighborhood = st.selectbox("Neighborhood", nb["name"])
        property_type = st.selectbox("Property type", options["property_type"], format_func=label)
        in_complex = st.selectbox("Inside a gated complex", options["in_complex"], format_func=label)
    with c2:
        st.subheader("Size")
        gross_m2 = st.number_input("Gross area (m²)", 30, 1000, int(medians["gross_m2"]), step=5)
        net_m2 = st.number_input("Net area (m², 0 = unknown)", 0, 1000, 0, step=5)
        rooms = st.number_input("Rooms", 1.0, 10.0, 2.0, step=0.5)
        living_rooms = st.number_input("Living rooms", 0, 5, 1)
        bathrooms = st.number_input("Bathrooms", 0, 6, 1)
    with c3:
        st.subheader("Building")
        building_age = st.number_input("Building age (years)", 0, 100, 10)
        building_floors = st.number_input("Floors in the building", 1, 70, 5)
        floor = st.number_input("Floor (basement < 0, ground = 0)", -3, 70, 2)
        heating_type = st.selectbox("Heating", options["heating_type"], format_func=label,
                                    index=options["heating_type"].index("Kombi Doğalgaz"))

    with st.expander("More details (optional)"):
        d1, d2, d3 = st.columns(3)
        usage_status = d1.selectbox("Usage status", options["usage_status"], format_func=label)
        furnishing = d1.selectbox("Furnishing", options["furnishing"], format_func=label)
        construction_status = d2.selectbox("Construction status", options["construction_status"], format_func=label,
                                           index=options["construction_status"].index("Unknown"))
        title_status = d2.selectbox("Title status", options["title_status"], format_func=label,
                                    index=options["title_status"].index("Unknown"))
        structure_type = d3.selectbox("Structure type", options["structure_type"], format_func=label,
                                      index=options["structure_type"].index("Unknown"))
        loan_eligible = d3.selectbox("Eligible for a mortgage", options["loan_eligible"], format_func=label)
        swap = d3.selectbox("Open to swap", options["swap"], format_func=label,
                            index=options["swap"].index("Unknown"))

    if not st.button("Estimate price and rent", type="primary"):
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
    m1, m2, m3 = st.columns(3)
    m1.metric("Estimated price", f"{price:,.0f} TL", help=f"Model: {price_meta['model_name']}")
    m2.metric("Estimated monthly rent", f"{rent:,.0f} TL", help=f"Model: {rent_meta['model_name']}")
    m3.metric("Price per m²", f"{price / gross_m2:,.0f} TL")
    st.caption(f"Gross rental yield: {rent * 12 / price:.1%} per year. "
               "Typical error on the test set: about ±20% for price and ±22% for rent (MAPE). "
               "Both estimates were saved to the `predictions` table with a timestamp.")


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
        st.write("No estimates yet. Make one in the **Predict** tab.")
        return
    df["neighborhood"] = df["neighborhood"].str.split(" / ").str[1]
    st.write(f"{len(df)} most recent estimates made in the app (each estimate saves one price and one rent row).")
    st.dataframe(df, hide_index=True, width="stretch",
                 column_config={"predicted_at": st.column_config.DatetimeColumn("Time", format="YYYY-MM-DD HH:mm:ss"),
                                "predicted": st.column_config.NumberColumn("Prediction (TL)", format="%,.0f")})
    st.code("SELECT * FROM predictions WHERE source = 'app' ORDER BY predicted_at DESC;", language="sql")


def tab_price_change():
    df = query("SELECT * FROM v_district_price_change ORDER BY change_pct DESC")
    if df.empty:
        st.warning("No price history yet. Run `python load_history.py`.")
        return
    df = df.astype({"median_2020": float, "median_2022": float, "change_pct": float})
    totals = query("SELECT period, SUM(listing_count) AS n FROM district_price_history GROUP BY period")

    c1, c2, c3 = st.columns(3)
    c1.metric("Median change across districts", f"{df['change_pct'].median():+.0f}%")
    c2.metric("Districts compared", len(df), help="Districts with at least 50 listings in both periods")
    c3.metric("Listings", " / ".join(f"{int(n):,}" for n in totals.sort_values('period')['n']),
              help="2020 / 2022")

    st.subheader("Change in median price per m², 2020 → 2022")
    chart = alt.Chart(df).mark_bar().encode(
        x=alt.X("change_pct:Q", title="Change (%)"),
        y=alt.Y("district:N", sort="-x", title=None),
        color=alt.Color("change_pct:Q", scale=alt.Scale(scheme="blues"), legend=None),
        tooltip=["district", alt.Tooltip("median_2020:Q", format=",.0f"),
                 alt.Tooltip("median_2022:Q", format=",.0f"), "change_pct"],
    ).properties(height=26 * len(df))
    st.altair_chart(chart, width="stretch")

    st.subheader("Median price per m² (TL)")
    long = df.melt(id_vars="district", value_vars=["median_2020", "median_2022"],
                   var_name="period", value_name="price_per_m2")
    long["period"] = long["period"].str[-4:]
    chart2 = alt.Chart(long).mark_bar().encode(
        y=alt.Y("district:N", sort=alt.EncodingSortField("price_per_m2", op="max", order="descending"), title=None),
        x=alt.X("price_per_m2:Q", title="TL per m²"),
        color=alt.Color("period:N", title="Period"),
        yOffset="period:N",
        tooltip=["district", "period", alt.Tooltip("price_per_m2:Q", format=",.0f")],
    ).properties(height=34 * len(df))
    st.altair_chart(chart2, width="stretch")
    st.caption("Approximate comparison: the two periods come from different listing datasets. "
               "Single-district changes also depend on which homes were listed (e.g. many new residences).")
    st.dataframe(df, hide_index=True, width="stretch")


def tab_models():
    df = query("""
        SELECT DISTINCT ON (m.target, m.model_name, x.split)
               m.target, m.model_name AS model, x.split, x.rmse, x.mae, x.mape, x.r2,
               m.train_seconds, m.trained_at, m.hyperparameters
        FROM models m JOIN metrics x USING (model_id)
        ORDER BY m.target, m.model_name, x.split, m.trained_at DESC""")
    if df.empty:
        st.warning("No models yet. Run `python train_models.py`.")
        return
    df[["rmse", "mae", "mape", "r2"]] = df[["rmse", "mae", "mape", "r2"]].astype(float)

    c1, c2 = st.columns(2)
    target = c1.radio("Target", ["price", "rent"], horizontal=True, format_func=str.capitalize)
    split = c2.radio("Data split", ["test", "validation", "train"], horizontal=True, format_func=str.capitalize)
    view = df[(df["target"] == target) & (df["split"] == split)].sort_values("rmse")

    st.dataframe(view[["model", "rmse", "mae", "mape", "r2", "train_seconds", "trained_at"]],
                 hide_index=True, width="stretch",
                 column_config={"rmse": st.column_config.NumberColumn("RMSE (TL)", format="%,.0f"),
                                "mae": st.column_config.NumberColumn("MAE (TL)", format="%,.0f"),
                                "mape": st.column_config.NumberColumn("MAPE (%)", format="%.1f"),
                                "r2": st.column_config.NumberColumn("R²", format="%.3f"),
                                "train_seconds": st.column_config.NumberColumn("Training (s)", format="%.1f"),
                                "trained_at": st.column_config.DatetimeColumn("Trained at", format="YYYY-MM-DD HH:mm")})

    metric = st.selectbox("Chart", ["mape", "r2", "mae", "rmse"],
                          format_func={"mape": "MAPE (%)", "r2": "R²", "mae": "MAE (TL)", "rmse": "RMSE (TL)"}.get)
    chart = alt.Chart(view).mark_bar().encode(
        x=alt.X(f"{metric}:Q", title=metric.upper()),
        y=alt.Y("model:N", sort="x" if metric != "r2" else "-x", title=None),
        color=alt.Color("model:N", legend=None),
        tooltip=["model", alt.Tooltip(f"{metric}:Q", format=",.3f")],
    ).properties(height=40 * len(view))
    st.altair_chart(chart, width="stretch")

    with st.expander("Hyperparameters"):
        for r in view.itertuples():
            st.write(f"**{r.model}**")
            st.json(r.hyperparameters, expanded=False)
    st.caption("All models use the same train / validation / test split (70 / 15 / 15, stratified by district). "
               "Lower RMSE, MAE and MAPE are better; higher R² is better.")


def tab_explain():
    figs = tm.BASE_DIR / "figures"
    if not any(figs.glob("*.png")):
        st.warning("No figures yet. Run `python explain_models.py`.")
        return
    st.write("SHAP shows how much each feature pushes a single prediction up or down. "
             "The models predict log(TL), so a SHAP value of 0.1 is roughly a 10% change.")
    target = st.radio("Model", ["price", "rent"], horizontal=True, format_func=str.capitalize, key="shap_target")
    c1, c2 = st.columns(2)
    c1.image(str(figs / f"shap_importance_{target}.png"), caption="Global feature importance (mean |SHAP|)")
    c2.image(str(figs / f"shap_summary_{target}.png"), caption="Every test listing: red = high feature value")
    if target == "rent":
        st.subheader("Effect of usage status on rent")
        st.image(str(figs / "rent_usage_status_effect.png"))
        st.caption("With location and size unchanged, homes with a tenant get a lower predicted rent. "
                   "Rents are declared by sellers: for empty homes they are partly the seller's own estimate.")


# ----------------------------------------------------------------------
st.title("🏠 Istanbul Real Estate Valuation & Rent Prediction")
st.caption("Regression models trained on 22,491 Istanbul apartment listings stored in PostgreSQL.")

tabs = st.tabs(["Predict", "Prediction history", "Price change 2020–2022", "Model comparison", "Explainability"])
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
