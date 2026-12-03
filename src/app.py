"""
Streamlit app: Istanbul Real Estate Valuation & Rent Prediction

Tabs
    Predict             price + rent estimate for a new home; every estimate is saved to `predictions`
    Prediction history  estimates made in the app, read back from the database
    Price change        district price per m², 2020 vs 2022 (v_district_price_change)
    Model comparison    test / validation metrics of every trained model (models + metrics)
    Explainability      SHAP figures from explain_models.py
    Price trend - LSTM  Istanbul house price index: Naive / Momentum / ARIMA / LSTM errors (1, 3, 6 months ahead) and forecast

Run:
    streamlit run src/app.py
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
from config import DB_URL, FIG_DIR, MODEL_DIR

st.set_page_config(page_title="Istanbul Real Estate Valuation", page_icon="🏠", layout="wide",
                   initial_sidebar_state="collapsed")
ui.apply()

# Category values are stored in Turkish (as in the source data); these are their English labels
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
    "Kütük": "Log", "Prefabrik": "Prefabricated", "Taş Bina": "Stone", "Kagir": "Brick masonry",
    "True": "Yes", "False": "No", "Unknown": "Unknown",
}


def label(value: str) -> str:
    return LABELS.get(value, value)


# ----------------------------------------------------------------------
# Data and models (cached)
# ----------------------------------------------------------------------
@st.cache_resource
def get_engine():
    return create_engine(DB_URL)


@st.cache_resource
def load_model(target: str):
    meta = json.loads((MODEL_DIR / f"{target}_best.json").read_text())
    path = MODEL_DIR / meta["file"]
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
    if (rooms, living) == (1, 0):
        return "1+0 (studio)"
    return f"{rooms:g}+{living}"


def query(sql: str) -> pd.DataFrame:
    with get_engine().connect() as c:
        return pd.read_sql(text(sql), c)


def save_prediction(model_id: int, inputs: dict, predicted: float):
    with get_engine().begin() as c:
        c.execute(text("INSERT INTO predictions (model_id, source, inputs, predicted) "
                       "VALUES (:m, 'app', CAST(:i AS JSONB), :p)"),
                  {"m": model_id, "i": json.dumps(inputs, ensure_ascii=False), "p": round(predicted, 2)})


@st.cache_data(ttl=600)
def kfe_since_listings():
    """Nominal Istanbul KFE now / KFE in Feb 2022 (when the listings were collected); None if not loaded."""
    try:
        df = query("SELECT period, kfe FROM price_index WHERE period IN "
                   "('2022-02-01', (SELECT MAX(period) FROM price_index)) ORDER BY period")
    except Exception:
        return None
    if len(df) != 2:
        return None
    return float(df["kfe"].iloc[1]) / float(df["kfe"].iloc[0]), pd.to_datetime(df["period"].iloc[1])


def settings_text(model: str, params: dict | None) -> str:
    """One readable line per model: **LightGBM**: learning_rate = `0.03`, num_leaves = `63`, ..."""
    if not params:
        return f"**{model}**: default settings"
    params = dict(params)
    if "rule" in params:                       # Naive / Momentum: a rule, not a setting
        return f"**{model}**: {params['rule']}"
    search = params.pop("search", None)
    text = ", ".join(f"{k} = `{v:.4g}`" if isinstance(v, float) else f"{k} = `{v}`"   # floats: 4 significant digits
                     for k, v in sorted(params.items()))
    return f"**{model}**: {text}" + (f"  \n_{search}_" if search else "")


def choose(container, title: str, options: list, default=None, format_func=label, **kwargs):
    """Dropdown that starts at `default` and shows English labels for the Turkish category values."""
    index = options.index(default) if default in options else 0
    return container.selectbox(title, options, index=index, format_func=format_func, **kwargs)


# ----------------------------------------------------------------------
# Tabs
# ----------------------------------------------------------------------
def tab_predict():
    options, neighborhoods, medians = load_options()
    form, result = st.columns([3, 2], gap="large")
    x = {}   # the inputs of the model, filled by the form below

    with form:
        with st.container(border=True, key="panel_location"):
            st.subheader("Location")
            c1, c2 = st.columns(2)
            district = c1.selectbox("District", options["district"])
            nb = neighborhoods[neighborhoods["district"] == district].sort_values("name")
            neighborhood = c2.selectbox("Neighborhood", nb["name"])
            x["district"] = district
            x["neighborhood"] = f"{district} / {neighborhood}"
            x["property_type"] = choose(c1, "Property type", options["property_type"])
            x["in_complex"] = choose(c2, "Inside a gated complex", options["in_complex"])
        with st.container(border=True, key="panel_size"):
            st.subheader("Size")
            c1, c2 = st.columns(2)
            x["gross_m2"] = c1.number_input("Gross area (m²)", 30, 1000, int(medians["gross_m2"]), step=5)
            x["net_m2"] = c2.number_input("Net area (m², 0 = unknown)", 0, 1000, 0, step=5) or None
            x["rooms"], x["living_rooms"] = choose(
                c1, "Rooms + living rooms", options["layout"], (2.0, 1), format_func=layout_label,
                help="As written in Turkish listings: 2+1 = 2 rooms and 1 living room. "
                     "Half rooms (e.g. 2.5+1) are small extra rooms.")
            x["bathrooms"] = c2.number_input("Bathrooms", 0, 6, 1)
        with st.container(border=True, key="panel_building"):
            st.subheader("Building")
            c1, c2 = st.columns(2)
            x["building_age"] = c1.number_input("Building age (years)", 0, 100, 10)
            x["building_floors"] = c2.number_input("Floors in the building", 1, 70, 5)
            x["floor"] = c1.number_input("Floor (basement < 0, ground = 0)", -3, 70, 2)
            x["heating_type"] = choose(c2, "Heating", options["heating_type"], "Kombi Doğalgaz")

        with st.expander("More details (optional)"):
            d1, d2 = st.columns(2)
            x["usage_status"] = choose(d1, "Usage status", options["usage_status"])
            x["furnishing"] = choose(d2, "Furnishing", options["furnishing"])
            x["construction_status"] = choose(d1, "Construction status", options["construction_status"], "Unknown")
            x["title_status"] = choose(d2, "Title status", options["title_status"], "Unknown")
            x["structure_type"] = choose(d1, "Structure type", options["structure_type"], "Unknown")
            x["loan_eligible"] = choose(d2, "Eligible for a mortgage", options["loan_eligible"])
            x["swap"] = choose(d1, "Open to swap", options["swap"], "Unknown")

        clicked = st.button("Estimate price and rent", type="primary")

    with result:
        ui.note("Estimates reflect **2022 market conditions** (listings from late 2021 – early 2022).")
        if not clicked:
            waiting = "Fill in the details and press the button"
            ui.cards([("Estimated price", "—", waiting, "main"), ("Estimated monthly rent", "—", waiting, "accent")])
            return

        X = pd.DataFrame([x])[tm.FEATURES]
        X[tm.NUMERIC] = X[tm.NUMERIC].astype(float)

        price_model, price_meta = load_model("price")
        rent_model, rent_meta = load_model("rent")
        price = float(tm.predict_tl(price_model, X)[0])
        rent = float(tm.predict_tl(rent_model, X)[0])
        save_prediction(price_meta["model_id"], x, price)
        save_prediction(rent_meta["model_id"], x, rent)

        # Likely range = ± the average test-set error (MAPE): about 20% for price, 22% for rent
        ui.cards([
            ("Estimated price", f"{price:,.0f} TL",
             f"Likely range {price * 0.8:,.0f} – {price * 1.2:,.0f} TL · {price_meta['model_name']}", "main"),
            ("Estimated monthly rent", f"{rent:,.0f} TL",
             f"Likely range {rent * 0.78:,.0f} – {rent * 1.22:,.0f} TL · {rent_meta['model_name']}", "accent"),
        ])
        ui.cards([("Price per m²", f"{price / x['gross_m2']:,.0f} TL", f"{district} · {neighborhood}", ""),
                  ("Gross rental yield", f"{rent * 12 / price:.1%}", "yearly rent ÷ price", "")])
        trend = kfe_since_listings()
        if trend:
            ratio, latest = trend
            ui.note(f"**Approximate value at {latest:%B %Y} prices: {price * ratio:,.0f} TL** "
                    f"(× {ratio:.1f}, the change in the Istanbul house price index since February 2022). "
                    "Istanbul-wide average, not adjusted for district or home type.")
        st.caption("The likely range uses the average test-set error (MAPE: about ±20% for price, ±22% for rent). "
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
    df["target"] = df["target"].str.capitalize()
    st.write(f"{len(df)} most recent estimates made in the app (each estimate saves one price and one rent row).")
    st.dataframe(df, hide_index=True, width="stretch",
                 column_config={"predicted_at": st.column_config.DatetimeColumn("Time", format="YYYY-MM-DD HH:mm:ss"),
                                "target": "Target", "model_name": "Model",
                                "district": "District", "neighborhood": "Neighborhood",
                                "gross_m2": "Gross area (m²)", "rooms": "Rooms",
                                "predicted": st.column_config.NumberColumn("Prediction (TL)", format="%,.0f")})
    st.code("SELECT * FROM predictions WHERE source = 'app' ORDER BY predicted_at DESC;", language="sql")


def tab_price_change():
    df = query("SELECT * FROM v_district_price_change ORDER BY change_pct DESC")
    if df.empty:
        st.warning("No price history yet. Run `python src/load_history.py`.")
        return
    df = df.astype({"median_2020": float, "median_2022": float, "change_pct": float})
    totals = query("SELECT period, SUM(listing_count) AS n FROM district_price_history GROUP BY period")

    ui.cards([("Median change across districts", f"{df['change_pct'].median():+.0f}%", "2020 → 2022", "main"),
              ("Districts compared", str(len(df)), "Districts with at least 50 listings in both periods", ""),
              ("Listings", " / ".join(f"{int(n):,}" for n in totals.sort_values("period")["n"]), "2020 / 2022",
               "accent")])

    ui.section("Change in median price per m², 2020 → 2022")
    chart = alt.Chart(df).mark_bar().encode(
        x=alt.X("change_pct:Q", title="Change (%)"),
        y=alt.Y("district:N", sort="-x", title=None),
        color=alt.Color("change_pct:Q", scale=alt.Scale(range=["#C9D8D3", ui.GREEN]), legend=None),
        tooltip=["district", alt.Tooltip("median_2020:Q", format=",.0f"),
                 alt.Tooltip("median_2022:Q", format=",.0f"), "change_pct"],
    ).properties(height=26 * len(df))
    st.altair_chart(chart, width="stretch")

    ui.section("Median price per m² (TL)")
    long = df.melt(id_vars="district", value_vars=["median_2020", "median_2022"],
                   var_name="period", value_name="price_per_m2")
    long["period"] = long["period"].str[-4:]
    chart2 = alt.Chart(long).mark_bar().encode(
        y=alt.Y("district:N", sort=alt.EncodingSortField("price_per_m2", op="max", order="descending"), title=None),
        x=alt.X("price_per_m2:Q", title="TL per m²"),
        color=alt.Color("period:N", title="Period", scale=alt.Scale(range=["#C9B8A6", ui.TERRACOTTA])),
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
        st.warning("No models yet. Run `python src/train_models.py`.")
        return
    df[["rmse", "mae", "mape", "r2"]] = df[["rmse", "mae", "mape", "r2"]].astype(float)

    c1, c2 = st.columns(2)
    target = c1.radio("Target", ["price", "rent"], horizontal=True, format_func=str.capitalize, key="m_target")
    split = c2.radio("Data split", ["test", "validation", "train"], horizontal=True, format_func=str.capitalize,
                     key="m_split")
    view = df[(df["target"] == target) & (df["split"] == split)].sort_values("rmse")

    st.dataframe(view[["model", "rmse", "mae", "mape", "r2", "train_seconds", "trained_at"]],
                 hide_index=True, width="stretch",
                 column_config={"model": "Model",
                                "rmse": st.column_config.NumberColumn("RMSE (TL)", format="%,.0f"),
                                "mae": st.column_config.NumberColumn("MAE (TL)", format="%,.0f"),
                                "mape": st.column_config.NumberColumn("MAPE (%)", format="%.1f"),
                                "r2": st.column_config.NumberColumn("R²", format="%.3f"),
                                "train_seconds": st.column_config.NumberColumn("Training (s)", format="%.1f"),
                                "trained_at": st.column_config.DatetimeColumn("Trained at",
                                                                              format="YYYY-MM-DD HH:mm")})

    names = {"mape": "MAPE (%)", "r2": "R²", "mae": "MAE (TL)", "rmse": "RMSE (TL)"}
    metric = st.selectbox("Chart", list(names), format_func=names.get, key="m_metric")
    chart = alt.Chart(view).mark_bar().encode(
        x=alt.X(f"{metric}:Q", title=names[metric]),
        y=alt.Y("model:N", sort="x" if metric != "r2" else "-x", title=None),
        color=alt.Color("model:N", legend=None),
        tooltip=["model", alt.Tooltip(f"{metric}:Q", format=",.3f")],
    ).properties(height=40 * len(view))
    st.altair_chart(chart, width="stretch")

    with st.expander("Hyperparameters"):
        for r in view.itertuples():
            st.markdown(settings_text(r.model, r.hyperparameters))
    st.caption("All models use the same train / validation / test split (70 / 15 / 15, stratified by district). "
               "Lower RMSE, MAE and MAPE are better; higher R² is better.")


def tab_explain():
    if not any(FIG_DIR.glob("*.png")):
        st.warning("No figures yet. Run `python src/explain_models.py`.")
        return
    st.write("SHAP shows how much each feature pushes a single prediction up or down. "
             "The models predict log(TL), so a SHAP value of 0.1 is roughly a 10% change.")
    target = st.radio("Model", ["price", "rent"], horizontal=True, format_func=str.capitalize, key="shap_target")
    c1, c2 = st.columns(2)
    c1.image(str(FIG_DIR / f"shap_importance_{target}.png"), caption="Global feature importance (mean |SHAP|)")
    c2.image(str(FIG_DIR / f"shap_summary_{target}.png"), caption="Every test listing: red = high feature value")
    if target == "rent":
        ui.section("Effect of usage status on rent")
        st.image(str(FIG_DIR / "rent_usage_status_effect.png"))
        st.caption("With location and size unchanged, homes with a tenant get a lower predicted rent. "
                   "Rents are declared by sellers: for empty homes they are partly the seller's own estimate.")


TREND_COLORS = {"LSTM": ui.TERRACOTTA, "ARIMA": "#3E6E8E", "Naive": "#9DB4AB", "Momentum": "#D9A86C"}


def tab_trend():
    try:
        index = query("SELECT period, kfe_2023, cpi_2023, real_index FROM price_index ORDER BY period")
        fc = query("SELECT model_name, period, source, real_index, kfe_2023, actual_real FROM trend_forecasts")
        mt = query("""
            SELECT DISTINCT ON (model_name, horizon) model_name AS model, horizon, rmse, mae, mape,
                   test_start, test_end, train_seconds, hyperparameters
            FROM trend_metrics ORDER BY model_name, horizon, trained_at DESC""")
    except Exception:
        st.warning("No price index yet. Run `python src/load_price_index.py` and `python src/train_lstm.py`.")
        return
    if index.empty or mt.empty:
        st.warning("Run `python src/load_price_index.py` and then `python src/train_lstm.py`.")
        return
    num = ["kfe_2023", "cpi_2023", "real_index"]
    index[num] = index[num].astype(float)
    fc[["real_index", "kfe_2023"]] = fc[["real_index", "kfe_2023"]].astype(float)
    mt[["rmse", "mae", "mape"]] = mt[["rmse", "mae", "mape"]].astype(float)
    index["period"], fc["period"] = pd.to_datetime(index["period"]), pd.to_datetime(fc["period"])
    # One row per model: MAPE for each horizon, MAE / RMSE one month ahead
    one = mt[mt["horizon"] == 1].set_index("model")
    errors = mt.pivot(index="model", columns="horizon", values="mape").add_prefix("mape_")
    errors = errors.join(one[["mae", "rmse", "train_seconds"]]).sort_values("mape_1").reset_index()
    test_start = fc.loc[fc["source"] == "test", "period"].min()
    first, last = index.iloc[0], index.iloc[-1]

    ui.note("Data: CBRT (TCMB) EVDS, Istanbul **House Price Index** (KFE) and **Consumer Price Index** (TÜFE), "
            "monthly. Both are rebased so that their **2023 average = 100**. "
            "Real index = house prices after inflation (100 × KFE ÷ CPI).")
    ui.cards([("Real house prices since the peak", f"{last['real_index'] / index['real_index'].max() - 1:+.0%}",
               f"{index.loc[index['real_index'].idxmax(), 'period']:%b %Y} → {last['period']:%b %Y}", "main"),
              ("Nominal house prices", f"×{last['kfe_2023'] / first['kfe_2023']:.0f}",
               f"{first['period']:%Y} → {last['period']:%Y} (consumer prices ×{last['cpi_2023'] / first['cpi_2023']:.0f})",
               ""),
              ("LSTM error, 1 month ahead (MAPE)", f"{one.loc['LSTM', 'mape']:.2f}%",
               f"best model: {errors.iloc[0]['model']} ({errors.iloc[0]['mape_1']:.2f}%)", "accent")])

    c1, c2 = st.columns(2)
    scale = c1.radio("Index", ["Real (after inflation)", "Nominal"], horizontal=True, key="t_scale")
    models = c2.multiselect("Models", errors["model"].tolist(), default=["LSTM", "ARIMA", "Naive"], key="t_models")
    col = "real_index" if scale.startswith("Real") else "kfe_2023"
    since = st.slider("From year", int(first["period"].year), int(last["period"].year) - 1, 2018, key="t_since")

    hist = index[index["period"].dt.year >= since]
    shown = fc[fc["model_name"].isin(models)].copy()
    shown["kind"] = shown["source"].map({"test": "Test prediction", "future": "Forecast"})
    base = alt.Chart(hist).mark_line(color=ui.INK, strokeWidth=2.2).encode(
        x=alt.X("period:T", title=None), y=alt.Y(f"{col}:Q", title=scale + " index (2023 avg = 100)", scale=alt.Scale(zero=False)),
        tooltip=[alt.Tooltip("period:T", format="%Y-%m"), alt.Tooltip(f"{col}:Q", format=",.1f")])
    lines = alt.Chart(shown).mark_line(strokeWidth=1.6).encode(
        x="period:T", y=f"{col}:Q",
        color=alt.Color("model_name:N", title="Model", scale=alt.Scale(domain=list(TREND_COLORS),
                                                                        range=list(TREND_COLORS.values()))),
        strokeDash=alt.StrokeDash("kind:N", title=None, scale=alt.Scale(domain=["Test prediction", "Forecast"],
                                                                         range=[[1, 0], [6, 4]])),
        detail="source:N",
        tooltip=["model_name", "kind", alt.Tooltip("period:T", format="%Y-%m"), alt.Tooltip(f"{col}:Q", format=",.1f")])
    rule = alt.Chart(pd.DataFrame({"period": [test_start]})).mark_rule(color=ui.MUTED, strokeDash=[2, 3]).encode(
        x="period:T")
    st.altair_chart((base + lines + rule).properties(height=380), width="stretch")
    st.caption(f"Solid black = actual index. The test period starts at the dotted line ({test_start:%b %Y}); "
               "each test prediction is made one month ahead, using only the months before it. "
               "Dashed = 6-month forecast from the last month. "
               "The nominal forecast assumes inflation stays at its average of the last 12 months.")

    ui.section("Test-set error by forecast horizon")
    pct = lambda title: st.column_config.NumberColumn(title, format="%.2f")  # noqa: E731
    st.dataframe(errors, hide_index=True, width="stretch",
                 column_config={"model": "Model", "mape_1": pct("MAPE 1 month (%)"),
                                "mape_3": pct("MAPE 3 months (%)"), "mape_6": pct("MAPE 6 months (%)"),
                                "mae": pct("MAE 1 month (index points)"), "rmse": pct("RMSE 1 month (index points)"),
                                "train_seconds": st.column_config.NumberColumn("Training (s)", format="%.1f")})
    st.caption(f"Every horizon is scored on the same {pd.to_datetime(mt['test_start'].iloc[0]):%b %Y} – "
               f"{pd.to_datetime(mt['test_end'].iloc[0]):%b %Y} target months; a 6-month forecast for a month uses "
               "only data up to 6 months before it. Naive = next month equals this month. "
               "Momentum = this month's change repeats.")

    future = (fc[fc["source"] == "future"].pivot(index="period", columns="model_name", values=col)
              .reindex(columns=errors["model"]))
    future.index = pd.to_datetime(future.index).strftime("%Y-%m")
    with st.expander("6-month forecast values"):
        st.dataframe(future.round(1), width="stretch")
    with st.expander("Hyperparameters"):
        for model in errors["model"]:
            st.markdown(settings_text(model, one.loc[model, "hyperparameters"]))


# ----------------------------------------------------------------------
ui.hero("Istanbul · 2022 market", "Real Estate Valuation & Rent Prediction",
        "Estimate the fair market value and monthly rent of an Istanbul apartment with regression "
        "models trained on real listings stored in PostgreSQL.",
        [("22,491", "listings in PostgreSQL"), ("39", "districts"), ("8", "models compared"),
         ("±20%", "typical price error")])

tabs = st.tabs(["Predict", "Prediction history", "Price change 2020–2022", "Model comparison", "Explainability",
                "Price trend - LSTM"])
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
with tabs[5]:
    tab_trend()
