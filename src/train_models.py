"""
Train and compare price and rent models.

1. Read the cleaned listings FROM THE DATABASE (`v_listings`).
2. For each target (price, rent) split the data once into train / validation / test
   (70 / 15 / 15, stratified by district, random_state=42). All models use the same split.
3. Train Ridge, Lasso, LightGBM and CatBoost on log1p(target).
4. Convert predictions back to TL with expm1 and compute RMSE, MAE, MAPE and R² in TL.
5. Write every model to `models`, its metrics to `metrics` and its test predictions to `predictions`.
6. Save the best model of each target (lowest validation RMSE) to the `models/` folder.

Each run adds new rows (with timestamps), so earlier results stay in the database.
tune_models.py reuses `train_and_compare` from this file with tuned models.

Usage:
    python src/train_models.py
"""

import json
import time

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor, early_stopping, log_evaluation
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso, Ridge
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler, TargetEncoder
from sqlalchemy import create_engine, text

from config import BASE_DIR, DB_URL, MODEL_DIR

RANDOM_STATE = 42
TEST_SIZE, VALIDATION_SIZE = 0.15, 0.15
MIN_DISTRICT_SIZE = 20   # smaller districts are grouped as 'other' for stratification only

NUMERIC = ["gross_m2", "net_m2", "rooms", "living_rooms", "bathrooms",
           "building_age", "building_floors", "floor"]
AREA = ["gross_m2", "net_m2"]
CATEGORICAL = ["property_type", "heating_type", "furnishing", "usage_status", "construction_status",
               "title_status", "structure_type", "in_complex", "loan_eligible", "swap", "district"]
HIGH_CARDINALITY = ["neighborhood"]   # ~730 values: target encoding for linear models
CAT_FEATURES = CATEGORICAL + HIGH_CARDINALITY   # every text column (tree models read them directly)
FEATURES = NUMERIC + CAT_FEATURES
# The price is never used as a feature of the rent model (it would leak the target).


# ----------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------
def load_listings(engine) -> pd.DataFrame:
    df = pd.read_sql("SELECT * FROM v_listings", engine)
    df["price"] = df["price"].astype(float)
    df["rent"] = df["rent"].astype(float)
    df[NUMERIC] = df[NUMERIC].astype(float)
    # Missing categories become their own level; booleans become text ('True' / 'False' / 'Unknown')
    for c in CATEGORICAL:
        df[c] = df[c].astype(object).where(df[c].notna(), "Unknown").astype(str)
    # Neighborhood names repeat across districts, so make them unique
    df["neighborhood"] = df["district"] + " / " + df["neighborhood"]
    return df


def split(df: pd.DataFrame):
    """70 / 15 / 15 split, stratified by district so every district appears in every part."""
    counts = df["district"].value_counts()
    strata = df["district"].where(df["district"].map(counts) >= MIN_DISTRICT_SIZE, "other")
    train_val, test = train_test_split(df, test_size=TEST_SIZE, stratify=strata,
                                       random_state=RANDOM_STATE)
    val_share = VALIDATION_SIZE / (1 - TEST_SIZE)
    train, val = train_test_split(train_val, test_size=val_share, stratify=strata.loc[train_val.index],
                                  random_state=RANDOM_STATE)
    return train, val, test


# ----------------------------------------------------------------------
# Models
# ----------------------------------------------------------------------
def linear_pipeline(model) -> Pipeline:
    # Areas enter as log(m²): with a log target this means "1% more area -> x% higher price".
    # In raw m² a linear model extrapolates exponentially for very large homes.
    pre = ColumnTransformer([
        ("area", Pipeline([("impute", SimpleImputer(strategy="median")),
                           ("log", FunctionTransformer(np.log1p)),
                           ("scale", StandardScaler())]), AREA),
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                          ("scale", StandardScaler())]), [c for c in NUMERIC if c not in AREA]),
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=10), CATEGORICAL),
        ("nbh", TargetEncoder(cv=KFold(5, shuffle=True, random_state=RANDOM_STATE)), HIGH_CARDINALITY),
    ])
    return Pipeline([("prep", pre), ("model", model)])


def category_map(X: pd.DataFrame) -> dict:
    """The categories seen in the training data, per text column (needed by LightGBM)."""
    return {c: sorted(X[c].unique()) for c in CAT_FEATURES}


def as_category(X: pd.DataFrame, categories: dict) -> pd.DataFrame:
    """LightGBM reads pandas 'category' columns natively; use the training categories everywhere."""
    X = X.copy()
    for c, cats in categories.items():
        X[c] = pd.Categorical(X[c].where(X[c].isin(cats)), categories=cats)   # unseen -> missing
    return X


def train_ridge(X_tr, y_tr, X_val, y_val):
    params = {"alpha": 1.0}
    return linear_pipeline(Ridge(**params)).fit(X_tr, y_tr), params


def train_lasso(X_tr, y_tr, X_val, y_val):
    params = {"alpha": 0.0005, "max_iter": 20000}
    return linear_pipeline(Lasso(**params)).fit(X_tr, y_tr), params


def train_lightgbm(X_tr, y_tr, X_val, y_val):
    params = {"n_estimators": 5000, "learning_rate": 0.03, "num_leaves": 63, "min_child_samples": 20,
              "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.8,
              "random_state": RANDOM_STATE, "verbose": -1}
    cats = category_map(X_tr)
    model = LGBMRegressor(**params)
    # Early stopping on the validation set: stop adding trees when validation error stops improving
    model.fit(as_category(X_tr, cats), y_tr, eval_X=(as_category(X_val, cats),), eval_y=(y_val,),
              callbacks=[early_stopping(200, verbose=False), log_evaluation(0)])
    model.category_map_ = cats
    params["best_iteration"] = model.best_iteration_
    return model, params


def train_catboost(X_tr, y_tr, X_val, y_val):
    params = {"iterations": 5000, "learning_rate": 0.05, "depth": 6, "loss_function": "RMSE",
              "random_seed": RANDOM_STATE, "verbose": 0}
    model = CatBoostRegressor(**params, cat_features=CAT_FEATURES)
    model.fit(X_tr, y_tr, eval_set=(X_val, y_val), early_stopping_rounds=200)
    params["best_iteration"] = model.get_best_iteration()
    return model, params


MODELS = {"Ridge": train_ridge, "Lasso": train_lasso,
          "LightGBM": train_lightgbm, "CatBoost": train_catboost}


def predict_tl(model, X: pd.DataFrame) -> np.ndarray:
    """Predict on the log scale and convert back to TL."""
    if isinstance(model, LGBMRegressor):
        X = as_category(X, model.category_map_)
    return np.expm1(model.predict(X))


def metrics_tl(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {"rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
            "mae": float(mean_absolute_error(y_true, y_pred)),
            "mape": float(100 * mean_absolute_percentage_error(y_true, y_pred)),   # in percent
            "r2": float(r2_score(y_true, y_pred))}


# ----------------------------------------------------------------------
# Database
# ----------------------------------------------------------------------
def save_results(engine, name, target, params, seconds, scores, test, test_pred) -> int:
    with engine.begin() as c:
        model_id = c.execute(text(
            "INSERT INTO models (model_name, target, hyperparameters, train_seconds) "
            "VALUES (:n, :t, CAST(:h AS JSONB), :s) RETURNING model_id"),
            {"n": name, "t": target, "h": json.dumps(params), "s": round(seconds, 2)}).scalar()
        c.execute(text("INSERT INTO metrics (model_id, split, rmse, mae, mape, r2) "
                       "VALUES (:m, :split, :rmse, :mae, :mape, :r2)"),
                  [{"m": model_id, "split": s, **v} for s, v in scores.items()])
        pd.DataFrame({"model_id": model_id, "listing_id": test["listing_id"].values, "source": "test",
                      "predicted": np.round(test_pred, 2), "actual": test[target].values}
                     ).to_sql("predictions", c, if_exists="append", index=False, method="multi", chunksize=5000)
    return model_id


def save_best(name, target, model, model_id):
    MODEL_DIR.mkdir(exist_ok=True)
    for old in MODEL_DIR.glob(f"{target}_best.*"):
        old.unlink()
    if isinstance(model, CatBoostRegressor):
        path = MODEL_DIR / f"{target}_best.cbm"
        model.save_model(path)
    else:
        path = MODEL_DIR / f"{target}_best.joblib"
        joblib.dump(model, path)
    (MODEL_DIR / f"{target}_best.json").write_text(json.dumps(
        {"model_id": model_id, "model_name": name, "target": target, "file": path.name,
         "features": FEATURES, "categorical": CAT_FEATURES, "target_transform": "log1p"}, indent=2))
    return path


# ----------------------------------------------------------------------
# Train, evaluate and save (shared with tune_models.py)
# ----------------------------------------------------------------------
def train_and_compare(engine, listings, target, trainers: dict, suffix: str = "") -> list[dict]:
    """
    Train every model in `trainers` on the same split, store its results in the database and
    save the one with the lowest validation RMSE. `trainers` maps a model name to a function
    (X_train, y_train, X_val, y_val) -> (fitted model, hyperparameters).
    """
    train, val, test = split(listings[listings[target].notna()])
    parts = {"train": train, "validation": val, "test": test}
    y_tr, y_val = np.log1p(train[target]), np.log1p(val[target])
    print(f"\n=== Target: {target}  (train {len(train):,} / validation {len(val):,} / test {len(test):,}) ===")

    results, best = [], None
    for name, fit in trainers.items():
        name = name + suffix
        start = time.perf_counter()
        model, params = fit(train[FEATURES], y_tr, val[FEATURES], y_val)
        seconds = time.perf_counter() - start

        preds = {s: predict_tl(model, d[FEATURES]) for s, d in parts.items()}
        scores = {s: metrics_tl(d[target].values, preds[s]) for s, d in parts.items()}
        model_id = save_results(engine, name, target, params, seconds, scores, test, preds["test"])

        v, t = scores["validation"], scores["test"]
        print(f"{name:<17} {seconds:6.1f}s  validation RMSE {v['rmse']:>12,.0f}  |  "
              f"test RMSE {t['rmse']:>12,.0f}  MAE {t['mae']:>11,.0f}  MAPE {t['mape']:5.1f}%  R² {t['r2']:.3f}")
        results.append({"target": target, "model": name, **{f"test_{k}": x for k, x in t.items()}})
        if best is None or v["rmse"] < best["rmse"]:
            best = {"rmse": v["rmse"], "name": name, "model": model, "model_id": model_id}

    path = save_best(best["name"], target, best["model"], best["model_id"])
    print(f"Best {target} model (lowest validation RMSE): {best['name']} -> {path.relative_to(BASE_DIR)}")
    return results


def main():
    engine = create_engine(DB_URL)
    listings = load_listings(engine)
    results = []
    for target in ["price", "rent"]:
        results += train_and_compare(engine, listings, target, MODELS)

    print("\nTest set comparison (TL)")
    table = pd.DataFrame(results).set_index(["target", "model"])
    print(table.to_string(formatters={"test_rmse": "{:,.0f}".format, "test_mae": "{:,.0f}".format,
                                      "test_mape": "{:.1f}%".format, "test_r2": "{:.3f}".format}))
    print("\nStored in the database:  SELECT * FROM models JOIN metrics USING (model_id);")


if __name__ == "__main__":
    main()
