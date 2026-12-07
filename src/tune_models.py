"""
Hyperparameter search for the price and rent models, same split as train_models.py.
Candidates are fit on train and scored on validation, test is only used at the end.
"""

import argparse
from functools import partial

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from scipy.stats import loguniform, randint, uniform
from sklearn.linear_model import Lasso, Ridge
from sklearn.model_selection import GridSearchCV, ParameterSampler, PredefinedSplit, RandomizedSearchCV
from sqlalchemy import create_engine

import train_models as tm
from config import DB_URL

N_ITER = {"LightGBM": 30, "CatBoost": 12}


# rmse on log scale, in TL a few very expensive homes dominate it
SCORER = "neg_root_mean_squared_error"

SEARCHES = {
    "Ridge": dict(
        kind="grid", estimator=lambda: tm.linear_pipeline(Ridge()),
        params={"model__alpha": [0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, 100]}),
    "Lasso": dict(
        kind="grid", estimator=lambda: tm.linear_pipeline(Lasso(max_iter=20000)),
        params={"model__alpha": [0.00003, 0.0001, 0.0003, 0.001, 0.003, 0.01]}),
    "LightGBM": dict(
        kind="random",
        estimator=lambda: LGBMRegressor(subsample_freq=1, random_state=tm.RANDOM_STATE, verbose=-1),
        params={"n_estimators": randint(300, 3000),
                "learning_rate": loguniform(0.01, 0.1),
                "num_leaves": randint(15, 255),
                "min_child_samples": randint(5, 100),
                "subsample": uniform(0.6, 0.4),
                "colsample_bytree": uniform(0.4, 0.6),
                "reg_lambda": loguniform(1e-3, 10),
                "cat_smooth": randint(1, 50)}),
    "CatBoost": dict(
        kind="random",
        estimator=lambda: CatBoostRegressor(loss_function="RMSE", random_seed=tm.RANDOM_STATE, verbose=0,
                                            cat_features=tm.CAT_FEATURES),
        params={"iterations": randint(500, 2500),
                "learning_rate": loguniform(0.02, 0.15),
                "depth": randint(4, 9),
                "l2_leaf_reg": loguniform(1, 30),
                "random_strength": uniform(0, 2)}),
}


def search(name, X_tr, y_tr, X_val, y_val):
    spec = SEARCHES[name]
    y_tr, y_val = np.asarray(y_tr), np.asarray(y_val)
    if name == "LightGBM":
        cats = tm.category_map(X_tr)
        X_tr, X_val = tm.as_category(X_tr, cats), tm.as_category(X_val, cats)
    X = pd.concat([X_tr, X_val])
    y = np.concatenate([y_tr, y_val])
    fold = PredefinedSplit(np.r_[np.full(len(X_tr), -1), np.zeros(len(X_val))])

    if name == "CatBoost":
        # sklearn 1.9 can't clone CatBoost (cat_features), so do the random search by hand
        candidates = list(ParameterSampler(spec["params"], N_ITER[name], random_state=tm.RANDOM_STATE))
        scores = [np.sqrt(np.mean((spec["estimator"]().set_params(**p).fit(X_tr, y_tr).predict(X_val) - y_val) ** 2))
                  for p in candidates]
        best_params, method = candidates[int(np.argmin(scores))], "Random search"
    else:
        if spec["kind"] == "grid":
            s = GridSearchCV(spec["estimator"](), spec["params"], scoring=SCORER, cv=fold, refit=False)
        else:
            s = RandomizedSearchCV(spec["estimator"](), spec["params"], n_iter=N_ITER[name], scoring=SCORER,
                                   cv=fold, refit=False, random_state=tm.RANDOM_STATE)
        s.fit(X, y)
        best_params, candidates, method = s.best_params_, s.cv_results_["params"], type(s).__name__

    model = spec["estimator"]().set_params(**best_params).fit(X_tr, y_tr)
    if name == "LightGBM":
        model.category_map_ = cats
    params = {k.replace("model__", ""): (float(v) if isinstance(v, (float, np.floating)) else int(v)
                                        if isinstance(v, (int, np.integer)) else v)
              for k, v in best_params.items()}
    print(f"          best params: {params}")
    params["search"] = f"{method}, {len(candidates)} candidates, scored on validation RMSE (log scale)"
    return model, params


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", choices=["price", "rent"])
    args = ap.parse_args()

    engine = create_engine(DB_URL)
    listings = tm.load_listings(engine)
    trainers = {name: partial(search, name) for name in SEARCHES}
    for target in [args.target] if args.target else ["price", "rent"]:
        tm.train_and_compare(engine, listings, target, trainers, suffix=" (tuned)")

    print("\nCompare with the baseline runs:")
    print("  SELECT m.target, m.model_name, x.rmse, x.mae, x.mape, x.r2 FROM models m JOIN metrics x USING (model_id)")
    print("  WHERE x.split = 'test' ORDER BY m.target, m.model_name;")


if __name__ == "__main__":
    main()
