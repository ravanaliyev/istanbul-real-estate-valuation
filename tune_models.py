"""
Hyperparameter tuning for the price and rent models.

Uses exactly the same data and train / validation / test split as train_models.py.

- Ridge, Lasso:      GridSearchCV over the regularisation strength alpha
- LightGBM, CatBoost: RandomizedSearchCV over tree size, learning rate, regularisation, ...

The search is scored on the VALIDATION set only (PredefinedSplit: fit on train, score on
validation), using RMSE on the log scale (relative error). The test set is used once, after the search, to report the final metrics.
Each tuned model is stored in `models` as e.g. 'LightGBM (tuned)', next to the baseline runs.
The best tuned model per target (lowest validation RMSE) replaces the files in `models/`.

Usage:
    python tune_models.py                  # both targets
    python tune_models.py --target rent    # one target
"""

import argparse
import time

import numpy as np
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from scipy.stats import loguniform, randint, uniform
from sklearn.linear_model import Lasso, Ridge
from sklearn.model_selection import GridSearchCV, ParameterSampler, PredefinedSplit, RandomizedSearchCV
from sqlalchemy import create_engine

import train_models as tm

N_ITER = {"LightGBM": 30, "CatBoost": 12}   # random combinations tried per target


# Search score: RMSE on the log scale, i.e. the relative error. RMSE in TL is dominated by a few
# very expensive homes / very high rents, so a search on it mostly tunes for those outliers.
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
                                            cat_features=tm.CATEGORICAL + tm.HIGH_CARDINALITY),
        params={"iterations": randint(500, 2500),
                "learning_rate": loguniform(0.02, 0.15),
                "depth": randint(4, 9),
                "l2_leaf_reg": loguniform(1, 30),
                "random_strength": uniform(0, 2)}),
}


def search(name, X_tr, y_tr, X_val, y_val):
    """Search on train -> validation, then refit the best settings on train only."""
    spec = SEARCHES[name]
    if name == "LightGBM":
        cats = {c: sorted(X_tr[c].unique()) for c in tm.CATEGORICAL + tm.HIGH_CARDINALITY}
        X_tr, X_val = tm.as_category(X_tr, cats), tm.as_category(X_val, cats)
    X = tm.pd.concat([X_tr, X_val])
    y = np.concatenate([y_tr, y_val])
    fold = PredefinedSplit(np.r_[np.full(len(X_tr), -1), np.zeros(len(X_val))])  # -1 = train only

    if name == "CatBoost":
        # CatBoost cannot be cloned by scikit-learn 1.9 (cat_features), so the same random search
        # is written out by hand: sample candidates, fit on train, score on validation.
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
    params["search"] = f"{method}, {len(candidates)} candidates, scored on validation RMSE (log scale)"
    return model, params


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", choices=["price", "rent"])
    args = ap.parse_args()

    engine = create_engine(tm.DB_URL)
    listings = tm.load_listings(engine)
    rows = []

    for target in [args.target] if args.target else ["price", "rent"]:
        data = listings[listings[target].notna()]
        train, val, test = tm.split(data)
        parts = {"train": train, "validation": val, "test": test}
        y_tr, y_val = np.log1p(train[target]).values, np.log1p(val[target]).values
        print(f"\n=== Target: {target} ===")

        best = None
        for name in SEARCHES:
            start = time.perf_counter()
            model, params = search(name, train[tm.FEATURES], y_tr, val[tm.FEATURES], y_val)
            seconds = time.perf_counter() - start

            preds = {s: tm.predict_tl(model, d[tm.FEATURES]) for s, d in parts.items()}
            scores = {s: tm.metrics_tl(parts[s][target].values, preds[s]) for s in parts}
            model_id = tm.save_results(engine, f"{name} (tuned)", target, params, seconds, scores,
                                       test, preds["test"])
            v, t = scores["validation"], scores["test"]
            print(f"{name:<9} {seconds:6.0f}s  validation RMSE {v['rmse']:>12,.0f}  |  test RMSE {t['rmse']:>12,.0f}"
                  f"  MAE {t['mae']:>11,.0f}  MAPE {t['mape']:5.1f}%  R² {t['r2']:.3f}")
            print(f"          best params: { {k: v for k, v in params.items() if k != 'search'} }")
            rows.append((target, name, t))
            if best is None or v["rmse"] < best[0]:
                best = (v["rmse"], name, model, model_id)

        path = tm.save_best(f"{best[1]} (tuned)", target, best[2], best[3])
        print(f"Best {target} model (lowest validation RMSE): {best[1]} (tuned) -> {path.relative_to(tm.BASE_DIR)}")

    print("\nCompare with the baseline runs:")
    print("  SELECT m.target, m.model_name, x.rmse, x.mae, x.mape, x.r2 FROM models m JOIN metrics x USING (model_id)")
    print("  WHERE x.split = 'test' ORDER BY m.target, m.model_name;")


if __name__ == "__main__":
    main()
