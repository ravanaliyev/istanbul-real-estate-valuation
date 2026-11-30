"""
Explain the price and rent models with SHAP.

For each target the tuned tree model (LightGBM or CatBoost) with the lowest validation RMSE is
taken from the `models` table, refit on the training set with its stored hyperparameters, and
explained on the test set with SHAP (TreeExplainer).

Because the models predict log1p(TL), a SHAP value s means "this feature changes the prediction
by roughly (exp(s) - 1) × 100 percent" compared with the average listing.

Figures are written to figures/:
    shap_importance_<target>.png   mean |SHAP| per feature (global importance)
    shap_summary_<target>.png      beeswarm: every test listing, every feature
    rent_usage_status_effect.png   effect of usage status (empty / tenant / owner) on rent

Run train_models.py and tune_models.py first.
"""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from catboost import CatBoostRegressor, Pool
from lightgbm import LGBMRegressor
from sqlalchemy import create_engine, text

import train_models as tm

FIG_DIR = tm.BASE_DIR / "figures"
TREE_MODELS = {"LightGBM (tuned)": LGBMRegressor, "CatBoost (tuned)": CatBoostRegressor}
USAGE_LABELS = {"Boş": "Empty", "Kiracı Oturuyor": "Tenant", "Mülk Sahibi Oturuyor": "Owner"}


def best_tree_model(engine, target):
    """Latest tuned LightGBM / CatBoost run with the lowest validation RMSE."""
    row = engine.connect().execute(text("""
        SELECT DISTINCT ON (m.model_name) m.model_id, m.model_name, m.hyperparameters, x.rmse
        FROM models m JOIN metrics x USING (model_id)
        WHERE m.target = :t AND x.split = 'validation' AND m.model_name = ANY(:names)
        ORDER BY m.model_name, m.trained_at DESC"""), {"t": target, "names": list(TREE_MODELS)}).all()
    if not row:
        raise SystemExit("No tuned tree models found. Run tune_models.py first.")
    return min(row, key=lambda r: r.rmse)


def refit(name, params, X_tr, y_tr):
    params = {k: v for k, v in params.items() if k not in ("search", "best_iteration")}
    if name.startswith("LightGBM"):
        cats = {c: sorted(X_tr[c].unique()) for c in tm.CATEGORICAL + tm.HIGH_CARDINALITY}
        model = LGBMRegressor(**params, subsample_freq=1, random_state=tm.RANDOM_STATE, verbose=-1)
        model.fit(tm.as_category(X_tr, cats), y_tr)
        model.category_map_ = cats
    else:
        model = CatBoostRegressor(**params, loss_function="RMSE", random_seed=tm.RANDOM_STATE, verbose=0,
                                  cat_features=tm.CATEGORICAL + tm.HIGH_CARDINALITY)
        model.fit(X_tr, y_tr)
    return model


def shap_values(model, X):
    if isinstance(model, LGBMRegressor):
        X = tm.as_category(X, model.category_map_)
        return shap.TreeExplainer(model).shap_values(X)
    # CatBoost computes exact SHAP values itself; the last column is the base value
    return model.get_feature_importance(Pool(X, cat_features=tm.CATEGORICAL + tm.HIGH_CARDINALITY),
                                        type="ShapValues")[:, :-1]


def plot_importance(sv, target, model_name):
    imp = pd.Series(np.abs(sv).mean(axis=0), index=tm.FEATURES).sort_values()
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.barh(imp.index, imp.values, color="#3b6ea5")
    ax.set_xlabel("mean |SHAP value| (log scale of the target)")
    ax.set_title(f"Feature importance - {target} model ({model_name})")
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"shap_importance_{target}.png", dpi=150)
    plt.close(fig)
    return imp.sort_values(ascending=False)


def plot_summary(sv, X, target, model_name):
    # Categories are shown by their code for the colour scale; numeric features keep their values
    Xn = X.copy()
    for c in tm.CATEGORICAL + tm.HIGH_CARDINALITY:
        Xn[c] = Xn[c].astype("category").cat.codes
    shap.summary_plot(sv, Xn, show=False, max_display=15)
    plt.title(f"SHAP summary - {target} model ({model_name})")
    plt.tight_layout()
    plt.savefig(FIG_DIR / f"shap_summary_{target}.png", dpi=150)
    plt.close()


def plot_usage_status(sv, X, rents, model_name):
    """Average SHAP effect of usage status on rent, as a percentage."""
    col = tm.FEATURES.index("usage_status")
    effect = (pd.DataFrame({"status": X["usage_status"].values, "shap": sv[:, col]})
              .groupby("status")["shap"].mean())
    pct = (np.exp(effect) - 1) * 100
    pct = pct.rename(index=USAGE_LABELS).sort_values()
    counts = X["usage_status"].map(USAGE_LABELS).value_counts()

    fig, ax = plt.subplots(figsize=(7, 3.5))
    colors = ["#c0504d" if v < 0 else "#4f81bd" for v in pct.values]
    ax.barh(pct.index, pct.values, color=colors)
    for i, (k, v) in enumerate(pct.items()):
        ax.text(v + (0.3 if v >= 0 else -0.3), i, f"{v:+.1f}%  (n={counts.get(k, 0)})",
                va="center", ha="left" if v >= 0 else "right")
    ax.axvline(0, color="black", linewidth=0.8)
    lim = max(abs(pct.values).max() * 1.8, 5)
    ax.set_xlim(-lim, lim)
    ax.set_xlabel("average effect on predicted rent (SHAP, %)")
    ax.set_title(f"Effect of usage status on rent ({model_name}, test set)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "rent_usage_status_effect.png", dpi=150)
    plt.close(fig)

    raw = rents.groupby(X["usage_status"].map(USAGE_LABELS)).median()
    return pct, raw


def main():
    FIG_DIR.mkdir(exist_ok=True)
    engine = create_engine(tm.DB_URL)
    listings = tm.load_listings(engine)

    for target in ["price", "rent"]:
        data = listings[listings[target].notna()]
        train, _, test = tm.split(data)
        row = best_tree_model(engine, target)
        params = row.hyperparameters if isinstance(row.hyperparameters, dict) else json.loads(row.hyperparameters)
        model = refit(row.model_name, params, train[tm.FEATURES], np.log1p(train[target]))

        X = test[tm.FEATURES]
        sv = shap_values(model, X)
        imp = plot_importance(sv, target, row.model_name)
        plot_summary(sv, X, target, row.model_name)

        print(f"\n=== {target}: {row.model_name} (model_id {row.model_id}) ===")
        print("Top 10 features by mean |SHAP|:")
        for f, v in imp.head(10).items():
            print(f"  {f:<20}{v:.3f}   (~{(np.exp(v) - 1) * 100:.0f}% average effect)")

        if target == "rent":
            pct, raw = plot_usage_status(sv, X, test["rent"], row.model_name)
            print("\nUsage status effect on rent (SHAP, other features held as they are):")
            for k, v in pct.items():
                print(f"  {k:<8}{v:+.1f}%")
            print("Median declared rent in the test set (raw, not controlled for size / location):")
            for k, v in raw.items():
                print(f"  {k:<8}{v:,.0f} TL")

    print(f"\nFigures saved to {FIG_DIR.relative_to(tm.BASE_DIR)}/")


if __name__ == "__main__":
    main()
