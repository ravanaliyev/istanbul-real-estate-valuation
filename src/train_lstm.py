"""
Forecasts the monthly real house price index with Naive, Momentum, ARIMA and LSTM.
Target is the monthly log change, first 80% of months = train, last 20% = test.
Errors are computed 1, 3 and 6 months ahead (run load_price_index.py first).
"""

import itertools
import json
import time
import warnings

import matplotlib
import numpy as np
import pandas as pd
import torch
from sqlalchemy import create_engine, text
from statsmodels.tsa.arima.model import ARIMA
from sklearn.preprocessing import StandardScaler

from config import DB_URL, FIG_DIR

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

warnings.filterwarnings("ignore", module="statsmodels")

TEST_SHARE = 0.20
VALID_SHARE = 0.15      # for early stopping
WINDOW = 12
HORIZON = 6
HORIZONS = (1, 3, 6)
SEED = 42
LSTM_PARAMS = {"window": WINDOW, "hidden_size": 32, "num_layers": 1, "dropout": 0.2,
               "learning_rate": 0.005, "max_epochs": 500, "patience": 40, "batch_size": 16}


# data
def load_index(engine) -> pd.DataFrame:
    df = pd.read_sql("SELECT period, kfe_2023, cpi_2023, real_index FROM price_index ORDER BY period", engine,
                     parse_dates=["period"])
    df[["kfe_2023", "cpi_2023", "real_index"]] = df[["kfe_2023", "cpi_2023", "real_index"]].astype(float)
    df["change"] = np.log(df["real_index"]).diff()
    return df.dropna().reset_index(drop=True)


def metrics(actual: np.ndarray, predicted: np.ndarray) -> dict:
    err = predicted - actual
    return {"rmse": float(np.sqrt(np.mean(err ** 2))), "mae": float(np.mean(np.abs(err))),
            "mape": float(100 * np.mean(np.abs(err / actual)))}


# each model returns (forecast, params), forecast(origin, h) gives the next h changes
# using only changes[:origin + 1]
def naive(changes: np.ndarray, n_train: int):
    return (lambda origin, h: np.zeros(h)), {"rule": "next index = last index"}


def momentum(changes: np.ndarray, n_train: int):
    return (lambda origin, h: np.repeat(changes[origin], h)), {"rule": "next change = last change"}


def arima(changes: np.ndarray, n_train: int):
    best = None
    for p, q in itertools.product(range(3), range(3)):
        fit = ARIMA(changes[:n_train], order=(p, 0, q)).fit()
        if best is None or fit.aic < best.aic:
            best = fit

    def forecast(origin, h):
        # no refit, just apply the fitted params
        return np.asarray(best.apply(changes[:origin + 1]).forecast(h))
    return forecast, {"order": list(best.model.order), "aic": round(float(best.aic), 2)}


class LSTMNet(torch.nn.Module):
    def __init__(self, hidden_size, num_layers, dropout):
        super().__init__()
        self.lstm = torch.nn.LSTM(1, hidden_size, num_layers, batch_first=True)
        self.dropout = torch.nn.Dropout(dropout)
        self.out = torch.nn.Linear(hidden_size, 1)

    def forward(self, x):
        h, _ = self.lstm(x)
        return self.out(self.dropout(h[:, -1])).squeeze(-1)


def windows(series: np.ndarray, targets: range):
    X = np.stack([series[t - WINDOW:t] for t in targets])[..., None]
    y = series[list(targets)]
    return torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)


def lstm(changes: np.ndarray, n_train: int):
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    p = LSTM_PARAMS

    scaler = StandardScaler().fit(changes[:n_train, None])    # fit on train only
    z = scaler.transform(changes[:, None]).ravel()

    n_fit = int(n_train * (1 - VALID_SHARE))
    X_fit, y_fit = windows(z, range(WINDOW, n_fit))
    X_val, y_val = windows(z, range(n_fit, n_train))

    model = LSTMNet(p["hidden_size"], p["num_layers"], p["dropout"])
    opt = torch.optim.Adam(model.parameters(), lr=p["learning_rate"])
    loss_fn = torch.nn.MSELoss()
    best_loss, best_state, best_epoch, wait = np.inf, None, 0, 0
    for epoch in range(p["max_epochs"]):
        model.train()
        for idx in torch.randperm(len(X_fit)).split(p["batch_size"]):
            opt.zero_grad()
            loss_fn(model(X_fit[idx]), y_fit[idx]).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            val_loss = loss_fn(model(X_val), y_val).item()
        if val_loss < best_loss:
            best_loss, best_epoch, wait = val_loss, epoch, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= p["patience"]:
                break
    model.load_state_dict(best_state)
    model.eval()

    def forecast(origin, h):
        # feed predictions back in
        history, out = list(z[origin + 1 - WINDOW:origin + 1]), []
        with torch.no_grad():
            for _ in range(h):
                x = torch.tensor(history[-WINDOW:], dtype=torch.float32)[None, :, None]
                out.append(model(x).item())
                history.append(out[-1])
        return scaler.inverse_transform(np.array(out)[:, None]).ravel()
    return forecast, {**p, "best_epoch": best_epoch + 1}


# main
def main():
    engine = create_engine(DB_URL)
    df = load_index(engine)
    changes = df["change"].to_numpy()
    level = df["real_index"].to_numpy()
    period = df["period"]
    n_train = int(len(df) * (1 - TEST_SHARE))
    last = len(df) - 1

    # for the nominal forecast assume inflation stays like the last 12 months
    monthly_inflation = (df["cpi_2023"].iloc[-1] / df["cpi_2023"].iloc[-13]) ** (1 / 12)
    future_period = pd.date_range(period.iloc[-1] + pd.offsets.MonthBegin(), periods=HORIZON, freq="MS")
    future_cpi = df["cpi_2023"].iloc[-1] * monthly_inflation ** np.arange(1, HORIZON + 1)

    print(f"{len(df)} monthly changes: train {period.iloc[0]:%Y-%m} .. {period.iloc[n_train - 1]:%Y-%m} "
          f"({n_train}), test {period.iloc[n_train]:%Y-%m} .. {period.iloc[-1]:%Y-%m} ({len(df) - n_train})")

    with engine.begin() as c:
        c.execute(text("DELETE FROM trend_forecasts"))
    # same target months for all horizons
    targets = list(range(n_train + max(HORIZONS) - 1, len(df)))
    results, table = {}, {}
    for name, fn in [("Naive", naive), ("Momentum", momentum), ("ARIMA", arima), ("LSTM", lstm)]:
        start = time.time()
        forecast, params = fn(changes, n_train)
        seconds = time.time() - start

        pred = np.array([level[t - 1] * np.exp(forecast(t - 1, 1)[0]) for t in range(n_train, len(df))])
        results[name] = {"pred": pred}
        for h in HORIZONS:
            h_pred = np.array([level[t - h] * np.exp(forecast(t - h, h).sum()) for t in targets])
            m = metrics(level[targets], h_pred)
            table[(name, h)] = m["mape"]
            with engine.begin() as c:
                c.execute(text("INSERT INTO trend_metrics (model_name, horizon, test_start, test_end, rmse, mae, "
                               "mape, hyperparameters, train_seconds) VALUES (:n, :h, :s, :e, :rmse, :mae, :mape, "
                               "CAST(:p AS JSONB), :t)"),
                          {"n": name, "h": h, "s": period.iloc[targets[0]].date(), "e": period.iloc[-1].date(),
                           **{k: round(v, 4) for k, v in m.items()}, "p": json.dumps(params), "t": round(seconds, 2)})

        future_real = level[-1] * np.exp(np.cumsum(forecast(last, HORIZON)))
        results[name]["future"] = future_real
        rows = pd.concat([
            pd.DataFrame({"model_name": name, "period": period.iloc[n_train:], "source": "test", "real_index": pred,
                          "kfe_2023": pred * df["cpi_2023"].iloc[n_train:] / 100, "actual_real": level[n_train:]}),
            pd.DataFrame({"model_name": name, "period": future_period, "source": "future",
                          "real_index": future_real, "kfe_2023": future_real * future_cpi / 100}),
        ]).round({"real_index": 4, "kfe_2023": 4, "actual_real": 4})
        with engine.begin() as c:
            rows.to_sql("trend_forecasts", c, if_exists="append", index=False)
        print(f"{name:8} trained in {seconds:5.1f}s   {params}")

    print("\nTest MAPE (%) by forecast horizon (months ahead):")
    print(pd.Series(table).unstack().reindex(results.keys()).rename(columns=lambda h: f"{h} month").round(2)
          .to_string())
    print(f"\nFuture nominal index assumes {monthly_inflation - 1:.2%} monthly inflation (last 12-month average).")
    print("Real index forecast (2023 average = 100):")
    print(pd.DataFrame({k: v["future"] for k, v in results.items()},
                       index=future_period.strftime("%Y-%m")).round(1).to_string())
    plot(df, n_train, future_period, results)


def plot(df, n_train, future_period, results):
    colors = {"Naive": "#8C7B6B", "Momentum": "#9DB4AB", "ARIMA": "#3E6E8E", "LSTM": "#C2703D"}
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(df["period"], df["real_index"], color="#1E2A32", lw=1.8, label="Actual")
    ax.axvline(df["period"].iloc[n_train], color="#999", ls=":", lw=1)
    ax.text(df["period"].iloc[n_train], ax.get_ylim()[1], "  test", va="top", color="#666")
    for name, r in results.items():
        ax.plot(df["period"].iloc[n_train:], r["pred"], color=colors[name], lw=1.2, label=f"{name} (test)")
        ax.plot(future_period, r["future"], color=colors[name], lw=1.6, ls="--")
    ax.set_title("Istanbul real house price index (2023 average = 100): test predictions and 6-month forecast")
    ax.set_ylabel("Real index")
    ax.legend(frameon=False, ncol=4)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    FIG_DIR.mkdir(exist_ok=True)
    fig.savefig(FIG_DIR / "price_trend_forecast.png", dpi=150)
    plt.close(fig)
    print(f"Chart saved to {FIG_DIR / 'price_trend_forecast.png'}")


if __name__ == "__main__":
    main()
