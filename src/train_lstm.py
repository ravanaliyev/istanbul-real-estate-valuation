"""
Istanbul house price trend: Naive, Momentum, ARIMA and LSTM on the monthly real house price index

Reads `price_index` FROM THE DATABASE (load with load_price_index.py first).

1. Target: monthly log change of the real index, r_t = log(I_t / I_{t-1}).
   Changes are close to stationary; the index level itself keeps trending.
2. Chronological split: first 80% of the months = train, last 20% = test. No shuffling.
3. Three models predict next month's change; the predicted index is I_{t-1} * exp(predicted change):
     Naive     next index = this month's index (change = 0, "random walk")
     Momentum  next change = this month's change
     ARIMA     statsmodels ARIMA(p, 0, q) on the changes; (p, q) picked by AIC on the train set
     LSTM      PyTorch LSTM, the last 12 changes -> next change. The scaler is fitted on train only;
               the last 15% of the train months are used for early stopping.
4. Test metrics (RMSE / MAE in index points, MAPE %) -> `trend_metrics`,
   test predictions and a 6-month forecast -> `trend_forecasts`, chart -> figures/price_trend_forecast.png.

The future nominal index assumes inflation stays at its average of the last 12 months (stated in the app).

Usage:
    python src/train_lstm.py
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
import matplotlib.pyplot as plt  # noqa: E402  (after choosing the backend)

warnings.filterwarnings("ignore", module="statsmodels")

TEST_SHARE = 0.20
VALID_SHARE = 0.15      # of the train months, for LSTM early stopping
WINDOW = 12             # LSTM input: the last 12 monthly changes
HORIZON = 6             # months to forecast after the last data point
SEED = 42
LSTM_PARAMS = {"window": WINDOW, "hidden_size": 32, "num_layers": 1, "dropout": 0.2,
               "learning_rate": 0.005, "max_epochs": 500, "patience": 40, "batch_size": 16}


# ----------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------
def load_index(engine) -> pd.DataFrame:
    df = pd.read_sql("SELECT period, kfe_2023, cpi_2023, real_index FROM price_index ORDER BY period", engine,
                     parse_dates=["period"])
    df[["kfe_2023", "cpi_2023", "real_index"]] = df[["kfe_2023", "cpi_2023", "real_index"]].astype(float)
    df["change"] = np.log(df["real_index"]).diff()
    return df.dropna().reset_index(drop=True)    # the first month has no change


def metrics(actual: np.ndarray, predicted: np.ndarray) -> dict:
    err = predicted - actual
    return {"rmse": float(np.sqrt(np.mean(err ** 2))), "mae": float(np.mean(np.abs(err))),
            "mape": float(100 * np.mean(np.abs(err / actual)))}


# ----------------------------------------------------------------------
# Models: each returns (test predictions of the change, future predictions of the change)
# ----------------------------------------------------------------------
def naive(changes: np.ndarray, n_train: int):
    """Textbook naive forecast (random walk): next month's index = this month's index."""
    return np.zeros(len(changes) - n_train), np.zeros(HORIZON), {"rule": "next index = last index"}


def momentum(changes: np.ndarray, n_train: int):
    test = changes[n_train - 1:-1]                  # prediction for month t = change of month t-1
    future = np.repeat(changes[-1], HORIZON)
    return test, future, {"rule": "next change = last change"}


def arima(changes: np.ndarray, n_train: int):
    best = None
    for p, q in itertools.product(range(3), range(3)):
        fit = ARIMA(changes[:n_train], order=(p, 0, q)).fit()
        if best is None or fit.aic < best.aic:
            best = fit
    # Same parameters, applied to the whole series: one-step-ahead predictions without refitting
    full = best.apply(changes)
    test = full.predict(start=n_train, end=len(changes) - 1)
    future = full.forecast(HORIZON)
    order = best.model.order
    return test, future, {"order": list(order), "aic": round(float(best.aic), 2)}


class LSTMNet(torch.nn.Module):
    def __init__(self, hidden_size, num_layers, dropout):
        super().__init__()
        self.lstm = torch.nn.LSTM(1, hidden_size, num_layers, batch_first=True)
        self.dropout = torch.nn.Dropout(dropout)
        self.out = torch.nn.Linear(hidden_size, 1)

    def forward(self, x):                           # x: (batch, window, 1)
        h, _ = self.lstm(x)
        return self.out(self.dropout(h[:, -1])).squeeze(-1)   # use the last time step


def windows(series: np.ndarray, targets: range):
    """Inputs = the WINDOW values before each target index."""
    X = np.stack([series[t - WINDOW:t] for t in targets])[..., None]
    y = series[list(targets)]
    return torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)


def lstm(changes: np.ndarray, n_train: int):
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    p = LSTM_PARAMS

    scaler = StandardScaler().fit(changes[:n_train, None])    # train months only: no information from the test set
    z = scaler.transform(changes[:, None]).ravel()

    n_fit = int(n_train * (1 - VALID_SHARE))
    X_fit, y_fit = windows(z, range(WINDOW, n_fit))
    X_val, y_val = windows(z, range(n_fit, n_train))
    X_test, _ = windows(z, range(n_train, len(z)))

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

    with torch.no_grad():
        test_z = model(X_test).numpy()
        # Future: feed each prediction back in as the newest input (recursive forecast)
        history, future_z = list(z[-WINDOW:]), []
        for _ in range(HORIZON):
            x = torch.tensor(history[-WINDOW:], dtype=torch.float32)[None, :, None]
            future_z.append(model(x).item())
            history.append(future_z[-1])
    inverse = lambda v: scaler.inverse_transform(np.asarray(v)[:, None]).ravel()  # noqa: E731
    return inverse(test_z), inverse(future_z), {**p, "best_epoch": best_epoch + 1}


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------
def main():
    engine = create_engine(DB_URL)
    df = load_index(engine)
    changes = df["change"].to_numpy()
    level = df["real_index"].to_numpy()
    n_train = int(len(df) * (1 - TEST_SHARE))
    test_period = df["period"].iloc[n_train:]
    actual = level[n_train:]
    previous = level[n_train - 1:-1]                 # true index of the month before each test month

    # Future nominal index: real forecast * CPI, with CPI growing at its average of the last 12 months
    monthly_inflation = (df["cpi_2023"].iloc[-1] / df["cpi_2023"].iloc[-13]) ** (1 / 12)
    future_period = pd.date_range(df["period"].iloc[-1] + pd.offsets.MonthBegin(), periods=HORIZON, freq="MS")
    future_cpi = df["cpi_2023"].iloc[-1] * monthly_inflation ** np.arange(1, HORIZON + 1)

    print(f"{len(df)} monthly changes: train {df['period'].iloc[0]:%Y-%m} .. {df['period'].iloc[n_train - 1]:%Y-%m} "
          f"({n_train}), test {test_period.iloc[0]:%Y-%m} .. {test_period.iloc[-1]:%Y-%m} ({len(test_period)})")

    results = {}
    with engine.begin() as c:
        c.execute(text("DELETE FROM trend_forecasts"))
    for name, fn in [("Naive", naive), ("Momentum", momentum), ("ARIMA", arima), ("LSTM", lstm)]:
        start = time.time()
        test_change, future_change, params = fn(changes, n_train)
        seconds = time.time() - start
        pred = previous * np.exp(test_change)
        future_real = level[-1] * np.exp(np.cumsum(future_change))
        m = metrics(actual, pred)
        results[name] = {"pred": pred, "future": future_real, **m}
        print(f"{name:8} RMSE {m['rmse']:6.2f}  MAE {m['mae']:6.2f}  MAPE {m['mape']:5.2f}%   {seconds:5.1f}s   {params}")

        rows = pd.concat([
            pd.DataFrame({"model_name": name, "period": test_period, "source": "test", "real_index": pred,
                          "kfe_2023": pred * df["cpi_2023"].iloc[n_train:] / 100, "actual_real": actual}),
            pd.DataFrame({"model_name": name, "period": future_period, "source": "future",
                          "real_index": future_real, "kfe_2023": future_real * future_cpi / 100}),
        ]).round({"real_index": 4, "kfe_2023": 4, "actual_real": 4})
        with engine.begin() as c:
            c.execute(text("INSERT INTO trend_metrics (model_name, test_start, test_end, rmse, mae, mape, "
                           "hyperparameters, train_seconds) VALUES (:n, :s, :e, :rmse, :mae, :mape, "
                           "CAST(:h AS JSONB), :t)"),
                      {"n": name, "s": test_period.iloc[0].date(), "e": test_period.iloc[-1].date(),
                       **{k: round(v, 4) for k, v in m.items()}, "h": json.dumps(params), "t": round(seconds, 2)})
            rows.to_sql("trend_forecasts", c, if_exists="append", index=False)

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
