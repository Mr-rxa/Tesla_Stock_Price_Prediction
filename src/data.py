"""Data loading, features, windowing and metrics."""
import numpy as np
import pandas as pd

HORIZONS = (1, 5, 10)          # trading days ahead
WINDOW = 30                    # past trading days the model sees
FEATURE_SETS = {"returns": ["ret"], "multi": ["ret", "range", "vol_chg", "ma_gap"]}


def load_prices(path):
    return pd.read_csv(path, parse_dates=["Date"]).sort_values("Date").set_index("Date")


def add_features(df):
    """Every column uses information up to and including that day only."""
    f = pd.DataFrame(index=df.index)
    f["close"] = df["Close"]
    f["ret"] = np.log(df["Close"]).diff()
    f["range"] = (df["High"] - df["Low"]) / df["Close"]
    f["vol_chg"] = np.log(df["Volume"]).diff()
    f["ma_gap"] = df["Close"] / df["Close"].rolling(20).mean() - 1
    f["vol20"] = f["ret"].rolling(20).std()
    return f.dropna()


def make_targets(close):
    """Log change from day t to t+h. NaN where the future is not known."""
    lc = np.log(close)
    return np.column_stack([(lc.shift(-h) - lc).to_numpy() for h in HORIZONS])


def make_windows(values, origins, window=WINDOW):
    return np.stack([values[i - window + 1:i + 1] for i in origins]).astype("float32")


def price_metrics(close_now, true_ret, pred_ret):
    actual, pred = close_now * np.exp(true_ret), close_now * np.exp(pred_ret)
    err = actual - pred
    return {"MSE": np.mean(err ** 2), "RMSE": np.sqrt(np.mean(err ** 2)),
            "MAE": np.mean(np.abs(err)),
            "R2": 1 - np.sum(err ** 2) / np.sum((actual - actual.mean()) ** 2),
            "Direction_%": 100 * np.mean((pred_ret > 0) == (true_ret > 0))}


def skill_ci(close_now, true_ret, pred_ret, block=10, n_boot=2000, seed=42):
    """MAE improvement over persistence (%), with a 95% block-bootstrap interval."""
    actual = close_now * np.exp(true_ret)
    e_model = np.abs(actual - close_now * np.exp(pred_ret))
    e_naive = np.abs(actual - close_now)
    rng, n = np.random.default_rng(seed), len(actual)
    boots = []
    for _ in range(n_boot):
        starts = rng.integers(0, n - block + 1, size=n // block + 1)
        idx = (starts[:, None] + np.arange(block)).ravel()[:n]
        boots.append(100 * (1 - e_model[idx].mean() / e_naive[idx].mean()))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return 100 * (1 - e_model.mean() / e_naive.mean()), lo, hi
