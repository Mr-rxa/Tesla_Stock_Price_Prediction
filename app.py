import json
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from tensorflow import keras

from src.data import HORIZONS, WINDOW, add_features, load_prices

ROOT = Path(__file__).parent
st.set_page_config(page_title="Tesla price forecast", page_icon="📈", layout="wide")
meta = json.loads((ROOT / "models/meta.json").read_text())


@st.cache_resource
def get_model(name):
    return keras.models.load_model(ROOT / f"models/{name}.keras")


st.title("Tesla closing price forecast")
st.warning("Coursework demo, not investment advice. In testing, neither model beat "
           "the simple guess that the price will not change.")

names = ["LSTM", "SimpleRNN"]
name = st.sidebar.selectbox("Model", names, index=names.index(meta["chosen"]))
upload = st.sidebar.file_uploader("Your own CSV (optional, same columns as TSLA.csv)", type="csv")

try:
    df = load_prices(upload if upload else ROOT / "data/TSLA.csv")
    cols = ["High", "Low", "Close", "Volume"]
    df = df[cols].apply(pd.to_numeric, errors="coerce").ffill().dropna()
    if (df <= 0).any().any() or df.index.duplicated().any():
        raise ValueError("prices and volume must be positive and dates unique")
    f = add_features(df)
    if len(f) < WINDOW:
        raise ValueError(f"at least {WINDOW + 20} trading days are needed")
except (ValueError, KeyError, pd.errors.ParserError) as e:
    st.error(f"Could not use this file: {e}")
    st.stop()

first, last = f.index[WINDOW - 1].date(), f.index[-1].date()
picked = st.sidebar.date_input("Forecast from date", value=last, min_value=first, max_value=last,
                               key=f"date_{first}_{last}")
i = f.index.searchsorted(pd.Timestamp(picked), side="right") - 1

x = (f[meta["columns"]].iloc[i - WINDOW + 1:i + 1].to_numpy() - meta["x_mean"]) / meta["x_std"]
pred = get_model(name)(x[None].astype("float32"), training=False).numpy()[0]
pred = pred * meta["y_std"] + meta["y_mean"]
close_now = f.close.iloc[i]
band = np.array(meta["q"][name]) * f.vol20.iloc[i]
mid = close_now * np.exp(pred)
low, high = close_now * np.exp(pred - band), close_now * np.exp(pred + band)

st.subheader(f"Close on {f.index[i].date()}: ${close_now:,.2f}")
for k, (col, h) in enumerate(zip(st.columns(3), HORIZONS)):
    col.metric(f"{h} trading day{'s' if h > 1 else ''} ahead", f"${mid[k]:,.2f}",
               f"{100 * (mid[k] / close_now - 1):+.2f}%")
    col.caption(f"90% range: ${low[k]:,.0f} to ${high[k]:,.0f}")
    if i + h < len(f):
        col.caption(f"Actual: ${f.close.iloc[i + h]:,.2f}")

past = f.close.iloc[max(0, i - 90):i + 1]
ahead = f.close.iloc[i:i + max(HORIZONS) + 1]
x_past = np.arange(-len(past) + 1, 1)
fig, ax = plt.subplots(figsize=(10, 3.4))
ax.plot(x_past, past, label="history")
if len(ahead) > 1:
    ax.plot(np.arange(len(ahead)), ahead, "k--", label="actual")
ax.errorbar(HORIZONS, mid, yerr=[mid - low, high - mid], fmt="o", capsize=4, color="tab:orange",
            label=f"{name} forecast")
ax.set_xlabel("trading days from the selected date")
ax.set_ylabel("$")
ax.legend()
ax.grid(alpha=.3)
st.pyplot(fig)
plt.close(fig)

if not upload and str(f.index[i].date()) < meta["test_start"]:
    st.info(f"This date is before {meta['test_start']}, so it was used in training or validation.")

st.subheader("Test set results (March 2018 to January 2020)")
table = pd.read_csv(ROOT / "results/test_metrics.csv")
st.dataframe(table.round(2), hide_index=True, width="stretch")
st.caption("Prices in the bundled data are from before Tesla's 2020 and 2022 stock splits.")
