"""Next-day GBP/USD forecasting: 4 neural networks against a naive baseline.

Each model sees the last 30 daily opening prices and predicts the next one. Data is split in time order
(70% train, 15% validation, 15% test), the scaler is fitted on the training data only, and every model
is trained with 3 random seeds so the scores are not down to one lucky run.

Usage:  python src/forecast.py
"""
import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras import Input, Sequential
from tensorflow.keras.layers import GRU, LSTM, Dense, Dropout, Flatten
from tensorflow.keras.optimizers import Adam

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
SEQ = 30
SEEDS = [1, 2, 3]

# ---- Data -------------------------------------------------------------------------------------
df = pd.read_csv(os.path.join(ROOT, "data", "gbpusd_daily_open.csv"))
df["Date"] = pd.to_datetime(df["Time"], unit="s")
df = df.sort_values("Date").reset_index(drop=True)[["Date", "Open"]]
print(f"{len(df):,} daily prices, {df.Date.min():%d %b %Y} to {df.Date.max():%d %b %Y}, "
      f"range {df.Open.min():.4f} to {df.Open.max():.4f}")

n_train, n_val = int(len(df) * 0.70), int(len(df) * 0.15)
train, val, test = df[:n_train], df[n_train:n_train + n_val], df[n_train + n_val:]
print(f"Train {len(train)} days to {train.Date.max():%d %b %Y}, validation {len(val)}, "
      f"test {len(test)} days from {test.Date.min():%d %b %Y}")

# Fit the scaler on training data only, so nothing about the test period leaks into training
scaler = MinMaxScaler().fit(train[["Open"]])
scale = lambda part: scaler.transform(part[["Open"]]).ravel()


def windows(values):
    X = np.array([values[i:i + SEQ] for i in range(len(values) - SEQ)])
    y = np.array([values[i + SEQ] for i in range(len(values) - SEQ)])
    return X.reshape(-1, SEQ, 1), y


X_train, y_train = windows(scale(train))
X_val, y_val = windows(scale(val))
X_test, y_test = windows(scale(test))
actual = test["Open"].values[SEQ:]
test_dates = test["Date"].values[SEQ:]


# ---- Models (same layers as the coursework; Deep Regression now flattens first) ---------------
def feedforward():
    return [Flatten(), Dense(64, activation="relu"), Dense(32, activation="relu"), Dense(1)]


def lstm():
    return [LSTM(50, return_sequences=True), LSTM(50), Dense(1)]


def gru():
    return [GRU(50, return_sequences=True), GRU(50), Dense(1)]


def deep_regression():
    # The original applied Dense layers to every time step and returned 30 outputs per window.
    # Flattening first gives one next-day forecast, which is what the metric compares.
    return [Flatten(), Dense(128, activation="relu"), Dropout(0.2), Dense(64, activation="relu"), Dense(1)]


MODELS = {"Feedforward NN": feedforward, "LSTM": lstm, "GRU": gru, "Deep Regression": deep_regression}


def score(pred):
    return (mean_absolute_error(actual, pred), np.sqrt(mean_squared_error(actual, pred)), r2_score(actual, pred))


rows, preds = [], {}
# Naive baseline: tomorrow's open equals today's open
naive = test["Open"].values[SEQ - 1:-1]
mae, rmse, r2 = score(naive)
rows.append({"model": "Naive (tomorrow = today)", "mae": mae, "rmse": rmse, "r2": r2,
             "mae_sd": 0.0})
preds["Naive (tomorrow = today)"] = naive

for name, layers in MODELS.items():
    runs = []
    for seed in SEEDS:
        tf.keras.utils.set_random_seed(seed)
        model = Sequential([Input((SEQ, 1))] + layers())
        model.compile(optimizer=Adam(learning_rate=0.001), loss="mse")
        model.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=20, batch_size=16, verbose=0)
        p = scaler.inverse_transform(model.predict(X_test, verbose=0).reshape(-1, 1)).ravel()
        runs.append((score(p), p))
    m = np.array([r[0] for r in runs])
    rows.append({"model": name, "mae": m[:, 0].mean(), "rmse": m[:, 1].mean(), "r2": m[:, 2].mean(),
                 "mae_sd": m[:, 0].std()})
    preds[name] = np.mean([r[1] for r in runs], axis=0)
    print(f"{name:16} MAE {m[:, 0].mean():.4f} (+/- {m[:, 0].std():.4f})  RMSE {m[:, 1].mean():.4f}  "
          f"R2 {m[:, 2].mean():.3f}")

res = pd.DataFrame(rows).sort_values("mae").reset_index(drop=True)
res["mae_pips"] = res["mae"] * 10000
print("\nTest set results (mean of 3 seeds), sorted by MAE\n",
      res[["model", "mae", "mae_pips", "rmse", "r2"]].round(4).to_string(index=False))
res.round(5).to_csv(os.path.join(ROOT, "results.csv"), index=False)

# ---- Charts -----------------------------------------------------------------------------------
img = os.path.join(ROOT, "images")
plt.figure(figsize=(10, 4.5))
plt.plot(df.Date, df.Open, color="#9aa5b1", lw=1)
for part, c, label in [(train, "#2a6f97", "Train"), (val, "#e9a23b", "Validation"), (test, "#c0392b", "Test")]:
    plt.plot(part.Date, part.Open, color=c, lw=1.2, label=label)
plt.title("GBP/USD daily open and time-ordered split"); plt.ylabel("USD per GBP"); plt.legend()
plt.tight_layout(); plt.savefig(os.path.join(img, "price-and-split.png"), dpi=150); plt.close()

plt.figure(figsize=(10, 4.5))
plt.plot(test_dates, actual, color="black", lw=1.6, label="Actual")
for name, c in [("LSTM", "#2a6f97"), ("GRU", "#468faf"), ("Naive (tomorrow = today)", "#c0392b")]:
    plt.plot(test_dates, preds[name], lw=1, color=c, label=name)
plt.title("Test period: next-day forecasts against actual"); plt.ylabel("USD per GBP"); plt.legend()
plt.tight_layout(); plt.savefig(os.path.join(img, "test-forecasts.png"), dpi=150); plt.close()

plt.figure(figsize=(8, 4))
r = res.iloc[::-1]
plt.barh(r.model, r.mae_pips, color=["#c0392b" if "Naive" in m else "#2a6f97" for m in r.model])
plt.xlabel("Mean absolute error on the test set (pips)"); plt.title("Next-day forecast error by model")
plt.tight_layout(); plt.savefig(os.path.join(img, "error-by-model.png"), dpi=150); plt.close()
print("Charts written to images/")
