from pathlib import Path
import numpy as np
import pandas as pd

data_path = "/Users/arina/Desktop/lab_rnn_gru_lstm/source/Steel_industry_data.csv"
MEAS = ["usage_kwh", "lagging_current_reactive.power_kvarh", "leading_current_reactive_power_kvarh",
        "co2(tco2)", "lagging_current_power_factor", "leading_current_power_factor"]
NUM = MEAS + ["nsm"]
CAT = ["weekstatus", "day_of_week", "load_type"]


def load(path=data_path):
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip().str.lower()
    df["date"] = pd.to_datetime(df["date"], format="%d/%m/%Y %H:%M")
    df.loc[df["date"].dt.strftime("%H:%M") == "00:00", "date"] += pd.Timedelta(days=1)
    df = df.sort_values("date").reset_index(drop=True)
    assert not df[["date"] + NUM + CAT].isna().any().any(), "есть пропуски"
    assert (df["date"].diff()[1:] == pd.Timedelta(minutes=15)).all(), "шаг не 15 минут"
    return df


def prepare(window=8, train_frac=0.56, val_frac=0.14, path=data_path):
    df = load(path)
    n = len(df) - window                                   # число окон
    tr_end, va_end = int(n * train_frac), int(n * (train_frac + val_frac))
    fit = slice(0, window + tr_end)                        # строки, которые видит train

    num = df[NUM].astype(float)
    q1, q3 = num[MEAS].iloc[fit].quantile([0.25, 0.75]).to_numpy()
    iqr = q3 - q1
    num[MEAS] = num[MEAS].clip(np.where(iqr > 0, q1 - 1.5 * iqr, -np.inf),
                               np.where(iqr > 0, q3 + 1.5 * iqr, np.inf), axis=1)
    num = (num - num.iloc[fit].mean()) / num.iloc[fit].std(ddof=0).replace(0, 1)

    # one-hot с колонками из train
    train_cols = pd.get_dummies(df[CAT].iloc[fit]).columns
    cat = pd.get_dummies(df[CAT], dtype=float).reindex(columns=train_cols, fill_value=0)

    feats = np.hstack([num.to_numpy(), cat.to_numpy()])
    x = feats[np.arange(n)[:, None] + np.arange(window)]  # (N, T, D)
    y = df["usage_kwh"].to_numpy(float)[window:]          # расход на следующем шаге, без обрезки
    mu, sd = y[:tr_end].mean(), y[:tr_end].std()
    y_scaled = (y - mu) / sd

    parts = {"train": slice(0, tr_end), "val": slice(tr_end, va_end), "test": slice(va_end, n)}
    out = {k: (x[s], y_scaled[s], y[s]) for k, s in parts.items()}
    out["scaler"] = (mu, sd)
    out["dates_test"] = df["date"].to_numpy()[window:][parts["test"]]
    print(f"[data] X {x.shape}, train/val/test = {tr_end}/{va_end - tr_end}/{n - va_end}")
    return out
