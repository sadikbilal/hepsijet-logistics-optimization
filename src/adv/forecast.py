"""Gelişmiş aşama talep tahmini — LightGBM global model.

Seri anahtarı artık (cikis, varis, saat) — her O-D için 09:00 ve 17:00 ayrı serilerdir.
Hedef pencere: 29 Haziran – 5 Temmuz 2026 (7 gün × 2 saat).
Sadece geçmişte görülen (cikis, varis, saat) serileri tahminlenir (şartname QA).
"""
from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

from .data import AdvData

FORECAST_START = date(2026, 6, 29)
FORECAST_DAYS = 7
FORECAST_DATES = [FORECAST_START + timedelta(days=i) for i in range(FORECAST_DAYS)]

LAGS = [1, 2, 3, 7, 14]
ROLLS = [7, 14, 28]

# 2026 Oca–Tem resmî/dinî tatiller (arife dahil) — hedef pencerede (29.06–05.07) tatil yok;
# özellik, eğitimdeki anomali günlerin haftagünü desenini kirletmesini önler.
HOLIDAYS_2026 = {
    date(2026, 1, 1),
    date(2026, 3, 19), date(2026, 3, 20), date(2026, 3, 21), date(2026, 3, 22),  # Ramazan B.
    date(2026, 4, 23), date(2026, 5, 1), date(2026, 5, 19),
    date(2026, 5, 26), date(2026, 5, 27), date(2026, 5, 28), date(2026, 5, 29),
    date(2026, 5, 30),                                                            # Kurban B.
}

LGBM_PARAMS = dict(
    objective="regression_l1", n_estimators=500, learning_rate=0.05, num_leaves=63,
    min_child_samples=30, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
    random_state=42, n_jobs=-1, verbose=-1,
)

FEATURES = (
    [f"lag_{l}" for l in LAGS]
    + [f"rmean_{w}" for w in ROLLS]
    + [f"rstd_{w}" for w in ROLLS]
    + ["dow", "day", "is_weekend", "saat", "pair_mean", "cikis", "varis",
       "is_holiday", "near_holiday"]
)
CAT_FEATURES = ["cikis", "varis"]


def _full_grid(hist: pd.DataFrame, last_date: date, cutoff: date) -> pd.DataFrame:
    keys = hist[["cikis", "varis", "saat"]].drop_duplicates()
    dates = pd.date_range(hist["tarih"].min(), last_date, freq="D").date
    grid = (
        keys.assign(k=1)
        .merge(pd.DataFrame({"tarih": dates, "k": 1}), on="k").drop(columns="k")
        .merge(hist, on=["cikis", "varis", "saat", "tarih"], how="left")
    )
    pre = grid["tarih"] <= cutoff
    grid.loc[pre, "desi"] = grid.loc[pre, "desi"].fillna(0.0)
    return grid.sort_values(["cikis", "varis", "saat", "tarih"]).reset_index(drop=True)


def _add_features(grid: pd.DataFrame, pair_mean: pd.Series) -> pd.DataFrame:
    df = grid.copy()
    g = df.groupby(["cikis", "varis", "saat"], observed=True)["desi"]
    for l in LAGS:
        df[f"lag_{l}"] = g.shift(l)
    base = g.shift(1)
    for w in ROLLS:
        df[f"rmean_{w}"] = base.rolling(w, min_periods=1).mean()
        df[f"rstd_{w}"] = base.rolling(w, min_periods=2).std()
    ts = pd.to_datetime(df["tarih"])
    df["dow"] = ts.dt.weekday
    df["day"] = ts.dt.day
    df["is_weekend"] = (df["dow"] >= 5).astype(int)
    dts = ts.dt.date
    df["is_holiday"] = dts.isin(HOLIDAYS_2026).astype(int)
    near = {h + timedelta(days=k) for h in HOLIDAYS_2026 for k in (-1, 1)} - HOLIDAYS_2026
    df["near_holiday"] = dts.isin(near).astype(int)
    key = list(zip(df.cikis, df.varis, df.saat))
    df["pair_mean"] = pd.Series(key, index=df.index).map(pair_mean).astype(float)
    df["cikis"] = df["cikis"].astype("category")
    df["varis"] = df["varis"].astype("category")
    return df


def forecast(data: AdvData, target_dates: list[date] | None = None,
             train_cutoff: date | None = None) -> pd.DataFrame:
    """Dönüş: [cikis, varis, saat, tarih, desi] — target_dates için recursive tahmin."""
    target_dates = sorted(target_dates or FORECAST_DATES)
    cutoff = train_cutoff or (target_dates[0] - timedelta(days=1))
    hist = data.history[data.history.tarih <= max(cutoff, data.history.tarih.max())]

    pair_mean = hist[hist.tarih <= cutoff].groupby(["cikis", "varis", "saat"])["desi"].mean()
    p99 = hist[hist.tarih <= cutoff].groupby(["cikis", "varis", "saat"])["desi"].quantile(0.99)

    grid = _full_grid(hist, target_dates[-1], cutoff)
    train = _add_features(grid[grid.tarih <= cutoff], pair_mean).dropna(subset=["lag_14"])
    model = LGBMRegressor(**LGBM_PARAMS)
    model.fit(train[FEATURES], np.log1p(train["desi"].clip(lower=0)),
              categorical_feature=CAT_FEATURES)

    for d in target_dates:
        feat = _add_features(grid, pair_mean)
        rows = feat[feat.tarih == d]
        pred = np.expm1(model.predict(rows[FEATURES]))
        cap = [p99.get((c, v, s), np.inf)
               for c, v, s in zip(rows.cikis.astype(str), rows.varis.astype(str), rows.saat)]
        grid.loc[rows.index, "desi"] = np.clip(pred, 0, np.array(cap) * 1.5)

    out = grid[grid.tarih.isin(target_dates)][["cikis", "varis", "saat", "tarih", "desi"]].copy()
    out["desi"] = out["desi"].round(2)
    return out.sort_values(["tarih", "saat", "cikis", "varis"]).reset_index(drop=True)


def backtest(data: AdvData, horizon: int = 7) -> dict:
    last = data.history.tarih.max()
    val_dates = [last - timedelta(days=horizon - 1 - i) for i in range(horizon)]
    cutoff = val_dates[0] - timedelta(days=1)
    pred = forecast(data, val_dates, cutoff)
    act = data.history[data.history.tarih.isin(val_dates)]
    m = pred.merge(act, on=["cikis", "varis", "saat", "tarih"], how="left",
                   suffixes=("_pred", "_act"))
    m["desi_act"] = m["desi_act"].fillna(0.0)
    wape = m["desi_pred"].sub(m["desi_act"]).abs().sum() / max(m["desi_act"].sum(), 1)
    return {"horizon": horizon, "WAPE": round(float(wape), 4),
            "MAE": round(float(m["desi_pred"].sub(m["desi_act"]).abs().mean()), 2), "n": len(m)}
