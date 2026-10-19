"""Talep tahmini — LightGBM global model (89 O->D serisi tek modelde).

Yaklaşım:
- Tüm hatlar için (hat × gün) tam ızgara; eksik günler 0 desi sayılır.
- Lag + rolling + takvim + hat özellikleri. Hedef log1p(desi).
- Tahmin recursive: her hedef gün tahmin edilip lag'lere geri beslenir.
- Backtest: son 7 gün hold-out, WAPE metriği.
"""
from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

from .data_loader import CompetitionData, FORECAST_DATES

LAGS = [1, 2, 3, 7, 14]
ROLLS = [7, 14, 28]

LGBM_PARAMS = dict(
    objective="regression_l1",
    n_estimators=400,
    learning_rate=0.05,
    num_leaves=31,
    min_child_samples=30,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    random_state=42,
    n_jobs=-1,
    verbose=-1,
)


def _full_grid(demand: pd.DataFrame, last_date: date, train_cutoff: date) -> pd.DataFrame:
    """Hat × gün tam ızgara. train_cutoff'a kadar gerçek (0-fill), sonrası NaN (tahmin edilecek)."""
    pairs = demand[["cikis", "varis"]].drop_duplicates()
    start = demand["tarih"].min()
    dates = pd.date_range(start, last_date, freq="D").date
    grid = (
        pairs.assign(key=1)
        .merge(pd.DataFrame({"tarih": dates, "key": 1}), on="key")
        .drop(columns="key")
    )
    known = demand[demand["tarih"] <= train_cutoff]
    grid = grid.merge(known, on=["cikis", "varis", "tarih"], how="left")
    # train_cutoff'a kadar eksik gün = 0; sonrası tahmin için NaN bırak
    pre = grid["tarih"] <= train_cutoff
    grid.loc[pre, "desi"] = grid.loc[pre, "desi"].fillna(0.0)
    return grid.sort_values(["cikis", "varis", "tarih"]).reset_index(drop=True)


def _add_features(grid: pd.DataFrame, pair_mean: pd.Series) -> pd.DataFrame:
    df = grid.copy()
    g = df.groupby(["cikis", "varis"], observed=True)["desi"]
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
    df["pair_mean"] = list(zip(df.cikis, df.varis))
    df["pair_mean"] = df["pair_mean"].map(pair_mean).astype(float)
    df["cikis"] = df["cikis"].astype("category")
    df["varis"] = df["varis"].astype("category")
    return df


FEATURES = (
    [f"lag_{l}" for l in LAGS]
    + [f"rmean_{w}" for w in ROLLS]
    + [f"rstd_{w}" for w in ROLLS]
    + ["dow", "day", "is_weekend", "pair_mean", "cikis", "varis"]
)
CAT_FEATURES = ["cikis", "varis"]


def _fit(train: pd.DataFrame) -> LGBMRegressor:
    model = LGBMRegressor(**LGBM_PARAMS)
    model.fit(
        train[FEATURES],
        np.log1p(train["desi"].clip(lower=0)),
        categorical_feature=CAT_FEATURES,
    )
    return model


def forecast(
    data: CompetitionData,
    target_dates: list[date] | None = None,
    train_cutoff: date | None = None,
) -> pd.DataFrame:
    """target_dates'i recursive tahmin et. Dönüş: [cikis, varis, tarih, desi(tahmin)]."""
    target_dates = sorted(target_dates or FORECAST_DATES)
    if train_cutoff is None:
        train_cutoff = target_dates[0] - timedelta(days=1)

    pair_mean = (
        data.demand[data.demand.tarih <= train_cutoff]
        .groupby(["cikis", "varis"])["desi"].mean()
    )
    # tahmin penceresinde hat geçmiş p99 üst sınır (aşırı tahmini kırp)
    p99 = (
        data.demand[data.demand.tarih <= train_cutoff]
        .groupby(["cikis", "varis"])["desi"].quantile(0.99)
    )

    grid = _full_grid(data.demand, last_date=target_dates[-1], train_cutoff=train_cutoff)
    train = _add_features(grid[grid.tarih <= train_cutoff], pair_mean).dropna(subset=["lag_14"])
    model = _fit(train)

    for d in target_dates:
        feat = _add_features(grid, pair_mean)
        rows = feat[feat.tarih == d]
        pred = np.expm1(model.predict(rows[FEATURES]))
        cap = [p99.get((c, v), np.inf) for c, v in zip(rows.cikis.astype(str), rows.varis.astype(str))]
        pred = np.clip(pred, 0, np.array(cap) * 1.5)
        grid.loc[rows.index, "desi"] = pred

    out = grid[grid.tarih.isin(target_dates)][["cikis", "varis", "tarih", "desi"]].copy()
    out["desi"] = out["desi"].round(2)
    return out.reset_index(drop=True)


def backtest(data: CompetitionData, horizon: int = 7) -> dict:
    """Son `horizon` günü hold-out yap, recursive tahminle, WAPE/MAE raporla."""
    last = data.demand.tarih.max()
    val_dates = [last - timedelta(days=horizon - 1 - i) for i in range(horizon)]
    cutoff = val_dates[0] - timedelta(days=1)
    pred = forecast(data, target_dates=val_dates, train_cutoff=cutoff)
    actual = data.demand[data.demand.tarih.isin(val_dates)]
    m = pred.merge(actual, on=["cikis", "varis", "tarih"], how="left",
                   suffixes=("_pred", "_act"))
    m["desi_act"] = m["desi_act"].fillna(0.0)
    wape = m["desi_pred"].sub(m["desi_act"]).abs().sum() / max(m["desi_act"].sum(), 1)
    mae = m["desi_pred"].sub(m["desi_act"]).abs().mean()
    return {
        "horizon": horizon,
        "val_dates": [str(d) for d in val_dates],
        "WAPE": round(float(wape), 4),
        "MAE": round(float(mae), 2),
        "n": len(m),
    }
