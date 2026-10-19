"""Çıktı dosyalarını üret: tahminlenen_talep.xlsx, arac_planlama.xlsx, toplam maliyet."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

OUTPUT_DIR = Path(__file__).resolve().parents[2] / "outputs"

# Kolon adları/sırası şartname örnek formatına (example_solution) birebir uyar;
# ek bilgi kolonları (mesafe, kapasite, doluluk) zorunluların ardına eklenir.
DEMAND_COLS = {
    "tarih": "Tarih",
    "cikis": "Çıkış TM",
    "varis": "Varış TM",
    "desi": "Tahmin Edilen Desi",
}
# (iç kolon -> çıktı kolonu). "Araç Tipi" türetilir (ör. "Kiralık Tır").
PLAN_COLS = {
    "tarih": "Tarih",
    "_arac_tipi": "Araç Tipi",
    "cikis": "Çıkış TM",
    "varis": "Varış TM",
    "tasinan_desi": "Atanan Desi",
    "maliyet": "Maliyet (TL)",
    "mesafe_km": "Mesafe (km)",
    "kapasite": "Araç Kapasitesi (desi)",
    "doluluk": "Doluluk Oranı",
    "sefer": "Sefer No",  # aynı Sefer No = tek araç (uğrama/multi-stop bacakları)
}


def export_forecast(forecast_df: pd.DataFrame, path: Path | None = None) -> Path:
    path = path or OUTPUT_DIR / "tahminlenen_talep.xlsx"
    path.parent.mkdir(parents=True, exist_ok=True)
    df = forecast_df.rename(columns=DEMAND_COLS)[list(DEMAND_COLS.values())]
    df.to_excel(path, index=False)
    return path


def export_plan(plan_df: pd.DataFrame, total_cost: float, path: Path | None = None,
                forecast_df: pd.DataFrame | None = None) -> Path:
    path = path or OUTPUT_DIR / "arac_planlama.xlsx"
    path.parent.mkdir(parents=True, exist_ok=True)
    src = plan_df.copy()
    src["_arac_tipi"] = src["tip"].astype(str) + " " + src["arac"].astype(str)
    plan = src.rename(columns=PLAN_COLS)[list(PLAN_COLS.values())]
    summary = _summary(plan_df, total_cost, forecast_df)
    with pd.ExcelWriter(path) as xl:
        plan.to_excel(xl, sheet_name="Araç Planı", index=False)
        summary.to_excel(xl, sheet_name="Özet", index=False)
    return path


def _summary(plan_df: pd.DataFrame, total_cost: float,
             forecast_df: pd.DataFrame | None = None) -> pd.DataFrame:
    kiralik = plan_df[plan_df.tip == "Kiralık"]
    spot = plan_df[plan_df.tip == "Spot"]
    rows = [
        ("Toplam Maliyet (TL)", round(total_cost, 2)),
        ("Kiralık Maliyet (TL)", round(kiralik.maliyet.sum(), 2)),
        ("Spot Maliyet (TL)", round(spot.maliyet.sum(), 2)),
        ("Toplam Araç Sevkiyatı", len(plan_df)),
        ("Kiralık Sevkiyat", len(kiralik)),
        ("Spot Sevkiyat", len(spot)),
        ("Taşınan Toplam Desi", round(plan_df.tasinan_desi.sum(), 2)),
        ("Ortalama Spot Doluluk", round(spot.doluluk.mean(), 4) if len(spot) else 0),
    ]
    if forecast_df is not None:
        unserved = round(forecast_df.desi.sum() - plan_df.tasinan_desi.sum(), 2)
        rows.append(("Karşılanmayan Desi (<%10 politika)", unserved))
    return pd.DataFrame(rows, columns=["Metrik", "Değer"])
