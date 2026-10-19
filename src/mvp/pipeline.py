"""Uçtan uca MVP pipeline: veri -> tahmin -> optimizasyon -> çıktılar."""
from __future__ import annotations

import time

from .data_loader import load_all
from .export import export_forecast, export_plan
from .forecast import backtest, forecast
from .optimize import optimize_plan


def run() -> dict:
    t0 = time.time()
    data = load_all()
    print(f"[1/4] Veri yüklendi: {len(data.tms)} TM, {len(data.demand)} talep satırı")

    bt = backtest(data)
    print(f"[2/4] Backtest (son {bt['horizon']} gün): WAPE={bt['WAPE']}  MAE={bt['MAE']}")

    fc = forecast(data)
    print(f"[3/4] Tahmin üretildi: {len(fc)} satır (11-17 Mayıs), toplam {fc.desi.sum():,.0f} desi")

    plan, total = optimize_plan(data, fc)
    print(f"[4/4] Plan: {len(plan)} sevkiyat | Toplam maliyet: {total:,.2f} TL")

    p1 = export_forecast(fc)
    p2 = export_plan(plan, total, forecast_df=fc)
    print(f"Çıktılar: {p1.name}, {p2.name}  (süre {time.time()-t0:.1f}s)")

    return {"backtest": bt, "total_cost": total, "n_forecast": len(fc), "n_plan": len(plan)}


if __name__ == "__main__":
    run()
