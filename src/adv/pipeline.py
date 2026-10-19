"""Gelişmiş aşama uçtan uca pipeline: veri → tahmin → plan → çıktı → doğrulama.

Çalıştırma:  uv run python -m src.adv.pipeline
"""
from __future__ import annotations

import time

import pandas as pd

from .data import load_all
from .export import write_forecast, write_plan
from .forecast import forecast
from .plan import build_plan
from .validate import validate


def assign_ids(f: pd.DataFrame) -> pd.DataFrame:
    """Tahmin satırlarına stabil Talep ID ata (D00001…)."""
    f = f.sort_values(["tarih", "saat", "cikis", "varis"]).reset_index(drop=True)
    f["talep_id"] = [f"D{i + 1:05d}" for i in range(len(f))]
    return f


def run(write: bool = True) -> dict:
    t0 = time.perf_counter()
    data = load_all()

    f = assign_ids(forecast(data))
    demand = f[f.desi > 0].copy()
    plan = build_plan(data, demand)

    res = validate(data, plan, demand)
    res["runtime_s"] = round(time.perf_counter() - t0, 1)

    if write:
        fp = write_forecast(f)          # tüm satırlar (0 dahil) — şartname gereği
        pp = write_plan(plan)
        res["forecast_file"] = str(fp)
        res["plan_file"] = str(pp)
    return res


if __name__ == "__main__":
    r = run()
    print(f"Runtime: {r['runtime_s']}s | legs: {r['legs']}")
    print(f"Maliyet — op: {r['op_cost']:,.0f} | SLA: {r['sla_cost']:,.0f} | TOPLAM: {r['total_cost']:,.0f} TL")
    print(f"Doğrulama: {'GEÇTI' if r['ok'] else 'HATA'}  (op eşleşme: {r['op_cost_matches_plan']})")
    for e in r["errors"][:10]:
        print("  ERR:", e)
    for w in r["warnings"][:10]:
        print("  WARN:", w)
    if r.get("plan_file"):
        print("Yazıldı:", r["forecast_file"], "|", r["plan_file"])
