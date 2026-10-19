"""Gelişmiş aşama doğrulama — kısıtları ve maliyeti plandan bağımsız yeniden hesaplar.

Hard kısıtlar (ihlal = diskalifikasyon): elleçleme kapasitesi, tır kapasitesi, araç desi
kapasitesi, kiralık kuralları (sadece kendi hattı, tek bacak, her gün zorunlu çıkış).
"""
from __future__ import annotations

from collections import defaultdict

import pandas as pd

from .data import AdvData, HANDLING_MIN_PER_DESI
from .model import build_leg, release_dt, sla_penalty
from .plan import Plan


def validate(data: AdvData, plan: Plan, demand: pd.DataFrame) -> dict:
    errors: list[str] = []
    warns: list[str] = []

    # 1) araç desi kapasitesi
    for l in plan.legs:
        cap = data.vehicles[l.arac].capacity
        if l.load > cap + 1e-3:
            errors.append(f"Kapasite aşımı {l.vehicle_id} {l.arac}: {l.load:.0f}>{cap:.0f}")

    # 2) elleçleme kapasitesi (TM, gün) — elleçleme desi bazında (uğrama ara durakta çıkış=0)
    H = defaultdict(float)
    for l in plan.legs:
        H[(l.o, l.dep.date())] += l.cikis_ell_min / HANDLING_MIN_PER_DESI
        H[(l.d, l.arr.date())] += l.varis_ell_min / HANDLING_MIN_PER_DESI
    for (tm, day), used in H.items():
        if used > data.handling_cap[tm] + 1e-3:
            errors.append(f"Elleçleme aşımı {tm} {day}: {used:.0f}>{data.handling_cap[tm]:.0f}")

    # 3) tır kapasitesi (TM, gün) — sadece Tır tipi
    T = defaultdict(int)
    for l in plan.legs:
        if l.arac == "Tır":
            T[(l.o, l.dep.date())] += 1
            T[(l.d, l.arr.date())] += 1
    for (tm, day), cnt in T.items():
        if cnt > data.tir_cap.get(tm, 0):
            errors.append(f"Tır aşımı {tm} {day}: {cnt}>{data.tir_cap.get(tm,0)}")

    # 4) kiralık kuralları
    rental_lanes = {(r.cikis, r.varis, r.arac) for r in data.rentals.itertuples(index=False)}
    days = sorted({r.tarih for r in demand.itertuples(index=False)})
    kir_count = defaultdict(int)  # (o,d,arac,day) -> adet
    for l in plan.legs:
        if not l.kiralik:
            continue
        if (l.o, l.d, l.arac) not in rental_lanes:
            errors.append(f"Kiralık geçersiz hat {l.vehicle_id}: {l.o}->{l.d} {l.arac}")
        kir_count[(l.o, l.d, l.arac, l.dep.date())] += 1
    for r in data.rentals.itertuples(index=False):
        for day in days:
            got = kir_count.get((r.cikis, r.varis, r.arac, day), 0)
            if got < r.adet:
                errors.append(f"Kiralık eksik çıkış {r.cikis}->{r.varis} {r.arac} {day}: {got}<{r.adet}")

    # 5) maliyet yeniden hesap (op) ve SLA
    op = 0.0
    for l in plan.legs:
        veh = data.vehicles[l.arac]
        usage_h = l.cikis_ell_min / 60 + l.wait_h + l.travel_h + l.varis_ell_min / 60
        op += veh.hourly(l.kiralik) * usage_h + data.km(l.o, l.d) * veh.per_km(l.kiralik)
    sla = 0.0
    for orig_id, pl in plan.pieces_of.items():
        dl = plan.deadline[orig_id]
        for piece, leg in pl:
            sla += sla_penalty(piece.desi, dl, leg.arr)

    # 6) talep muhasebesi: taşınan + ertelenen = toplam
    total_demand = float(demand["desi"].sum())
    moved = sum(p.desi for l in plan.legs for p in l.dropped)  # her parça indiği yerde 1 kez
    if abs(moved + plan.deferred_desi - total_demand) > max(1.0, total_demand * 1e-4):
        warns.append(f"Talep muhasebesi: taşınan {moved:.0f}+ertelenen {plan.deferred_desi:.0f} "
                     f"≠ toplam {total_demand:.0f}")
    if plan.deferred_desi > 1e-6:
        warns.append(f"Ertelenen (kapasite) desi: {plan.deferred_desi:.0f}")

    return {
        "ok": len(errors) == 0,
        "errors": errors,
        "warnings": warns,
        "op_cost": round(op, 2),
        "sla_cost": round(sla, 2),
        "total_cost": round(op + sla, 2),
        "op_cost_matches_plan": abs(op - plan.op_cost) < 1.0,
        "legs": len(plan.legs),
        "moved_desi": round(moved, 1),
        "total_demand": round(total_demand, 1),
    }
