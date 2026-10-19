"""Atama optimizasyonu — her (hat, gün) bağımsız.

Kurallar (Dataset A / MVP):
- Kiralık araçlar zorunlu ve önceliklidir; tanımlı rota/tip/sayıda mutlaka plana girer,
  maliyeti kullanılsa da kullanılmasa da sayılır.
- Kalan talep spot araçlarla karşılanır; her spot araç >= %10 dolu olmalıdır.
- Spot havuzu sınırsız; konsolidasyon yok (direkt atama).
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import pandas as pd
from ortools.sat.python import cp_model

from .costing import rental_cost, spot_cost
from .data_loader import MIN_SPOT_FILL, CompetitionData, Vehicle


@dataclass
class Assignment:
    tarih: date
    cikis: str
    varis: str
    arac: str
    tip: str          # "Kiralık" | "Spot"
    mesafe_km: float
    kapasite: float
    tasinan_desi: float
    doluluk: float    # 0..1
    maliyet: float
    sefer: str = ""   # araç-sefer kimliği; uğrama (multi-stop) bacakları aynı sefer'i paylaşır


def _choose_spot(R: float, dist_km: float, vehicles: dict[str, Vehicle]) -> dict[str, int]:
    """R desi'yi en düşük spot maliyetiyle karşılayan araç tipi adetlerini seç (CP-SAT).

    Kısıtlar: toplam kapasite >= R ve toplam kapasite <= R/%10 (her araç >=%10 dolabilsin).
    """
    if R <= 0:
        return {}
    names = list(vehicles)
    caps = [int(vehicles[n].capacity) for n in names]
    costs = [round(spot_cost(vehicles[n], dist_km)) for n in names]
    min_cap = min(caps)

    # Politika: kurala sıkı uyum. R, en küçük aracın %10'unu (560 desi) dahi dolduramıyorsa
    # spot araç EKLENMEZ (<%10 spot yasak). Bu talep bu gün karşılanmadan bırakılır.
    if R < MIN_SPOT_FILL * min_cap:
        return {}

    m = cp_model.CpModel()
    n = [m.new_int_var(0, int(R // min_cap) + 2, f"n_{i}") for i in range(len(names))]
    total_cap = sum(n[i] * caps[i] for i in range(len(names)))
    m.add(total_cap >= int(round(R)))
    # toplam kapasite <= R / %10  (ortalama doluluk >= %10 garanti; dağıtımla her araç >=%10)
    m.add(total_cap * int(round(MIN_SPOT_FILL * 100)) <= int(round(R)) * 100)
    m.minimize(sum(n[i] * costs[i] for i in range(len(names))))

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = 2.0
    status = solver.solve(m)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        # nadir infeasible (R >= %10 eşiği): en küçük araçla kapasiteyi tamamla (>=%10 garanti)
        import math
        return {names[caps.index(min_cap)]: math.ceil(R / min_cap)}
    return {names[i]: int(solver.value(n[i])) for i in range(len(names)) if solver.value(n[i]) > 0}


def _distribute(caps: list[float], total: float, min_fill: float) -> list[float]:
    """`total` yükü araçlara dağıt; mümkünse her araç >= min_fill*kapasite."""
    loads = [0.0] * len(caps)
    rem = total
    base = [min_fill * c for c in caps]
    if sum(base) <= total:  # her araca %10 taban ver, kalanı doldur
        loads = base[:]
        rem = total - sum(base)
        for i in sorted(range(len(caps)), key=lambda i: -caps[i]):
            add = min(caps[i] - loads[i], rem)
            loads[i] += add
            rem -= add
    else:  # taban karşılanamıyor (edge): kapasiteye göre orantısal
        for i in range(len(caps)):
            loads[i] = min(caps[i], total * caps[i] / sum(caps))
    return loads


def solve_route_day(
    tarih: date, cikis: str, varis: str, demand: float,
    dist_km: float, rentals: list[tuple[str, int]], vehicles: dict[str, Vehicle],
) -> tuple[list[Assignment], float]:
    """Bir hat-gün için atamaları ve toplam maliyeti üret."""
    rows: list[Assignment] = []

    # 1) Kiralıklar (zorunlu). Bireysel araçlara aç.
    rental_units: list[Vehicle] = []
    for tip, adet in rentals:
        rental_units += [vehicles[tip]] * adet
    rental_cap = sum(v.capacity for v in rental_units)

    # 2) Kalan talep -> spot karışımı
    R = max(0.0, demand - rental_cap)
    spot_counts = _choose_spot(R, dist_km, vehicles)
    spot_units: list[Vehicle] = []
    for tip, adet in spot_counts.items():
        spot_units += [vehicles[tip]] * adet

    # 3) Yük dağıtımı (raporlama için doluluk). Önce kiralıkları doldur, sonra spot.
    rental_units.sort(key=lambda v: -v.capacity)
    rload = _distribute([v.capacity for v in rental_units], min(demand, rental_cap), 0.0) \
        if rental_units else []
    spot_units.sort(key=lambda v: -v.capacity)
    sload = _distribute([v.capacity for v in spot_units], R, MIN_SPOT_FILL) if spot_units else []

    total_cost = 0.0
    for v, load in zip(rental_units, rload):
        c = rental_cost(v, dist_km)
        total_cost += c
        rows.append(Assignment(tarih, cikis, varis, v.name, "Kiralık", round(dist_km, 2),
                               v.capacity, round(load, 2), round(load / v.capacity, 4), round(c, 2)))
    for v, load in zip(spot_units, sload):
        c = spot_cost(v, dist_km)
        total_cost += c
        rows.append(Assignment(tarih, cikis, varis, v.name, "Spot", round(dist_km, 2),
                               v.capacity, round(load, 2), round(load / v.capacity, 4), round(c, 2)))
    return rows, total_cost


def _consolidate_multistop(
    leftovers: list[tuple[date, str, str, float]],
    vehicles: dict[str, Vehicle], dist: pd.DataFrame,
) -> list[Assignment]:
    """Direkt atamada karşılanamayan küçük yükleri aynı (gün, çıkış) için tek bir spot araçla
    uğrayarak (multi-stop / milk-run) taşı. MVP'de uğrama serbest, konsolidasyon yasak —
    bu yüzden yalnızca AYNI çıkışlı yükler birleştirilir.

    Birleşik yük >= en küçük aracın %10'u ise tek araçla >=%10 dolulukla taşınır; aksi halde
    (tek başına araç <%10 kalacağından) o yük kuralı çiğnememek için bırakılır.
    """
    rows: list[Assignment] = []
    if not leftovers:
        return rows
    df = pd.DataFrame(leftovers, columns=["tarih", "cikis", "varis", "load"])
    thresh = MIN_SPOT_FILL * min(v.capacity for v in vehicles.values())

    for (tarih, cikis), g in df.groupby(["tarih", "cikis"]):
        combined = float(g["load"].sum())
        if combined < thresh:
            continue  # tek araç >=%10 dolduramaz -> kural gereği karşılanmaz
        fit = [v for v in vehicles.values() if v.capacity >= combined]
        if not fit:
            continue  # tek araca sığmıyor (bu veri setinde oluşmuyor)
        v = min(fit, key=lambda x: x.capacity)  # sığan en küçük (en ucuz) araç

        # nearest-neighbor rota sırası (çıkıştan başlayarak)
        remaining = list(zip(g["varis"], g["load"]))
        prev, legs, tour_km = cikis, [], 0.0
        while remaining:
            varis, load = min(remaining, key=lambda dl: dist.loc[prev, dl[0]])
            remaining.remove((varis, load))
            leg = float(dist.loc[prev, varis])
            tour_km += leg
            legs.append((varis, float(load), leg))
            prev = varis

        fill = combined / v.capacity  # araç bazında doluluk (tüm bacaklar için >=%10)
        sefer = f"MS-{tarih}-{cikis}"
        for varis, load, leg in legs:
            # maliyet bacaklara dağıtılır: km payı + sabit günlüğün yük-oranlı payı.
            # Bacak maliyetleri toplamı = spot_cost(v, tour_km) (tek günlük, tüm tur km'si).
            cost = v.spot_per_km * leg + v.spot_daily * (load / combined)
            rows.append(Assignment(tarih, cikis, varis, v.name, "Spot", round(leg, 2),
                                   v.capacity, round(load, 2), round(fill, 4),
                                   round(cost, 2), sefer))
    return rows


def optimize_plan(data: CompetitionData, forecast_df: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    """Tahmin edilen talebe göre tüm hat-günler için araç planı + toplam maliyet."""
    base_rows: list[Assignment] = []
    leftovers: list[tuple[date, str, str, float]] = []
    for r in forecast_df.itertuples(index=False):
        dist_km = float(data.dist.loc[r.cikis, r.varis])
        rentals = data.rentals_for(r.cikis, r.varis)
        rows, _ = solve_route_day(r.tarih, r.cikis, r.varis, float(r.desi),
                                  dist_km, rentals, data.vehicles)
        base_rows += rows
        unmet = float(r.desi) - sum(a.tasinan_desi for a in rows)
        if unmet > 1e-6:
            leftovers.append((r.tarih, r.cikis, r.varis, unmet))

    for i, a in enumerate(base_rows):
        a.sefer = f"S{i}"  # her direkt sevkiyat ayrı araç-sefer

    all_rows = base_rows + _consolidate_multistop(leftovers, data.vehicles, data.dist)
    plan = pd.DataFrame([a.__dict__ for a in all_rows])
    return plan, round(float(plan["maliyet"].sum()), 2)
