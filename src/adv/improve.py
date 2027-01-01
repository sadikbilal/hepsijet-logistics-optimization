"""Plan iyileştirme — büyük komşuluk araması (LNS, tavlama kabul kuralıyla).

Yapıcı planlayıcı ilk planı saniyeler içinde kurar. Bu modül kalan süre bütçesini daha
ucuz bir plan aramaya harcar: aynı çıkış TM'sinden birkaç sefer seçilir, duraklarının bir
kısmı sökülür ve en ucuz yerlerine yeniden yerleştirilir.

Yapıcı aşamaya göre iki ek serbestlik vardır:
- Spot uğrama rotasında tır da kullanılabilir (tır kotası izin verdiği sürece).
- Yük, zorunlu kiralık araçların boş kalan yerine taşınabilir.

Elleçleme ve tır kotaları her adımda korunur; kiralık araçlar hattını ve çıkış gününü
değiştirmez. Zaman birimi dakikadır (EPOCH'tan itibaren).
"""
from __future__ import annotations

import math
import random
import time
from collections import defaultdict
from datetime import datetime, timedelta

import pandas as pd

from .data import HANDLING_MIN_PER_DESI, SLA_PENALTY_PER_DESI_HOUR, AdvData
from .model import Piece, build_leg, build_milkrun, release_dt, sla_penalty
from .plan import Plan

EPOCH = datetime(2020, 1, 1)
DAY = 1440
EPS = 1e-6

# Durak: (varış TM, parçalar, toplam desi, en geç release). Parça: (talep_id, desi).
Stop = tuple[str, tuple, float, float]


def _minutes(dt: datetime) -> float:
    return (dt - EPOCH).total_seconds() / 60


class Route:
    """Bir aracın seferi. Değişmez; her hamle yeni bir nesne üretir."""

    __slots__ = ("o", "start", "stops", "load", "kiralik", "arac", "cost", "handling", "tir")

    def __init__(self, o, start, stops, load, kiralik, arac, cost, handling, tir):
        self.o = o
        self.start = start
        self.stops = stops
        self.load = load
        self.kiralik = kiralik
        self.arac = arac
        self.cost = cost              # işletme + SLA
        self.handling = handling      # [((tm, gün), desi), ...]
        self.tir = tir                # [(tm, gün), ...]


class Improver:
    def __init__(self, data: AdvData, plan: Plan, demand: pd.DataFrame, seed: int = 0):
        self.data = data
        self.plan = plan
        self.rng = random.Random(seed)
        self.types = sorted(data.vehicles.values(), key=lambda v: v.capacity)
        self.max_cap = self.types[-1].capacity
        self.min_spot_km = min(v.spot_km for v in self.types)
        self.km = data._km_d
        self.travel = {a: {k: h * 60 for k, h in d.items()} for a, d in data._th_d.items()}
        self.deadline = {k: _minutes(v) for k, v in plan.deadline.items()}
        self.release = {r.talep_id: _minutes(release_dt(r.tarih, r.saat))
                        for r in demand.itertuples(index=False)}

        self.handling: dict = defaultdict(float)
        self.tir: dict = defaultdict(int)
        self.routes: dict[str, list[Route]] = defaultdict(list)
        for route in self._read_plan(plan):
            self._add(route)
        self.cost = sum(r.cost for rs in self.routes.values() for r in rs)
        self.start_cost = self.cost

    # ─── Plan <-> rota dönüşümü ───────────────────────────────────────────────

    def _stop(self, dest: str, pieces) -> Stop:
        merged: dict = defaultdict(float)
        for pid, desi in pieces:
            merged[pid] += desi
        items = tuple(merged.items())
        return (dest, items, sum(merged.values()),
                max((self.release[pid] for pid in merged), default=-math.inf))

    def _read_plan(self, plan: Plan):
        by_vehicle: dict = defaultdict(list)
        for leg in plan.legs:
            by_vehicle[leg.vehicle_id].append(leg)
        for legs in by_vehicle.values():
            first = legs[0]
            start = _minutes(first.dep) - first.cikis_ell_min - first.wait_h * 60
            stops = tuple(self._stop(leg.d, [(p.talep_id, p.desi) for p in leg.dropped])
                          for leg in legs)
            yield self._make(first.o, start, stops, first.arac if first.kiralik else None)

    def to_plan(self) -> Plan:
        """Rotaları planlayıcıyla aynı maliyet modelinden geçirip Plan'a çevir."""
        legs, pieces_of, number = [], defaultdict(list), 0
        ordered = sorted((r for rs in self.routes.values() for r in rs),
                         key=lambda r: (not r.kiralik, r.start, r.o, r.stops[0][0]))
        for route in ordered:
            number += 1
            vid = f"V{number:05d}"
            start = EPOCH + timedelta(minutes=route.start)
            stops = [(d, [Piece(pid, desi) for pid, desi in items])
                     for d, items, _load, _rel in route.stops]
            if route.kiralik:
                dest, pieces = stops[0]
                new = [build_leg(self.data, vid, True, route.arac, route.o, dest, start, pieces)]
            else:
                new = build_milkrun(self.data, vid, route.arac, route.o, start, stops)
            legs.extend(new)
            for leg in new:
                for piece in leg.dropped:
                    pieces_of[piece.talep_id].append((piece, leg))
        penalties = {
            pid: sum(sla_penalty(p.desi, self.plan.deadline[pid], leg.arr) for p, leg in placed)
            for pid, placed in pieces_of.items()
        }
        return Plan(legs=legs, penalties=penalties, deferred_desi=self.plan.deferred_desi,
                    pieces_of=dict(pieces_of), deadline=self.plan.deadline)

    # ─── Maliyet ve kapasite ──────────────────────────────────────────────────

    def _make(self, o: str, start: float, stops: tuple, rental: str | None = None) -> Route | None:
        """Rotayı kur ve maliyetini hesapla; araca sığmıyorsa None."""
        load = sum(s[2] for s in stops)
        kiralik = rental is not None
        if kiralik:
            veh = self.data.vehicles[rental]
            if load > veh.capacity + EPS:
                return None
        else:
            veh = next((v for v in self.types if v.capacity >= load - EPS), None)
            if veh is None:
                return None
        per_min, per_km = veh.hourly(kiralik) / 60, veh.per_km(kiralik)
        travel, km, deadline = self.travel[veh.name], self.km, self.deadline
        is_tir = veh.name == "Tır"

        t = start + load * HANDLING_MIN_PER_DESI
        handling = [((o, int(t // DAY)), load)]
        tir = []
        distance = penalty = 0.0
        prev = o
        for dest, items, desi, _rel in stops:
            if is_tir:
                tir.append((prev, int(t // DAY)))
            distance += km[(prev, dest)]
            t += travel[(prev, dest)] + desi * HANDLING_MIN_PER_DESI
            for pid, d in items:
                late = t - deadline[pid]
                if late > EPS:
                    penalty += d * math.ceil(late / 60 - EPS)
            day = int(t // DAY)
            handling.append(((dest, day), desi))
            if is_tir:
                tir.append((dest, day))
            prev = dest
        cost = (t - start) * per_min + distance * per_km + penalty * SLA_PENALTY_PER_DESI_HOUR
        return Route(o, start, stops, load, kiralik, veh.name, cost, handling, tir)

    def _add(self, route: Route) -> None:
        self.routes[route.o].append(route)
        for key, desi in route.handling:
            self.handling[key] += desi
        for key in route.tir:
            self.tir[key] += 1

    def _remove(self, route: Route) -> None:
        self.routes[route.o].remove(route)
        for key, desi in route.handling:
            self.handling[key] -= desi
        for key in route.tir:
            self.tir[key] -= 1

    def _fits(self, new: Route, old: Route | None) -> bool:
        """`old` çıkıp `new` girince kotalar aşılmıyor mu?"""
        handling: dict = defaultdict(float)
        tir: dict = defaultdict(int)
        for key, desi in new.handling:
            handling[key] += desi
        for key in new.tir:
            tir[key] += 1
        if old is not None:
            for key, desi in old.handling:
                handling[key] -= desi
            for key in old.tir:
                tir[key] -= 1
        for key, desi in handling.items():
            if desi > EPS and self.handling[key] + desi > self.data.handling_cap[key[0]] + EPS:
                return False
        for key, n in tir.items():
            if n > 0 and self.tir[key] + n > self.data.tir_cap.get(key[0], 0):
                return False
        return True

    def _within_caps(self, route: Route) -> bool:
        """Defterdeki bir rotanın dokunduğu kotalar şu an aşılmamış mı?"""
        return (all(self.handling[key] <= self.data.handling_cap[key[0]] + EPS
                    for key, _ in route.handling)
                and all(self.tir[key] <= self.data.tir_cap.get(key[0], 0) for key in route.tir))

    # ─── Hamleler ─────────────────────────────────────────────────────────────

    def _best_insertion(self, o: str, stop: Stop) -> tuple[Route | None, Route | None]:
        """Durağı en ucuz yere koy. Dönüş: (yerine geçilen rota veya None, yeni rota)."""
        dest, items, desi, release = stop
        km = self.km
        best_old, best_new, best_delta = None, None, math.inf

        # Yeni araç: yük hazır olur olmaz ya da kota doluysa sonraki günlerde.
        for wait in range(4):
            new = self._make(o, release + wait * DAY, (stop,))
            if new.cost < best_delta and self._fits(new, None):
                best_old, best_new, best_delta = None, new, new.cost
                break

        for route in self.routes[o]:
            if route.load + desi > self.max_cap + EPS or abs(route.start - release) > 4 * DAY:
                continue
            start = max(route.start, release)
            stops = route.stops
            same = next((i for i, s in enumerate(stops) if s[0] == dest), None)
            if route.kiralik:
                if same is None:
                    continue
                new = self._make(o, start, (self._stop(dest, stops[0][1] + items),), route.arac)
                # Zorunlu sefer kendi gününde çıkmalı.
                if new is None or new.handling[0][0] != route.handling[0][0]:
                    continue
                candidates = (new,)
            elif same is not None:
                merged = self._stop(dest, stops[same][1] + items)
                candidates = (self._make(o, start, stops[:same] + (merged,) + stops[same + 1:]),)
            else:
                candidates = []
                for i in range(len(stops) + 1):
                    a = stops[i - 1][0] if i else o
                    detour = km[(a, dest)]
                    if i < len(stops):
                        detour += km[(dest, stops[i][0])] - km[(a, stops[i][0])]
                    if detour * self.min_spot_km < best_delta:
                        candidates.append(self._make(o, start, stops[:i] + (stop,) + stops[i:]))
            for new in candidates:
                if new is None:
                    continue
                delta = new.cost - route.cost
                if delta < best_delta - EPS and self._fits(new, route):
                    best_old, best_new, best_delta = route, new, delta
        return best_old, best_new

    def _related(self, o: str, count: int) -> list[Route]:
        """Rastgele bir rota ve ona zaman/konum olarak yakın rotalar."""
        rng, km = self.rng, self.km
        loaded = [r for r in self.routes[o] if r.load > EPS]
        seed = rng.choice(loaded)
        target = rng.choice(seed.stops)[0]

        def distance(route: Route) -> float:
            near = min(0.0 if s[0] == target else km[(target, s[0])] for s in route.stops)
            return (near / 200 + abs(route.start - seed.start) / DAY) * (0.5 + rng.random())

        others = sorted((r for r in loaded if r is not seed), key=distance)
        return [seed] + others[:count - 1]

    def _split_by_release(self, stop: Stop) -> list[Stop]:
        groups: dict = defaultdict(list)
        for pid, desi in stop[1]:
            groups[self.release[pid]].append((pid, desi))
        return [self._stop(stop[0], pieces) for pieces in groups.values()]

    def _step(self, temperature: float) -> None:
        rng = self.rng
        o = rng.choices(self.origins, self.weights)[0]
        removed: list[Route] = []
        added: list[Route] = []

        def swap(old: Route | None, new: Route | None) -> None:
            if old is not None:
                self._remove(old)
                if old in added:
                    added.remove(old)
                else:
                    removed.append(old)
            if new is not None:
                self._add(new)
                added.append(new)

        pool: list[Stop] = []
        for route in self._related(o, rng.randint(1, 4)):
            n = len(route.stops)
            k = n if rng.random() < 0.4 else rng.randint(1, n)
            out = set(rng.sample(range(n), k))
            keep = tuple(s for i, s in enumerate(route.stops) if i not in out)
            pool.extend(route.stops[i] for i in out)
            if route.kiralik:
                rest = self._make(o, route.start, (self._stop(route.stops[0][0], ()),), route.arac)
            else:
                rest = self._make(o, route.start, keep) if keep else None
            swap(route, rest)

        if rng.random() < 0.3:
            pool = [part for stop in pool for part in self._split_by_release(stop)]
        if rng.random() < 0.5:
            pool.sort(key=lambda s: -s[2])
        else:
            rng.shuffle(pool)

        # Kalan duraklar artık daha erken varır; gün değiştiyse kota yeniden denetlenir.
        feasible = all(self._within_caps(r) for r in added)
        for stop in pool if feasible else ():
            old, new = self._best_insertion(o, stop)
            if new is None:
                feasible = False
                break
            swap(old, new)

        delta = sum(r.cost for r in added) - sum(r.cost for r in removed)
        if feasible and (delta <= 0 or rng.random() < math.exp(-delta / temperature)):
            self.cost += delta
            return
        for route in added:
            self._remove(route)
        for route in removed:
            self._add(route)

    def run(self, seconds: float, iterations: int | None = None,
            t_start: float = 400.0, t_end: float = 5.0) -> Plan:
        """Süre (veya adım) bütçesi bitene kadar ara; bulunan en ucuz planı döndür."""
        self.origins = [o for o, rs in self.routes.items() if any(r.load > EPS for r in rs)]
        self.weights = [sum(r.cost for r in self.routes[o]) for o in self.origins]
        best_cost, best = self.cost, {o: list(rs) for o, rs in self.routes.items()}
        begin = time.perf_counter()
        self.steps = 0
        while self.origins:
            if iterations is not None:
                progress = self.steps / iterations
            else:
                progress = (time.perf_counter() - begin) / seconds
            if progress >= 1:
                break
            self._step(t_start * (t_end / t_start) ** progress)
            self.steps += 1
            if self.cost < best_cost - 0.01:
                best_cost = self.cost
                best = {o: list(rs) for o, rs in self.routes.items()}
        self.routes, self.cost = defaultdict(list, best), best_cost
        return self.to_plan()


def improve_plan(data: AdvData, plan: Plan, demand: pd.DataFrame, seconds: float,
                 seed: int = 0, iterations: int | None = None) -> Plan:
    """`plan`ı süre bütçesi içinde iyileştir. Sonuç hiçbir zaman girdiden pahalı olmaz."""
    better = Improver(data, plan, demand, seed).run(seconds, iterations)
    return better if better.total_cost < plan.total_cost else plan
