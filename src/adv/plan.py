"""Gelişmiş aşama planlayıcı — kapasite-farkında yapıcı (constructive) çözüm.

Aşamalar:
1) Talep ID atama (D00001…) — Talep-tahmini ile Taşıma-planı birebir eşleşir.
2) Zorunlu kiralık: her gün her kiralık hat için `adet` araç sefere çıkar, o günün hat
   talebini kapasiteye kadar yükler (talep olmasa bile boş çıkar).
3) Spot atama: kalan talep, en ucuz araç paketlemesiyle direkt taşınır. Tır kapasitesi
   olmayan/dolmuş TM'lerde tır dışlanır (Kamyon/Hafif Kamyon/Kamyonet limitsiz).
4) Elleçleme kapasitesi aşımı → yük ertesi güne ertelenir (SLA cezası doğurabilir).

Çıktı: kısıtlara %100 uyan, izlenebilir (araç+talep ID) bir taşıma planı.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta

import pandas as pd

from .data import AdvData, HANDLING_MIN_PER_DESI
from .model import Leg, Piece, build_leg, build_milkrun, deadline_dt, release_dt, sla_penalty


@dataclass
class Ledger:
    data: AdvData
    handling: dict = field(default_factory=lambda: defaultdict(float))  # (tm,day)->desi
    tir: dict = field(default_factory=lambda: defaultdict(int))          # (tm,day)->adet

    def handling_headroom(self, tm: str, day: date) -> float:
        return self.data.handling_cap[tm] - self.handling[(tm, day)]

    def tir_headroom(self, tm: str, day: date) -> int:
        return self.data.tir_cap.get(tm, 0) - self.tir[(tm, day)]

    def tir_ok(self, o: str, d: str, dep_day: date, arr_day: date) -> bool:
        return self.tir_headroom(o, dep_day) >= 1 and self.tir_headroom(d, arr_day) >= 1

    def commit(self, leg: Leg) -> None:
        # elleçleme desi bazında (uğrama ara durağında çıkış elleçleme=0 → doğru muhasebe)
        self.handling[(leg.o, leg.dep.date())] += leg.cikis_ell_min / HANDLING_MIN_PER_DESI
        self.handling[(leg.d, leg.arr.date())] += leg.varis_ell_min / HANDLING_MIN_PER_DESI
        if leg.arac == "Tır":
            self.tir[(leg.o, leg.dep.date())] += 1
            self.tir[(leg.d, leg.arr.date())] += 1


@dataclass
class Plan:
    legs: list[Leg]
    penalties: dict          # orig talep_id -> toplam SLA cezası
    deferred_desi: float     # elleçleme kapasitesi nedeniyle ertelenen desi
    pieces_of: dict = field(default_factory=dict)   # orig talep_id -> [(Piece, Leg), ...]
    deadline: dict = field(default_factory=dict)     # orig talep_id -> deadline datetime

    @property
    def op_cost(self) -> float:
        return sum(l.op_cost for l in self.legs)

    @property
    def sla_cost(self) -> float:
        return sum(self.penalties.values())

    @property
    def total_cost(self) -> float:
        return self.op_cost + self.sla_cost


class Planner:
    def __init__(self, data: AdvData, ship_buffer_h: float | None = None,
                 milkrun: bool = True):
        self.data = data
        self.milkrun = milkrun
        if ship_buffer_h is not None:
            self.SHIP_BUFFER_H = ship_buffer_h
        self.MILKRUN_CAP = max(v.capacity for v in data.vehicles.values() if v.name != "Tır")
        self.TIR_CARVE_MIN = data.vehicles["Tır"].capacity if "Tır" in data.vehicles else 0.0
        self.ledger = Ledger(data)
        self.legs: list[Leg] = []
        self._vid = 0
        # her orijinal talep_id -> [(piece, leg), ...] SLA hesabı ve suffix için
        self.pieces_of: dict = defaultdict(list)
        self.deadline: dict = {}   # orig talep_id -> deadline datetime
        self.release: dict = {}    # orig talep_id -> release datetime
        self.deferred = 0.0
        self._overflow: list = []  # elleçleme kapasitesine sığmayan (o, dest, gün, pool)

    # Talep release slotları girdiden türetilir (şartname Bölüm 7: sabit varsayım yok).
    # Geliştirme verisinde 09:00/17:00 olduğundan varsayılanlar bu değerlerdir.
    EARLY_H = 9    # en erken talep tamamlanma saati
    LATE_H = 17    # en geç talep tamamlanma saati

    def _max_load_in_day(self, saat: int) -> float:
        """`saat`'te başlayan çıkış elleçlemesinin gün sonunu aşmaması için yük tavanı (desi).

        Elleçleme yükle orantılı olduğundan geç bir release saatinde tam kapasite yüklemek
        kalkışı (dep) ertesi güne taşıyabilir; bu da kapasite muhasebesini planlanan günden
        kaydırır. 09:00/17:00 verisinde tavan araç kapasitelerinin çok üstündedir (bağlayıcı
        değil), yalnızca geç slotlu veri setlerinde devreye girer."""
        return max((24 - saat) * 60 / HANDLING_MIN_PER_DESI - 1.0, 0.0)

    def _derive_slots(self, demand: pd.DataFrame) -> None:
        """Erken/geç release saatlerini talep tablosundan oku (kodda gömülü saat yok)."""
        hours = [int(h) for h in demand["saat"].unique()]
        if hours:
            self.EARLY_H, self.LATE_H = min(hours), max(hours)

    def _new_vid(self) -> str:
        self._vid += 1
        return f"V{self._vid:05d}"

    def _allowed_types(self, o: str, d: str, dep_day: date, arr_day: date) -> list:
        """Kapasiteye göre azalan araç listesi; tır sadece kapasite varsa."""
        vs = self.data.vehicles_by_capacity()
        if not self.ledger.tir_ok(o, d, dep_day, arr_day):
            vs = [v for v in vs if v.name != "Tır"]
        return vs

    def _cheapest_single(self, o: str, d: str, load: float, kiralik: bool, allowed) -> str:
        """`load`u tek araçta taşıyacak en ucuz araç tipi (sığanlar arası)."""
        fits = [v for v in allowed if v.capacity >= load] or [allowed[0]]
        best, best_c = None, float("inf")
        for v in fits:
            leg = build_leg(self.data, "tmp", kiralik, v.name, o, d,
                            datetime(2000, 1, 1), [Piece("t", load)])
            if leg.op_cost < best_c:
                best, best_c = v.name, leg.op_cost
        return best

    def _register(self, orig_id: str, leg: Leg, piece: Piece) -> None:
        self.pieces_of[orig_id].append((piece, leg))

    def _take_pieces(self, pool: list, load: float) -> tuple[list[Piece], int]:
        """pool'dan `load` kadar desi tüket (erken slot önce). Dönüş: (pieces, max_saat)."""
        pool.sort(key=lambda x: x[1])  # saat artan
        taken: list[Piece] = []
        max_saat = self.EARLY_H
        need = load
        for i, (pid, saat, dz) in enumerate(pool):
            if need <= 1e-6:
                break
            if dz <= 1e-6:
                continue
            t = min(dz, need)
            taken.append(Piece(pid, t))
            pool[i] = (pid, saat, dz - t)
            need -= t
            max_saat = max(max_saat, saat)
        pool[:] = [(pid, s, dz) for (pid, s, dz) in pool if dz > 1e-6]
        return taken, max_saat

    def _assign_batch(self, o: str, d: str, day: date, pool: list,
                      kiralik: bool = False) -> float:
        """Aynı (o,d,gün) talep havuzunu birleştirip direkt araçlarla ata.
        pool: [(talep_id, saat, desi), ...] (mutable). Dönüş: taşınamayan (ertelenen) desi."""
        cur_day = day
        guard = 0

        def next_day() -> None:
            """Ertesi güne geç; bekleyen yük artık günün başında yüklenebilir."""
            nonlocal cur_day
            cur_day += timedelta(days=1)
            pool[:] = [(pid, self.EARLY_H, dz) for pid, _saat, dz in pool]

        while sum(p[2] for p in pool) > 1e-6 and guard < 80:
            guard += 1
            remaining = sum(p[2] for p in pool)
            head_o = self.ledger.handling_headroom(o, cur_day)
            if head_o <= 1e-6:
                next_day()
                continue
            allowed = self._allowed_types(o, d, cur_day, cur_day)
            biggest = allowed[0]
            load = min(remaining, biggest.capacity, head_o)
            arac = biggest.name if load >= biggest.capacity - 1e-6 \
                else self._cheapest_single(o, d, load, kiralik, allowed)
            pieces, max_saat = self._take_pieces(pool, load)
            leg = build_leg(self.data, self._new_vid(), kiralik, arac, o, d,
                            release_dt(cur_day, max_saat), pieces)
            # tır seçildiyse gerçek dep/arr günlerinde kapasiteyi doğrula; yoksa tır dışı yeniden kur
            if arac == "Tır" and not self.ledger.tir_ok(o, d, leg.dep.date(), leg.arr.date()):
                for p in pieces:
                    pool.append((p.talep_id, max_saat, p.desi))
                allowed = [v for v in allowed if v.name != "Tır"]
                biggest = allowed[0]
                load = min(remaining, biggest.capacity, head_o)
                arac = self._cheapest_single(o, d, load, kiralik, allowed)
                pieces, max_saat = self._take_pieces(pool, load)
                leg = build_leg(self.data, self._new_vid(), kiralik, arac, o, d,
                                release_dt(cur_day, max_saat), pieces)
            # çıkış/varış TM elleçleme kapasitesi yetmiyorsa parçaları geri koy, ertesi güne
            # kaydır. Çıkış tarafında bacağın GERÇEK dep gününe bakılır: geç bir release
            # saatinde elleçleme gün sonunu aşarsa dep ertesi güne kayar (ledger de oraya
            # işler), dolayısıyla cur_day üzerinden yapılan ön kontrol yeterli değildir.
            if (self.ledger.handling_headroom(leg.o, leg.dep.date()) < leg.load - 1e-6
                    or self.ledger.handling_headroom(d, leg.arr.date()) < leg.load - 1e-6):
                for p in pieces:
                    pool.append((p.talep_id, max_saat, p.desi))
                next_day()
                continue
            self.ledger.commit(leg)
            self.legs.append(leg)
            for p in leg.pieces:
                self._register(p.talep_id, leg, p)
        return sum(p[2] for p in pool)

    def _dispatch_rentals(self, demand_by_lane_day: dict) -> None:
        """Her gün her kiralık hat için zorunlu araçları çıkar, hat talebini yükle.

        Kiralık maliyeti batıktır (her gün çıkmak zorunda) → mümkün olan en çok talebi
        kiralığa yüklemek spot maliyetini doğrudan düşürür. Desinin büyük kısmı geç slotta
        açıldığından araç, geç slot yükü de alacaksa o saatte kalkar (şartname: çıkış saatini
        gün içinde biz seçeriz). Guard: geç kalkışla varış (elleçleme bitişi) ertesi güne
        sarkan TIR, ertesi günün varış kotasında zorunlu kiralık varışlara yer bırakmıyorsa
        erken slot + sadece erken-yük moduna düşülür (Tekirdağ 2/2 gibi sıkı kotalar)."""
        days = sorted({d for (_, _, d) in demand_by_lane_day})
        kir_tir_arrivals: dict = defaultdict(int)   # dest -> günlük zorunlu kiralık tır varışı
        for r in self.data.rentals.itertuples(index=False):
            if r.arac == "Tır":
                kir_tir_arrivals[r.varis] += r.adet

        def take(pool: list, room: float, only_early: bool) -> tuple[list[Piece], int]:
            """Dönüş: (alınan parçalar, alınanların en geç release saati)."""
            got: list[Piece] = []
            max_saat = self.EARLY_H
            for i, (pid, saat, dz) in enumerate(pool):
                if dz <= 1e-6 or room <= 1e-6 or (only_early and saat > self.EARLY_H):
                    continue
                t = min(dz, room)
                got.append(Piece(pid, t))
                pool[i] = (pid, saat, dz - t)
                room -= t
                max_saat = max(max_saat, saat)
            return got, max_saat

        for day in days:
            for r in self.data.rentals.itertuples(index=False):
                o, dd, arac, adet = r.cikis, r.varis, r.arac, r.adet
                cap = self.data.vehicles[arac].capacity
                pool = demand_by_lane_day.get((o, dd, day), [])
                for _ in range(adet):
                    # erken slot yükünü al; kalan yere geç slot yükü dene
                    pool.sort(key=lambda x: x[1])   # erken saatler önce
                    snapshot = list(pool)
                    vid = self._new_vid()
                    early, _h = take(pool, cap, only_early=True)
                    late, late_h = take(pool, cap - sum(p.desi for p in early),
                                        only_early=False)
                    if late:
                        leg = build_leg(self.data, vid, True, arac, o, dd,
                                        release_dt(day, late_h), early + late)
                        if leg.dep.date() > day:
                            # geç slotta tam yükün elleçlenmesi gün sonunu aşıyor → yükü
                            # gün içinde biten miktara kıs (kalanı spot akışına düşer)
                            pool[:] = snapshot
                            room = min(cap, self._max_load_in_day(late_h))
                            early, _h = take(pool, room, only_early=True)
                            late, late_h = take(
                                pool, room - sum(p.desi for p in early), only_early=False)
                            leg = build_leg(self.data, vid, True, arac, o, dd,
                                            release_dt(day, late_h), early + late)
                        guard_ok = True
                        if arac == "Tır" and leg.arr.date() > day:
                            head = self.ledger.tir_headroom(dd, leg.arr.date())
                            guard_ok = head >= 1 + kir_tir_arrivals.get(dd, 0)
                        if not guard_ok:
                            # Kısmi yükle 17:00 çıkışı dene: elleçleme yükle orantılı olduğundan
                            # yükü kısarak varış (elleçleme bitişi) aynı güne sığdırılabilir →
                            # ertesi günün kotasına hiç dokunulmaz (Tekirdağ 2/2, Balıkesir 1/1).
                            pool[:] = snapshot
                            avail_min = (24 - late_h) * 60 - self.data.travel_h(o, dd, arac) * 60
                            x_max = avail_min / (2 * HANDLING_MIN_PER_DESI) - 60  # yuvarlama payı
                            if x_max >= 500:
                                early, _h = take(pool, min(cap, x_max), only_early=True)
                                late, late_h = take(
                                    pool, min(cap, x_max) - sum(p.desi for p in early),
                                    only_early=False)
                                leg = build_leg(self.data, vid, True, arac, o, dd,
                                                release_dt(day, late_h), early + late)
                            if x_max < 500 or leg.arr.date() > day:
                                pool[:] = snapshot   # geri al → erken slot modu
                                early, _h = take(pool, cap, only_early=True)
                                leg = build_leg(self.data, vid, True, arac, o, dd,
                                                release_dt(day, self.EARLY_H), early)
                    else:
                        leg = build_leg(self.data, vid, True, arac, o, dd,
                                        release_dt(day, self.EARLY_H), early)
                    # Son güvence — gün koruması: kalkış planlanan güne sığmalı; tırda ayrıca
                    # ertesi güne sarkan varış, o günün zorunlu kiralık tır varışlarına yer
                    # bırakmalı. İhlal varsa erken slota dönülüp yük, hem çıkış hem varış
                    # elleçlemesi gün içinde bitecek miktara kısılır (gerekirse boş çıkar —
                    # zorunlu sefer her hâlükârda gerçekleşir).
                    if leg.dep.date() > day or (
                            arac == "Tır" and leg.arr.date() > day
                            and self.ledger.tir_headroom(dd, leg.arr.date())
                            < 1 + kir_tir_arrivals.get(dd, 0)):
                        avail_min = ((24 - self.EARLY_H) * 60
                                     - self.data.travel_h(o, dd, arac) * 60)
                        x_max = max(avail_min / (2 * HANDLING_MIN_PER_DESI) - 60, 0.0)
                        pool[:] = snapshot
                        early, _h = take(pool, min(cap, x_max), only_early=True)
                        leg = build_leg(self.data, vid, True, arac, o, dd,
                                        release_dt(day, self.EARLY_H), early)
                    self.ledger.commit(leg)
                    self.legs.append(leg)
                    for p in leg.pieces:
                        self._register(p.talep_id, leg, p)
                demand_by_lane_day[(o, dd, day)] = [(pid, s, dz) for (pid, s, dz) in pool if dz > 1e-6]

    SHIP_BUFFER_H = 6.5   # SLA güven payı (op↔SLA dengesi; kiralık çift-slot sonrası
                          # süpürmeyle 6.25–6.5 platosu optimal, 6.5 seçildi)
    # TIR_CARVE_MIN ve MILKRUN_CAP araç verisinden türetilir (bkz. __init__).
    # TIR_CARVE_MIN: tek-hedef akışta spot tır için min hacim = dolu tır. Kısmi tır süpürmede
    # kaybettirdi: kamyon alternatifi dedike sayılınca kıyas yanlı, 16000 eşiği toplamı
    # +10K kötüleştirdi.
    # MILKRUN_CAP: uğrama aracı doldurma kapasitesi = en büyük non-tır araç.

    def _nn_order(self, o: str, dests: list[str]) -> list[str]:
        """O'dan başlayarak en yakın komşu sırası (milk-run rotası)."""
        cur, rem, order = o, set(dests), []
        while rem:
            nxt = min(rem, key=lambda x: self.data.km(cur, x))
            order.append(nxt)
            cur = nxt
            rem.discard(nxt)
        return order

    def _smallest_type_for(self, load: float) -> str:
        """`load`u taşıyacak en küçük (en ucuz) non-tır araç tipi."""
        for v in sorted((v for v in self.data.vehicles.values() if v.name != "Tır"),
                        key=lambda v: v.capacity):
            if v.capacity >= load - 1e-6:
                return v.name
        return "Kamyon"

    def _route_total(self, o: str, start: datetime, stops: list) -> tuple[float, float]:
        """Verilen durak sırasının gerçek maliyeti — build_milkrun ile birebir aynı model.
        Dönüş: (op + SLA toplamı, SLA kısmı)."""
        load = sum(p.desi for _d, ps in stops for p in ps)
        arac = self._smallest_type_for(load)
        legs = build_milkrun(self.data, "tmp", arac, o, start, stops)
        op = sum(l.op_cost for l in legs)
        pen = sum(sla_penalty(p.desi, self.deadline[p.talep_id], l.arr)
                  for l in legs for p in l.dropped)
        return op + pen, pen

    def _best_order(self, o: str, start: datetime, stops: list) -> list:
        """Durak sırasını toplam (op+SLA) maliyete göre iyileştir: NN/EDD tohum + or-opt/2-opt.
        Cezasız rotada NN korunur (arama gereksiz)."""
        cost, pen = self._route_total(o, start, stops)
        if len(stops) <= 1 or pen <= 1e-9:
            return stops
        best, best_c = list(stops), cost
        edd = sorted(stops, key=lambda s: min(self.deadline[p.talep_id] for p in s[1]))
        c, _ = self._route_total(o, start, edd)
        if c < best_c - 1e-6:
            best, best_c = edd, c
        for _pass in range(4):
            improved = False
            n = len(best)
            for i in range(n):          # or-opt: bir durağı başka pozisyona taşı
                for j in range(n):
                    if i == j:
                        continue
                    cand = best[:i] + best[i + 1:]
                    cand[j:j] = [best[i]]
                    c, _ = self._route_total(o, start, cand)
                    if c < best_c - 1e-6:
                        best, best_c, improved = cand, c, True
            for i in range(n - 1):      # 2-opt: segmenti ters çevir
                for j in range(i + 1, n):
                    cand = best[:i] + best[i:j + 1][::-1] + best[j + 1:]
                    c, _ = self._route_total(o, start, cand)
                    if c < best_c - 1e-6:
                        best, best_c, improved = cand, c, True
            if not improved:
                break
        return best

    def _headroom_filter(self, o: str, start: datetime, stops: list) -> tuple[list, list]:
        """Elleçleme kapasitesine sığmayan durakları rotadan ayıkla.
        Origin: rota toplam yükü çıkış günü kapasitesine sığmalı; sığmıyorsa en büyük
        duraklar taşmaya alınır. Varış: her durağın inen yükü, varış günü (rota zamanla-
        masından) kapasitesine sığmalı. Dönüş: (kalan_duraklar, taşma_durakları)."""
        overflow: list = []
        stops = list(stops)
        while stops:
            total = sum(p.desi for _d, ps in stops for p in ps)
            arac = self._smallest_type_for(total)
            legs = build_milkrun(self.data, "tmp", arac, o, start, stops)
            # Çıkış kotası bacağın GERÇEK dep gününden düşer (geç release saatinde çıkış
            # elleçlemesi gün sonunu aşarsa dep ertesi güne kayar) — ledger.commit ile aynı gün.
            if self.ledger.handling_headroom(o, legs[0].dep.date()) < total - 1e-6:
                stops.sort(key=lambda s: -sum(p.desi for p in s[1]))
                overflow.append(stops.pop(0))
                continue
            bad = None
            for i, leg in enumerate(legs):
                drop = sum(p.desi for p in leg.dropped)
                if self.ledger.handling_headroom(leg.d, leg.arr.date()) < drop - 1e-6:
                    bad = i
                    break
            if bad is None:
                break
            overflow.append(stops.pop(bad))
        return stops, overflow

    def _overflow_pool(self, day: date, pieces: list[Piece]) -> list:
        """Taşan parçaları [(talep_id, saat, desi)] havuzuna çevir. O gün açılan talep kendi
        release saatini korur; daha önce açılmış olanlar günün başında yüklenebilir."""
        return [(p.talep_id,
                 self.release[p.talep_id].hour
                 if self.release[p.talep_id].date() == day else self.EARLY_H,
                 p.desi) for p in pieces]

    def _emit_route(self, o: str, start: datetime, stops: list) -> None:
        """Rotayı kesinleştir: sırala, gerekiyorsa böl (SLA kazancı > ek araç op'u ise),
        leg'leri kurup ledger'a işle. Kapasiteye sığmayan duraklar ertelenmiş direkt
        batch'e düşer (gün kaydırmalı)."""
        if not stops:
            return
        stops, overflow = self._headroom_filter(o, start, stops)
        for dest, ps in overflow:
            self._overflow.append((o, dest, start.date(),
                                   self._overflow_pool(start.date(), ps)))
        if not stops:
            return
        stops = self._best_order(o, start, stops)
        cost, _pen = self._route_total(o, start, stops)
        if len(stops) >= 2:
            best_i, best_c = None, cost
            for i in range(1, len(stops)):
                ca, _ = self._route_total(o, start, stops[:i])
                cb, _ = self._route_total(o, start, stops[i:])
                if ca + cb < best_c - 1e-6:
                    best_i, best_c = i, ca + cb
            if best_i is not None:
                self._emit_route(o, start, stops[:best_i])
                self._emit_route(o, start, stops[best_i:])
                return
        # sıralama arr günlerini kaydırmış olabilir → commit öncesi son kapasite filtresi
        stops, late_overflow = self._headroom_filter(o, start, stops)
        for dest, ps in late_overflow:
            self._overflow.append((o, dest, start.date(),
                                   self._overflow_pool(start.date(), ps)))
        if not stops:
            return
        load = sum(p.desi for _d, ps in stops for p in ps)
        arac = self._smallest_type_for(load)
        for leg in build_milkrun(self.data, self._new_vid(), arac, o, start, stops):
            self.ledger.commit(leg)
            self.legs.append(leg)
            for p in leg.dropped:
                self._register(p.talep_id, leg, p)

    def _carve_full_tirs(self, o: str, start: datetime, dest_pieces: dict) -> None:
        """Hacmi dolu tıra yeten hedeflere spot TIR ayır (kota + maliyet uygunsa).
        Sadece TAM dolu tır (22400) ayrılır; kalan hacim milk-run'a devam eder.
        Karşılaştırma: aynı 22400 desilik dilim için tır vs kamyon paketlemesi (gerçek maliyet)."""
        tir = self.data.vehicles.get("Tır")
        if tir is None:
            return
        for dest in list(dest_pieces):
            vol = sum(p.desi for p in dest_pieces[dest])
            while vol >= self.TIR_CARVE_MIN - 1e-6:
                # dilimi topla (parça bölerek; tam tır tercih, kalan hacim de yeterse kısmi)
                chunk: list[Piece] = []
                need = min(vol, tir.capacity)
                rest: list[Piece] = []
                for p in dest_pieces[dest]:
                    if need <= 1e-6:
                        rest.append(p)
                        continue
                    t = min(p.desi, need)
                    chunk.append(Piece(p.talep_id, t))
                    need -= t
                    if p.desi - t > 1e-6:
                        rest.append(Piece(p.talep_id, p.desi - t))
                tir_leg = build_leg(self.data, "tmp", False, "Tır", o, dest, start, chunk)
                if not self.ledger.tir_ok(o, dest, tir_leg.dep.date(), tir_leg.arr.date()):
                    break
                if (self.ledger.handling_headroom(o, tir_leg.dep.date()) < tir.capacity - 1e-6
                        or self.ledger.handling_headroom(dest, tir_leg.arr.date()) < tir.capacity - 1e-6):
                    break   # elleçleme sığmıyor → milk-run yolu (erteleme mekanizmalı) devralır
                # kamyon alternatifi: aynı dilimin dedike non-tır paketlemesi
                kam_cost = 0.0
                left = sum(p.desi for p in chunk)
                while left > 1e-6:
                    take = min(left, self.MILKRUN_CAP)
                    arac = self._smallest_type_for(take)
                    kam_cost += build_leg(self.data, "tmp", False, arac, o, dest,
                                          start, [Piece("t", take)]).op_cost
                    left -= take
                # SLA farkı: tır genelde daha hızlı; ceza farkını da hesaba kat
                tir_pen = sum(sla_penalty(p.desi, self.deadline[p.talep_id], tir_leg.arr)
                              for p in chunk)
                if tir_leg.op_cost + tir_pen >= kam_cost:
                    break
                leg = build_leg(self.data, self._new_vid(), False, "Tır", o, dest, start, chunk)
                self.ledger.commit(leg)
                self.legs.append(leg)
                for p in leg.dropped:
                    self._register(p.talep_id, leg, p)
                dest_pieces[dest] = rest
                vol = sum(p.desi for p in rest)
            if not dest_pieces[dest]:
                del dest_pieces[dest]

    def _assign_milkrun(self, o: str, ship_day: date, dep_saat: int,
                        dest_pieces: dict) -> None:
        """(o, ship_day) çıkışlı tüm hedefleri milk-run rotalarıyla ata (spot, non-tır).
        Önce dolu-tır carve-out, sonra NN sırasında araçları MILKRUN_CAP'e kadar doldur;
        her rota emit'te SLA-farkında sıralama + bölme iyileştirmesinden geçer."""
        start = release_dt(ship_day, dep_saat)
        self._carve_full_tirs(o, start, dest_pieces)
        if not dest_pieces:
            return
        order = self._nn_order(o, list(dest_pieces))
        cur_stops: list[tuple[str, list[Piece]]] = []
        cur_load = 0.0

        def flush():
            nonlocal cur_stops, cur_load
            if not cur_stops:
                return
            self._emit_route(o, start, cur_stops)
            cur_stops, cur_load = [], 0.0

        for dest in order:
            for p in dest_pieces[dest]:
                rem = p.desi
                while rem > 1e-6:
                    take = min(rem, self.MILKRUN_CAP - cur_load)
                    if cur_stops and cur_stops[-1][0] == dest:
                        cur_stops[-1][1].append(Piece(p.talep_id, take))
                    else:
                        cur_stops.append((dest, [Piece(p.talep_id, take)]))
                    cur_load += take
                    rem -= take
                    if cur_load >= self.MILKRUN_CAP - 1e-6:
                        flush()
        flush()

    def _ship_day(self, o: str, d: str, rday: date, saat: int) -> date:
        """SLA'in izin verdiği EN GEÇ çıkış günü — çok-günlü batch'leme için.
        Konservatif: en yavaş araç (Kamyonet) süresi + buffer ile erken slot çıkışında
        varış ≤ deadline."""
        dl = release_dt(rday, saat) + timedelta(days=self.data.sla_gun(o, d))
        est = timedelta(hours=self.data.travel_h(o, d, "Kamyonet") + self.SHIP_BUFFER_H)
        d0 = rday
        while release_dt(d0 + timedelta(days=1), self.EARLY_H) + est <= dl:
            d0 = d0 + timedelta(days=1)
        return d0

    def run(self, demand: pd.DataFrame) -> Plan:
        """demand: cols [talep_id, cikis, varis, saat, tarih, desi]."""
        self._derive_slots(demand)

        # deadline tablosu
        for r in demand.itertuples(index=False):
            self.deadline[r.talep_id] = deadline_dt(self.data, r.cikis, r.varis, r.tarih, r.saat)
            self.release[r.talep_id] = release_dt(r.tarih, r.saat)

        # hat-gün havuzu (kiralık pass için)
        lane_day: dict = defaultdict(list)
        for r in demand.itertuples(index=False):
            lane_day[(r.cikis, r.varis, r.tarih)].append((r.talep_id, r.saat, float(r.desi)))

        self._dispatch_rentals(lane_day)

        # kalan talep (spot): hat bazında interval point-cover ile çok-günlü konsolidasyon.
        # Her parçanın [release_gün, en_geç_çıkış] penceresini minimum çıkış gününde topla;
        # örtüşen pencereler aynı çıkış gününde birleşir (özellikle 2-gün SLA hatlarında).
        by_lane: dict = defaultdict(list)
        for (o, d, rday), pool in lane_day.items():
            for pid, saat, dz in pool:
                if dz <= 1e-6:
                    continue
                by_lane[(o, d)].append((pid, saat, dz, rday, self._ship_day(o, d, rday, saat)))

        if self.milkrun:
            # Origin bazlı milk-run: aynı (O, ship_day) çıkışlı tüm hedefleri rotalarla birleştir.
            # NOT: dalga ayrımı (erken/geç slot) denendi — desinin ~%90'ı geç slotta release
            # olduğundan erken dalga yarı boş araçlarla op'u patlatıyor (+6M > SLA kazancı
            # 0,4M). Tek dalga kalır; SLA, rota sıralama + maliyet-güdümlü bölme ile yönetilir.
            origin_buckets: dict = defaultdict(lambda: defaultdict(list))  # (O,sd)->{dest:[Piece]}
            dep_h: dict = defaultdict(lambda: self.EARLY_H)
            for (o, d), items in by_lane.items():
                items.sort(key=lambda x: x[4])
                cur: date | None = None
                for pid, saat, dz, rday, latest in items:
                    if cur is None or rday > cur:
                        cur = latest
                    origin_buckets[(o, cur)][d].append(Piece(pid, dz))
                    if rday == cur:
                        dep_h[(o, cur)] = max(dep_h[(o, cur)], saat)
            for (o, sd), dest_pieces in origin_buckets.items():
                self._assign_milkrun(o, sd, dep_h[(o, sd)], dest_pieces)
            # kapasiteye sığmayıp rotalardan ayıklanan yükler: gün-kaydırmalı direkt batch
            for o, dest, day, pool in self._overflow:
                self.deferred += self._assign_batch(o, dest, day, pool)
            self._overflow = []
        else:
            buckets: dict = defaultdict(list)
            for (o, d), items in by_lane.items():
                items.sort(key=lambda x: x[4])
                cur = None
                for pid, saat, dz, rday, latest in items:
                    if cur is None or rday > cur:
                        cur = latest
                    buckets[(o, d, cur)].append((pid, saat, dz))
            for (o, d, sd), pool in buckets.items():
                self.deferred += self._assign_batch(o, d, sd, pool, kiralik=False)

        # SLA cezaları (parça bazında, orijinal talep_id'ye topla)
        penalties: dict = defaultdict(float)
        for orig_id, pl in self.pieces_of.items():
            dl = self.deadline[orig_id]
            for piece, leg in pl:
                penalties[orig_id] += sla_penalty(piece.desi, dl, leg.arr)

        return Plan(legs=self.legs, penalties=dict(penalties), deferred_desi=self.deferred,
                    pieces_of=dict(self.pieces_of), deadline=dict(self.deadline))


def build_plan(data: AdvData, demand: pd.DataFrame, ship_buffer_h: float | None = None) -> Plan:
    return Planner(data, ship_buffer_h).run(demand)
