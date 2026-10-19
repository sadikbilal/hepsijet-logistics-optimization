"""Gelişmiş aşama — çekirdek zaman/maliyet modeli ve veri yapıları.

Bir aracın bir bacağı (leg): çıkış TM'de yükleme elleçlemesi → yol → varış TM'de indirme
elleçlemesi. Kullanım süresi = çıkış elleçleme + yol + (bekleme) + varış elleçleme (QA teyitli).
Maliyet = saatlik kira × kullanım süresi(saat) + km × km-maliyet.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta

from .data import AdvData, HANDLING_MIN_PER_DESI, SLA_PENALTY_PER_DESI_HOUR


def release_dt(day: date, saat: int) -> datetime:
    return datetime.combine(day, time(hour=saat))


def handling_minutes(desi: float) -> float:
    return desi * HANDLING_MIN_PER_DESI


@dataclass
class Piece:
    """Bir talebin (belki bölünmüş) bir parçası — bir bacakta taşınan."""
    talep_id: str          # D00001 veya D00001-1
    desi: float


@dataclass
class Leg:
    vehicle_id: str
    kiralik: bool
    arac: str              # araç tipi adı (Tır ...)
    o: str
    d: str
    dep: datetime
    arr: datetime          # varış elleçlemesi bittiği an
    load: float            # bu bacakta araçta bulunan toplam desi (uğrama: aboard)
    pieces: list[Piece] = field(default_factory=list)   # bu bacakta araçta olan parçalar
    dropped: list[Piece] = field(default_factory=list)  # bu bacağın varışında İNEN parçalar (SLA/ID)
    cikis_ell_min: float = 0.0
    varis_ell_min: float = 0.0
    travel_h: float = 0.0
    wait_h: float = 0.0
    op_cost: float = 0.0   # işletme maliyeti (kira + km), SLA hariç

    @property
    def arac_tipi(self) -> str:
        return "Kiralık" if self.kiralik else "Spot"


def build_leg(data: AdvData, vehicle_id: str, kiralik: bool, arac: str, o: str, d: str,
              start: datetime, pieces: list[Piece], wait_h: float = 0.0) -> Leg:
    """Bir bacağı zaman+maliyetiyle oluştur. start = çıkış elleçlemesinin başladığı an."""
    load = sum(p.desi for p in pieces)
    veh = data.vehicles[arac]
    cikis_min = handling_minutes(load)
    varis_min = handling_minutes(load)
    travel_h = data.travel_h(o, d, arac)
    dep = start + timedelta(minutes=cikis_min) + timedelta(hours=wait_h)
    arr = dep + timedelta(hours=travel_h) + timedelta(minutes=varis_min)
    usage_h = cikis_min / 60 + wait_h + travel_h + varis_min / 60
    op_cost = veh.hourly(kiralik) * usage_h + data.km(o, d) * veh.per_km(kiralik)
    return Leg(vehicle_id=vehicle_id, kiralik=kiralik, arac=arac, o=o, d=d,
               dep=dep, arr=arr, load=load, pieces=list(pieces), dropped=list(pieces),
               cikis_ell_min=cikis_min, varis_ell_min=varis_min,
               travel_h=travel_h, wait_h=wait_h, op_cost=op_cost)


def build_milkrun(data: AdvData, vehicle_id: str, arac: str, o: str, start: datetime,
                  stops: list[tuple[str, list[Piece]]]) -> list[Leg]:
    """Spot uğrama (milk-run): O'dan çıkıp `stops` sırasıyla ziyaret; her durakta ilgili
    parçalar iner. Tüm yük O'da yüklenir (çıkış elleçleme=toplam), her durakta inen kadar
    varış elleçleme. Dönüş: segment Leg listesi (aynı araç ID), maliyet segment'e dağıtılmış."""
    veh = data.vehicles[arac]
    total = sum(p.desi for stop in stops for p in stop[1])
    cikis_min = handling_minutes(total)
    t = start + timedelta(minutes=cikis_min)   # tüm yük yüklendikten sonra hareket
    legs: list[Leg] = []
    prev = o
    aboard = [p for _stop, ps in stops for p in ps]
    for i, (dest, drop_pieces) in enumerate(stops):
        travel_h = data.travel_h(prev, dest, arac)
        drop = sum(p.desi for p in drop_pieces)
        varis_min = handling_minutes(drop)
        dep_seg = t
        arr_seg = t + timedelta(hours=travel_h) + timedelta(minutes=varis_min)
        seg_cikis = cikis_min if i == 0 else 0.0
        usage_h = seg_cikis / 60 + travel_h + varis_min / 60
        op_cost = veh.hourly(False) * usage_h + data.km(prev, dest) * veh.spot_km
        legs.append(Leg(
            vehicle_id=vehicle_id, kiralik=False, arac=arac, o=prev, d=dest,
            dep=dep_seg, arr=arr_seg, load=sum(p.desi for p in aboard),
            pieces=list(aboard), dropped=list(drop_pieces),
            cikis_ell_min=seg_cikis, varis_ell_min=varis_min,
            travel_h=travel_h, op_cost=op_cost,
        ))
        # bu durakta inenleri araçtan düş
        drop_ids = {id(p) for p in drop_pieces}
        aboard = [p for p in aboard if id(p) not in drop_ids]
        t = arr_seg
        prev = dest
    return legs


def sla_penalty(desi: float, deadline: datetime, completion: datetime) -> float:
    """Gecikme saat bazında yukarı yuvarlanır; ceza = desi × saat × 0.4."""
    if completion <= deadline:
        return 0.0
    late_h = math.ceil((completion - deadline).total_seconds() / 3600.0)
    return desi * late_h * SLA_PENALTY_PER_DESI_HOUR


def deadline_dt(data: AdvData, o: str, d: str, day: date, saat: int) -> datetime:
    return release_dt(day, saat) + timedelta(days=data.sla_gun(o, d))
