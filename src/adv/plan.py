"""Plan and capacity-ledger data types shared by export.py and validate.py.

The planner itself (`Planner`, `build_plan`: mandatory-rental dispatch, multi-day
consolidation, milk-run routing, route-order local search and full-truck carve-out)
is co-authored with Ehlinaz Gümüş and is not part of this public subset.
See README.md -> Approach for how it works.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date

from .data import AdvData, HANDLING_MIN_PER_DESI
from .model import Leg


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
