"""Gelişmiş aşama (Dataset B) veri yükleme.

Girdiler (data/adv/):
- vehicles.xlsx          : 4 araç tipi kapasite + kiralık/spot saatlik kira + km maliyeti
- kiralik.xlsx           : sabit hatlarda zorunlu kiralık filo (çıkış, varış, adet, tür)
- lanes.xlsx             : TM x TM yönlü matris — mesafe_km, araç tipine göre süre (saat), SLA (gün)
- handling_capacity.xlsx : TM günlük elleçleme kapasitesi (desi)
- tir_capacity.xlsx      : TM günlük tır işlem kapasitesi (adet)
- history.xlsx           : geçmiş talep (tarih, cikis, varis, talep_id, toplam_desi, saat 9/17)
"""
from __future__ import annotations

import unicodedata
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "adv"

HANDLING_MIN_PER_DESI = 0.01      # elleçleme süresi: desi başına dakika
SLA_PENALTY_PER_DESI_HOUR = 0.4   # TL / (desi · geciken saat)

# araç adı -> lanes.xlsx içindeki seyir süresi kolonu
_TIME_COL = {
    "Tır": "Tir_Suresi_Saat",
    "Kamyon": "Kamyon_Suresi_Saat",
    "Hafif Kamyon": "Hafif_Kamyon_Suresi_Saat",
    "Kamyonet": "Kamyonet_Suresi_Saat",
}


def norm(name: str) -> str:
    return unicodedata.normalize("NFC", str(name).strip())


@dataclass(frozen=True)
class Vehicle:
    name: str
    capacity: float          # desi
    kiralik_hourly: float    # TL/saat
    kiralik_km: float        # TL/km
    spot_hourly: float       # TL/saat
    spot_km: float           # TL/km

    def hourly(self, kiralik: bool) -> float:
        return self.kiralik_hourly if kiralik else self.spot_hourly

    def per_km(self, kiralik: bool) -> float:
        return self.kiralik_km if kiralik else self.spot_km


@dataclass
class AdvData:
    vehicles: dict[str, Vehicle]           # araç adı -> Vehicle (kapasite azalan sırada)
    lanes: pd.DataFrame                    # index=(cikis,varis); km, sla_gun, time_<arac>
    handling_cap: dict[str, float]         # TM -> günlük elleçleme kapasitesi (desi)
    tir_cap: dict[str, int]                # TM -> günlük tır kapasitesi (adet)
    rentals: pd.DataFrame                  # cikis, varis, adet, arac
    history: pd.DataFrame                  # tarih(date), cikis, varis, saat(9/17), desi

    def __post_init__(self):
        # sık çağrılan lane lookup'ları düz dict'e al (pandas .loc rota aramasında darboğaz)
        self._km_d = {k: float(v) for k, v in self.lanes["km"].to_dict().items()}
        self._sla_d = {k: int(v) for k, v in self.lanes["sla_gun"].to_dict().items()}
        self._th_d = {a: {k: float(v) for k, v in self.lanes[f"time_{a}"].to_dict().items()}
                      for a in _TIME_COL}

    @property
    def tms(self) -> list[str]:
        return sorted(self.handling_cap)

    def km(self, o: str, d: str) -> float:
        return self._km_d[(o, d)]

    def travel_h(self, o: str, d: str, arac: str) -> float:
        return self._th_d[arac][(o, d)]

    def sla_gun(self, o: str, d: str) -> int:
        return self._sla_d[(o, d)]

    def vehicles_by_capacity(self) -> list[Vehicle]:
        return sorted(self.vehicles.values(), key=lambda v: -v.capacity)


def load_vehicles(path: Path) -> dict[str, Vehicle]:
    df = pd.read_excel(path, engine="calamine")
    df.columns = ["name", "capacity", "kiralik_hourly", "kiralik_km", "spot_hourly", "spot_km"]
    out: dict[str, Vehicle] = {}
    for r in df.itertuples(index=False):
        out[norm(r.name)] = Vehicle(
            name=norm(r.name),
            capacity=float(r.capacity),
            kiralik_hourly=float(r.kiralik_hourly),
            kiralik_km=float(r.kiralik_km),
            spot_hourly=float(r.spot_hourly),
            spot_km=float(r.spot_km),
        )
    return out


def load_lanes(path: Path) -> pd.DataFrame:
    df = pd.read_excel(path, engine="calamine")
    df["cikis"] = df["cikis"].map(norm)
    df["varis"] = df["varis"].map(norm)
    out = pd.DataFrame({
        "cikis": df["cikis"],
        "varis": df["varis"],
        "km": df["mesafe_km"].astype(float),
        "sla_gun": df["hedef_teslim_gun"].astype(int),
    })
    for arac, col in _TIME_COL.items():
        out[f"time_{arac}"] = df[col].astype(float)
    return out.set_index(["cikis", "varis"])


def load_capacity(path: Path, val_col: str) -> dict:
    df = pd.read_excel(path, engine="calamine")
    df.columns = ["tm", "cap"] if len(df.columns) == 2 else df.columns
    df["tm"] = df["tm"].map(norm)
    return dict(zip(df["tm"], df["cap"]))


def load_rentals(path: Path) -> pd.DataFrame:
    df = pd.read_excel(path, engine="calamine")
    df.columns = ["cikis", "varis", "adet", "arac"]
    df["cikis"] = df["cikis"].map(norm)
    df["varis"] = df["varis"].map(norm)
    df["arac"] = df["arac"].map(norm)
    df["adet"] = df["adet"].astype(int)
    return df


def load_history(path: Path) -> pd.DataFrame:
    df = pd.read_excel(path, engine="calamine")
    df["cikis"] = df["cikis"].map(norm)
    df["varis"] = df["varis"].map(norm)
    df["tarih"] = pd.to_datetime(df["tarih"]).dt.date
    df["saat"] = df["talep_tamamlanma_saati"].astype(str).str.split(":").str[0].astype(int)
    df = df.rename(columns={"toplam_desi": "desi"})
    df["desi"] = df["desi"].astype(float)
    return df[["tarih", "cikis", "varis", "saat", "desi"]].sort_values(
        ["cikis", "varis", "saat", "tarih"]
    ).reset_index(drop=True)


_EMPTY_HISTORY = pd.DataFrame(columns=["tarih", "cikis", "varis", "saat", "desi"])


def load_all(data_dir: Path | None = None, with_history: bool = True) -> AdvData:
    """with_history=False: geçmiş talep tablosu okunmaz.

    Geçmiş veri yalnızca talep tahmini modülünün girdisidir; plan üretimi statik referans
    verilerle çalışır. Final backtest'te tahmin çalıştırılmadığından (şartname Bölüm 2)
    main.py bu dosyayı okumayarak gereksiz G/Ç süresinden kaçınır.
    """
    d = data_dir or DATA_DIR
    tir_cap = {k: int(round(v)) for k, v in load_capacity(d / "tir_capacity.xlsx", "cap").items()}
    return AdvData(
        vehicles=load_vehicles(d / "vehicles.xlsx"),
        lanes=load_lanes(d / "lanes.xlsx"),
        handling_cap={k: float(v) for k, v in load_capacity(d / "handling_capacity.xlsx", "cap").items()},
        tir_cap=tir_cap,
        rentals=load_rentals(d / "kiralik.xlsx"),
        history=load_history(d / "history.xlsx") if with_history else _EMPTY_HISTORY.copy(),
    )
