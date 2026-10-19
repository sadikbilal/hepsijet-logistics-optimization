"""Yarışma veri setlerini yükleme, normalize etme ve türetilmiş yapıları hazırlama.

Girdiler (data/):
- koordinatlar.xlsx           : TM enlem/boylam
- arac_kapasite_maliyet.xlsx  : araç tipi kapasite + kiralık/spot maliyetleri
- kiralik_araclar.xlsx        : rota bazlı sabit kiralık filo
- desi_talep.xlsx             : geçmiş günlük desi talebi (O->D)
"""
from __future__ import annotations

import unicodedata
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from .distance import build_distance_matrix

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
EXCEL_EPOCH = date(1899, 12, 30)  # 46023 -> 2026-01-01

# Tahmin hedefi: 11-17 Mayıs 2026 (7 gün), şartname soru-cevap.
FORECAST_START = date(2026, 5, 11)
FORECAST_DAYS = 7
FORECAST_DATES = [FORECAST_START + timedelta(days=i) for i in range(FORECAST_DAYS)]

MIN_SPOT_FILL = 0.10  # spot araç minimum %10 doluluk kısıtı (FAQ #1)


def norm_tm(name: str) -> str:
    """TM adını dosyalar arası tutarlı bir anahtara çevir (whitespace + NFC)."""
    return unicodedata.normalize("NFC", str(name).strip())


def _to_date(value) -> date:
    """Excel seri numarası veya tarih değerini date'e çevir."""
    if isinstance(value, (pd.Timestamp,)):
        return value.date()
    if hasattr(value, "date") and not isinstance(value, (int, float)):
        return value.date()
    return EXCEL_EPOCH + timedelta(days=int(value))


@dataclass(frozen=True)
class Vehicle:
    name: str
    capacity: float          # desi
    rental_daily: float      # kiralık günlük kira (TL)
    rental_per_km: float     # kiralık km başına (TL)
    spot_daily: float        # spot sabit günlük (TL)
    spot_per_km: float       # spot km başına (TL)


@dataclass
class CompetitionData:
    coords: pd.DataFrame                      # index=TM, cols=[enlem, boylam]
    dist: pd.DataFrame                        # TM x TM, km (haversine)
    vehicles: dict[str, Vehicle]              # araç adı -> Vehicle
    demand: pd.DataFrame                      # cols=[cikis, varis, tarih, desi]
    rentals: pd.DataFrame                     # cols=[cikis, varis, adet, arac]

    @property
    def tms(self) -> list[str]:
        return self.coords.index.tolist()

    def rentals_for(self, cikis: str, varis: str) -> list[tuple[str, int]]:
        """Bir rota için tanımlı (araç tipi, adet) listesi."""
        m = self.rentals[(self.rentals.cikis == cikis) & (self.rentals.varis == varis)]
        return list(zip(m.arac, m.adet.astype(int)))


def load_coords(path: Path | None = None) -> pd.DataFrame:
    df = pd.read_excel(path or DATA_DIR / "koordinatlar.xlsx")
    df.columns = ["tm", "enlem", "boylam"]
    df["tm"] = df["tm"].map(norm_tm)
    return df.set_index("tm")[["enlem", "boylam"]].astype(float)


def load_vehicles(path: Path | None = None) -> dict[str, Vehicle]:
    df = pd.read_excel(path or DATA_DIR / "arac_kapasite_maliyet.xlsx")
    df.columns = ["name", "capacity", "rental_daily", "rental_per_km", "spot_daily", "spot_per_km"]
    out: dict[str, Vehicle] = {}
    for r in df.itertuples(index=False):
        out[norm_tm(r.name)] = Vehicle(
            name=norm_tm(r.name),
            capacity=float(r.capacity),
            rental_daily=float(r.rental_daily),
            rental_per_km=float(r.rental_per_km),
            spot_daily=float(r.spot_daily),
            spot_per_km=float(r.spot_per_km),
        )
    return out


def load_rentals(path: Path | None = None) -> pd.DataFrame:
    df = pd.read_excel(path or DATA_DIR / "kiralik_araclar.xlsx")
    df.columns = ["cikis", "varis", "adet", "arac"]
    df["cikis"] = df["cikis"].map(norm_tm)
    df["varis"] = df["varis"].map(norm_tm)
    df["arac"] = df["arac"].map(norm_tm)
    df["adet"] = df["adet"].astype(int)
    return df


def load_demand(path: Path | None = None) -> pd.DataFrame:
    df = pd.read_excel(path or DATA_DIR / "desi_talep.xlsx")
    df.columns = ["cikis", "varis", "tarih", "desi"]
    df["cikis"] = df["cikis"].map(norm_tm)
    df["varis"] = df["varis"].map(norm_tm)
    df["tarih"] = df["tarih"].map(_to_date)
    df["desi"] = df["desi"].astype(float)
    return df.sort_values(["cikis", "varis", "tarih"]).reset_index(drop=True)


def load_all() -> CompetitionData:
    coords = load_coords()
    return CompetitionData(
        coords=coords,
        dist=build_distance_matrix(coords),
        vehicles=load_vehicles(),
        demand=load_demand(),
        rentals=load_rentals(),
    )
