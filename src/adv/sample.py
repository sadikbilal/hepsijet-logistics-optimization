"""Uydurma örnek veri — yarışma verisi paylaşılmadığı için kodu denemek ve test etmek içindir.

Tarifeler, kapasiteler, kiralık hatlar ve talepler tamamen uydurmadır; yarışma verisiyle
ilgisi yoktur. Yalnızca dosya biçimleri aynıdır. Şehir koordinatları yaklaşıktır.

Çalıştırma:  python -m src.adv.sample     (data/ klasörüne yazar, var olan dosyayı ezmez)
"""
from __future__ import annotations

import math
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from .data import _TIME_COL, DATA_DIR, AdvData, Vehicle
from .input import REQUIRED_COLUMNS

CITIES = {
    "Ankara": (39.9, 32.9), "Antalya": (36.9, 30.7), "Bursa": (40.2, 29.1),
    "Diyarbakır": (37.9, 40.2), "Erzurum": (39.9, 41.3), "İstanbul": (41.0, 29.0),
    "İzmir": (38.4, 27.1), "Konya": (37.9, 32.5), "Samsun": (41.3, 36.3),
    "Trabzon": (41.0, 39.7),
}
# ad: kapasite, kiralık TL/saat, kiralık TL/km, spot TL/saat, spot TL/km, ortalama km/saat
VEHICLES = {
    "Tır": (24000, 450, 22, 800, 45, 62),
    "Kamyon": (13000, 310, 16, 560, 33, 68),
    "Hafif Kamyon": (8000, 240, 13, 430, 26, 70),
    "Kamyonet": (3500, 170, 10, 320, 20, 75),
}
RENTALS = [("İstanbul", "Ankara", 1, "Tır"), ("İzmir", "Bursa", 1, "Kamyon")]
START = date(2026, 1, 5)


def _distance_km(a: str, b: str) -> float:
    (la1, lo1), (la2, lo2) = CITIES[a], CITIES[b]
    p1, p2 = math.radians(la1), math.radians(la2)
    h = (math.sin((p2 - p1) / 2) ** 2
         + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lo2 - lo1) / 2) ** 2)
    return round(1.3 * 2 * 6371 * math.asin(math.sqrt(h)), 1)   # 1,3: yol/kuş uçuşu payı


def _lanes() -> pd.DataFrame:
    rows = []
    for o in CITIES:
        for d in CITIES:
            if o != d:
                km = _distance_km(o, d)
                rows.append({"cikis": o, "varis": d, "mesafe_km": km,
                             "hedef_teslim_gun": 1 if km < 600 else 2,
                             **{_TIME_COL[v]: round(km / spec[5], 2)
                                for v, spec in VEHICLES.items()}})
    return pd.DataFrame(rows)


def sample_data() -> AdvData:
    """Örnek referans veriyi doğrudan bellekte kur."""
    lanes = _lanes().rename(columns={"mesafe_km": "km", "hedef_teslim_gun": "sla_gun",
                                     **{col: f"time_{v}" for v, col in _TIME_COL.items()}})
    return AdvData(
        vehicles={n: Vehicle(n, *map(float, spec[:5])) for n, spec in VEHICLES.items()},
        lanes=lanes.set_index(["cikis", "varis"]),
        handling_cap={c: 90000.0 for c in CITIES},
        tir_cap={c: 6 for c in CITIES},
        rentals=pd.DataFrame(RENTALS, columns=["cikis", "varis", "adet", "arac"]),
        history=pd.DataFrame(columns=["tarih", "cikis", "varis", "saat", "desi"]),
    )


def sample_demand(days: int = 7, scale: float = 1.0, seed: int = 0) -> pd.DataFrame:
    """Planlayıcının iç şemasında rastgele talep: [talep_id, cikis, varis, saat, tarih, desi]."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(days):
        for o in CITIES:
            for d in CITIES:
                if o == d:
                    continue
                for saat, share in ((9, 0.15), (17, 0.85)):
                    desi = float(round(scale * share * rng.lognormal(7.0, 0.8)))
                    if desi > 0:
                        rows.append((o, d, saat, START + timedelta(days=i), desi))
    df = pd.DataFrame(rows, columns=["cikis", "varis", "saat", "tarih", "desi"])
    df.insert(0, "talep_id", [f"D{i + 1:05d}" for i in range(len(df))])
    return df


def write_sample(root: Path | None = None) -> list[Path]:
    """Örnek veriyi data/ altına yarışma dosyalarıyla aynı biçimde yaz."""
    adv = (root / "adv") if root else DATA_DIR
    demand = sample_demand()
    demand = pd.DataFrame({
        "id": demand.talep_id,
        "tarih": demand.tarih.map(lambda x: x.strftime("%d.%m.%Y")),
        "saat": demand.saat.map(lambda h: f"{h:02d}:00"),
        "cikis": demand.cikis, "varis": demand.varis, "desi": demand.desi,
    })
    demand.columns = REQUIRED_COLUMNS
    vehicles = pd.DataFrame(
        [(n, *spec[:5]) for n, spec in VEHICLES.items()],
        columns=["arac", "kapasite", "kiralik_saat", "kiralik_km", "spot_saat", "spot_km"])
    files = {
        adv / "vehicles.xlsx": vehicles,
        adv / "lanes.xlsx": _lanes(),
        adv / "handling_capacity.xlsx": pd.DataFrame({"tm": list(CITIES), "cap": 90000}),
        adv / "tir_capacity.xlsx": pd.DataFrame({"tm": list(CITIES), "cap": 6}),
        adv / "kiralik.xlsx": pd.DataFrame(RENTALS, columns=["cikis", "varis", "adet", "arac"]),
        adv.parent / "one_week_backtest.xlsx": demand,
    }
    existing = [str(p) for p in files if p.exists()]
    if existing:
        raise FileExistsError("Var olan dosyaların üzerine yazılmaz: " + ", ".join(existing))
    adv.mkdir(parents=True, exist_ok=True)
    for path, df in files.items():
        df.to_excel(path, index=False)
    return list(files)


if __name__ == "__main__":
    try:
        for written in write_sample():
            print(written)
    except FileExistsError as e:
        sys.exit(str(e))
