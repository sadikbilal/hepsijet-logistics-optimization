"""Gelişmiş aşama çıktı üretimi — Talep-tahmini.xlsx ve Tasima-plani.xlsx (şartname formatı).

Talep-tahmini kolonları: Talep ID | Tarih | Talep Tamamlama Saati | Çıkış TM | Varış TM | Tahmin Edilen Desi
Tasima-plani kolonları: Araç ID | Araç Tipi | Araç türü | Çıkış/Varış TM | Çıkış/Varış Tarihi+Saati |
                        Talep ID | Taşınan Desi | Yolculuk süresi | Varış/Çıkış elleçleme süresi |
                        SLA cezası | Toplam maliyet
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .model import sla_penalty
from .plan import Plan

OUT_DIR = Path(__file__).resolve().parents[2] / "outputs"

# Taşıma planı şeması — şartname Bölüm 5, ad ve sıra birebir. Tek doğruluk kaynağı:
# hem yazımda hem teslim öncesi self-check'te (main.py) bu liste kullanılır.
PLAN_COLUMNS = [
    "Araç ID", "Araç Tipi", "Araç türü",
    "Çıkış Transfer Merkezi", "Varış Transfer Merkezi",
    "Çıkış Tarihi", "Çıkış Saati", "Varış Tarihi", "Varış Saati",
    "Talep ID", "Taşınan Desi", "Yolculuk süresi",
    "Varış elleçleme süresi", "Çıkış Elleçleme süresi",
    "SLA cezası", "Toplam maliyet",
]


def _d(dt) -> str:
    return dt.strftime("%d.%m.%Y")


def _t(dt) -> str:
    return dt.strftime("%H:%M")


def write_forecast(forecast_df: pd.DataFrame, path: Path | None = None) -> Path:
    """forecast_df: [talep_id, cikis, varis, saat, tarih, desi] (tüm satırlar, 0 dahil)."""
    df = forecast_df.copy()
    out = pd.DataFrame({
        "Talep ID": df["talep_id"],
        "Tarih": pd.to_datetime(df["tarih"]).dt.strftime("%d.%m.%Y"),
        "Talep Tamamlama Saati": df["saat"].map(lambda s: f"{int(s):02d}:00"),
        "Çıkış Transfer Merkezi": df["cikis"],
        "Varış Transfer Merkezi": df["varis"],
        "Tahmin Edilen Desi": df["desi"].round(2),
    })
    path = path or (OUT_DIR / "Talep-tahmini.xlsx")
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_excel(path, index=False, engine="xlsxwriter")
    return path


def _display_ids(plan: Plan) -> dict:
    """Her İNEN (dropped) Piece nesnesi -> gösterim Talep ID. Araçlara bölünmüşse D0001-1, -2."""
    ids: dict = {}
    for orig_id, pl in plan.pieces_of.items():
        ordered = sorted(pl, key=lambda pl_: pl_[1].dep)
        if len(ordered) == 1:
            ids[id(ordered[0][0])] = orig_id
        else:
            for i, (piece, _leg) in enumerate(ordered, start=1):
                ids[id(piece)] = f"{orig_id}-{i}"
    return ids


def plan_to_rows(plan: Plan) -> pd.DataFrame:
    ids = _display_ids(plan)
    rows = []
    for leg in plan.legs:
        first = True
        dropped_ids = {id(p) for p in leg.dropped}
        pieces = leg.pieces or [None]
        for piece in pieces:
            if piece is None:      # boş kiralık sefer
                desi, tid, sla = 0.0, "", 0.0
            else:
                desi = round(piece.desi, 2)
                tid = ids.get(id(piece), piece.talep_id)
                # SLA yalnızca parçanın İNDİĞİ bacakta yazılır (uğramada çift sayım olmaz)
                dl = plan.deadline.get(piece.talep_id)
                sla = round(sla_penalty(piece.desi, dl, leg.arr), 2) \
                    if (dl and id(piece) in dropped_ids) else 0.0
            rows.append({
                "Araç ID": leg.vehicle_id,
                "Araç Tipi": leg.arac_tipi,
                "Araç türü": leg.arac,
                "Çıkış Transfer Merkezi": leg.o,
                "Varış Transfer Merkezi": leg.d,
                "Çıkış Tarihi": _d(leg.dep),
                "Çıkış Saati": _t(leg.dep),
                "Varış Tarihi": _d(leg.arr),
                "Varış Saati": _t(leg.arr),
                "Talep ID": tid,
                "Taşınan Desi": desi,
                "Yolculuk süresi": round(leg.travel_h, 3),
                "Varış elleçleme süresi": round(leg.varis_ell_min, 2),
                "Çıkış Elleçleme süresi": round(leg.cikis_ell_min, 2),
                "SLA cezası": sla,
                # işletme maliyeti bacak başına bir kez (ilk satır) — sütun toplamı doğru kalsın
                "Toplam maliyet": round(leg.op_cost, 2) if first else 0.0,
            })
            first = False
    return pd.DataFrame(rows, columns=PLAN_COLUMNS)


def write_plan(plan: Plan, path: Path | None = None) -> Path:
    df = plan_to_rows(plan)
    path = path or (OUT_DIR / "Tasima-plani.xlsx")
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_excel(path, index=False, engine="xlsxwriter")
    return path
