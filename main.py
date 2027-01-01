#!/usr/bin/env python3
"""TEKNOFEST 2026 Lojistik Anahat Optimizasyonu — final backtest giriş noktası.

Şartname Bölüm 3: `python main.py` argümansız, etkileşimsiz, uçtan uca çalışır.
Sadece OPTİMİZASYON adımını koşar (Bölüm 2) — talep tahmini modülü çağrılmaz,
import bile edilmez.

Akış:  talep tablosu (Bölüm 4)  →  taşıma planı (Bölüm 5)  →  şema self-check

Yapıcı plan, yarışmadan sonra eklenen iyileştirme aramasıyla 60 saniye boyunca ucuzlatılır.
Süre `--improve-seconds` ile değişir; 0 verilirse yarışmada teslim edilen plan üretilir.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.adv.data import load_all                                  # noqa: E402
from src.adv.export import PLAN_COLUMNS, write_plan                # noqa: E402
from src.adv.improve import improve_plan                       # noqa: E402
from src.adv.input import load_demand, resolve_input_path          # noqa: E402
from src.adv.plan import build_plan                                # noqa: E402
from src.adv.validate import validate                              # noqa: E402

OUT_DIR = ROOT / "outputs"
OUT_FILE = OUT_DIR / "Tasima-plani.xlsx"


def force_utf8_stdio() -> None:
    """stdout/stderr'i UTF-8'e sabitler.

    Windows'ta çıktı bir dosyaya ya da boruya yönlendirildiğinde metin akışı
    konsol kod sayfasına (Türkçe kurulumda cp1254) düşer; bu akışta `→` gibi
    karakterler UnicodeEncodeError fırlatıp koşuyu daha plan kurulmadan
    düşürür. Yalnızca raporlama akışını etkiler, hesaba dokunmaz.
    """
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError, OSError):
            pass   # akış yeniden yapılandırılamıyorsa (ör. test yakalaması) olduğu gibi bırak


def check_schema(path: Path) -> None:
    """Yazılan dosyayı geri okuyup kolon ad/sıra/sayısını şartnameyle karşılaştır."""
    import pandas as pd

    cols = list(pd.read_excel(path, sheet_name=0, engine="calamine", nrows=0).columns)
    if cols != PLAN_COLUMNS:
        raise RuntimeError(
            "Çıktı şeması şartnameyle uyuşmuyor.\n"
            f"  beklenen ({len(PLAN_COLUMNS)}): {PLAN_COLUMNS}\n"
            f"  yazılan  ({len(cols)}): {cols}"
        )


def main() -> int:
    force_utf8_stdio()
    parser = argparse.ArgumentParser(description="Haftalık taşıma planını üret.")
    parser.add_argument("--improve-seconds", type=float, default=60.0,
                        help="iyileştirme araması süresi (0: kapalı)")
    args = parser.parse_args()
    t0 = time.perf_counter()

    input_path = resolve_input_path(ROOT)
    print(f"Girdi: {input_path}")

    data = load_all(with_history=False)   # tahmin girdisi okunmaz (Bölüm 2)
    demand_all = load_demand(input_path, data)
    demand = demand_all[demand_all.desi > 0].copy()
    days = sorted(demand_all["tarih"].unique())
    print(f"Talep: {len(demand_all)} satır, {len(demand)} taşınabilir, "
          f"{demand['desi'].sum():,.0f} desi | dönem: {days[0]} → {days[-1]} ({len(days)} gün)")

    plan = build_plan(data, demand)
    if args.improve_seconds > 0:
        print(f"Yapıcı plan: {plan.total_cost:,.0f} TL | iyileştiriliyor "
              f"({args.improve_seconds:.0f} s)")
        plan = improve_plan(data, plan, demand, args.improve_seconds)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = write_plan(plan, OUT_FILE)
    check_schema(path)

    res = validate(data, plan, demand)
    runtime = time.perf_counter() - t0
    print(f"Plan: {len(plan.legs)} bacak | op {plan.op_cost:,.0f} + SLA {plan.sla_cost:,.0f}"
          f" = TOPLAM {plan.total_cost:,.0f} TL")
    print(f"Doğrulama: {'GEÇTI' if res['ok'] else 'İHLAL VAR'}")
    for e in res["errors"][:10]:
        print(f"  ihlal: {e}", file=sys.stderr)
    print(f"Çıktı: {path}")
    print(f"Süre: {runtime:.1f} s")
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
