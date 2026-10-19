"""Kısıt ve maliyet doğrulama. Üretilen planın yarışma kurallarına uyumunu denetler."""
from __future__ import annotations

from .costing import rental_cost, spot_cost
from .data_loader import MIN_SPOT_FILL, load_all
from .forecast import forecast
from .optimize import optimize_plan


def validate() -> dict:
    data = load_all()
    fc = forecast(data)
    plan, total = optimize_plan(data, fc)

    issues: list[str] = []
    warnings: list[str] = []

    # 1) Tahmin bütünlüğü
    pairs = set(map(tuple, data.demand[["cikis", "varis"]].drop_duplicates().values))
    fc_pairs = set(map(tuple, fc[["cikis", "varis"]].drop_duplicates().values))
    if not fc_pairs <= pairs:
        issues.append(f"Tahmin geçmişte olmayan hat içeriyor: {fc_pairs - pairs}")
    if (fc.desi < 0).any():
        issues.append("Negatif tahmin değeri var")
    n_days = fc.tarih.nunique()
    if len(fc) != len(pairs) * n_days:
        warnings.append(f"Tahmin satırı {len(fc)} != {len(pairs)}*{n_days}")

    # 2) Kiralık zorunluluğu: her kiralık rota-gününde tanımlı tip/sayı mevcut mu
    for (cikis, varis), grp in data.rentals.groupby(["cikis", "varis"]):
        req = grp.groupby("arac").adet.sum().to_dict()
        for d in fc.tarih.unique():
            got = plan[(plan.cikis == cikis) & (plan.varis == varis)
                       & (plan.tarih == d) & (plan.tip == "Kiralık")]
            got_cnt = got.arac.value_counts().to_dict()
            for arac, adet in req.items():
                if got_cnt.get(arac, 0) != adet:
                    issues.append(f"Kiralık eksik: {cikis}->{varis} {d} {arac} "
                                  f"beklenen {adet} bulunan {got_cnt.get(arac,0)}")

    # 3) Kapasite talebi karşılıyor mu (hat-gün). Politika: talebi < en küçük aracın %10'u
    #    (560 desi) olan kiralıksız hat-günler bilinçli karşılanmaz -> uyarı; gerisi hata.
    thresh = MIN_SPOT_FILL * min(v.capacity for v in data.vehicles.values())
    cap = plan.groupby(["cikis", "varis", "tarih"]).kapasite.sum()
    dem = fc.set_index(["cikis", "varis", "tarih"]).desi
    deficit = (dem - cap.reindex(dem.index).fillna(0))
    short = deficit[deficit > 1e-6]
    tiny = short[short < thresh]
    real = short[short >= thresh]
    if len(real):
        issues.append(f"{len(real)} hat-günde kapasite talebi karşılamıyor "
                      f"(toplam açık {real.sum():.1f} desi)")
    if len(tiny):
        warnings.append(
            f"{len(tiny)} hat-gün politika gereği karşılanmadı (talep <{thresh:.0f} desi, "
            f"spot <%10 olacağından): toplam {tiny.sum():.0f} desi = "
            f"%{100*tiny.sum()/fc.desi.sum():.3f}. Kural-uyumlu (<%10 spot eklenmez)."
        )

    # 4) Spot min %10 doluluk (politika gereği ihlal beklenmiyor)
    spot = plan[plan.tip == "Spot"]
    sub = spot[spot.doluluk < MIN_SPOT_FILL - 1e-6]
    if len(sub):
        issues.append(f"{len(sub)} spot sevkiyat <%10 doluluk (kural ihlali)")

    # 5) Maliyet tutarlılığı (bağımsız yeniden hesap). Uğrama bacakları tek araç-sefer'dir:
    #    sefer bazında grupla, maliyet = tek günlük + tur km (bacak km'lerinin toplamı).
    recomputed = 0.0
    for _, grp in plan.groupby("sefer"):
        v = data.vehicles[grp.arac.iloc[0]]
        tour_km = float(grp.mesafe_km.sum())
        cost_fn = rental_cost if grp.tip.iloc[0] == "Kiralık" else spot_cost
        recomputed += cost_fn(v, tour_km)
    if abs(recomputed - total) > 1.0:
        issues.append(f"Maliyet tutarsız: rapor {total:.2f} vs yeniden hesap {recomputed:.2f}")
    if abs(plan.maliyet.sum() - total) > 1.0:
        issues.append(f"Satır maliyet toplamı {plan.maliyet.sum():.2f} != toplam {total:.2f}")

    report = {
        "total_cost": total,
        "n_plan": len(plan),
        "issues": issues,
        "warnings": warnings,
        "passed": len(issues) == 0,
    }
    _print(report)
    return report


def _print(r: dict) -> None:
    print(f"Toplam maliyet : {r['total_cost']:,.2f} TL")
    print(f"Plan sevkiyat  : {r['n_plan']}")
    print(f"Sonuç          : {'GEÇTI ✅' if r['passed'] else 'KALDI ❌'}")
    for w in r["warnings"]:
        print(f"  ⚠ {w}")
    for i in r["issues"]:
        print(f"  ✗ {i}")


if __name__ == "__main__":
    import sys
    sys.exit(0 if validate()["passed"] else 1)
