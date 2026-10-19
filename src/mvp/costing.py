"""Maliyet fonksiyonları (TL). Mesafe haversine km, tek yönlü (dönüş hesaba katılmaz)."""
from __future__ import annotations

from .data_loader import Vehicle


def rental_cost(v: Vehicle, dist_km: float) -> float:
    """Kiralık araç maliyeti = günlük kira + km başına * mesafe."""
    return v.rental_daily + v.rental_per_km * dist_km


def spot_cost(v: Vehicle, dist_km: float) -> float:
    """Spot araç maliyeti = sabit günlük + km başına * mesafe."""
    return v.spot_daily + v.spot_per_km * dist_km
