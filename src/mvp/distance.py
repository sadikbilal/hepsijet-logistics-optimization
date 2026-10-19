"""Haversine (kuş uçuşu) mesafe hesabı ve TM mesafe matrisi.

Şartname soru-cevap: mesafeler kuş uçuşu / haversine ile hesaplanmalıdır.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

EARTH_RADIUS_KM = 6371.0088


def haversine(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """İki nokta arası kuş uçuşu mesafe (km)."""
    rlat1, rlon1, rlat2, rlon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    dlat = rlat2 - rlat1
    dlon = rlon2 - rlon1
    a = np.sin(dlat / 2) ** 2 + np.cos(rlat1) * np.cos(rlat2) * np.sin(dlon / 2) ** 2
    return float(2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(a)))


def build_distance_matrix(coords: pd.DataFrame) -> pd.DataFrame:
    """coords: index=TM adı, kolonlar=['enlem','boylam']. Dönüş: TM×TM km matrisi."""
    tms = coords.index.tolist()
    lat = coords["enlem"].to_numpy()
    lon = coords["boylam"].to_numpy()
    rlat = np.radians(lat)[:, None]
    rlon = np.radians(lon)[:, None]
    dlat = rlat - rlat.T
    dlon = rlon - rlon.T
    a = np.sin(dlat / 2) ** 2 + np.cos(rlat) * np.cos(rlat.T) * np.sin(dlon / 2) ** 2
    km = 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(a))
    return pd.DataFrame(km, index=tms, columns=tms)
