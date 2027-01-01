"""Çekirdek doğruluk testleri."""
import pytest

from src.mvp.costing import rental_cost, spot_cost
from src.mvp.data_loader import DATA_DIR, Vehicle, load_all
from src.mvp.distance import haversine
from src.mvp.optimize import _choose_spot, solve_route_day

needs_data = pytest.mark.skipif(
    not (DATA_DIR / "koordinatlar.xlsx").exists(), reason="yarışma verisi paylaşılmıyor")


def test_haversine_known_distance():
    # İstanbul - Ankara ~ 350 km kuş uçuşu
    d = haversine(41.0082, 28.9784, 39.9334, 32.8597)
    assert 330 < d < 380


def test_cost_functions():
    v = Vehicle("Tır", 22400, 7000, 13, 11700, 25)
    assert rental_cost(v, 100) == 7000 + 13 * 100
    assert spot_cost(v, 100) == 11700 + 25 * 100


@needs_data
def test_choose_spot_covers_demand():
    veh = load_all().vehicles
    counts = _choose_spot(30000, 200, veh)
    cap = sum(veh[t].capacity * n for t, n in counts.items())
    assert cap >= 30000


@needs_data
def test_route_day_rental_mandatory_and_capacity():
    data = load_all()
    veh = data.vehicles
    dist = float(data.dist.loc["İstanbul", "Yalova"])
    rentals = data.rentals_for("İstanbul", "Yalova")  # 2 Tır
    rows, cost = solve_route_day(None, "İstanbul", "Yalova", 60000, dist, rentals, veh)
    kiralik = [r for r in rows if r.tip == "Kiralık"]
    assert len(kiralik) == 2 and all(r.arac == "Tır" for r in kiralik)
    assert sum(r.kapasite for r in rows) >= 60000
    assert cost > 0


@needs_data
def test_spot_min_fill_for_large_demand():
    data = load_all()
    rows, _ = solve_route_day(None, "Mersin", "Eskişehir", 50000,
                              float(data.dist.loc["Mersin", "Eskişehir"]),
                              [], data.vehicles)
    for r in rows:
        if r.tip == "Spot":
            assert r.doluluk >= 0.10 - 1e-6
