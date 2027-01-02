"""Planlayıcı, iyileştirme ve doğrulayıcı testleri — uydurma örnek veriyle çalışır."""
import copy
from datetime import timedelta

import pytest

from src.adv.data import load_all
from src.adv.improve import Improver, improve_plan
from src.adv.input import load_demand
from src.adv.plan import build_plan
from src.adv.sample import sample_data, sample_demand, write_sample
from src.adv.validate import validate


@pytest.fixture(scope="module")
def data():
    return sample_data()


@pytest.fixture(scope="module")
def demand():
    return sample_demand(days=3)


@pytest.fixture(scope="module")
def plan(data, demand):
    return build_plan(data, demand)


@pytest.fixture(scope="module")
def improved(data, plan, demand):
    return improve_plan(data, plan, demand, seconds=0, iterations=600)


def test_constructive_plan_is_valid(data, plan, demand):
    res = validate(data, plan, demand)
    assert res["errors"] == []
    assert res["total_cost"] == pytest.approx(plan.total_cost, abs=1)


def test_improvement_is_valid_and_cheaper(data, plan, improved, demand):
    res = validate(data, improved, demand)
    assert res["errors"] == []
    assert res["total_cost"] < 0.95 * plan.total_cost
    assert res["total_cost"] == pytest.approx(improved.total_cost, abs=1)


def test_search_tracks_the_real_cost(data, plan, demand):
    search = Improver(data, plan, demand, seed=1)
    assert search.cost == pytest.approx(plan.total_cost, abs=1)
    result = search.run(seconds=0, iterations=200)
    assert search.cost == pytest.approx(result.total_cost, abs=1)


def test_same_seed_gives_the_same_plan(data, plan, demand, improved):
    again = improve_plan(data, plan, demand, seconds=0, iterations=600)
    assert again.total_cost == improved.total_cost


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_tight_capacity_is_respected(demand, seed):
    tight = sample_data()
    tight.handling_cap = {c: 26000.0 for c in tight.handling_cap}
    tight.tir_cap = {c: 2 for c in tight.tir_cap}
    plan = build_plan(tight, demand)
    assert validate(tight, plan, demand)["errors"] == []
    better = improve_plan(tight, plan, demand, seconds=0, iterations=300, seed=seed)
    assert validate(tight, better, demand)["errors"] == []


def _errors(data, demand, plan, change):
    broken = copy.deepcopy(plan)
    change(broken)
    return " ".join(validate(data, broken, demand)["errors"])


def test_validator_catches_broken_plans(data, demand, plan):
    spot = next(i for i, leg in enumerate(plan.legs) if not leg.kiralik)

    def early(p):
        for leg in [x for x in p.legs if x.vehicle_id == p.legs[spot].vehicle_id]:
            leg.dep -= timedelta(days=3)
            leg.arr -= timedelta(days=3)

    def lost(p):
        p.legs[spot].dropped[0].desi -= 5

    def missing_rental(p):
        p.legs.remove(next(leg for leg in p.legs if leg.kiralik))

    assert "hazır olmadan" in _errors(data, demand, plan, early)
    assert "Eksik/fazla teslim" in _errors(data, demand, plan, lost)
    assert "Kiralık eksik" in _errors(data, demand, plan, missing_rental)


def test_sample_files_match_the_loader(tmp_path, data):
    write_sample(tmp_path)
    loaded = load_all(tmp_path / "adv", with_history=False)
    assert loaded.vehicles == data.vehicles
    assert loaded.km("Ankara", "Konya") == data.km("Ankara", "Konya")
    demand = load_demand(tmp_path / "one_week_backtest.xlsx", loaded)
    assert demand["desi"].sum() == pytest.approx(sample_demand()["desi"].sum())
    with pytest.raises(FileExistsError):
        write_sample(tmp_path)
