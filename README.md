# Line-Haul Logistics Optimization: TEKNOFEST 2026 × Hepsiburada / HepsiJET

ML demand forecasting plus capacity-aware vehicle planning for a national parcel line-haul network.

**Result:** 4th in Turkey in the final of the TEKNOFEST 2026 *AI-Supported Logistics Trunk Line Optimization* competition (500+ applicants). Team **Ayzek GraphSentinel**.

> This is a curated public subset of a private team repository. Competition data (demand history, vehicle tariffs, lane matrices, capacities) is **not included**, so the results below cannot be reproduced from this repo. A generator for made-up sample data is included, so the planner can still be run and tested. The planner is co-authored with Ehlinaz Gümüş and included with her permission (see [Credits](#credits)).

## Problem

- 18 transfer centres (TMs), 306 directed lanes (18 × 17).
- Each lane has two fixed demand release times per day (09:00 and 17:00), measured in *desi* (volumetric weight).
- **Forecast** one week of demand per lane and slot.
- **Plan** which vehicle carries which load, on which day and route, at minimum cost. The plan must respect:
  - vehicle capacity
  - daily handling capacity per TM
  - daily truck-slot capacity per TM
  - mandatory rental fleets that depart every day, whether loaded or not
- Lateness is a soft constraint: delivery past the SLA deadline costs `0.4 TL × desi × late hour`.
- Cost model: `hourly rate × usage time + km × per-km rate`, with separate rental and spot tariffs.

About 82 % of operating cost came from the per-km component, which does not depend on load. So the real lever was **filling vehicles**, not finding shorter routes.

## Approach

```mermaid
flowchart LR
    A[Demand history] --> B[LightGBM global model<br/>lane × slot series]
    B --> C[Weekly forecast<br/>4,046 rows]
    C --> D[Capacity-aware constructive planner]
    D --> D1[Mandatory rentals<br/>dual-slot loading]
    D --> D2[Multi-day consolidation<br/>interval point-cover]
    D --> D3[Milk-run routing<br/>+ route local search]
    D --> D4[Full-truck carve-out]
    D1 & D2 & D3 & D4 --> E[Transport plan]
    E --> F[Independent validator<br/>recomputes every constraint]
    F --> G[Spec-exact Excel export]
```

1. **Forecast** (`src/adv/forecast.py`)
   - One global LightGBM model over all (origin, destination, slot) series.
   - Features: lags (1, 2, 3, 7, 14 days), rolling mean and std, calendar features, 2026 holiday and holiday-eve flags.
   - Target is `log1p(desi)`. Prediction is recursive, with a per-lane p99 clip.
   - Hold-out WAPE ≈ 0.289; the holiday flags brought it down from 0.311.
2. **Cost and time model** (`src/adv/model.py`)
   - Each leg is load handling, then travel, then unload handling. Handling takes 0.01 min per desi.
   - SLA lateness is rounded up to the hour.
3. **Planner** (co-authored). A solver-free constructive heuristic with two live capacity ledgers:
   - Mandatory rentals depart at 17:00 so they can carry both slots. Rental utilisation rose from 8 % to 37 %.
   - Interval point-cover merges each lane's demand windows into as few departures as the SLA allows.
   - Milk runs: each origin's daily destinations are chained with nearest-neighbour routing.
   - Route order is improved with or-opt / 2-opt local search on the true objective (operating cost + SLA penalty). Splitting a route costs an extra vehicle, so routes are split recursively only when that extra cost is outweighed.
   - Full spot trucks are carved out for lanes with enough volume.
4. **Validation** (`src/adv/validate.py`)
   - Recomputes the plan independently of the planner.
   - Checks vehicle capacity, handling and truck quotas, rental rules, cost consistency and demand accounting.
   - Final plan: **0 constraint violations**.
5. **Robust input** (`src/adv/input.py`). The final round ran on a surprise input file. The loader therefore:
   - matches columns by name, by token and by content
   - finds a shifted header row
   - derives missing IDs and hours
   - tolerates malformed rows

An earlier **MVP stage** (`src/mvp/`) used a LightGBM forecast plus an **OR-Tools CP-SAT** vehicle-mix model per lane and day. We replaced it with the constructive planner once time-of-day, consolidation and capacities entered the problem.

**Numbers (advanced stage, own forecast):**
- Total cost ≈ 12.05 M TL: 11.78 M TL operating + 0.26 M TL SLA.
- Consolidation cut cost by 42 % against direct-only shipping (≈ 20.8 M TL).
- End-to-end runtime ≈ 8 s.

## After the competition: spending the runtime on cost

The jury's feedback in the final was that we had the fastest algorithm among the finalists and also the most expensive plan. Speed was never the scoring criterion; plan cost was. We had treated runtime as something to minimise instead of a budget to spend.

`src/adv/improve.py` fixes that. It takes the constructive plan and runs a large neighborhood search with simulated annealing: pick a few related routes from one origin, remove some of their stops and put each one back where it costs least. It also uses two options the constructive planner leaves out:

- trucks (Tır) can run multi-stop routes while the daily quota allows it
- freight can move into the unused space of the mandatory rental vehicles

Measured on the competition data, which is not in this repo:

| Plan | Cost (M TL) | Change |
|---|---|---|
| Submitted in the final | 12.05 | |
| + 10 s search | 9.15 – 9.29 | −23 to −24 % |
| + 60 s search | 8.91 – 8.94 | −26 % |
| + 300 s search | 8.77 – 8.88 | −26 to −27 % |

Ranges cover three random seeds on one desktop CPU core. On two other rehearsal inputs, a busy week and a ten-day period, 60 s of search saved 29 %. Every plan passes the validator with 0 violations.

These results came after the competition and did not count towards our ranking.

The validator now also checks that freight is ready before it is loaded, that every shipment arrives in full at the right place, and that vehicle legs connect. This exposed a bug in the planner: on very busy days, overflow freight could leave before its release time. That is fixed, and the submitted plan is unchanged.

## Tech stack

Python 3.11+ · pandas · LightGBM · OR-Tools CP-SAT (MVP) · openpyxl / python-calamine / xlsxwriter · pytest

## Structure

```
src/adv/              advanced + final stage
  data.py             static reference data loaders (vehicles, lanes, capacities, rentals)
  input.py            fault-tolerant demand-file parser (final round input contract)
  model.py            time + cost model: legs, milk-run legs, SLA penalty
  forecast.py         LightGBM demand forecast + backtest
  plan.py             constructive planner + local search (co-authored)
  improve.py          improvement search (LNS) on top of the constructive plan
  sample.py           made-up sample data for running and testing
  pipeline.py         forecast → plan → validate → export
  validate.py         independent plan validator
  export.py           spec-exact Excel output (16-column transport plan)
src/mvp/              MVP stage: haversine distances, CP-SAT vehicle mix, LightGBM forecast
main.py               final-round entry point: demand file → transport plan → schema self-check
tests/test_adv.py     planner, search and validator tests on sample data
tests/test_core.py    MVP unit tests (some need the competition data files)
```

## Running

```bash
pip install -e ".[dev]"
python -m src.adv.sample               # write sample data to data/
python main.py                         # plan + 60 s improvement search
python main.py --improve-seconds 0     # constructive plan only
pytest
```

## My role

Team captain; my focus was optimisation, the planning algorithm and validation. I wrote:
- the data layer, cost/time model, input parser, validator and export
- most of the forecasting code
- the MVP-stage CP-SAT optimizer
- the base constructive planner: rental dispatch, consolidation and capacity ledgers
- the test suite
- the improvement search, added after the competition

## Credits

- **Ehlinaz Gümüş** led machine learning and demand forecasting. In `src/adv/forecast.py` the holiday features are hers. She also co-authored the planner's route-level optimisation:
  - SLA-aware stop ordering with or-opt / 2-opt local search
  - cost-guided route splitting
  - full-truck carve-out
  - rental dual-slot loading improvements

  Her planner code is included with her permission. She also built the live demo server, the decision-support dashboard and the final presentation, which are not included here.
- Advisor: Asst. Prof. Dr. Sema Servi.
- Built within AYZEK, the Selçuk University AI & Algorithms Community.
