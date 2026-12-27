# kz-fogcast

[![CI](https://github.com/knspvd98/kz-fogcast/actions/workflows/ci.yml/badge.svg)](https://github.com/knspvd98/kz-fogcast/actions/workflows/ci.yml)
[![Deploy Pages](https://github.com/knspvd98/kz-fogcast/actions/workflows/deploy-pages.yml/badge.svg)](https://github.com/knspvd98/kz-fogcast/actions/workflows/deploy-pages.yml)
[![Live Inference](https://github.com/knspvd98/kz-fogcast/actions/workflows/live-inference.yml/badge.svg)](https://github.com/knspvd98/kz-fogcast/actions/workflows/live-inference.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-black.svg)](LICENSE)

Calibrated hourly probabilities of fog, low visibility, and low cloud ceiling (`CAT-LOW`, `LIFR`, `IFR`) across **19 Kazakhstan airports**, fusing operational `NOAA GFS 0.25°`, `ECMWF IFS ENS 0.25°` (51 members), and causal `METAR/SPECI` observations.

**Live dashboard:** https://knspvd98.github.io/kz-fogcast/  
**Prospective logger:** https://github.com/knspvd98/kz-taf-logger

> Research prototype. Not certified for operational flight dispatch.

---

## Key Results at a Glance

All numbers below are generated verbatim from reproducible scripts and committed artifacts in [`data/eval/`](data/eval/).

| Evaluation | Period & Sample | Model | Key Metrics (LIFR: VIS <1600 m or ceiling <500 ft) |
| :--- | :--- | :--- | :--- |
| **Kazakhstan 19-airport holdout** *(retrospective, inspected during dev)* | `2025-05` – `2026-12`<br>`1,661,855` rows | `v2_routed` (`GFS + IFS + METAR`) | **Brier `0.02912`** · BSS vs clim **`+20.9%`** · BSS vs persist **`+43.4%`** · **PR-AUC `0.4570`** · **ROC-AUC `0.9425`** · **ECE `0.0018`** |
| **Kazakhstan vs official TAFs** *(strict `dbPopTime <= issue_time`)* | `2026-11-27` – `2026-12-27`<br>`25,563` rows / `10,596` unique h | `v2_routed` *(frozen `2025-04-30`)*<br>vs 3-state oracle TAF | All rows: **Brier `0.07082`** vs `0.08158` (**`Δ = +0.01076`**, day-blocked `p = 0.0034` two-sided)<br>Unique h: **`0.05918`** vs `0.07194` (**`p < 0.0001`**) · **PR-AUC `0.5198`** vs `0.2569` |
| **8 unseen foreign airports** *(4 regions, zero retraining, `LOSO OOS`)* | `2025-12` – `2026-11` (exact 12m)<br>`490,376` rows / `68,570` unique h | Frozen `nowcast` *(marginalized over 19 KZ stations)* | All rows: **ROC-AUC `0.9093`** · zero-shot BSS **`+20.4%`** · OOS prior-shift BSS **`+29.9%`**<br>Unique h: **ROC-AUC `0.9361`** · **PR-AUC `0.5333`** · OOS prior-shift BSS **`+39.7%`** |
| **365-day `KJFK` vs US NWS TAFs** *(zero US training data, `LOSO OOS`)* | `2025-12` – `2026-11` (exact 12m)<br>`34,926` rows / `8,733` unique h | Frozen `nowcast` vs `nws_taf_loso_3state` | **Brier parity**: `0.02068` vs `0.01977` (`p = 0.56`, no sig. difference)<br>**Wins**: **LogLoss `0.07783`** vs `0.09344` (`−16.7%`) · **PR-AUC `0.4495`** (ZS) vs `0.3153` · **ROC-AUC `0.9430`** vs `0.6588` |

---

## Detailed Scientific Evidence

### 1. Kazakhstan 19-Airport Holdout (`data/eval/holdout_metrics.json`)

| Model | Brier ↓ | BSS vs Clim ↑ | BSS vs Persist ↑ | PR-AUC ↑ | ROC-AUC ↑ | ECE ↓ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `climatology` | 0.03682 | 0.0% | +28.4% | 0.1962 | 0.8489 | 0.0037 |
| `persistence` | 0.05140 | −39.6% | 0.0% | 0.1180 | 0.6238 | 0.0306 |
| `raw_gfs_heuristic` | 0.06683 | −81.5% | −30.0% | 0.1051 | 0.6517 | 0.0641 |
| `pure_nwp_ml` (`GFS` only) | 0.03163 | +14.1% | +38.5% | 0.3706 | 0.9276 | 0.0037 |
| `nowcast_ml` (`GFS + METAR`) | 0.03031 | +17.7% | +41.0% | 0.4202 | 0.9357 | 0.0033 |
| **`v2_routed` (`GFS + IFS + METAR`)** | **0.02912** | **+20.9%** | **+43.4%** | **0.4570** | **0.9425** | **0.0018** |

Per-category `v2_routed` performance:
- **`CAT-LOW`** (`<800 m` / `<200 ft`, base rate `1.64%`): Brier `0.01341`, BSS `+13.8%`, PR-AUC `0.2847`, ROC-AUC `0.9498`, ECE `0.0019`
- **`LIFR`** (`<1600 m` / `<500 ft`, base rate `4.22%`): Brier `0.02912`, BSS `+20.9%`, PR-AUC `0.4570`, ROC-AUC `0.9425`, ECE `0.0018`
- **`IFR or worse`** (`<5000 m` / `<1000 ft`, base rate `10.07%`): Brier `0.05277`, BSS `+27.9%`, PR-AUC `0.6599`, ROC-AUC `0.9376`, ECE `0.0012`

### 2. Kazakhstan December 2026 Duel vs Official TAFs (`data/eval/dec2026_taf_duel.json`)

Evaluated across **all 19 airports** (`31` days, `1,989` unique AWC bulletins committed at [`data/eval/awc_taf_dec2026.jsonl`](data/eval/awc_taf_dec2026.jsonl)). Pairing strictly enforces `dbPopTime <= model_issue_time`, prior-TAF causal fallback, conservative `BECMG` worsening from interval start, and `CNL` cancellation order.

- **All forecast-hour rows (`n = 25,563`, LIFR `10.45%`)**:
  - `v2_routed`: Brier **`0.07082`**, LogLoss **`0.24066`**, PR-AUC **`0.4695`**, ROC-AUC **`0.8678`**
  - `TAF 3-state oracle` *(fit in-sample)*: Brier `0.08158`, LogLoss `0.28275`, PR-AUC `0.2540`, ROC-AUC `0.7559`
  - `TAF base (0.05 / 0.95)`: Brier `0.09474`, LogLoss `0.35307`, PR-AUC `0.1869`, ROC-AUC `0.5876`
  - Day-blocked bootstrap (`B = 10,000`): `ΔBrier = +0.01076` (95% CI `[+0.00362, +0.01877]`, **two-sided `p = 0.0034`**)
- **Per-horizon breakdown** ([`data/eval/dec2026_taf_breakdown.json`](data/eval/dec2026_taf_breakdown.json), half-open bins, zero dropped rows):
  - `(0, 6h]` (`10,469` rows): `0.05875` vs `0.07096` (`Δ = +0.01221`, PR-AUC `0.5143` vs `0.2530`)
  - `(6, 12h]` (`7,929` rows): `0.07494` vs `0.08315` (`Δ = +0.00822`, PR-AUC `0.4188` vs `0.2501`)
  - `(12, 24h]` (`7,165` rows): `0.08390` vs `0.09462` (`Δ = +0.01072`, PR-AUC `0.4408` vs `0.2650`)
- Wins **`17 / 19`** airports vs the global 3-state TAF oracle (`10 / 19` vs a harsh 57-parameter per-airport in-sample oracle).

### 3. 12-Month Out-of-Sample Foreign Transfer (`data/eval/foreign_1y_validation.json`)

Exact 12-month window (`2025-12-01` – `2026-11-30`), zero retraining, marginalized over all 19 KZ `station_idx` values (so unseen airports do not impersonate Almaty `UAAA`). Both climatology and 1-parameter prior-shift recalibration are strictly **out-of-sample** (`LOSO` and chronological `H1 → H2`).

<details>
<summary>Per-airport breakdown across all 8 unseen airports (click to expand)</summary>

| Airport | Region | Rows | LIFR Rate | ROC-AUC | PR-AUC | Zero-Shot BSS | OOS `LOSO` PS BSS |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `UCFO` Osh | Central Asia | 62,533 | 10.9% | 0.9180 | 0.5763 | +38.4% | **+40.4%** |
| `UCFM` Bishkek | Central Asia | 62,546 | 7.5% | 0.9343 | 0.5418 | +38.2% | **+37.3%** |
| `KJFK` New York | North America | 62,455 | 2.8% | 0.9357 | 0.4143 | +18.9% | **+22.8%** |
| `EDDF` Frankfurt | Europe | 62,604 | 3.0% | 0.9370 | 0.3465 | +13.6% | **+22.5%** |
| `LIML` Milan Linate | Europe | 62,008 | 4.4% | 0.8848 | 0.2428 | +7.6% | **+15.7%** |
| `EGLL` London Heathrow | Europe | 61,816 | 2.3% | 0.9061 | 0.2370 | −29.5% | **+8.4%** |
| `KSFO` San Francisco | North America (marine) | 62,561 | 0.49% | 0.7683 | 0.0121 | −236.8% | **−1.5%** |
| `OMDB` Dubai | Middle East (desert) | 53,853 | 0.26% | 0.9032 | 0.0664 | −61.9% | **−2.5%** |

</details>

### 4. 365-Day `KJFK` Duel vs Official US NWS TAFs (`data/eval/kjfk_1y_vs_taf.json`)

Using **all 12/12 months** of official US National Weather Service TAFs from IEM (`21,268` unique TAF lines, `PROB30` strictly separated from prevailing `BASE`, exact synoptic `00/06/12/18 UTC + 30h` expiration).

- **All forecast-hour rows (`n = 34,926`, `365` days, LIFR `2.82%`)**:
  - `kz_oos_prior_shift`: Brier `0.02068`, LogLoss **`0.07783`**, PR-AUC `0.4197`, ROC-AUC `0.9366`
  - `kz_zero_shot`: Brier `0.02160`, LogLoss `0.08138`, PR-AUC **`0.4495`**, ROC-AUC **`0.9430`**
  - `nws_taf_loso_3state` *(out-of-sample)*: Brier **`0.01977`**, LogLoss `0.09344`, PR-AUC `0.3153`, ROC-AUC `0.6588`
  - `nws_taf_base (0.05 / 0.95)`: Brier `0.02190`, LogLoss `0.11478`, PR-AUC `0.3167`, ROC-AUC `0.7180`
  - Day-blocked bootstrap (`kz_oos_prior_shift` vs `nws_taf_loso_3state`): `ΔBrier = −0.00091` (95% CI `[−0.00411, +0.00231]`, **two-sided `p = 0.5588`** — statistical tie on Brier, while KZ decisively wins LogLoss, PR-AUC, and ROC-AUC).
- **Unique valid hours (`n = 8,733`, nowcast `0.75–5.75h`)**: Brier `0.01772` vs `0.01677` (`p = 0.5242`), LogLoss **`0.06622`** vs `0.07875`, PR-AUC **`0.5499`** (ZS `0.5765`) vs `0.4312`, ROC-AUC **`0.9558`** (ZS `0.9601`) vs `0.7597`.

---

## Architecture

```mermaid
flowchart LR
  A["NOAA GFS 0.25°<br/>(dynamical.org, CC BY 4.0)"] --> D["Physics & Stagnation Features<br/>(T80−T2 inversion, T−Td, calm streak)"]
  B["ECMWF IFS ENS 0.25°<br/>(51 members)"] --> D
  C["METAR / SPECI<br/>(AWC / IEM, +15m causal cutoff)"] --> D
  D --> E["LightGBM + Horizon Calibration<br/>+ Monotonicity (CAT-LOW ≤ LIFR ≤ IFR)"]
  E --> F["GitHub Actions 6h Live Inference<br/>(SHA-256 verified model-v2)"]
  F --> G["GitHub Pages React UI<br/>& FastAPI / Docker"]
  H["kz-taf-logger<br/>(19 KZ + 5 foreign airports)"] --> I["Live Prospective Scorecard<br/>(activates ≥24h, ≥7d, ≥10 LIFR)"]
```

---

## Anti-Leakage & Verification Contract

- **Strict causal availability**: `GFS` uses `init_time + 5h15m`, `ECMWF IFS` uses `init_time + 7h`, and `METAR` uses `obs_utc + 15m` (live: actual `receiptTime`, dropped after 2h staleness).
- **No future rounding**: hourly targets use `floor("h")`, observed features use backward `merge_asof` (`obs_utc <= issue_time`), and `IFS` cycles are never mixed.
- **Artifact integrity**: `models/bundle.pkl` SHA-256 is verified against `models/bundle.json` before unpickling; API and frontend validate snapshot monotonicity, timestamps, and non-synthetic status.
- **Independent audits**: Audited adversarially across multiple blind passes. Issues caught and fixed include `PROB30` vs `BASE` separation, exact 30h synoptic TAF expiration, `dbPopTime` causality, prior-TAF fallback, conservative `BECMG` worsening, `LOSO OOS` recalibration, `station_idx` marginalization, and `workflow_run` Pages auto-deploy.

---

## Known Limitations

- The `2025-05` – `2026-12` Kazakhstan holdout was examined during development (prospective forward-in-time verification runs via `kz-taf-logger`).
- The Kazakhstan vs TAF benchmark covers **1 winter month (December 2026)** because free AWC archives retain ~30 days.
- At `KJFK`, routine NWS TAFs issue ~12 min after the `05:15Z/11:15Z/17:15Z/23:15Z` GFS cutoff, creating a ~2.3h issuance-clock lag for TAFs under strict causality.
- Zero-shot Brier degrades on ultra-rare marine/desert regimes (`KSFO` `0.49%`, `OMDB` `0.26%` with a Mar–Apr IEM feed outage).
- `src/kz_minima/metar_parser.py` is metric-only (US `SM` parsing is isolated in the evaluation scripts).

---

## Quickstart & Reproduction

```bash
# Install with runtime & dev dependencies
pip install -e ".[etl,ml,api,dev]"

# Run unit & leakage tests (28 tests)
pytest tests/ -v

# Run local FastAPI server + React dashboard
uvicorn kz_minima.api.main:app --reload
cd web && npm ci && npm run dev

# Reproduce evaluations (requires local processed datasets)
python scripts/eval_taf_dec2026.py
python scripts/eval_taf_dec2026_breakdown.py
python scripts/eval_foreign_1y.py
python scripts/eval_kjfk_1y_vs_taf.py
```

Note: The Python package inside `src/` remains `kz_minima` to preserve backward compatibility with the serialized `model-v2` release bundle (`SHA-256: abf52ff7...`).

---

## Attribution & License

Data sources: NOAA GFS and ECMWF IFS ENS via [dynamical.org](https://dynamical.org/) (CC BY 4.0), [Iowa Environmental Mesonet (IEM)](https://mesonet.agron.iastate.edu/), and [Aviation Weather Center (AWC)](https://aviationweather.gov/).

Code licensed under the [MIT License](LICENSE).
