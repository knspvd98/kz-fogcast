# Kazakhstan Airport Visibility & Low-Ceiling Forecast

Hourly probabilities for fog, low visibility, and low cloud ceiling (`CAT-LOW`, `LIFR`, `IFR`) across 19 Kazakhstan airports. Combines operational `NOAA GFS 0.25°`, `ECMWF IFS ENS 0.25°` (51 ensemble members), and live `METAR/SPECI` reports.

- **Live dashboard:** https://knspvd98.github.io/kz-fogcast/
- **Observation logger:** https://github.com/knspvd98/kz-taf-logger

[![CI](https://github.com/knspvd98/kz-fogcast/actions/workflows/ci.yml/badge.svg)](https://github.com/knspvd98/kz-fogcast/actions/workflows/ci.yml)
[![Deploy Pages](https://github.com/knspvd98/kz-fogcast/actions/workflows/deploy-pages.yml/badge.svg)](https://github.com/knspvd98/kz-fogcast/actions/workflows/deploy-pages.yml)
[![Live Inference](https://github.com/knspvd98/kz-fogcast/actions/workflows/live-inference.yml/badge.svg)](https://github.com/knspvd98/kz-fogcast/actions/workflows/live-inference.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25693575.svg)](https://doi.org/10.5281/zenodo.25693575)
[![MIT](https://img.shields.io/badge/license-MIT-grey.svg)](LICENSE)

*Research prototype. Not for operational flight dispatch.*

---

## Summary

Calibrated LightGBM classifiers trained on 2021–2025 operational forecast archives, evaluated across four setups:

1. **Kazakhstan holdout** (`2025-05` – `2026-12`, 19 airports, 1.66M rows) — beats climatology, persistence, and raw GFS rules across all three visibility categories.
2. **Kazakhstan vs official TAFs** (December 2026, 19 airports, 31 days) — lower Brier score than a calibrated 3-state TAF oracle (`p = 0.0034`).
3. **Out-of-sample foreign transfer** (`2025-12` – `2026-11`, 8 unseen airports across 4 regions) — strong ranking without retraining (`ROC-AUC 0.909`, `OOS BSS +29.9%`); struggles only on ultra-rare marine and desert regimes (`KSFO`, `OMDB`).
4. **Full year at `KJFK` vs US NWS TAFs** (`2025-12` – `2026-11`, 365 days) — zero US training data; ties LOSO-calibrated NWS TAFs on Brier (`p = 0.56`) while scoring better on LogLoss, PR-AUC, and ROC-AUC.

---

## Benchmarks

### Kazakhstan holdout (LIFR)

Visibility `<1600 m` or ceiling `<500 ft`. Inspected during development; live forward verification runs through `kz-taf-logger`.

| Model | Brier ↓ | BSS vs clim ↑ | PR-AUC ↑ | ROC-AUC ↑ | ECE ↓ |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Climatology | 0.03682 | 0.0% | 0.1962 | 0.8489 | 0.0037 |
| Persistence | 0.05140 | −39.6% | 0.1180 | 0.6238 | 0.0306 |
| Raw GFS rule | 0.06683 | −81.5% | 0.1051 | 0.6517 | 0.0641 |
| LightGBM (`GFS` only) | 0.03163 | +14.1% | 0.3706 | 0.9276 | 0.0037 |
| LightGBM (`GFS + METAR`) | 0.03031 | +17.7% | 0.4202 | 0.9357 | 0.0033 |
| **Routed `v2` (`GFS + IFS + METAR`)** | **0.02912** | **+20.9%** | **0.4570** | **0.9425** | **0.0018** |

Across categories for `v2_routed`: `CAT-LOW` (`PR-AUC 0.2847`, `ECE 0.0019`), `LIFR` (`0.4570`, `0.0018`), `IFR or worse` (`0.6599`, `0.0012`). Source: [`holdout_metrics.json`](data/eval/holdout_metrics.json).

### Kazakhstan vs official TAFs (December 2026)

19 airports, 31 days (`2026-11-27` – `2026-12-27`), 1,989 unique AWC bulletins stored in [`awc_taf_dec2026.jsonl`](data/eval/awc_taf_dec2026.jsonl). Pairing requires `dbPopTime <= model_issue_time` with prior-TAF fallback and conservative `BECMG` worsening.

| Forecast | Brier ↓ | LogLoss ↓ | PR-AUC ↑ | ROC-AUC ↑ |
| :--- | ---: | ---: | ---: | ---: |
| **`v2_routed` (frozen `2025-04-30`)** | **0.07082** | **0.24066** | **0.4695** | **0.8678** |
| TAF 3-state oracle (in-sample) | 0.08158 | 0.28275 | 0.2540 | 0.7559 |
| TAF base (`0.05 / 0.95`) | 0.09474 | 0.35307 | 0.1869 | 0.5876 |

Day-blocked bootstrap (10,000 resamples, 25,563 forecast-hour rows): `ΔBrier = +0.01076`, 95% CI `[+0.00362, +0.01877]`, two-sided `p = 0.0034`. On unique valid hours (`10,596` h): `0.05918` vs `0.07194` (`p < 0.0001`). Source: [`dec2026_taf_duel.json`](data/eval/dec2026_taf_duel.json), [`dec2026_taf_breakdown.json`](data/eval/dec2026_taf_breakdown.json).

### One year at `KJFK` vs US NWS TAFs

Full 12 months (`2025-12` – `2026-11`, 365 days, 34,926 forecast-hour rows). The model was trained only on Kazakhstan airports, marginalized over all 19 KZ `station_idx` values, and calibrated out-of-sample with leave-one-season-out (LOSO) prior-shift. NWS TAFs are parsed with `PROB30` separated from prevailing `BASE` and exact 30h synoptic expiration.

| Forecast | Brier ↓ | LogLoss ↓ | PR-AUC ↑ | ROC-AUC ↑ |
| :--- | ---: | ---: | ---: | ---: |
| KZ model (zero-shot) | 0.02160 | 0.08138 | **0.4495** | **0.9430** |
| KZ model (LOSO prior-shift) | 0.02068 | **0.07783** | 0.4197 | 0.9366 |
| US NWS TAF (LOSO 3-state) | **0.01977** | 0.09344 | 0.3153 | 0.7273* |
| US NWS TAF (`0.05 / 0.95`) | 0.02190 | 0.11478 | 0.3167 | 0.7180 |

*\*Oracle/unshifted ROC-AUC shown to avoid cross-fold shift distortion (pooled LOSO ROC-AUC is 0.6588).*

Brier difference vs LOSO-calibrated NWS TAF is not statistically significant (`Δ = −0.00091`, 95% CI `[−0.00411, +0.00231]`, `p = 0.5588`). On unique nowcast hours (`8,733` h, `0.75–5.75h`): Brier `0.01772` vs `0.01677` (`p = 0.5242`), LogLoss `0.06622` vs `0.07875`, PR-AUC `0.5499` vs `0.4312`. Source: [`kjfk_1y_vs_taf.json`](data/eval/kjfk_1y_vs_taf.json).

### Foreign transfer (8 unseen airports, 12 months)

Exact 12-month window (`2025-12` – `2026-11`, 490,376 rows), zero retraining, strict LOSO out-of-sample prior-shift and climatology. Overall: `ROC-AUC 0.9093`, zero-shot BSS `+20.4%`, LOSO prior-shift BSS `+29.9%` (`+39.7%` on unique hours).

<details>
<summary>Per-airport results</summary>

| Airport | Region | LIFR rate | ROC-AUC | PR-AUC | Zero-shot BSS | LOSO prior-shift BSS |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `UCFO` Osh | Central Asia | 10.9% | 0.9180 | 0.5763 | +38.4% | +40.4% |
| `UCFM` Bishkek | Central Asia | 7.5% | 0.9343 | 0.5418 | +38.2% | +37.3% |
| `KJFK` New York | North America | 2.8% | 0.9357 | 0.4143 | +18.9% | +22.8% |
| `EDDF` Frankfurt | Europe | 3.0% | 0.9370 | 0.3465 | +13.6% | +22.5% |
| `LIML` Milan Linate | Europe | 4.4% | 0.8848 | 0.2428 | +7.6% | +15.7% |
| `EGLL` London Heathrow | Europe | 2.3% | 0.9061 | 0.2370 | −29.5% | +8.4% |
| `KSFO` San Francisco | North America | 0.49% | 0.7683 | 0.0121 | −236.8% | −1.5% |
| `OMDB` Dubai | Middle East | 0.26% | 0.9032 | 0.0664 | −61.9% | −2.5% |

</details>

Source: [`foreign_1y_validation.json`](data/eval/foreign_1y_validation.json).

---

## How it works

```mermaid
flowchart LR
  A[GFS 0.25°] --> D[Physics & stagnation features]
  B[ECMWF IFS ENS 51m] --> D
  C[METAR / SPECI] --> D
  D --> E[LightGBM + calibration]
  E --> F[6h GitHub Actions]
  F --> G[GitHub Pages UI & FastAPI]
  H[kz-taf-logger] --> I[Live scorecard]
```

Causal cutoffs are fixed across both training and live inference:

- `GFS`: `init_time + 5h15m`
- `ECMWF IFS`: `init_time + 7h` (cycles never mixed)
- `METAR`: `obs_utc + 15m` in archives; actual `receiptTime` live (hidden when older than 2h)
- Hourly targets use `floor("h")`; observed features use backward `merge_asof` (`obs_utc <= issue_time`)
- `models/bundle.pkl` is SHA-256 verified against `models/bundle.json` before unpickling

### Known limitations

- Kazakhstan vs TAF covers one winter month (free AWC archives keep ~30 days); longer verification is accumulating in `kz-taf-logger`.
- At `KJFK`, routine NWS TAFs issue ~12 min after the `05:15/11:15/17:15/23:15Z` GFS cutoff, adding ~2.3h issuance lag under strict causality.
- Without local retraining, Brier degrades on rare marine/desert fog regimes (`KSFO`, `OMDB`).
- `src/kz_minima/metar_parser.py` is metric-only; US statute-mile parsing lives inside the evaluation scripts.

---

## Running locally

```bash
pip install -e ".[etl,ml,api,dev]"
pytest tests/ -v

# API + dashboard
uvicorn kz_minima.api.main:app --reload
cd web && npm ci && npm run dev

# Reproduce benchmarks (requires local processed datasets)
python scripts/eval_taf_dec2026.py
python scripts/eval_taf_dec2026_breakdown.py
python scripts/eval_foreign_1y.py
python scripts/eval_kjfk_1y_vs_taf.py
```

The Python package inside `src/` stays named `kz_minima` for compatibility with the serialized `model-v2` release bundle.

---

## Data & License

Weather data from NOAA GFS and ECMWF IFS ENS via [dynamical.org](https://dynamical.org/) (CC BY 4.0), [Iowa Environmental Mesonet](https://mesonet.agron.iastate.edu/), and [Aviation Weather Center](https://aviationweather.gov/). Code is released under the [MIT License](LICENSE).
