# Kazakhstan Airport Visibility & Low-Ceiling Forecast

Hourly probabilities for fog, low visibility, and low cloud ceiling (`CAT-LOW`, `LIFR`, `IFR`) across 19 Kazakhstan airports. Combines operational `NOAA GFS 0.25°`, `ECMWF IFS ENS 0.25°` (51 ensemble members), and live `METAR/SPECI` reports.

- **Live dashboard:** https://knspvd98.github.io/kz-fogcast/
- **Observation logger:** https://github.com/knspvd98/kz-taf-logger
- **Reproduction dataset (Zenodo):** https://doi.org/10.5281/zenodo.25754041

[![CI](https://github.com/knspvd98/kz-fogcast/actions/workflows/ci.yml/badge.svg)](https://github.com/knspvd98/kz-fogcast/actions/workflows/ci.yml)
[![Deploy Pages](https://github.com/knspvd98/kz-fogcast/actions/workflows/deploy-pages.yml/badge.svg)](https://github.com/knspvd98/kz-fogcast/actions/workflows/deploy-pages.yml)
[![Live Inference](https://github.com/knspvd98/kz-fogcast/actions/workflows/live-inference.yml/badge.svg)](https://github.com/knspvd98/kz-fogcast/actions/workflows/live-inference.yml)
[![Software DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25695524.svg)](https://doi.org/10.5281/zenodo.25695524)
[![Dataset DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25754041.svg)](https://doi.org/10.5281/zenodo.25754041)
[![MIT](https://img.shields.io/badge/license-MIT-grey.svg)](LICENSE)

*Research prototype. Not for operational flight dispatch.*

---

## Summary

Calibrated LightGBM classifiers trained on 2021–2025 operational forecast archives, evaluated across four setups:

1. **Kazakhstan holdout** (`2025-05` – `2026-12`, 19 airports, 1.66M rows) — beats climatology and persistence across all three visibility categories, and raw GFS rule on LIFR.
2. **Kazakhstan vs official TAFs** (December 2026, 19 airports, 31 days) — lower Brier score than a calibrated 3-state TAF oracle (`p = 0.0034`).
3. **Out-of-sample foreign transfer** (`2025-12` – `2026-11`, 8 unseen airports across 4 regions) — strong ranking without retraining (`ROC-AUC 0.909`, `LOSO BSS +29.8%`, concentrated in Central Asian basins); struggles on rare marine and desert regimes (`KSFO`, `OMDB`).
4. **Full year at `KJFK` vs US NWS TAFs** (`2025-12` – `2026-11`, 365 days) — zero US training data; no statistically significant Brier difference vs LOSO-calibrated NWS TAFs (`p = 0.56`), with better LogLoss and PR-AUC.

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

19 airports, 31 days (`2026-11-27` – `2026-12-27`), 1,989 unique AWC bulletins (raw bulletin file omitted from `main`; SHA-256 `2bcf4f1914529008d83d835d80d3ccec96dd0eed8979a225e680e9c6da83f687` — see [NOTICE.md](NOTICE.md)). Pairing requires `dbPopTime <= model_issue_time` with prior-TAF fallback and conservative `BECMG` worsening.

| Forecast | Brier ↓ | LogLoss ↓ | PR-AUC ↑ | ROC-AUC ↑ |
| :--- | ---: | ---: | ---: | ---: |
| **`v2_routed` (frozen `2025-04-30`)** | **0.07082** | **0.24066** | **0.4695** | **0.8678** |
| TAF 3-state oracle (in-sample) | 0.08158 | 0.28275 | 0.2540 | 0.7559 |
| TAF base (`0.05 / 0.95`) | 0.09474 | 0.35307 | 0.1869 | 0.5876 |

Day-blocked bootstrap (10,000 resamples, 25,563 forecast-hour rows): `ΔBrier = +0.01076`, 95% CI `[+0.00362, +0.01877]`, two-sided `p = 0.0034`. On unique valid hours (`10,596` h): `0.05918` vs `0.07194` (`p < 0.0002`). Source: [`dec2026_taf_duel.json`](data/eval/dec2026_taf_duel.json), [`dec2026_taf_breakdown.json`](data/eval/dec2026_taf_breakdown.json).

### One year at `KJFK` vs US NWS TAFs

Full 12 months (`2025-12` – `2026-11`, 365 days, 34,896 forecast-hour rows). The model was trained only on Kazakhstan airports, marginalized over all 19 KZ `station_idx` values, and calibrated out-of-sample with leave-one-season-out (LOSO) prior-shift. NWS TAFs separate `PROB30` from prevailing `BASE` and respect active cycle expirations for pre-synoptic amendments.

| Forecast | Brier ↓ | LogLoss ↓ | PR-AUC ↑ | ROC-AUC ↑ |
| :--- | ---: | ---: | ---: | ---: |
| KZ model (zero-shot) | 0.02162 | 0.08143 | **0.4495** | **0.9430** |
| KZ model (LOSO prior-shift) | 0.02070 | **0.07789** | 0.4197 | 0.9366 |
| US NWS TAF (LOSO 3-state) | **0.01979** | 0.09351 | 0.3154 | 0.6589* |
| US NWS TAF (`0.05 / 0.95`) | 0.02192 | 0.11483 | 0.3167 | 0.7180 |

*\*Pooled LOSO ROC-AUC (0.6589) is depressed by cross-season threshold shifts; the unshifted oracle 3-state ROC-AUC is 0.7273.*

Brier difference vs LOSO-calibrated NWS TAF is not statistically significant (`Δ = −0.00091`, 95% CI `[−0.00412, +0.00231]`, `p = 0.5584`). On unique nowcast hours (`8,733` h, `0.75–5.75h`): Brier `0.01773` vs `0.01677` (`p = 0.5240`), LogLoss `0.06622` vs `0.07875`, PR-AUC `0.5499` vs `0.4312`. Source: [`kjfk_1y_vs_taf.json`](data/eval/kjfk_1y_vs_taf.json).

### Foreign transfer (8 unseen airports, 12 months)

Exact 12-month window (`2025-12` – `2026-11`, 491,319 rows, 19,798 LIFR rows), zero retraining, retrospective LOSO prior-shift and climatology. Overall: `ROC-AUC 0.9090`, zero-shot BSS `+20.2%`, LOSO prior-shift BSS `+29.8%` (`+39.6%` on unique hours). Note that zero-shot gain is concentrated in Central Asian basins (`UCFO`, `UCFM`); outside them, prior-shift recalibration is required.

<details>
<summary>Per-airport results</summary>

| Airport | Region | LIFR rate | ROC-AUC | PR-AUC | Zero-shot BSS | LOSO prior-shift BSS |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `UCFO` Osh | Central Asia | 10.9% | 0.9180 | 0.5763 | +38.4% | +40.4% |
| `UCFM` Bishkek | Central Asia | 7.5% | 0.9343 | 0.5418 | +38.2% | +37.3% |
| `KJFK` New York | North America | 2.8% | 0.9357 | 0.4143 | +18.9% | +22.8% |
| `EDDF` Frankfurt | Europe | 3.0% | 0.9370 | 0.3465 | +13.6% | +22.5% |
| `LIML` Milan Linate | Europe | 4.4% | 0.8841 | 0.2433 | +7.5% | +15.8% |
| `EGLL` London Heathrow | Europe | 2.3% | 0.9047 | 0.2317 | −30.5% | +8.1% |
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

# Offline reproduction (recommended): download the standalone Zenodo dataset
# https://doi.org/10.5281/zenodo.25754041 (kz-fogcast-reproduction-1.0.0.zip)
unzip kz-fogcast-reproduction-1.0.0.zip && cd kz-fogcast-reproduction-1.0.0
docker build -t fogcast-review . && docker run --rm fogcast-review

# Or rerun benchmark scripts locally (requires local processed datasets & external AWC TAF archive)
python scripts/eval_taf_dec2026.py --taf-jsonl /path/to/awc_taf_dec2026.jsonl
python scripts/eval_taf_dec2026_breakdown.py --taf-jsonl /path/to/awc_taf_dec2026.jsonl
python scripts/eval_foreign_1y.py
python scripts/eval_kjfk_1y_vs_taf.py
```

The Python package inside `src/` stays named `kz_minima` for compatibility with the serialized `model-v2` release bundle.

---

## Data & License

- **Code & documentation:** [MIT License](LICENSE) (Copyright © 2026 Dias Konyspayev). The MIT license applies **only** to original code and documentation, not to third-party weather data or raw aviation bulletins.
- **Derived evaluation tables:** author-derived statistics and metrics under `data/eval/` are shared under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), subject to upstream notices.
- **Third-party sources:** NOAA GFS and ECMWF IFS ENS via [dynamical.org](https://dynamical.org/) (CC BY 4.0), [Iowa Environmental Mesonet](https://mesonet.agron.iastate.edu/), and [NOAA Aviation Weather Center](https://aviationweather.gov/). The bulk December 2026 AWC TAF archive is excluded from `main`, and current operational `METAR`/`TAF` display strings in `public/snapshots/` are excluded from the MIT grant; full notices and file-level scope are in [NOTICE.md](NOTICE.md).

> These results are based on data and products of the European Centre for Medium-Range Weather Forecasts (ECMWF).
> © 2021–2026 European Centre for Medium-Range Weather Forecasts (ECMWF). Source [www.ecmwf.int](https://www.ecmwf.int/).
> This data is published under a Creative Commons Attribution 4.0 International (CC BY 4.0). https://creativecommons.org/licenses/by/4.0/
> ECMWF does not accept any liability whatsoever for any error or omission in the data, their availability, or for any loss or damage arising from their use.
