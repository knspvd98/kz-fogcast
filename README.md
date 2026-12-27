# kz-aerodrome-minima

Hourly probabilities for 19 Kazakhstan airports. Each target is the worst observed condition in a UTC hour. CAT-LOW means prevailing visibility below 800 m or ceiling below 200 ft. LIFR uses 1,600 m or 500 ft. IFR or worse uses 5,000 m or 1,000 ft. These are research labels. Use official products for flight decisions.

## Local setup

Run from the repository root with Python 3.12. The web build uses Node 22 or later.

```sh
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -e ".[etl,ml,api,dev]"
pytest tests/ -v
uvicorn kz_minima.api.main:app --port 8000
```

In another terminal run `cd web && npm ci && npm run dev`. By default the UI reads the three published JSON files. Set `VITE_API_URL=http://localhost:8000` for API mode with a static fallback. After eight hours the UI hides the live forecast and the API reports degraded health. METAR display expires after two hours. The Docker image serves the API and published JSON data. Mount a refreshed directory at `/app/public/snapshots` for continuous updates.

## Training and evaluation

```sh
python -m kz_minima.etl.download_metar
python -m kz_minima.etl.extract_gfs --start 2021-05-01 --end 2026-12-26T06:00:00
python -m kz_minima.etl.extract_ifs_ens --start 2021-05-01 --end 2026-12-26
python -m kz_minima.features.dataset_builder
python -m kz_minima.ml.train
python -m kz_minima.ml.evaluate
```

The two dynamical.org archive downloads are large. Reuse validated `gfs_kz.parquet` and `ifs_ens_kz.parquet` under `data/processed` when available. The standalone Kaggle workers cover the same fixed range. IEM refreshes the current half-year. Keep the raw CSVs to reproduce an exact dataset.

GFS runs at 00/06/12/18 UTC. The feature cutoff is initialization plus 5 h 15 min. The model covers GFS leads 6–48 h, or 0.75–42.75 h from cutoff. Live output drops hours that have started before generation. Published `lead_h` rounds the remaining time up. `gfs_lead_h` is the original model lead. Rolling features start at GFS hour 1. IFS uses one initialization at least 7 h old, with a nearest valid time within 2 h. The routed model uses nowcast when core ensemble fields are missing. Cloud cover alone is optional because of the 2024–2025 archive gap.

IEM lacks receipt timestamps. Historical availability is estimated as observation time plus 15 minutes. Live data uses the later of that estimate and AWC receipt. Reports older than two hours at each cutoff are excluded. The display may show a newer report than the model input. Historical access to revisions and exact data publication times cannot be reconstructed from this archive.

Fit targets end in January 2024. Early stopping runs February–April 2024, calibration May 2024–April 2025 and retrospective evaluation from May 2025. Boundary-crossing forecasts are excluded. The evaluation period has been examined during development. Counts refer to forecast rows and include repeated target hours across cycles. Climatology uses distinct historical station-hours by month and UTC hour. Persistence uses observed category flags, falls back to climatology and clips to 0.02–0.98. The raw GFS heuristic uses 0.05/0.85. The JSON field `pr_auc` stores average precision.

## Live runs and comparison

```sh
python -m kz_minima.inference.run_live --dry-run
python -m kz_minima.inference.run_live
python -m kz_minima.duel.scorecard --logger-data ../kz-taf-logger/data
```

Both runs require the locally trained or trusted release file `models/bundle.pkl` matching `models/bundle.json`. The dry run uses synthetic GFS offline and writes only to `dry_run/`. Only real snapshots go into history. The workflow expects a release asset named `bundle.pkl` and the sibling repository `kz-taf-logger`. Override the latter with `KZ_TAF_LOGGER_REPO` (owner/repository). Private archives need a read-only `KZ_TAF_LOGGER_TOKEN` secret.

The comparison keeps the latest eligible paired forecast per airport and UTC hour for the current routed model. TAF must be issued and available (`dbPopTime`) by model cutoff. Verification waits until 15 minutes after the observed hour closes. A cancelled bulletin invalidates earlier forecasts. FM changes are evaluated within the hour, BECMG worsening applies conservatively from interval start (clearing at interval end). PROB30/40 applies to its own LIFR event. Remaining binary indications use a 5%/95% proxy. Scores appear after at least 24 pairs across seven distinct days and 10 LIFR events. Sparse logs can miss reports and amendments.
