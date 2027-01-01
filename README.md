[![Airport Visibility Forecast. Hourly probabilities of poor visibility and low cloud ceilings at 19 airports in Kazakhstan.](assets/kz-fogcast-banner.jpg)](https://knspvd98.github.io/kz-fogcast/)

[Open the live forecast](https://knspvd98.github.io/kz-fogcast/) to compare hourly probabilities with the latest airport observations and official forecasts.

**Almaty, 31 December 2026.** The [05:15 UTC forecast](https://github.com/knspvd98/kz-fogcast/blob/4af9e417a40125258e78834590aec4820f57201a/public/snapshots/history/2026-12-31T05-46-58Z.json) gave a **90% chance of LIFR at 18:00 UTC**. That means visibility below 1,600 m or a cloud ceiling below 500 ft. The [11:15 UTC update](https://github.com/knspvd98/kz-fogcast/blob/4af9e417a40125258e78834590aec4820f57201a/public/snapshots/history/2026-12-31T11-17-04Z.json) revised that probability to 88%.

This is a research project. Do not use it for flight planning or dispatch.

## Reading the forecast

Each category applies when visibility or the cloud ceiling falls below its threshold. An hour with 700 m visibility meets all three thresholds, so the probabilities overlap.

| Category | Visibility below | Cloud ceiling below |
| --- | ---: | ---: |
| CAT-LOW | 800 m | 200 ft |
| LIFR | 1,600 m | 500 ft |
| IFR or worse | 5,000 m | 1,000 ft |

The model combines NOAA’s GFS forecast with recent airport observations (METAR and SPECI). When the ECMWF ensemble is available for the forecast hour, the forecast switches to a LightGBM model that also uses information from all 51 ensemble members. The [forecast workflow](.github/workflows/live-inference.yml) runs on a six-hour cycle.

## Results

### Kazakhstan vs. official TAFs (31 winter days)

The [observation logger](https://github.com/knspvd98/kz-taf-logger) collects airport reports and terminal aerodrome forecasts (TAFs). For each hour, the comparison uses only a TAF already available when the model issued its forecast.

From 27 November to 27 December 2026, the Kazakhstan sample covered 1,989 bulletins, 25,563 forecast-hour rows and 10,596 distinct airport hours (10.45% LIFR). TAFs describe conditions in words and codes. To score them as probabilities, the [evaluation script](scripts/eval_taf_dec2026.py) grouped hours by whether the TAF forecast LIFR as prevailing, temporary only, or absent, and assigned each group its observed LIFR frequency from the same 31 days (a strong in-sample baseline). The **Brier score** and **LogLoss** measure probability error (lower is better); **PR-AUC** and **ROC-AUC** measure ranking quality (higher is better).

| Forecast (all 25,563 rows) | Brier ↓ | LogLoss ↓ | PR-AUC ↑ | ROC-AUC ↑ |
| --- | ---: | ---: | ---: | ---: |
| Model (frozen April 2025) | **0.07082** | **0.24066** | **0.4695** | **0.8678** |
| TAF 3-state estimate (in-sample) | 0.08158 | 0.28275 | 0.2540 | 0.7559 |
| TAF base (0.05 / 0.95) | 0.09474 | 0.35307 | 0.1869 | 0.5876 |

Across all 25,563 forecasts, the model lowered Brier error by 0.01076 relative to the 3-state TAF estimate (day-blocked bootstrap 95% CI [+0.00362, +0.01877], two-sided p = 0.0034). Using only the latest forecast for each of the 10,596 unique airport hours gave 0.05918 vs. 0.07194 (ΔBrier = +0.01277, p < 0.0002; PR-AUC 0.5198 vs. 0.2569). The model also had lower Brier error across all three lead-time bands: 0–6 h (0.05875 vs. 0.07096), 6–12 h (0.07494 vs. 0.08315) and 12–24 h (0.08390 vs. 0.09462).

**An important caveat:** although the model had lower average Brier error overall, it beat the 3-state TAF estimate in Brier score at **10 of 19 airports** (and in PR-AUC at 17 of 19). The Brier advantage concentrated at fog-prone hubs with larger samples—Almaty (0.17599 vs. 0.20191), Taraz (0.10376 vs. 0.12204), Turkestan (0.06333 vs. 0.07780) and Shymkent (0.07510 vs. 0.08862). At 9 airports—including Astana (0.11319 vs. 0.11226) and smaller stations with few winter LIFR hours—the 3-state TAF estimate had slightly lower Brier error (by 0.00039 to 0.00534). Sources: [overall results](data/eval/dec2026_taf_duel.json) and [breakdown by airport and horizon](data/eval/dec2026_taf_breakdown.json).

<details>
<summary>Per-airport breakdown (19 Kazakhstan airports, 31 days)</summary>

Sorted by observed LIFR hours. Positive ΔBrier means lower error for the model.

| Airport | Rows | LIFR rate | Model Brier | TAF Brier | ΔBrier | Model PR-AUC | TAF PR-AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Almaty (UAAA) | 2,199 | 34.1% | 0.17599 | 0.20191 | +0.02593 | 0.6077 | 0.4659 |
| Astana (UACC) | 2,191 | 15.2% | 0.11319 | 0.11226 | −0.00093 | 0.5147 | 0.3016 |
| Taraz (UADD) | 2,203 | 15.1% | 0.10376 | 0.12204 | +0.01828 | 0.5425 | 0.2118 |
| Shymkent (UAII) | 2,203 | 10.2% | 0.07510 | 0.08862 | +0.01352 | 0.4507 | 0.1391 |
| Turkestan (UAIT) | 2,191 | 10.0% | 0.06333 | 0.07780 | +0.01447 | 0.5595 | 0.2331 |
| Atyrau (UATG) | 2,203 | 7.2% | 0.05885 | 0.06257 | +0.00371 | 0.2988 | 0.1498 |
| Karaganda (UAKK) | 2,200 | 7.0% | 0.05284 | 0.06097 | +0.00813 | 0.4869 | 0.1340 |
| Aktobe (UATT) | 2,203 | 6.2% | 0.04945 | 0.05609 | +0.00664 | 0.3109 | 0.1122 |
| Aktau (UATE) | 2,203 | 4.2% | 0.03898 | 0.04027 | +0.00128 | 0.1742 | 0.0491 |
| Kostanay (UAUU) | 1,056 | 6.1% | 0.05366 | 0.05274 | −0.00092 | 0.2734 | 0.1413 |
| Taldykorgan (UAAT) | 300 | 17.7% | 0.09588 | 0.09054 | −0.00534 | 0.6795 | 0.5620 |
| Zhezkazgan (UAKD) | 385 | 10.9% | 0.05461 | 0.06619 | +0.01158 | 0.7706 | 0.4402 |
| Pavlodar (UASP) | 497 | 5.4% | 0.05378 | 0.05123 | −0.00255 | 0.0563 | 0.0614 |
| Balkhash (UAAH) | 354 | 6.8% | 0.03935 | 0.03888 | −0.00046 | 0.6450 | 0.4731 |
| Uralsk (UARR) | 1,054 | 2.3% | 0.01720 | 0.01908 | +0.00189 | 0.4077 | 0.1745 |
| Kyzylorda (UAOO) | 1,043 | 2.2% | 0.02238 | 0.01900 | −0.00339 | 0.0892 | 0.1493 |
| Petropavlovsk (UACP) | 309 | 1.9% | 0.01986 | 0.01900 | −0.00086 | 0.0419 | 0.0216 |
| Semey (UASS) | 401 | 1.2% | 0.01257 | 0.01191 | −0.00066 | 0.0871 | 0.0446 |
| Kokshetau (UACK) | 368 | 0.5% | 0.00580 | 0.00540 | −0.00039 | 0.0792 | 0.0055 |

</details>

### 19-month Kazakhstan holdout

The [holdout evaluation](data/eval/holdout_metrics.json) covered May 2025 through December 2026 (1,661,855 forecast-hour rows across all 19 airports, 4.22% LIFR). These results were visible during development; independent forward verification runs through the [observation logger](https://github.com/knspvd98/kz-taf-logger).

| LIFR model | Brier ↓ | Skill vs. climatology ↑ | PR-AUC ↑ | ROC-AUC ↑ | ECE ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Historical frequencies (climatology) | 0.03682 | 0.0% | 0.1962 | 0.8489 | 0.0037 |
| Persistence | 0.05140 | −39.6% | 0.1180 | 0.6238 | 0.0306 |
| Raw GFS rule | 0.06683 | −81.5% | 0.1051 | 0.6517 | 0.0641 |
| LightGBM (GFS only) | 0.03163 | +14.1% | 0.3706 | 0.9276 | 0.0037 |
| LightGBM (GFS + METAR) | 0.03031 | +17.7% | 0.4202 | 0.9357 | 0.0033 |
| **Routed model (GFS + ECMWF + METAR)** | **0.02912** | **+20.9%** | **0.4570** | **0.9425** | **0.0018** |

The routed model improved over historical frequencies across all three categories: CAT-LOW (1.64% rate, Brier 0.01341 vs. 0.01556, +13.8% skill, PR-AUC 0.2847), LIFR (+20.9%, PR-AUC 0.4570) and IFR or worse (10.07% rate, Brier 0.05277 vs. 0.07324, +27.9% skill, PR-AUC 0.6599). LIFR skill declined gradually with lead time: +33.6% at 1–6 h, +23.7% at 7–12 h, +20.8% at 13–24 h and +16.1% at 25–43 h.

### Out-of-sample tests abroad

To test generalization without retraining, the frozen Kazakhstan model was evaluated over a full year (December 2025 through November 2026) at airports outside Kazakhstan.

At [New York JFK](data/eval/kjfk_1y_vs_taf.json) (365 days, 34,896 forecast-hour rows, zero US training data), the model was compared with official US National Weather Service TAFs using leave-one-season-out (LOSO) recalibration for both.

| New York JFK (12 months) | Brier ↓ | LogLoss ↓ | PR-AUC ↑ | ROC-AUC ↑ |
| --- | ---: | ---: | ---: | ---: |
| Kazakhstan model (zero-shot) | 0.02162 | 0.08143 | **0.4495** | **0.9430** |
| Kazakhstan model (seasonal recalibration) | 0.02070 | **0.07789** | 0.4197 | 0.9366 |
| US NWS TAF (seasonal 3-state) | **0.01979** | 0.09351 | 0.3154 | 0.6589 |
| US NWS TAF (0.05 / 0.95) | 0.02192 | 0.11483 | 0.3167 | 0.7180 |

The Brier difference between the recalibrated model and US NWS TAFs was not statistically significant (ΔBrier = −0.00091, 95% CI [−0.00412, +0.00231], p = 0.56), while the model achieved lower LogLoss and higher PR-AUC. On unique short-range hours (8,733 hours at 0.75–5.75 h), Brier was 0.01773 vs. 0.01677 (p = 0.52), LogLoss 0.06622 vs. 0.07875 and PR-AUC 0.5499 vs. 0.4312. Routine NWS TAFs issue about 12 minutes after the GFS cutoff, which adds roughly 2.3 hours of average issuance lag under strict causal pairing; pooled LOSO TAF ROC-AUC is also lowered by cross-season threshold shifts (the unshifted 3-state TAF ROC-AUC was 0.7273).

Across [eight unseen foreign airports](data/eval/foreign_1y_validation.json) (491,319 rows across four regions), the frozen model reached 0.9090 ROC-AUC, +20.2% Brier skill over climatology zero-shot and +29.8% after seasonal recalibration (+39.6% on unique 0–6 h hours). Zero-shot gains concentrated in Central Asian basins; outside them, recalibration helped in Europe and New York, while rare marine and desert fog regimes did not beat historical frequencies without local retraining.

| Airport | Region | LIFR rate | ROC-AUC | PR-AUC | Zero-shot skill | Recalibrated skill |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Osh (UCFO) | Central Asia | 10.9% | 0.9180 | 0.5763 | +38.4% | +40.4% |
| Bishkek (UCFM) | Central Asia | 7.5% | 0.9343 | 0.5418 | +38.2% | +37.3% |
| New York JFK (KJFK) | North America | 2.8% | 0.9357 | 0.4143 | +18.9% | +22.8% |
| Frankfurt (EDDF) | Europe | 3.0% | 0.9370 | 0.3465 | +13.6% | +22.5% |
| Milan Linate (LIML) | Europe | 4.4% | 0.8841 | 0.2433 | +7.5% | +15.8% |
| London Heathrow (EGLL) | Europe | 2.3% | 0.9047 | 0.2317 | −30.5% | +8.1% |
| San Francisco (KSFO) | North America | 0.5% | 0.7683 | 0.0121 | −236.8% | −1.5% |
| Dubai (OMDB) | Middle East | 0.3% | 0.9032 | 0.0664 | −61.9% | −2.5% |

<details>
<summary>When observations enter the model</summary>

The archive allows 5 hours 15 minutes for GFS and 7 hours for the ECMWF ensemble after each model cycle starts. Historical METAR reports enter 15 minutes after observation. Live runs use the actual receipt time and exclude observations older than two hours.

The [METAR parser](src/kz_minima/metar_parser.py) reads visibility in metres. The US evaluation scripts handle statute miles separately.

</details>

## Run the dashboard locally

The dashboard can read the [saved forecasts](public/snapshots/) directly. Use Node.js 22 and open [localhost:5173](http://localhost:5173) after the server starts.

```bash
git clone https://github.com/knspvd98/kz-fogcast.git
cd kz-fogcast/web
npm ci
npm run dev
```

<details>
<summary>Python API and tests</summary>

From the repository root, use Python 3.12 in a separate terminal.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[etl,ml,api,dev]"
python -m pytest tests/ -q
uvicorn kz_minima.api.main:app --reload
```

Open the [API documentation](http://localhost:8000/docs). To query the API from the dashboard, start the web server with `VITE_API_URL=http://localhost:8000 npm run dev`.

</details>

<details>
<summary>Reproduce the published comparisons</summary>

Download the [reproduction dataset](https://doi.org/10.5281/zenodo.25754041). In the download directory, run the following commands with Docker installed.

```bash
unzip kz-fogcast-reproduction-1.0.0.zip
cd kz-fogcast-reproduction-1.0.0
docker build -t fogcast-review .
docker run --rm fogcast-review
```

The [evaluation scripts](scripts/) in this repository require processed datasets. The Kazakhstan TAF comparison also needs the original AWC bulletin archive, which is excluded from this repository. The [results file](data/eval/dec2026_taf_duel.json) records the archive checksum.

</details>

## Citation

Citation metadata is in [CITATION.cff](CITATION.cff) ([software DOI](https://doi.org/10.5281/zenodo.25695524), [reproduction dataset DOI](https://doi.org/10.5281/zenodo.25754041)).

## Data and license

Code and documentation are under the [MIT License](LICENSE); derived [evaluation tables](data/eval/) are under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

Forecasts use NOAA GFS and ECMWF IFS ENS (© 2021–2026 [ECMWF](https://www.ecmwf.int/), CC BY 4.0) via [dynamical.org](https://dynamical.org/), historical observations and US TAFs from the [Iowa Environmental Mesonet](https://mesonet.agron.iastate.edu/), and live METAR/TAF bulletins from the [NOAA Aviation Weather Center](https://aviationweather.gov/). Full source notices, disclaimers and third-party exclusions are in [NOTICE.md](NOTICE.md).
