[![Airport Visibility Forecast. Hourly probabilities of poor visibility and low cloud ceilings at 19 airports in Kazakhstan.](assets/kz-fogcast-banner.jpg)](https://knspvd98.github.io/kz-fogcast/)

[Live dashboard](https://knspvd98.github.io/kz-fogcast/)  /  [Forecast archive](public/snapshots/history/)  /  [Evaluation data](https://doi.org/10.5281/zenodo.25754041)

Every six hours, the [forecast pipeline](.github/workflows/live-inference.yml) estimates the probability of low visibility or a low cloud ceiling for each of the next 43 hours. It combines NOAA GFS forecasts with local weather reports (METAR and SPECI). For hours covered by the ECMWF ensemble, the LightGBM model also uses forecasts from its 51 members.

## Forecast accuracy in Kazakhstan

Across 19 airports, the model reduced the Brier score for low instrument flight rules (LIFR) by **20.9%** compared with historical frequencies for the same airport, month and hour. The reduction ranged from 33.6% in the first six hours to 16.1% at 25–43 hours.

The [evaluation](data/eval/holdout_metrics.json) covers 1,661,855 predictions from May 2025 to December 2026. Each category applies when either visibility or the cloud ceiling falls below its threshold. Lower Brier scores mean smaller errors in the predicted probabilities.

| Category | Visibility | Ceiling | Historical Brier | Model Brier | Error reduction |
| --- | ---: | ---: | ---: | ---: | ---: |
| CAT-LOW | < 800 m | < 200 ft | 0.01556 | 0.01341 | 13.8% |
| LIFR | < 1,600 m | < 500 ft | 0.03682 | 0.02912 | 20.9% |
| IFR or worse | < 5,000 m | < 1,000 ft | 0.07324 | 0.05277 | 27.9% |

<details>
<summary>Model comparisons and forecast range</summary>

These scores were available during model development. The [observation logger](https://github.com/knspvd98/kz-taf-logger) collects new reports for ongoing verification.

| LIFR model | Brier | Skill vs. climatology | PR-AUC | ROC-AUC | ECE |
| --- | ---: | ---: | ---: | ---: | ---: |
| Historical frequencies (climatology) | 0.03682 | 0.0% | 0.1962 | 0.8489 | 0.0037 |
| Persistence | 0.05140 | −39.6% | 0.1180 | 0.6238 | 0.0306 |
| Raw GFS rule | 0.06683 | −81.5% | 0.1051 | 0.6517 | 0.0641 |
| LightGBM (GFS only) | 0.03163 | +14.1% | 0.3706 | 0.9276 | 0.0037 |
| LightGBM (GFS + METAR) | 0.03031 | +17.7% | 0.4202 | 0.9357 | 0.0033 |
| **Full model** | **0.02912** | **+20.9%** | **0.4570** | **0.9425** | **0.0018** |

| Hours ahead | LIFR Brier | Error reduction vs. historical frequencies | PR-AUC |
| --- | ---: | ---: | ---: |
| 1–6 | 0.02437 | 33.6% | 0.5930 |
| 7–12 | 0.02808 | 23.7% | 0.4733 |
| 13–24 | 0.02917 | 20.8% | 0.4444 |
| 25–43 | 0.03091 | 16.1% | 0.3934 |

</details>

## Official forecasts and model predictions

From 27 November to 27 December 2026, the model’s LIFR Brier score was **13.2% lower** than the estimate derived from official terminal aerodrome forecasts (TAFs). The [comparison](data/eval/dec2026_taf_duel.json) paired 25,563 predictions with 1,989 bulletins available at forecast time.

| LIFR forecast | Brier score | PR-AUC | ROC-AUC |
| --- | ---: | ---: | ---: |
| Model | 0.07082 | 0.4695 | 0.8678 |
| TAF estimate | 0.08158 | 0.2540 | 0.7559 |

The model gave more accurate probabilities at **10 of 19 airports**. It ranked hours with LIFR conditions ahead of other hours more effectively at **17 of 19**, as measured by PR-AUC.

[![LIFR comparison across 19 airports. The model had lower Brier scores at 10 airports and higher PR-AUC at 17. The TAF estimate led on both measures in Pavlodar and Kyzylorda.](assets/lifr-by-airport.png)](data/eval/dec2026_taf_breakdown.json)

<details>
<summary>How the TAF probabilities were calculated</summary>

The [evaluation script](scripts/eval_taf_dec2026.py) classified each TAF according to whether it predicted LIFR as prevailing, temporary only, or absent. Each class received the observed LIFR frequency for that class over the same 31 days. The [breakdown](scripts/eval_taf_dec2026_breakdown.py) estimates these frequencies separately for each airport and each forecast range.

Several forecasts can refer to the same hour. Keeping only the latest prediction for each of 10,596 airport hours gave a Brier score of 0.05918 for the model and 0.07194 for the TAF estimate.

| Hours ahead | Forecasts | Model Brier | TAF Brier |
| --- | ---: | ---: | ---: |
| 0–6 | 10,469 | 0.05875 | 0.07096 |
| 6–12 | 7,929 | 0.07494 | 0.08315 |
| 12–24 | 7,165 | 0.08390 | 0.09462 |

Resampling whole days gave a 95% confidence interval of 0.00362 to 0.01877 for the overall Brier score difference (TAF minus model, p = 0.0034). The [airport samples](data/eval/dec2026_taf_breakdown.json) vary in size. At Kokshetau, only two of 368 forecasts corresponded to LIFR conditions.

</details>

## Performance outside Kazakhstan

At [eight airports outside Kazakhstan](data/eval/foreign_1y_validation.json), the model reduced the LIFR Brier score by 20.2% relative to historical frequencies without retraining. Osh and Bishkek saw the largest gains. In San Francisco and Dubai, historical frequencies remained more accurate even after local recalibration.

At [New York JFK](data/eval/kjfk_1y_vs_taf.json), a full year of forecasts gave a Brier score of 0.02070 for the recalibrated model and 0.01979 for the US National Weather Service TAF estimate. The difference was statistically inconclusive (p = 0.56).

<details>
<summary>Eight airports and the JFK comparison, December 2025 to November 2026</summary>

The study covered 491,319 predictions. Skill measures the percentage reduction in Brier score relative to historical frequencies. Negative values mean higher error. For recalibration, each season was evaluated using parameters estimated from the other seasons.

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

| New York JFK (12 months) | Brier | LogLoss | PR-AUC | ROC-AUC |
| --- | ---: | ---: | ---: | ---: |
| Kazakhstan model (zero-shot) | 0.02162 | 0.08143 | **0.4495** | **0.9430** |
| Kazakhstan model (seasonal recalibration) | 0.02070 | **0.07789** | 0.4197 | 0.9366 |
| US NWS TAF (seasonal 3-state) | **0.01979** | 0.09351 | 0.3154 | 0.6589 |
| US NWS TAF (0.05 / 0.95) | 0.02192 | 0.11483 | 0.3167 | 0.7180 |

The JFK comparison used 34,896 predictions. Routine US bulletins often arrived just after the model cutoff, so the comparison sometimes used an earlier TAF.

</details>

<details>
<summary>When observations enter the model</summary>

The evaluation assumes GFS forecasts become available 5 hours 15 minutes after the start of each cycle and ECMWF forecasts after 7 hours. Historical METAR reports enter 15 minutes after observation. Live runs use the actual receipt time and exclude observations older than two hours.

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

## Citation and licensing

[Software DOI](https://doi.org/10.5281/zenodo.25695524) / [Dataset DOI](https://doi.org/10.5281/zenodo.25754041) / [Citation metadata](CITATION.cff)

The [MIT license](LICENSE) covers the code and documentation. The [evaluation tables](data/eval/) use [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See [NOTICE.md](NOTICE.md) for data sources, usage restrictions and third-party rights.

These results are based on data and products of the European Centre for Medium-Range Weather Forecasts (ECMWF). © 2021–2026 [ECMWF](https://www.ecmwf.int/), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
