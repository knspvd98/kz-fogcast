# Third-Party Data Notices and License Scope

This repository uses split licensing. The [MIT License](LICENSE) applies **only** to the original source code, scripts, build files, and documentation written by Dias Konyspayev. It does **not** grant rights over third-party weather data, numerical weather prediction archives, or raw aviation weather bulletins.

Author-derived evaluation tables, metrics, and statistical summaries under `data/eval/` (excluding third-party raw bulletin texts) are shared under [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/) where applicable, subject to the upstream terms below.

No data provider endorses this research prototype. Outputs are **not suitable for operational flight decisions**.

---

## ECMWF IFS ENS

**These results are based on data and products of the European Centre for Medium-Range Weather Forecasts (ECMWF).**

Ensemble forecast data were accessed via [dynamical.org](https://dynamical.org/catalog/ecmwf-ifs-ens-forecast-15-day-0-25-degree/) (combining ECMWF Open Data and earlier archive data). The project selected airport grid points, computed ensemble summaries and event fractions, aligned valid times, and produced derived probabilities.

© 2021–2026 European Centre for Medium-Range Weather Forecasts (ECMWF). Source [www.ecmwf.int](https://www.ecmwf.int/).

This data is published under a Creative Commons Attribution 4.0 International (CC BY 4.0). https://creativecommons.org/licenses/by/4.0/

ECMWF does not accept any liability whatsoever for any error or omission in the data, their availability, or for any loss or damage arising from their use.

See the [ECMWF Terms of Use](https://apps.ecmwf.int/datasets/licences/general/). ECMWF retains its rights in its data. Attribution must be removed if ECMWF requests it.

---

## NOAA GFS

Forecast data from [NOAA GFS via dynamical.org](https://dynamical.org/catalog/noaa-gfs-forecast/), supplied by NOAA NWS NCEP through NOAA Open Data Dissemination and distributed by dynamical.org under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Original U.S. government NWS material is public domain in the United States; modified outputs are independent research products. See the [NWS Disclaimer](https://www.weather.gov/disclaimer).

---

## Iowa Environmental Mesonet (IEM)

Historical surface observations and U.S. NWS `KJFK` TAFs were retrieved from the [Iowa Environmental Mesonet](https://mesonet.agron.iastate.edu/) of Iowa State University. See the [IEM Disclaimer](https://mesonet.agron.iastate.edu/disclaimer.php). Only derived evaluation metrics and statistics are included in this repository; original international reports are not relicensed.

---

## NOAA Aviation Weather Center (AWC)

International `METAR/SPECI` and `TAF` bulletins disseminated by the [NOAA Aviation Weather Center API](https://aviationweather.gov/data/api/) originate from multiple national issuers. Because a blanket redistribution license for raw international Kazakhstan TAF bulletins could not be verified, the bulk December 2026 archive `data/eval/awc_taf_dec2026.jsonl` (2,203 lines, 1,989 unique bulletins, SHA-256 `2bcf4f1914529008d83d835d80d3ccec96dd0eed8979a225e680e9c6da83f687`) has been removed from `main`; only derived evaluation metrics remain under `data/eval/`. Earlier tagged releases (`v1.0.0`, `v1.0.1`) contain the original file for archival continuity.

Live dashboard snapshots under `public/snapshots/` (`latest.json` and `history/*.json`) include current operational `METAR`/`TAF` text strings solely for real-time display on the web interface. Those third-party strings are **excluded** from the MIT license grant and are not relicensed; see the [NWS Disclaimer](https://www.weather.gov/disclaimer) regarding third-party information.
