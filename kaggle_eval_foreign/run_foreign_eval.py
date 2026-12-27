"""Kaggle US-runner: 1-year (4-season) zero-shot + prior-shift validation across 8 foreign airports.

Downloads 2025-12-01 .. 2026-12-26 GFS 0.25 deg from dynamical.org (fast inside US cloud)
and IEM ASOS METAR/SPECI for 8 contrast airports:
  - Central Asian basins: UCFM (Bishkek), UCFO (Osh)
  - Europe fog hubs:      LIML (Milan), EDDF (Frankfurt), EGLL (London)
  - North America marine: KSFO (San Francisco), KJFK (New York)
  - Desert / dust / heat: OMDB (Dubai)

Outputs:
  - foreign_gfs_1y.parquet
  - foreign_metar_1y.parquet
  - foreign_eval_summary.json  (if bundle.pkl is provided via KZ_BUNDLE_PATH)
"""

from __future__ import annotations

import io
import json
import os
from pathlib import Path

import pandas as pd
import requests

FOREIGN_STATIONS = {
    "UCFM": {"name": "Bishkek (KG)", "lat": 43.0613, "lon": 74.4776, "elev": 637, "climate_zone": "basin"},
    "UCFO": {"name": "Osh (KG)", "lat": 40.6090, "lon": 72.7933, "elev": 892, "climate_zone": "basin"},
    "LIML": {"name": "Milan Linate (IT)", "lat": 45.4451, "lon": 9.2767, "elev": 108, "climate_zone": "basin"},
    "EDDF": {"name": "Frankfurt (DE)", "lat": 50.0379, "lon": 8.5622, "elev": 111, "climate_zone": "steppe"},
    "EGLL": {"name": "London Heathrow (GB)", "lat": 51.4700, "lon": -0.4543, "elev": 25, "climate_zone": "caspian"},
    "KSFO": {"name": "San Francisco (US)", "lat": 37.6213, "lon": -122.3790, "elev": 4, "climate_zone": "caspian"},
    "KJFK": {"name": "New York JFK (US)", "lat": 40.6413, "lon": -73.7781, "elev": 4, "climate_zone": "caspian"},
    "OMDB": {"name": "Dubai (AE)", "lat": 25.2532, "lon": 55.3657, "elev": 19, "climate_zone": "south"},
}

GFS_VARS = [
    "temperature_2m",
    "temperature_80m",
    "relative_humidity_2m",
    "geopotential_height_cloud_ceiling",
    "total_cloud_cover_atmosphere",
    "wind_u_10m",
    "wind_v_10m",
    "wind_u_80m",
    "wind_v_80m",
    "wind_u_100m",
    "wind_v_100m",
    "pressure_surface",
    "pressure_reduced_to_mean_sea_level",
    "downward_short_wave_radiation_flux_surface",
    "downward_long_wave_radiation_flux_surface",
    "categorical_freezing_rain_surface",
    "categorical_snow_surface",
    "precipitation_surface",
    "precipitable_water_atmosphere",
]

START = "2025-12-01"
END = "2026-12-26T06:00:00"
OUT_DIR = Path(os.getenv("KZ_OUT_DIR", "."))


def download_iem_metar() -> Path:
    out = OUT_DIR / "foreign_metar_1y.parquet"
    if out.exists():
        print(f"[skip] {out}")
        return out
    params = [
        ("data", "metar"),
        ("year1", "2025"),
        ("month1", "11"),
        ("day1", "28"),
        ("year2", "2026"),
        ("month2", "12"),
        ("day2", "28"),
        ("tz", "Etc/UTC"),
        ("format", "onlycomma"),
        ("latlon", "no"),
        ("elev", "no"),
        ("missing", "M"),
        ("trace", "T"),
        ("direct", "no"),
        ("report_type", "3"),
        ("report_type", "4"),
    ]
    for st in FOREIGN_STATIONS:
        params.append(("station", st))
    resp = requests.get(
        "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py",
        params=params,
        timeout=180,
    )
    resp.raise_for_status()
    df = pd.read_csv(io.StringIO(resp.text))
    df.to_parquet(out, index=False)
    print(f"[ok] METAR saved: {len(df):,} rows -> {out}")
    return out


def download_gfs_1y() -> Path:
    import subprocess, sys
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "dynamical-catalog", "icechunk", "zarr", "xarray"])
    import dynamical_catalog
    import numpy as np
    import xarray as xr

    out = OUT_DIR / "foreign_gfs_1y.parquet"
    if out.exists():
        print(f"[skip] {out}")
        return out

    from concurrent.futures import ThreadPoolExecutor

    sts = list(FOREIGN_STATIONS.keys())
    lats = xr.DataArray([FOREIGN_STATIONS[s]["lat"] for s in sts], dims="station", coords={"station": sts})
    lons = xr.DataArray([FOREIGN_STATIONS[s]["lon"] for s in sts], dims="station", coords={"station": sts})
    ds = dynamical_catalog.open("noaa-gfs-forecast", chunks=None)

    months = list(pd.period_range(START, END, freq="M"))

    def _fetch_month(p: pd.Period) -> pd.DataFrame:
        m_start = max(pd.Timestamp(START), p.start_time)
        m_end = min(pd.Timestamp(END), p.end_time)
        print(f"[fetch GFS] {p} ({m_start} .. {m_end})", flush=True)
        sub = (
            ds[GFS_VARS]
            .sel(init_time=slice(m_start.to_datetime64(), m_end.to_datetime64()))
            .sel(lead_time=slice(np.timedelta64(1, "h"), np.timedelta64(48, "h")))
            .sel(latitude=lats, longitude=lons, method="nearest")
        )
        df_m = sub.compute().to_dataframe().reset_index()
        ceil = df_m["geopotential_height_cloud_ceiling"]
        df_m["gfs_has_ceiling"] = ceil.notna() & (ceil <= 19000.0)
        df_m.loc[ceil > 19000.0, "geopotential_height_cloud_ceiling"] = np.nan
        df_m["init_time"] = pd.to_datetime(df_m["init_time"], utc=True)
        df_m["lead_h"] = (pd.to_timedelta(df_m["lead_time"]).dt.total_seconds() / 3600).astype("int16")
        df_m["valid_utc"] = df_m["init_time"] + pd.to_timedelta(df_m["lead_h"], unit="h")
        print(f"[done GFS] {p}: {len(df_m):,} rows", flush=True)
        return df_m.drop(columns=["lead_time", "latitude", "longitude"], errors="ignore")

    with ThreadPoolExecutor(max_workers=5) as ex:
        parts = list(ex.map(_fetch_month, months))

    full = pd.concat(parts, ignore_index=True)
    full.to_parquet(out, index=False)
    print(f"[ok] GFS saved: {len(full):,} rows -> {out}")
    return out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    download_iem_metar()
    download_gfs_1y()
    manifest = {
        "stations": list(FOREIGN_STATIONS.keys()),
        "start": START,
        "end": END,
        "files": ["foreign_metar_1y.parquet", "foreign_gfs_1y.parquet"],
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print("[done] ready for local zero-shot + prior-shift evaluation")


if __name__ == "__main__":
    main()
