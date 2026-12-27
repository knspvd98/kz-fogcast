"""Extract 19 Kazakhstan airports from dynamical.org noaa-gfs-forecast (Icechunk Zarr).

Designed for a US cloud runner (Colab / Kaggle / AWS us-west-2) with monthly
checkpointing so interrupted runs resume cleanly.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import dynamical_catalog
import numpy as np
import pandas as pd
import xarray as xr

from kz_minima.airports import AIRPORTS
from kz_minima.etl.cache import cached_month, complete_grid, write_parquet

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


def extract_month(
    ds: xr.Dataset,
    month_start: pd.Timestamp,
    month_end: pd.Timestamp,
    max_lead_h: int = 48,
) -> pd.DataFrame:
    lats = xr.DataArray([a.lat for a in AIRPORTS], dims="station", coords={"station": [a.icao for a in AIRPORTS]})
    lons = xr.DataArray([a.lon for a in AIRPORTS], dims="station", coords={"station": [a.icao for a in AIRPORTS]})

    # Skip lead_time == 0h because cloud/radiation/precip are NaN at analysis step
    sub = (
        ds[GFS_VARS]
        .sel(init_time=slice(month_start.to_datetime64(), month_end.to_datetime64()))
        .sel(lead_time=slice(np.timedelta64(1, "h"), np.timedelta64(max_lead_h, "h")))
        .sel(latitude=lats, longitude=lons, method="nearest")
    )
    computed = sub.compute()
    df = computed.to_dataframe().reset_index()

    # Mask dynamical.org documented >19,000m ceiling artifact ("no cloud ceiling")
    ceil = df["geopotential_height_cloud_ceiling"]
    df["gfs_has_ceiling"] = ceil.notna() & (ceil <= 19000.0)
    df.loc[ceil > 19000.0, "geopotential_height_cloud_ceiling"] = np.nan

    df["init_time"] = pd.to_datetime(df["init_time"], utc=True)
    df["lead_h"] = (pd.to_timedelta(df["lead_time"]).dt.total_seconds() / 3600).astype("int16")
    df["valid_utc"] = df["init_time"] + pd.to_timedelta(df["lead_h"], unit="h")
    return df.drop(columns=["lead_time", "latitude", "longitude"], errors="ignore")


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract KZ GFS archive from dynamical.org")
    parser.add_argument("--start", default="2021-05-01")
    parser.add_argument("--end", default="2026-12-26T06:00:00")
    parser.add_argument("--max-lead-h", type=int, default=48)
    parser.add_argument("--monthly-dir", type=Path, default=Path("data/raw/gfs_monthly"))
    parser.add_argument("--out", type=Path, default=Path("data/processed/gfs_kz.parquet"))
    args = parser.parse_args()

    args.monthly_dir.mkdir(parents=True, exist_ok=True)
    ds = dynamical_catalog.open("noaa-gfs-forecast", chunks=None)

    months = pd.period_range(args.start, args.end, freq="M")
    parts: list[Path] = []
    for p in months:
        m_file = args.monthly_dir / f"gfs_{p.strftime('%Y-%m')}.parquet"
        parts.append(m_file)
        m_start = max(pd.Timestamp(args.start), p.start_time)
        m_end = min(pd.Timestamp(args.end) + (pd.Timedelta(hours=18) if len(args.end) == 10 else pd.Timedelta(0)), p.end_time)
        grid = (m_start, m_end, args.max_lead_h, 1, GFS_VARS)
        if cached_month(m_file, *grid):
            print(f"[skip] {m_file.name}")
            continue
        print(f"[fetch] {p.strftime('%Y-%m')} ({m_start} .. {m_end}) ...")
        df_m = extract_month(ds, m_start, m_end, max_lead_h=args.max_lead_h)
        if not complete_grid(df_m, *grid):
            raise ValueError(f"Incomplete {p} grid, check archive availability and --end")
        write_parquet(df_m, m_file)
        print(f"  saved {len(df_m):,} rows -> {m_file.name}")

    full = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_parquet(full, args.out)
    print(f"Merged {len(full):,} total GFS rows -> {args.out}")


if __name__ == "__main__":
    main()
