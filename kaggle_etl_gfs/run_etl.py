"""Self-contained Kaggle US-runner ETL for noaa-gfs-forecast (2021-05 .. 2026-12)."""

import os
import subprocess
import sys
from pathlib import Path

WORKER_CODE = r'''
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import dynamical_catalog
import numpy as np
import pandas as pd
import xarray as xr

AIRPORTS = [
    ("UAAA", 43.352, 77.041), ("UACC", 51.022, 71.467), ("UAII", 42.364, 69.479),
    ("UATE", 43.860, 51.092), ("UATG", 47.122, 51.821), ("UATT", 50.246, 57.207),
    ("UAKK", 49.671, 73.334), ("UAUU", 53.207, 63.550), ("UARR", 51.151, 51.543),
    ("UAOO", 44.707, 65.592), ("UACP", 54.775, 69.183), ("UACK", 53.329, 69.595),
    ("UADD", 42.854, 71.304), ("UASP", 52.195, 77.074), ("UAKD", 47.708, 67.738),
    ("UAAH", 46.893, 75.005), ("UASS", 50.351, 80.234), ("UAAT", 45.125, 78.442),
    ("UAIT", 43.311, 68.551),
]

GFS_VARS = [
    "temperature_2m", "temperature_80m", "relative_humidity_2m",
    "geopotential_height_cloud_ceiling", "total_cloud_cover_atmosphere",
    "wind_u_10m", "wind_v_10m", "wind_u_80m", "wind_v_80m",
    "wind_u_100m", "wind_v_100m", "pressure_surface",
    "pressure_reduced_to_mean_sea_level",
    "downward_short_wave_radiation_flux_surface",
    "downward_long_wave_radiation_flux_surface",
    "categorical_freezing_rain_surface", "categorical_snow_surface",
    "precipitation_surface", "precipitable_water_atmosphere",
]

lats = xr.DataArray([a[1] for a in AIRPORTS], dims="station", coords={"station": [a[0] for a in AIRPORTS]})
lons = xr.DataArray([a[2] for a in AIRPORTS], dims="station", coords={"station": [a[0] for a in AIRPORTS]})

print("Opening noaa-gfs-forecast...", flush=True)
ds = dynamical_catalog.open("noaa-gfs-forecast", chunks=None)
months = pd.period_range("2021-05-01", "2026-12-26", freq="M")
out_dir = Path("/kaggle/working/gfs_monthly")
out_dir.mkdir(parents=True, exist_ok=True)

def process_month(p):
    m_file = out_dir / f"gfs_{p.strftime('%Y-%m')}.parquet"
    m_start = max(pd.Timestamp("2021-05-01"), p.start_time)
    m_end = min(pd.Timestamp("2026-12-26T06:00:00"), p.end_time)
    cycles = pd.date_range(m_start, m_end, freq="6h", tz="UTC")
    leads = range(1, 49, 1)
    def complete(frame):
        return (set(["station","lead_h","init_time","valid_utc"] + GFS_VARS).issubset(frame)
                and len(frame) == len(AIRPORTS) * len(cycles) * len(leads)
                and frame.station.isin([a[0] for a in AIRPORTS]).all()
                and frame.init_time.isin(cycles).all() and frame.lead_h.isin(leads).all()
                and frame.valid_utc.eq(frame.init_time + pd.to_timedelta(frame.lead_h,unit="h")).all()
                and not frame.duplicated(["station","init_time","lead_h"]).any())
    if m_file.exists():
        try:
            if complete(pd.read_parquet(m_file)):
                return m_file
        except (OSError, TypeError, ValueError):
            pass
    for attempt in range(3):
        try:
            t0 = time.perf_counter()
            sub = (
                ds[GFS_VARS]
                .sel(init_time=slice(m_start.to_datetime64(), m_end.to_datetime64()))
                .sel(lead_time=slice(np.timedelta64(1, "h"), np.timedelta64(48, "h")))
                .sel(latitude=lats, longitude=lons, method="nearest")
            ).compute()
            df = sub.to_dataframe().reset_index()
            ceil = df["geopotential_height_cloud_ceiling"]
            df["gfs_has_ceiling"] = ceil.notna() & (ceil <= 19000.0)
            df.loc[ceil > 19000.0, "geopotential_height_cloud_ceiling"] = np.nan
            df["init_time"] = pd.to_datetime(df["init_time"], utc=True)
            df["lead_h"] = (pd.to_timedelta(df["lead_time"]).dt.total_seconds() / 3600).astype("int16")
            df["valid_utc"] = df["init_time"] + pd.to_timedelta(df["lead_h"], unit="h")
            df = df.drop(columns=["lead_time", "latitude", "longitude"], errors="ignore")
            if not complete(df):
                raise ValueError(f"Incomplete {p} grid")
            tmp = m_file.with_suffix(".tmp")
            df.to_parquet(tmp, index=False)
            tmp.replace(m_file)
            print(f"[OK] {p} rows={len(df):,} in {time.perf_counter()-t0:.1f}s", flush=True)
            return m_file
        except Exception as exc:
            print(f"[RETRY {attempt+1}] {p}: {exc}", flush=True)
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"Failed month {p}")

parts = []
with ThreadPoolExecutor(max_workers=4) as pool:
    futs = {pool.submit(process_month, p): p for p in months}
    for fut in as_completed(futs):
        parts.append(fut.result())

parts.sort()
full = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
out_path = Path("/kaggle/working/gfs_kz.parquet")
full.to_parquet(out_path, index=False)
print(f"DONE: {len(full):,} rows -> {out_path} ({out_path.stat().st_size / 1e6:.1f} MB)", flush=True)
'''

def main():
    Path("/tmp/worker.py").write_text(WORKER_CODE, encoding="utf-8")
    if sys.version_info >= (3, 12):
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "dynamical-catalog", "icechunk", "xarray", "zarr", "pandas", "pyarrow"], check=True)
        subprocess.run([sys.executable, "/tmp/worker.py"], check=True)
    else:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "uv"], check=True)
        subprocess.run(["uv", "venv", "--python", "3.12", "/tmp/venv312"], check=True)
        subprocess.run(["uv", "pip", "install", "--python", "/tmp/venv312/bin/python", "dynamical-catalog", "icechunk", "xarray", "zarr", "pandas", "pyarrow"], check=True)
        subprocess.run(["/tmp/venv312/bin/python", "/tmp/worker.py"], check=True)

if __name__ == "__main__":
    main()
