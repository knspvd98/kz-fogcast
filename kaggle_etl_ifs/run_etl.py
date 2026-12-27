"""Self-contained Kaggle US-runner ETL for ECMWF IFS ENS 0.25° (51 members, 2021-05 .. 2026-12)."""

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

IFS_VARS = [
    "temperature_2m", "dew_point_temperature_2m", "temperature_925hpa",
    "wind_u_10m", "wind_v_10m", "total_cloud_cover_atmosphere",
]

def aggregate_ifs(ds_sub):
    t2m = ds_sub["temperature_2m"].to_numpy()
    td2m = ds_sub["dew_point_temperature_2m"].to_numpy()
    t925 = ds_sub["temperature_925hpa"].to_numpy()
    ws10 = np.hypot(ds_sub["wind_u_10m"].to_numpy(), ds_sub["wind_v_10m"].to_numpy())
    tcc = ds_sub["total_cloud_cover_atmosphere"].to_numpy()
    if np.nanmedian(t2m) > 150.0:
        t2m, td2m, t925 = t2m - 273.15, td2m - 273.15, t925 - 273.15
    dew_dep = t2m - td2m
    inv_925 = t925 - t2m
    ens_ax = ds_sub["temperature_2m"].dims.index("ensemble_member")
    non_ens = [d for d in ds_sub["temperature_2m"].dims if d != "ensemble_member"]
    idx = pd.MultiIndex.from_product([ds_sub[d].values for d in non_ens], names=non_ens)
    out = pd.DataFrame(index=idx).reset_index()
    for prefix, arr in (("ifs_t2m", t2m), ("ifs_dew_dep", dew_dep), ("ifs_ws10m", ws10), ("ifs_inv925", inv_925)):
        with np.errstate(invalid="ignore"):
            out[f"{prefix}_mean"] = np.nanmean(arr, axis=ens_ax).ravel().astype(np.float32)
            out[f"{prefix}_std"] = np.nanstd(arr, axis=ens_ax).ravel().astype(np.float32)
            out[f"{prefix}_p10"] = np.nanpercentile(arr, 10, axis=ens_ax).ravel().astype(np.float32)
            out[f"{prefix}_p90"] = np.nanpercentile(arr, 90, axis=ens_ax).ravel().astype(np.float32)
    with np.errstate(invalid="ignore"):
        all_nan_kd = np.all(np.isnan(tcc), axis=ens_ax, keepdims=True)
        all_nan = np.squeeze(all_nan_kd, axis=ens_ax)
        safe_tcc = np.where(all_nan_kd, 0.0, tcc)
        out["ifs_tcc_mean"] = np.where(all_nan, np.nan, np.nanmean(safe_tcc, axis=ens_ax)).ravel().astype(np.float32)
        out["ifs_tcc_std"] = np.where(all_nan, np.nan, np.nanstd(safe_tcc, axis=ens_ax)).ravel().astype(np.float32)
    valid_sat = np.isfinite(dew_dep)
    valid_calm = np.isfinite(ws10)
    valid_both = valid_sat & valid_calm
    sat_f = np.where(valid_sat, (dew_dep < 1.5).astype(np.float32), np.nan)
    calm_f = np.where(valid_calm, (ws10 < 2.5).astype(np.float32), np.nan)
    both_f = np.where(valid_both, ((dew_dep < 1.5) & (ws10 < 2.5)).astype(np.float32), np.nan)
    with np.errstate(invalid="ignore"):
        out["ifs_prob_sat"] = np.nanmean(sat_f, axis=ens_ax).ravel().astype(np.float32)
        out["ifs_prob_calm"] = np.nanmean(calm_f, axis=ens_ax).ravel().astype(np.float32)
        out["ifs_prob_fog_cond"] = np.nanmean(both_f, axis=ens_ax).ravel().astype(np.float32)
    out["init_time"] = pd.to_datetime(out["init_time"], utc=True)
    out["lead_h"] = (pd.to_timedelta(out["lead_time"]).dt.total_seconds() / 3600).astype("int16")
    out["valid_utc"] = out["init_time"] + pd.to_timedelta(out["lead_h"], unit="h")
    return out.drop(columns=["lead_time"], errors="ignore")

lats = xr.DataArray([a[1] for a in AIRPORTS], dims="station", coords={"station": [a[0] for a in AIRPORTS]})
lons = xr.DataArray([a[2] for a in AIRPORTS], dims="station", coords={"station": [a[0] for a in AIRPORTS]})

print("Opening ecmwf-ifs-ens-forecast-15-day-0-25-degree...", flush=True)
ds = dynamical_catalog.open("ecmwf-ifs-ens-forecast-15-day-0-25-degree", chunks=None)
months = pd.period_range("2021-05-01", "2026-12-26", freq="M")
out_dir = Path("/kaggle/working/ifs_monthly")
out_dir.mkdir(parents=True, exist_ok=True)

def process_month(p):
    m_file = out_dir / f"ifs_{p.strftime('%Y-%m')}.parquet"
    m_start = max(pd.Timestamp("2021-05-01"), p.start_time)
    m_end = min(pd.Timestamp("2026-12-26"), p.end_time)
    cycles = pd.date_range(m_start, m_end, freq="24h", tz="UTC")
    leads = range(3, 49, 3)
    def complete(frame):
        return (set(["station","lead_h","init_time","valid_utc"] + [f"ifs_{name}_{stat}" for name in ("t2m","dew_dep","ws10m","inv925") for stat in ("mean","std","p10","p90")] + ["ifs_prob_sat","ifs_prob_fog_cond","ifs_prob_calm","ifs_tcc_mean","ifs_tcc_std"]).issubset(frame)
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
                ds[IFS_VARS]
                .sel(init_time=slice(m_start.to_datetime64(), m_end.to_datetime64()))
                .sel(lead_time=slice(np.timedelta64(3, "h"), np.timedelta64(48, "h")))
                .sel(latitude=lats, longitude=lons, method="nearest")
            ).compute()
            df = aggregate_ifs(sub)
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
with ThreadPoolExecutor(max_workers=2) as pool:
    futs = {pool.submit(process_month, p): p for p in months}
    for fut in as_completed(futs):
        parts.append(fut.result())

parts.sort()
full = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
out_path = Path("/kaggle/working/ifs_ens_kz.parquet")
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
