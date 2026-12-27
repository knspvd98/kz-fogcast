"""Extract & aggregate v2 ensemble features from dynamical.org ECMWF IFS ENS 0.25°.

Reduces 51 ensemble members at 19 Kazakhstan airports into compact ensemble
statistics (mean, std, p10, p90, member-agreement probabilities) per
(station, init_time, valid_utc), handling documented NaN outages cleanly.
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
from kz_minima.features.physics import IFS_ENS_FEATURE_COLS

IFS_VARS = [
    "temperature_2m",
    "dew_point_temperature_2m",
    "temperature_925hpa",
    "wind_u_10m",
    "wind_v_10m",
    "total_cloud_cover_atmosphere",
]


def aggregate_ifs_members(ds_sub: xr.Dataset) -> pd.DataFrame:
    """Collapse 51 ensemble members into compact uncertainty & agreement features."""
    t2m = ds_sub["temperature_2m"].to_numpy()
    td2m = ds_sub["dew_point_temperature_2m"].to_numpy()
    t925 = ds_sub["temperature_925hpa"].to_numpy()
    u10 = ds_sub["wind_u_10m"].to_numpy()
    v10 = ds_sub["wind_v_10m"].to_numpy()
    ws10 = np.hypot(u10, v10)
    tcc = ds_sub["total_cloud_cover_atmosphere"].to_numpy()

    if np.nanmedian(t2m) > 150.0:
        t2m = t2m - 273.15
        td2m = td2m - 273.15
        t925 = t925 - 273.15

    dew_dep = t2m - td2m
    inv_925 = t925 - t2m

    # Member axis is the dimension named "ensemble_member"
    ens_ax = ds_sub["temperature_2m"].dims.index("ensemble_member")

    def _stats(arr: np.ndarray, prefix: str) -> dict[str, np.ndarray]:
        return {
            f"{prefix}_mean": np.nanmean(arr, axis=ens_ax).ravel(),
            f"{prefix}_std": np.nanstd(arr, axis=ens_ax).ravel(),
            f"{prefix}_p10": np.nanpercentile(arr, 10, axis=ens_ax).ravel(),
            f"{prefix}_p90": np.nanpercentile(arr, 90, axis=ens_ax).ravel(),
        }

    # Build coordinate index grid matching ravel() order (without ensemble_member)
    non_ens_dims = [d for d in ds_sub["temperature_2m"].dims if d != "ensemble_member"]
    coords = {d: ds_sub[d].values for d in non_ens_dims}
    idx = pd.MultiIndex.from_product([coords[d] for d in non_ens_dims], names=non_ens_dims)
    out = pd.DataFrame(index=idx).reset_index()

    for prefix, arr in (
        ("ifs_t2m", t2m),
        ("ifs_dew_dep", dew_dep),
        ("ifs_ws10m", ws10),
        ("ifs_inv925", inv_925),
    ):
        for col, vals in _stats(arr, prefix).items():
            out[col] = vals.astype(np.float32)

    # TCC has a known 2024-04..2025-11 NaN outage; guard nanmean safely
    with np.errstate(invalid="ignore"):
        all_nan_kd = np.all(np.isnan(tcc), axis=ens_ax, keepdims=True)
        all_nan = np.squeeze(all_nan_kd, axis=ens_ax)
        safe_tcc = np.where(all_nan_kd, 0.0, tcc)
        tcc_mean = np.where(all_nan, np.nan, np.nanmean(safe_tcc, axis=ens_ax))
        tcc_std = np.where(all_nan, np.nan, np.nanstd(safe_tcc, axis=ens_ax))
        out["ifs_tcc_mean"] = tcc_mean.ravel().astype(np.float32)
        out["ifs_tcc_std"] = tcc_std.ravel().astype(np.float32)

    # Member-agreement probabilities for fog / stagnation (preserve NaN for missing members)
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


def extract_month(
    ds: xr.Dataset,
    month_start: pd.Timestamp,
    month_end: pd.Timestamp,
    max_lead_h: int = 48,
) -> pd.DataFrame:
    lats = xr.DataArray([a.lat for a in AIRPORTS], dims="station", coords={"station": [a.icao for a in AIRPORTS]})
    lons = xr.DataArray([a.lon for a in AIRPORTS], dims="station", coords={"station": [a.icao for a in AIRPORTS]})

    sub = (
        ds[IFS_VARS]
        .sel(init_time=slice(month_start.to_datetime64(), month_end.to_datetime64()))
        .sel(lead_time=slice(np.timedelta64(3, "h"), np.timedelta64(max_lead_h, "h")))
        .sel(latitude=lats, longitude=lons, method="nearest")
    ).compute()
    return aggregate_ifs_members(sub)


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract v2 ECMWF IFS ENS archive (51 members)")
    parser.add_argument("--start", default="2021-05-01")
    parser.add_argument("--end", default="2026-12-26")
    parser.add_argument("--max-lead-h", type=int, default=48)
    parser.add_argument("--monthly-dir", type=Path, default=Path("data/raw/ifs_ens_monthly"))
    parser.add_argument("--out", type=Path, default=Path("data/processed/ifs_ens_kz.parquet"))
    args = parser.parse_args()

    args.monthly_dir.mkdir(parents=True, exist_ok=True)
    ds = dynamical_catalog.open("ecmwf-ifs-ens-forecast-15-day-0-25-degree", chunks=None)

    months = pd.period_range(args.start, args.end, freq="M")
    parts: list[Path] = []
    for p in months:
        m_file = args.monthly_dir / f"ifs_ens_{p.strftime('%Y-%m')}.parquet"
        parts.append(m_file)
        m_start = max(pd.Timestamp(args.start), p.start_time)
        m_end = min(pd.Timestamp(args.end), p.end_time)
        grid = (m_start, m_end, args.max_lead_h, 3, IFS_ENS_FEATURE_COLS)
        if cached_month(m_file, *grid):
            print(f"[skip] {m_file.name}")
            continue
        print(f"[fetch] {p.strftime('%Y-%m')} ...")
        df_m = extract_month(ds, m_start, m_end, max_lead_h=args.max_lead_h)
        if not complete_grid(df_m, *grid):
            raise ValueError(f"Incomplete {p} grid, check archive availability and --end")
        write_parquet(df_m, m_file)
        print(f"  saved {len(df_m):,} rows -> {m_file.name}")

    full = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_parquet(full, args.out)
    print(f"Merged {len(full):,} IFS ENS rows -> {args.out}")


if __name__ == "__main__":
    main()
