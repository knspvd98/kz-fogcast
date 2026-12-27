"""Live inference runner: dynamical.org GFS + ECMWF IFS ENS + AWC METAR/TAF."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from kz_minima.airports import AIRPORTS, ICAO_LIST
from kz_minima.features.dataset_builder import (
    IFS_PUBLICATION_DELAY,
    attach_ifs_features,
    attach_obs_features_backward,
    forecast_grid,
)
from kz_minima.features.physics import IFS_ENS_FEATURE_COLS, ifs_available
from kz_minima.metar_parser import parse_metar
from kz_minima.ml.artifacts import load_bundle
from kz_minima.ml.calibrate import enforce_category_monotonicity
from kz_minima.taf_parser import expand_taf_hourly
from kz_minima.timing import ISSUE_OFFSET, MAX_GFS_LEAD

AWC_BASE = "https://aviationweather.gov/api/data"


def _atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    text = json.dumps(payload, ensure_ascii=False, allow_nan=False)
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def _clean_num(val: float | int | None, ndigits: int = 1) -> float | None:
    if val is None:
        return None
    f = float(val)
    if not math.isfinite(f):
        return None
    return round(f, ndigits)


def fetch_live_metar(now_utc: dt.datetime) -> tuple[dict[str, dict], pd.DataFrame]:
    ids = ",".join(ICAO_LIST)
    resp = requests.get(f"{AWC_BASE}/metar?ids={ids}&format=json&hours=12", timeout=30)
    resp.raise_for_status()

    obs_rows = []
    latest: dict[str, dict] = {}
    for rec in resp.json():
        if not isinstance(rec, dict) or rec.get("icaoId") not in ICAO_LIST:
            continue
        st = rec["icaoId"]
        try:
            obs_ts = pd.Timestamp(rec["reportTime"]).tz_convert("UTC")
            received = pd.Timestamp(rec.get("receiptTime") or rec["reportTime"]).tz_convert("UTC")
        except (KeyError, ValueError, TypeError):
            continue
        if (
            pd.isna(obs_ts)
            or pd.isna(received)
            or max(obs_ts, received) > pd.Timestamp(now_utc)
            or not isinstance(rec.get("rawOb"), str)
            or st not in rec["rawOb"].split()[:4]
        ):
            continue
        ts_str = obs_ts.isoformat()
        parsed = parse_metar(rec.get("rawOb", ""))
        obs_rows.append(
            {
                "station": st,
                "obs_utc": obs_ts,
                "available_at_utc": received,
                "vis_m": parsed.vis_m,
                "ceiling_ft": parsed.ceiling_ft,
                "temp_c": parsed.temp_c,
                "dewpoint_c": parsed.dewpoint_c,
                "wind_speed_mps": parsed.wind_speed_mps,
                "has_fg": parsed.has_fg,
                "has_fzfg": parsed.has_fzfg,
                "has_br": parsed.has_br,
                "has_fu": parsed.has_fu,
                "cat_low": parsed.cat_low,
                "lifr": parsed.lifr,
                "ifr_or_worse": parsed.ifr_or_worse,
            }
        )
        if pd.Timestamp(now_utc) - obs_ts <= pd.Timedelta(hours=2) and (
            st not in latest or obs_ts > pd.Timestamp(latest[st]["report_time"])
        ):
            latest[st] = {
                "icao": st,
                "report_time": ts_str,
                "raw": rec.get("rawOb", ""),
                "is_speci": parsed.is_speci,
                "vis_m": parsed.vis_m,
                "ceiling_ft": parsed.ceiling_ft,
                "temp_c": parsed.temp_c,
                "dewpoint_c": parsed.dewpoint_c,
                "wind_speed_mps": parsed.wind_speed_mps,
                "wx_codes": list(parsed.wx_codes),
                "cat_low": parsed.cat_low,
                "lifr": parsed.lifr,
                "ifr_or_worse": parsed.ifr_or_worse,
            }
    return latest, pd.DataFrame(obs_rows)


def fetch_live_taf() -> dict[str, dict]:
    ids = ",".join(ICAO_LIST)
    resp = requests.get(f"{AWC_BASE}/taf?ids={ids}&format=json", timeout=30)
    resp.raise_for_status()
    out: dict[str, dict] = {}
    for rec in resp.json():
        if not isinstance(rec, dict) or not isinstance(rec.get("rawTAF"), str):
            continue
        st = rec.get("icaoId")
        issue_time = rec.get("issueTime")
        if not st or not issue_time:
            continue
        try:
            ts = pd.Timestamp(issue_time).tz_convert("UTC")
            if ts > pd.Timestamp.now(tz="UTC") or (st in out and ts < pd.Timestamp(out[st]["issue_time"])):
                continue
            hourly = expand_taf_hourly(rec.get("rawTAF", ""), issue_time)
        except (ValueError, TypeError):
            continue
        out[st] = {
            "issue_time": issue_time,
            "raw": rec.get("rawTAF", ""),
            "hourly": {h["valid_utc"]: h for h in hourly},
        }
    return out


def _airport_coords():
    import xarray as xr

    lats = xr.DataArray(
        [a.lat for a in AIRPORTS], dims="station", coords={"station": [a.icao for a in AIRPORTS]}
    )
    lons = xr.DataArray(
        [a.lon for a in AIRPORTS], dims="station", coords={"station": [a.icao for a in AIRPORTS]}
    )
    return lats, lons


def _pick_causal_init(init_values: np.ndarray, now_utc: dt.datetime, delay: pd.Timedelta) -> pd.Timestamp:
    cutoff = pd.Timestamp(now_utc) - delay
    ts_all = pd.to_datetime(init_values, utc=True)
    eligible = ts_all[ts_all <= cutoff]
    if len(eligible) == 0:
        raise RuntimeError(f"No causal init_time found <= {cutoff.isoformat()}")
    return pd.Timestamp(eligible.max())


def fetch_latest_gfs(now_utc: dt.datetime, max_lead_h: int = MAX_GFS_LEAD) -> tuple[str, pd.DataFrame]:
    import dynamical_catalog

    from kz_minima.etl.extract_gfs import GFS_VARS

    ds = dynamical_catalog.open("noaa-gfs-forecast", chunks=None)
    chosen_init = _pick_causal_init(ds.init_time.values, now_utc, ISSUE_OFFSET)
    lats, lons = _airport_coords()

    sub = (
        ds[GFS_VARS]
        .sel(init_time=chosen_init.tz_convert(None).to_datetime64())
        .sel(lead_time=slice(np.timedelta64(1, "h"), np.timedelta64(max_lead_h, "h")))
        .sel(latitude=lats, longitude=lons, method="nearest")
    ).compute()
    df = sub.to_dataframe().reset_index()
    ceil = df["geopotential_height_cloud_ceiling"]
    df["gfs_has_ceiling"] = ceil.notna() & (ceil <= 19000.0)
    df.loc[ceil > 19000.0, "geopotential_height_cloud_ceiling"] = np.nan
    df["init_time"] = chosen_init
    df["lead_h"] = (pd.to_timedelta(df["lead_time"]).dt.total_seconds() / 3600).astype("int16")
    df["valid_utc"] = df["init_time"] + pd.to_timedelta(df["lead_h"], unit="h")
    return chosen_init.strftime("%Y-%m-%dT%H:%M:%SZ"), df.drop(
        columns=["lead_time", "latitude", "longitude"], errors="ignore"
    )


def fetch_latest_ifs(now_utc: dt.datetime, max_lead_h: int = MAX_GFS_LEAD) -> tuple[str, pd.DataFrame]:
    import dynamical_catalog

    from kz_minima.etl.extract_ifs_ens import IFS_VARS, aggregate_ifs_members

    ds = dynamical_catalog.open("ecmwf-ifs-ens-forecast-15-day-0-25-degree", chunks=None)
    chosen_init = _pick_causal_init(ds.init_time.values, now_utc, IFS_PUBLICATION_DELAY)
    init_np = chosen_init.tz_convert(None).to_datetime64()
    lats, lons = _airport_coords()

    sub = (
        ds[IFS_VARS]
        .sel(init_time=slice(init_np, init_np))
        .sel(lead_time=slice(np.timedelta64(3, "h"), np.timedelta64(max_lead_h, "h")))
        .sel(latitude=lats, longitude=lons, method="nearest")
    ).compute()
    return chosen_init.strftime("%Y-%m-%dT%H:%M:%SZ"), aggregate_ifs_members(sub)


def run_inference(
    bundle_path: Path,
    out_dir: Path,
    skip_gfs: bool = False,
    skip_ifs: bool = False,
    is_dry_run: bool = False,
) -> dict:
    now = dt.datetime.now(dt.timezone.utc)
    synthetic = is_dry_run or skip_gfs
    bundle = load_bundle(bundle_path)
    init = (pd.Timestamp(now) - ISSUE_OFFSET).floor("6h")
    issue_ts = init + ISSUE_OFFSET
    ifs_init = None
    ifs_df = None
    if synthetic:
        metars, obs_df, tafs = {}, pd.DataFrame(), {}
        gfs_init = init.isoformat()
        rows = []
        for a in AIRPORTS:
            for lh in range(1, 49):
                rows.append(
                    {
                        "station": a.icao,
                        "init_time": pd.Timestamp(gfs_init),
                        "lead_h": lh,
                        "valid_utc": pd.Timestamp(gfs_init) + pd.Timedelta(hours=lh),
                        "temperature_2m": -8.0,
                        "temperature_80m": -3.0,
                        "relative_humidity_2m": 88.0,
                        "geopotential_height_cloud_ceiling": np.nan,
                        "total_cloud_cover_atmosphere": 35.0,
                        "wind_u_10m": 1.0,
                        "wind_v_10m": 1.0,
                        "wind_u_80m": 1.8,
                        "wind_v_80m": 1.2,
                        "wind_u_100m": 2.0,
                        "wind_v_100m": 1.4,
                        "pressure_surface": 95000.0,
                        "pressure_reduced_to_mean_sea_level": 102800.0,
                        "downward_short_wave_radiation_flux_surface": 0.0,
                        "downward_long_wave_radiation_flux_surface": 230.0,
                        "categorical_freezing_rain_surface": 0.0,
                        "categorical_snow_surface": 0.0,
                        "precipitation_surface": 0.0,
                        "precipitable_water_atmosphere": 6.0,
                    }
                )
        gfs_df = pd.DataFrame(rows)
    else:
        with ThreadPoolExecutor(max_workers=2) as pool:
            if not skip_ifs:
                future = pool.submit(fetch_latest_ifs, issue_ts, MAX_GFS_LEAD)
            gfs_init, gfs_df = fetch_latest_gfs(now, max_lead_h=MAX_GFS_LEAD)
            if not skip_ifs:
                try:
                    ifs_init, ifs_df = future.result()
                except Exception as exc:
                    print(f"[warn] IFS unavailable, routing to nowcast: {exc}")
        metars, obs_df = fetch_live_metar(dt.datetime.now(dt.timezone.utc))
        try:
            tafs = fetch_live_taf()
        except (requests.RequestException, ValueError) as exc:
            print(f"[warn] TAF unavailable: {exc}")
            tafs = {}

    if pd.Timestamp(gfs_init) != init or not gfs_df.init_time.eq(init).all():
        raise ValueError("Expected GFS cycle unavailable")
    feat_df = forecast_grid(gfs_df)
    counts = feat_df.groupby("station").size().reindex(ICAO_LIST, fill_value=0)
    if not counts.eq(MAX_GFS_LEAD - 5).all():
        raise ValueError("Incomplete GFS station/lead grid")
    if ifs_df is not None and not ifs_df.empty:
        if (
            pd.Timestamp(ifs_init) > issue_ts - IFS_PUBLICATION_DELAY
            or not ifs_df.init_time.eq(pd.Timestamp(ifs_init)).all()
            or ifs_df.duplicated(["station", "valid_utc"]).any()
        ):
            raise ValueError("Invalid IFS initialization or duplicate keys")
        ifs_df = ifs_df.loc[ifs_df.lead_h.between(3, MAX_GFS_LEAD)]
    if not synthetic and obs_df.empty:
        raise ValueError("Missing AWC observations")
    feat_df = attach_obs_features_backward(feat_df, obs_df)
    if not synthetic and feat_df.obs_utc.isna().all():
        raise ValueError("No usable observations at issue time")
    feat_df = attach_ifs_features(feat_df, ifs_df)
    route = ifs_available(feat_df)
    for c in IFS_ENS_FEATURE_COLS:
        if c not in feat_df:
            feat_df[c] = np.nan
    feat_df["uses_ifs"] = route
    targets = ("cat_low", "lifr", "ifr_or_worse")
    for name, mask in (("nowcast", ~route), ("v2_nowcast_ifs", route)):
        if not mask.any():
            continue
        config = bundle["modes"][name]
        X = feat_df.loc[mask, config["features"]]
        h = X.horizon_from_issue_h.to_numpy()
        probs = enforce_category_monotonicity(
            *(
                config["calibrators"][t].predict(config["models"][t].predict_proba(X)[:, 1], h)
                for t in targets
            )
        )
        if not np.isfinite(probs).all():
            raise ValueError("Non-finite probabilities")
        for col, values in zip(("p_cat_low", "p_lifr", "p_ifr"), probs):
            feat_df.loc[mask, col] = np.round(values, 4)

    now = dt.datetime.now(dt.timezone.utc)
    if pd.Timestamp(now) >= issue_ts + pd.Timedelta(hours=6):
        raise ValueError("Cycle expired during inference")
    feat_df = feat_df.loc[feat_df.valid_utc > now]
    n_ifs = int(feat_df.uses_ifs.sum())
    model_mode = "dry_run" if synthetic else ("lightgbm_v2_routed" if n_ifs else "lightgbm_nowcast")
    airports_out: dict[str, dict] = {}
    for a in AIRPORTS:
        sub = feat_df[feat_df["station"] == a.icao].sort_values("valid_utc")
        taf_info = tafs.get(a.icao, {})
        taf_hourly = taf_info.get("hourly", {})
        fcst_rows = []
        for _, r in sub.iterrows():
            v_iso = pd.Timestamp(r["valid_utc"]).tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ")
            th = taf_hourly.get(v_iso, {})
            fcst_rows.append(
                {
                    "valid_utc": v_iso,
                    "lead_h": math.ceil((r["valid_utc"] - now).total_seconds() / 3600),
                    "gfs_lead_h": int(r["lead_h"]),
                    "uses_ifs": bool(r["uses_ifs"]),
                    "p_cat_low": _clean_num(r["p_cat_low"], 4),
                    "p_lifr": _clean_num(r["p_lifr"], 4),
                    "p_ifr": _clean_num(r["p_ifr"], 4),
                    "t_2m": _clean_num(r["temperature_2m"], 1),
                    "inv_80m_2m": _clean_num(r["inv_80m_2m"], 1),
                    "dew_dep": _clean_num(r["dew_point_dep"], 1),
                    "ws_10m": _clean_num(r["ws_10m"], 1),
                    "ws_80m": _clean_num(r["ws_80m"], 1),
                    "calm_streak_h": int(r["calm_10m_streak_h"]),
                    "taf_base_lifr": th.get("taf_base_lifr"),
                    "taf_any_lifr": th.get("taf_any_lifr"),
                }
            )
        peak_lifr_12h = max((x["p_lifr"] for x in fcst_rows if x["lead_h"] <= 12), default=0.0)
        peak_lifr_48h = max((x["p_lifr"] for x in fcst_rows if x["p_lifr"] is not None), default=0.0)
        airports_out[a.icao] = {
            "icao": a.icao,
            "name_ru": a.name_ru,
            "name_en": a.name_en,
            "lat": a.lat,
            "lon": a.lon,
            "elevation_m": a.elevation_m,
            "climate_zone": a.climate_zone,
            "current_metar": metars.get(a.icao),
            "model_obs_utc": sub.obs_utc.iloc[0].isoformat() if pd.notna(sub.obs_utc.iloc[0]) else None,
            "current_taf": {"issue_time": taf_info.get("issue_time"), "raw": taf_info.get("raw")},
            "peak_lifr_12h": round(peak_lifr_12h, 4),
            "peak_lifr_48h": round(peak_lifr_48h, 4),
            "forecast": fcst_rows,
        }

    snapshot = {
        "generated_at_utc": now.isoformat().replace("+00:00", "Z"),
        "model_issue_utc": issue_ts.isoformat(),
        "model_sha256": bundle["model_sha256"],
        "ifs_rows": n_ifs,
        "forecast_rows": len(feat_df),
        "gfs_init_utc": gfs_init,
        "ifs_init_utc": ifs_init,
        "model_mode": model_mode,
        "is_synthetic": synthetic,
        "airports": airports_out,
    }

    if not synthetic:
        from kz_minima.snapshot import valid_snapshot

        if valid_snapshot(snapshot) is None:
            raise ValueError("Refusing to publish an invalid snapshot")
    target_dir = (out_dir / "dry_run") if (is_dry_run or skip_gfs) else out_dir
    if not (is_dry_run or skip_gfs):
        hist_file = out_dir / "history" / f"{now.strftime('%Y-%m-%dT%H-%M-%S')}Z.json"
        _atomic_write_json(hist_file, snapshot)
    _atomic_write_json(target_dir / "latest.json", snapshot)
    return snapshot


def main() -> None:
    parser = argparse.ArgumentParser(description="Run live KZ aerodrome minima inference")
    parser.add_argument("--bundle", type=Path, default=Path("models/bundle.pkl"))
    parser.add_argument("--out-dir", type=Path, default=Path("public/snapshots"))
    parser.add_argument("--skip-gfs", action="store_true", help="Skip dynamical.org fetch (offline dry-run)")
    parser.add_argument("--skip-ifs", action="store_true", help="Skip ECMWF IFS ENS live fetch")
    parser.add_argument(
        "--dry-run", action="store_true", help="Write isolated synthetic snapshot to dry_run/"
    )
    args = parser.parse_args()

    snap = run_inference(
        args.bundle,
        args.out_dir,
        skip_gfs=(args.skip_gfs or args.dry_run),
        skip_ifs=(args.skip_ifs or args.dry_run),
        is_dry_run=args.dry_run,
    )
    print(
        f"Generated live snapshot ({snap['model_mode']}, synthetic={snap['is_synthetic']}): "
        f"{len(snap['airports'])} airports, gfs_init={snap['gfs_init_utc']}, ifs_init={snap['ifs_init_utc']}"
    )


if __name__ == "__main__":
    main()
