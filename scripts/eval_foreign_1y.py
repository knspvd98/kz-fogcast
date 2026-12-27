"""Honest 12-month (2025-12 .. 2026-11) out-of-sample foreign validation across 8 airports.

Includes:
  - Exact 12-month window (no double-counted December).
  - 8 unseen foreign airports across 4 regions: EDDF, EGLL, LIML, OMDB, UCFM, UCFO, KSFO, KJFK
    (US statute-mile visibility parsed via _parse_us_sm_vis_m; IEM FAA LIDs mapped to ICAO).
  - Reports marginalized predictions across all 19 KZ station_idx values (so unseen airports
    do NOT silently impersonate UAAA/station_idx=0).
  - Uses strict OUT-OF-SAMPLE Leave-One-Season-Out (LOSO) and chronological H1 -> H2 splits
    for both prior-shift recalibration and seasonal climatology.
  - Uses half-open horizon bins (0, 6], (6, 12], (12, 24], (24, 48] so zero rows are dropped.
  - Reports both forecast-hour rows and unique (station, valid_utc) latest-issue hours.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

from kz_minima.airports import AIRPORTS, Airport
from kz_minima.features import physics
from kz_minima.features.dataset_builder import attach_obs_features_backward
from kz_minima.features.physics import compute_nwp_features
from kz_minima.metar_parser import parse_metar
from kz_minima.ml.artifacts import FEATURES, load_bundle
from kz_minima.ml.calibrate import enforce_category_monotonicity
from kz_minima.timing import ISSUE_OFFSET

DATA_DIR = Path("data/processed/foreign_1y")
BUNDLE = Path("models/bundle.pkl")
OUT_JSON = Path("data/eval/foreign_1y_validation.json")

FOREIGN_STATIONS = {
    "UCFM": {"name": "Bishkek (KG)", "lat": 43.0613, "lon": 74.4776, "elev": 637, "zone": "basin"},
    "UCFO": {"name": "Osh (KG)", "lat": 40.6090, "lon": 72.7933, "elev": 892, "zone": "basin"},
    "LIML": {"name": "Milan Linate (IT)", "lat": 45.4451, "lon": 9.2767, "elev": 108, "zone": "basin"},
    "EDDF": {"name": "Frankfurt (DE)", "lat": 50.0379, "lon": 8.5622, "elev": 111, "zone": "steppe"},
    "EGLL": {"name": "London Heathrow (GB)", "lat": 51.4700, "lon": -0.4543, "elev": 25, "zone": "caspian"},
    "OMDB": {"name": "Dubai (AE)", "lat": 25.2532, "lon": 55.3657, "elev": 19, "zone": "south"},
    "KSFO": {"name": "San Francisco (US)", "lat": 37.6213, "lon": -122.3790, "elev": 4, "zone": "caspian"},
    "KJFK": {"name": "New York JFK (US)", "lat": 40.6413, "lon": -73.7781, "elev": 4, "zone": "caspian"},
}

FAA_TO_ICAO = {"SFO": "KSFO", "JFK": "KJFK"}


def _parse_us_sm_vis_m(raw: str) -> int | None:
    """Parse US statute-mile visibility strictly in the main METAR body (before RMK/TEMPO/BECMG)."""
    import re
    body = re.split(r"\s+(?:RMK|TEMPO|BECMG|NOSIG)\b", raw, maxsplit=1)[0]
    m = re.search(r"(?:^|\s)(P|M)?(?:(\d+)\s+)?(\d+)/(\d+)SM(?:\s|$)", body)
    if m:
        prefix, whole, num, den = m.group(1), m.group(2), int(m.group(3)), int(m.group(4))
        miles = (int(whole) if whole else 0) + num / max(den, 1)
        if prefix == "M":
            miles = max(0.05, miles - 0.05)
        return min(10000, int(round(miles * 1609.344)))
    m2 = re.search(r"(?:^|\s)(P)?(\d+)SM(?:\s|$)", body)
    if m2:
        miles = int(m2.group(2))
        if m2.group(1) == "P":
            return 10000
        return min(10000, int(round(miles * 1609.344)))
    return None


def _prior_shift(p: np.ndarray, source_prior: float, target_prior: float) -> np.ndarray:
    eps = 1e-6
    pc = np.clip(p, eps, 1.0 - eps)
    sp = np.clip(source_prior, eps, 1.0 - eps)
    tp = np.clip(target_prior, eps, 1.0 - eps)
    logit = np.log(pc / (1.0 - pc))
    shift = np.log(tp / (1.0 - tp)) - np.log(sp / (1.0 - sp))
    return 1.0 / (1.0 + np.exp(-(logit + shift)))


def _score(y: np.ndarray, p_zs: np.ndarray, p_ps: np.ndarray, p_clim: np.ndarray, p_pers: np.ndarray) -> dict:
    has_both = len(np.unique(y)) == 2
    b_zs = float(brier_score_loss(y, p_zs))
    b_ps = float(brier_score_loss(y, p_ps))
    b_c = float(brier_score_loss(y, p_clim))
    b_p = float(brier_score_loss(y, p_pers))
    return {
        "n_rows": int(len(y)),
        "n_lifr": int(y.sum()),
        "lifr_rate": round(float(y.mean()), 4),
        "zero_shot_brier": round(b_zs, 5),
        "oos_prior_shift_brier": round(b_ps, 5),
        "oos_clim_brier": round(b_c, 5),
        "persist_brier": round(b_p, 5),
        "bss_vs_clim_zero_shot": round(1.0 - b_zs / max(b_c, 1e-6), 4),
        "bss_vs_clim_oos_prior_shift": round(1.0 - b_ps / max(b_c, 1e-6), 4),
        "pr_auc": round(float(average_precision_score(y, p_zs)), 4) if has_both else None,
        "roc_auc": round(float(roc_auc_score(y, p_zs)), 4) if has_both else None,
        "log_loss_zero_shot": round(float(log_loss(y, np.clip(p_zs, 1e-6, 1 - 1e-6))), 5) if has_both else None,
        "log_loss_oos_prior_shift": round(float(log_loss(y, np.clip(p_ps, 1e-6, 1 - 1e-6))), 5) if has_both else None,
    }


def _season(month: int) -> str:
    if month in (12, 1, 2):
        return "DJF"
    if month in (3, 4, 5):
        return "MAM"
    if month in (6, 7, 8):
        return "JJA"
    return "SON"


def _predict_marginalized(df: pd.DataFrame, m_cfg: dict) -> np.ndarray:
    """Average calibrated LIFR probabilities across all 19 KZ station_idx values (0..18)."""
    cols = FEATURES["nowcast"]
    h = df["horizon_from_issue_h"].to_numpy(dtype=np.float32)
    X_base = df[cols].copy()
    acc = np.zeros(len(df), dtype=np.float64)
    n_st = len(AIRPORTS)
    for st_idx in range(n_st):
        X_base["station_idx"] = np.int16(st_idx)
        c_low = m_cfg["calibrators"]["cat_low"].predict(
            m_cfg["models"]["cat_low"].predict_proba(X_base)[:, 1], h
        )
        c_lifr = m_cfg["calibrators"]["lifr"].predict(
            m_cfg["models"]["lifr"].predict_proba(X_base)[:, 1], h
        )
        c_ifr = m_cfg["calibrators"]["ifr_or_worse"].predict(
            m_cfg["models"]["ifr_or_worse"].predict_proba(X_base)[:, 1], h
        )
        _, c_lifr, _ = enforce_category_monotonicity(c_low, c_lifr, c_ifr)
        acc += c_lifr
    return acc / n_st


def main() -> None:
    print("Loading & parsing foreign METARs (exact 12m window: 2025-12-01 .. 2026-11-30)...", flush=True)
    raw_metar = pd.read_parquet(DATA_DIR / "foreign_metar_1y.parquet")
    obs_rows = []
    for st, ts_s, raw in zip(raw_metar["station"], raw_metar["valid"], raw_metar["metar"]):
        st = FAA_TO_ICAO.get(st, st)
        if not isinstance(raw, str) or not raw.strip() or st not in FOREIGN_STATIONS:
            continue
        ts = pd.Timestamp(ts_s, tz="UTC")
        p = parse_metar(raw)
        vis_m = p.vis_m
        lifr = p.lifr
        ifr = p.ifr_or_worse
        cat_low = p.cat_low
        if vis_m is None and st in ("KSFO", "KJFK"):
            vis_m = _parse_us_sm_vis_m(raw)
            if vis_m is not None:
                c = p.ceiling_ft
                cat_low = (vis_m < 800) or (c is not None and c < 200)
                lifr = (vis_m < 1600) or (c is not None and c < 500)
                ifr = (vis_m < 5000) or (c is not None and c < 1000)
        obs_rows.append(
            {
                "station": st,
                "obs_utc": ts,
                "available_at_utc": ts + pd.Timedelta(minutes=15),
                "vis_m": vis_m,
                "ceiling_ft": p.ceiling_ft,
                "temp_c": p.temp_c,
                "dewpoint_c": p.dewpoint_c,
                "wind_speed_mps": p.wind_speed_mps,
                "has_fg": p.has_fg,
                "has_fzfg": p.has_fzfg,
                "has_br": p.has_br,
                "has_fu": p.has_fu,
                "cat_low": cat_low,
                "lifr": lifr,
                "ifr_or_worse": ifr,
            }
        )
    obs = pd.DataFrame(obs_rows)
    obs_tgt = obs.dropna(subset=["lifr"]).copy()
    obs_tgt["valid_utc"] = obs_tgt["obs_utc"].dt.floor("h")
    hourly_y = obs_tgt.groupby(["station", "valid_utc"], as_index=False)["lifr"].max()

    for code, meta in FOREIGN_STATIONS.items():
        physics.AIRPORTS_BY_ICAO[code] = Airport(
            code, meta["name"], meta["name"], meta["lat"], meta["lon"], meta["elev"], "foreign", meta["zone"]
        )
        physics._STATION_MAP[code] = 0

    gfs = pd.read_parquet(DATA_DIR / "foreign_gfs_1y.parquet")
    gfs = gfs[gfs["station"].isin(FOREIGN_STATIONS)].copy()
    gfs = compute_nwp_features(gfs)
    gfs["issue_time"] = gfs["init_time"] + ISSUE_OFFSET
    gfs["horizon_from_issue_h"] = (
        (gfs["valid_utc"] - gfs["issue_time"]).dt.total_seconds() / 3600.0
    ).astype("float32")
    gfs = gfs[
        (gfs["horizon_from_issue_h"] > 0.0)
        & (gfs["valid_utc"] >= pd.Timestamp("2025-12-01T00:00:00Z"))
        & (gfs["valid_utc"] < pd.Timestamp("2026-12-01T00:00:00Z"))
    ].copy()

    df = attach_obs_features_backward(gfs, obs)
    df = df.merge(hourly_y, on=["station", "valid_utc"], how="inner")
    df["season"] = df["valid_utc"].dt.month.map(_season)

    print(f"Running marginalized zero-shot over 19 KZ stations on {len(df):,} rows...", flush=True)
    bundle = load_bundle(BUNDLE)
    df["p_zero_shot"] = _predict_marginalized(df, bundle["modes"]["nowcast"])

    # Strict Out-of-Sample Leave-One-Season-Out (LOSO) for prior-shift AND baseline climatology
    p_loso_ps = np.empty(len(df), dtype=np.float64)
    p_loso_clim = np.empty(len(df), dtype=np.float64)
    for st in FOREIGN_STATIONS:
        st_mask = df["station"] == st
        for s in ("DJF", "MAM", "JJA", "SON"):
            val_mask = st_mask & (df["season"] == s)
            trn_mask = st_mask & (df["season"] != s)
            if not val_mask.any():
                continue
            trn_rate = float(df.loc[trn_mask, "lifr"].mean())
            trn_pred_mean = float(df.loc[trn_mask, "p_zero_shot"].mean())
            p_loso_clim[val_mask.to_numpy()] = trn_rate
            p_loso_ps[val_mask.to_numpy()] = _prior_shift(
                df.loc[val_mask, "p_zero_shot"].to_numpy(dtype=np.float64),
                trn_pred_mean,
                trn_rate,
            )
    df["p_oos_ps"] = p_loso_ps
    df["p_oos_clim"] = p_loso_clim
    obs_f = df["obs_lifr"].astype(np.float64)
    df["p_pers"] = np.clip(obs_f.fillna(df["p_oos_clim"]).to_numpy(dtype=np.float64), 0.02, 0.98)

    # Also evaluate strict chronological H1 (Dec 2025 – May 2026) -> H2 (Jun 2026 – Nov 2026)
    split_ts = pd.Timestamp("2026-06-01T00:00:00Z")
    trn_h = df["valid_utc"] < split_ts
    val_h = df["valid_utc"] >= split_ts
    h2_df = df.loc[val_h].copy()
    p_h2_ps = np.empty(len(h2_df), dtype=np.float64)
    p_h2_clim = np.empty(len(h2_df), dtype=np.float64)
    for st in FOREIGN_STATIONS:
        m_trn = trn_h & (df["station"] == st)
        m_val = h2_df["station"] == st
        if not m_val.any():
            continue
        r = float(df.loc[m_trn, "lifr"].mean())
        pm = float(df.loc[m_trn, "p_zero_shot"].mean())
        p_h2_clim[m_val.to_numpy()] = r
        p_h2_ps[m_val.to_numpy()] = _prior_shift(
            h2_df.loc[m_val, "p_zero_shot"].to_numpy(dtype=np.float64), pm, r
        )
    h2_df["p_oos_ps"] = p_h2_ps
    h2_df["p_oos_clim"] = p_h2_clim
    h2_df["p_pers"] = np.clip(
        h2_df["obs_lifr"].astype(np.float64).fillna(h2_df["p_oos_clim"]).to_numpy(dtype=np.float64),
        0.02,
        0.98,
    )

    # Unique (station, valid_utc) latest-issue hours
    uniq = df.sort_values("issue_time").drop_duplicates(subset=["station", "valid_utc"], keep="last")

    # Half-open horizon bins: (0, 6], (6, 12], (12, 24], (24, 48] -> ZERO dropped rows
    by_horizon = {}
    for lo, hi, label in [(0, 6, "00_06h"), (6, 12, "06_12h"), (12, 24, "12_24h"), (24, 48, "24_48h")]:
        g = df[(df["horizon_from_issue_h"] > lo) & (df["horizon_from_issue_h"] <= hi)]
        if not g.empty:
            by_horizon[label] = _score(
                g["lifr"].to_numpy(dtype=np.int32),
                g["p_zero_shot"].to_numpy(),
                g["p_oos_ps"].to_numpy(),
                g["p_oos_clim"].to_numpy(),
                g["p_pers"].to_numpy(),
            )

    out = {
        "description": (
            "Strict 12-month (2025-12 to 2026-11) out-of-sample validation of frozen KZ nowcast model "
            "(marginalized across all 19 KZ station_idx values) on 8 unseen foreign airports across "
            "4 regions (Central Asia, Europe, Middle East, North America)."
        ),
        "period_start": df["valid_utc"].min().isoformat(),
        "period_end": df["valid_utc"].max().isoformat(),
        "n_airports": len(FOREIGN_STATIONS),
        "overall_loso": _score(
            df["lifr"].to_numpy(dtype=np.int32),
            df["p_zero_shot"].to_numpy(),
            df["p_oos_ps"].to_numpy(),
            df["p_oos_clim"].to_numpy(),
            df["p_pers"].to_numpy(),
        ),
        "chronological_h1_to_h2": _score(
            h2_df["lifr"].to_numpy(dtype=np.int32),
            h2_df["p_zero_shot"].to_numpy(),
            h2_df["p_oos_ps"].to_numpy(),
            h2_df["p_oos_clim"].to_numpy(),
            h2_df["p_pers"].to_numpy(),
        ),
        "unique_hours_loso": _score(
            uniq["lifr"].to_numpy(dtype=np.int32),
            uniq["p_zero_shot"].to_numpy(),
            uniq["p_oos_ps"].to_numpy(),
            uniq["p_oos_clim"].to_numpy(),
            uniq["p_pers"].to_numpy(),
        ),
        "by_airport_loso": {
            st: {
                "name": FOREIGN_STATIONS[st]["name"],
                **_score(
                    g["lifr"].to_numpy(dtype=np.int32),
                    g["p_zero_shot"].to_numpy(),
                    g["p_oos_ps"].to_numpy(),
                    g["p_oos_clim"].to_numpy(),
                    g["p_pers"].to_numpy(),
                ),
            }
            for st, g in sorted(df.groupby("station"))
        },
        "by_horizon_loso": by_horizon,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
