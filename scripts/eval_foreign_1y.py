"""1-year (4-season) zero-shot + prior-shift validation across 8 foreign airports.

Reads:
  - data/processed/foreign_1y/foreign_gfs_1y.parquet
  - data/processed/foreign_1y/foreign_metar_1y.parquet
  - models/bundle.pkl (frozen KZ nowcast model, SHA-256 verified)

Writes:
  - data/eval/foreign_1y_validation.json
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

from kz_minima.airports import Airport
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
    "KSFO": {"name": "San Francisco (US)", "lat": 37.6213, "lon": -122.3790, "elev": 4, "zone": "caspian"},
    "KJFK": {"name": "New York JFK (US)", "lat": 40.6413, "lon": -73.7781, "elev": 4, "zone": "caspian"},
    "OMDB": {"name": "Dubai (AE)", "lat": 25.2532, "lon": 55.3657, "elev": 19, "zone": "south"},
}


def _prior_shift(p: np.ndarray, source_prior: float, target_prior: float) -> np.ndarray:
    eps = 1e-6
    pc = np.clip(p, eps, 1.0 - eps)
    sp = np.clip(source_prior, eps, 1.0 - eps)
    tp = np.clip(target_prior, eps, 1.0 - eps)
    logit = np.log(pc / (1.0 - pc))
    shift = np.log(tp / (1.0 - tp)) - np.log(sp / (1.0 - sp))
    return 1.0 / (1.0 + np.exp(-(logit + shift)))


def _score(y: np.ndarray, pm: np.ndarray, p_shift: np.ndarray, p_clim: np.ndarray, p_pers: np.ndarray) -> dict:
    has_both = len(np.unique(y)) == 2
    b_m = float(brier_score_loss(y, pm))
    b_s = float(brier_score_loss(y, p_shift))
    b_c = float(brier_score_loss(y, p_clim))
    b_p = float(brier_score_loss(y, p_pers))
    return {
        "n_rows": int(len(y)),
        "n_lifr": int(y.sum()),
        "lifr_rate": round(float(y.mean()), 4),
        "zero_shot_brier": round(b_m, 5),
        "prior_shift_brier": round(b_s, 5),
        "clim_brier": round(b_c, 5),
        "persist_brier": round(b_p, 5),
        "bss_vs_clim_zero_shot": round(1.0 - b_m / max(b_c, 1e-6), 4),
        "bss_vs_clim_prior_shift": round(1.0 - b_s / max(b_c, 1e-6), 4),
        "pr_auc": round(float(average_precision_score(y, pm)), 4) if has_both else None,
        "roc_auc": round(float(roc_auc_score(y, pm)), 4) if has_both else None,
        "log_loss_zero_shot": round(float(log_loss(y, np.clip(pm, 1e-6, 1 - 1e-6))), 5) if has_both else None,
        "log_loss_prior_shift": round(float(log_loss(y, np.clip(p_shift, 1e-6, 1 - 1e-6))), 5) if has_both else None,
    }


def _season(month: int) -> str:
    if month in (12, 1, 2):
        return "DJF"
    if month in (3, 4, 5):
        return "MAM"
    if month in (6, 7, 8):
        return "JJA"
    return "SON"


def main() -> None:
    print("Loading & parsing 1-year foreign METARs...", flush=True)
    raw_metar = pd.read_parquet(DATA_DIR / "foreign_metar_1y.parquet")
    obs_rows = []
    for st, ts_s, raw in zip(raw_metar["station"], raw_metar["valid"], raw_metar["metar"]):
        if not isinstance(raw, str) or not raw.strip() or st not in FOREIGN_STATIONS:
            continue
        ts = pd.Timestamp(ts_s, tz="UTC")
        p = parse_metar(raw)
        obs_rows.append(
            {
                "station": st,
                "obs_utc": ts,
                "available_at_utc": ts + pd.Timedelta(minutes=15),
                "vis_m": p.vis_m,
                "ceiling_ft": p.ceiling_ft,
                "temp_c": p.temp_c,
                "dewpoint_c": p.dewpoint_c,
                "wind_speed_mps": p.wind_speed_mps,
                "has_fg": p.has_fg,
                "has_fzfg": p.has_fzfg,
                "has_br": p.has_br,
                "has_fu": p.has_fu,
                "cat_low": p.cat_low,
                "lifr": p.lifr,
                "ifr_or_worse": p.ifr_or_worse,
            }
        )
    obs = pd.DataFrame(obs_rows)
    obs_tgt = obs.dropna(subset=["lifr"]).copy()
    obs_tgt["valid_utc"] = obs_tgt["obs_utc"].dt.floor("h")
    hourly_y = obs_tgt.groupby(["station", "valid_utc"], as_index=False)["lifr"].max()
    print(f"  parsed {len(obs):,} METAR rows -> {len(hourly_y):,} hourly targets", flush=True)

    print("Computing NWP physics features on 1-year GFS...", flush=True)
    for code, meta in FOREIGN_STATIONS.items():
        physics.AIRPORTS_BY_ICAO[code] = Airport(
            code, meta["name"], meta["name"], meta["lat"], meta["lon"], meta["elev"], "foreign", meta["zone"]
        )
        physics._STATION_MAP[code] = -1

    gfs = pd.read_parquet(DATA_DIR / "foreign_gfs_1y.parquet")
    gfs = compute_nwp_features(gfs)
    gfs["issue_time"] = gfs["init_time"] + ISSUE_OFFSET
    gfs["horizon_from_issue_h"] = (
        (gfs["valid_utc"] - gfs["issue_time"]).dt.total_seconds() / 3600.0
    ).astype("float32")
    gfs = gfs[gfs["horizon_from_issue_h"] >= 1.0].copy()

    print("Joining causal METAR features & targets...", flush=True)
    df = attach_obs_features_backward(gfs, obs)
    df = df.merge(hourly_y, on=["station", "valid_utc"], how="inner")
    df["month"] = df["valid_utc"].dt.month
    df["season"] = df["month"].map(_season)

    print("Running frozen KZ nowcast model (zero-shot, station_idx=-1)...", flush=True)
    bundle = load_bundle(BUNDLE)
    m_cfg = bundle["modes"]["nowcast"]
    X = df[FEATURES["nowcast"]]
    h = df["horizon_from_issue_h"].to_numpy(dtype=np.float32)
    c_low = m_cfg["calibrators"]["cat_low"].predict(m_cfg["models"]["cat_low"].predict_proba(X)[:, 1], h)
    c_lifr = m_cfg["calibrators"]["lifr"].predict(m_cfg["models"]["lifr"].predict_proba(X)[:, 1], h)
    c_ifr = m_cfg["calibrators"]["ifr_or_worse"].predict(m_cfg["models"]["ifr_or_worse"].predict_proba(X)[:, 1], h)
    _, c_lifr, _ = enforce_category_monotonicity(c_low, c_lifr, c_ifr)
    df["p_zero_shot"] = c_lifr.astype(np.float64)

    # Compute per-airport seasonal climatology & persistence baselines
    df["p_clim"] = df.groupby(["station", "season"])["lifr"].transform("mean").astype(np.float64)
    df["p_pers"] = np.clip(df["obs_lifr"].fillna(df["p_clim"]).to_numpy(dtype=np.float64), 0.02, 0.98)

    # 1-parameter Bayes prior-shift per airport (matching station mean LIFR rate to KZ training prior ~0.045)
    kz_prior = float(df["p_zero_shot"].mean())
    p_shifted = np.empty(len(df), dtype=np.float64)
    for st, idx in df.groupby("station").groups.items():
        st_rate = float(df.loc[idx, "lifr"].mean())
        st_model_mean = float(df.loc[idx, "p_zero_shot"].mean())
        p_shifted[df.index.get_indexer(idx)] = _prior_shift(
            df.loc[idx, "p_zero_shot"].to_numpy(dtype=np.float64), st_model_mean, st_rate
        )
    df["p_prior_shift"] = p_shifted

    overall = _score(
        df["lifr"].to_numpy(dtype=np.int32),
        df["p_zero_shot"].to_numpy(),
        df["p_prior_shift"].to_numpy(),
        df["p_clim"].to_numpy(),
        df["p_pers"].to_numpy(),
    )
    by_airport = {
        st: {
            "name": FOREIGN_STATIONS[st]["name"],
            **_score(
                g["lifr"].to_numpy(dtype=np.int32),
                g["p_zero_shot"].to_numpy(),
                g["p_prior_shift"].to_numpy(),
                g["p_clim"].to_numpy(),
                g["p_pers"].to_numpy(),
            ),
        }
        for st, g in sorted(df.groupby("station"))
    }
    by_season = {
        s: _score(
            g["lifr"].to_numpy(dtype=np.int32),
            g["p_zero_shot"].to_numpy(),
            g["p_prior_shift"].to_numpy(),
            g["p_clim"].to_numpy(),
            g["p_pers"].to_numpy(),
        )
        for s, g in sorted(df.groupby("season"))
    }
    by_horizon = {}
    for lo, hi, label in [(1, 6, "01_06h"), (7, 12, "07_12h"), (13, 24, "13_24h"), (25, 43, "25_43h")]:
        g = df[(df["horizon_from_issue_h"] >= lo) & (df["horizon_from_issue_h"] <= hi)]
        if not g.empty:
            by_horizon[label] = _score(
                g["lifr"].to_numpy(dtype=np.int32),
                g["p_zero_shot"].to_numpy(),
                g["p_prior_shift"].to_numpy(),
                g["p_clim"].to_numpy(),
                g["p_pers"].to_numpy(),
            )

    out = {
        "description": "1-year (4-season) zero-shot + 1-parameter prior-shift validation of frozen KZ nowcast model (station_idx=-1) on 8 unseen foreign airports.",
        "period_start": df["valid_utc"].min().isoformat(),
        "period_end": df["valid_utc"].max().isoformat(),
        "mean_zero_shot_pred": round(kz_prior, 4),
        "overall": overall,
        "by_airport": by_airport,
        "by_season": by_season,
        "by_horizon": by_horizon,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
