"""12-month (4-season) head-to-head duel: frozen KZ model vs official US NWS TAFs at KJFK.

Uses:
  - IEM historical TAF archive (KJFK, 2025-11-28 .. 2026-12-02)
  - Cached 1-year Kaggle GFS & IEM METAR (data/processed/foreign_1y/)
  - Frozen KZ nowcast model (marginalized across all 19 KZ station_idx values, zero retraining)

Writes:
  - data/eval/kjfk_1y_vs_taf.json
"""

from __future__ import annotations

import ast
import io
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import requests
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
TAF_CACHE = DATA_DIR / "kjfk_taf_1y.csv"
BUNDLE = Path("models/bundle.pkl")
OUT_JSON = Path("data/eval/kjfk_1y_vs_taf.json")

KJFK_META = {"name": "New York JFK (US)", "lat": 40.6413, "lon": -73.7781, "elev": 4, "zone": "caspian"}


def _parse_us_sm_vis_m(raw: str) -> int | None:
    """Parse US statute-mile visibility strictly in the main METAR body (before RMK/TEMPO/BECMG)."""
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


def _row_is_lifr(vis_sm, skyc_s, skyl_s) -> bool:
    vis_lifr = False
    if pd.notna(vis_sm):
        vis_lifr = float(vis_sm) * 1609.344 < 1600.0
    ceil_lifr = False
    if isinstance(skyc_s, str) and isinstance(skyl_s, str) and skyc_s.startswith("["):
        try:
            covers = ast.literal_eval(skyc_s)
            heights = ast.literal_eval(skyl_s)
            for cov, h in zip(covers, heights):
                if cov in ("BKN", "OVC", "VV") and h is not None and float(h) < 500.0:
                    ceil_lifr = True
                    break
        except (ValueError, SyntaxError):
            pass
    return vis_lifr or ceil_lifr


def download_kjfk_tafs() -> pd.DataFrame:
    if TAF_CACHE.exists():
        df = pd.read_csv(TAF_CACHE)
        print(f"Loaded cached KJFK TAFs: {len(df):,} rows", flush=True)
        return df

    print("Downloading 12 months of official KJFK NWS TAFs from IEM...", flush=True)
    import time
    parts = []
    months = pd.period_range("2025-12", "2026-11", freq="M")
    for p in months:
        m_cache = DATA_DIR / f"kjfk_taf_{p}.csv"
        if m_cache.exists():
            df_m = pd.read_csv(m_cache)
            print(f"  {p}: {len(df_m):,} TAF lines (cached)", flush=True)
            parts.append(df_m)
            continue
        s = p.start_time - pd.Timedelta(days=2) if p == months[0] else p.start_time
        e = p.end_time + pd.Timedelta(days=1)
        params = {
            "station": "KJFK",
            "year1": s.year,
            "month1": s.month,
            "day1": s.day,
            "hour1": 0,
            "minute1": 0,
            "year2": e.year,
            "month2": e.month,
            "day2": e.day,
            "hour2": 0,
            "minute2": 0,
            "fmt": "csv",
        }
        for attempt in range(3):
            try:
                r = requests.get("https://mesonet.agron.iastate.edu/cgi-bin/request/taf.py", params=params, timeout=30)
                r.raise_for_status()
                df_m = pd.read_csv(io.StringIO(r.text))
                df_m.to_csv(m_cache, index=False)
                print(f"  {p}: {len(df_m):,} TAF lines", flush=True)
                parts.append(df_m)
                time.sleep(2.5)
                break
            except Exception as exc:
                if attempt == 2:
                    print(f"  {p}: SKIPPED after 3 attempts ({exc})", flush=True)
                else:
                    print(f"  {p}: retry {attempt + 1}/2 ({exc})", flush=True)
                    time.sleep(5)
    full = pd.concat(parts, ignore_index=True).drop_duplicates()
    if len(parts) == len(months):
        full.to_csv(TAF_CACHE, index=False)
    print(f"Loaded {len(parts)}/{len(months)} months -> {len(full):,} unique KJFK TAF lines", flush=True)
    return full


def expand_iem_tafs_hourly(taf_df: pd.DataFrame) -> dict[pd.Timestamp, list[tuple[pd.Timestamp, int, int]]]:
    """Expand IEM TAF dataframe into hourly (issue_ts, taf_base_lifr, taf_any_lifr) per valid_utc."""
    taf_df = taf_df.copy()
    taf_df["valid_dt"] = pd.to_datetime(taf_df["valid"], utc=True, errors="coerce")
    taf_df["fx_dt"] = pd.to_datetime(taf_df["fx_valid"], utc=True, errors="coerce")
    taf_df["fx_end_dt"] = pd.to_datetime(taf_df["fx_valid_end"], utc=True, errors="coerce")
    taf_df = taf_df.dropna(subset=["valid_dt", "fx_dt"])

    hourly: dict[pd.Timestamp, list[tuple[pd.Timestamp, int, int]]] = defaultdict(list)

    for product_id, grp in taf_df.groupby("product_id"):
        grp = grp.sort_values("fx_dt")
        issue_ts = grp["valid_dt"].iloc[0]
        # Strictly separate prevailing groups (Observation/Forecast) from TEMPO/PROB30!
        ftype = grp["ftype"].astype(str) if "ftype" in grp.columns else pd.Series("", index=grp.index)
        prev = grp[ftype.isin(["Observation", "Forecast"])].drop_duplicates(subset=["fx_dt"], keep="last")
        temps = grp[(grp["is_tempo"] == True) | ftype.str.startswith("Prob")]  # noqa: E712
        if prev.empty:
            continue

        # Synoptic 30h expiration for KJFK:
        # Routine TAFs align to (issue_ts + 1h).floor("6h") + 30h.
        # Amendments released before a synoptic hour keep the active cycle's expiration
        # unless their own forecast groups extend into the next cycle.
        is_amd = bool(grp["is_amendment"].iloc[0]) if "is_amendment" in grp.columns else False
        max_fx = max(
            grp["fx_dt"].max(),
            grp["fx_end_dt"].dropna().max() if grp["fx_end_dt"].notna().any() else grp["fx_dt"].max(),
        )
        cycle_end = issue_ts.floor("6h") + pd.Timedelta(hours=30)
        next_end = (issue_ts + pd.Timedelta(hours=1)).floor("6h") + pd.Timedelta(hours=30)
        nom_end = cycle_end if (is_amd and max_fx <= cycle_end) else next_end

        # Build prevailing segments [start, next_start)
        prev_starts = list(prev["fx_dt"])
        prev_lifr = [_row_is_lifr(v, sc, sl) for v, sc, sl in zip(prev["visibility"], prev["skyc"], prev["skyl"])]

        temp_windows = []
        for _, tr in temps.iterrows():
            t_lifr = _row_is_lifr(tr["visibility"], tr["skyc"], tr["skyl"])
            if t_lifr and pd.notna(tr["fx_end_dt"]):
                temp_windows.append((tr["fx_dt"], tr["fx_end_dt"]))

        h = issue_ts.ceil("h")
        while h < nom_end:
            # Prevailing state at hour h (check any transition within [h, h+1h))
            active_base = False
            found_base = False
            for i, st_t in enumerate(prev_starts):
                en_t = prev_starts[i + 1] if i + 1 < len(prev_starts) else nom_end
                if st_t < h + pd.Timedelta(hours=1) and en_t > h:
                    found_base = True
                    if prev_lifr[i]:
                        active_base = True
            if not found_base:
                h += pd.Timedelta(hours=1)
                continue
            active_tempo = any(st_t < h + pd.Timedelta(hours=1) and en_t > h for st_t, en_t in temp_windows)
            hourly[h].append((issue_ts, int(active_base), int(active_base or active_tempo)))
            h += pd.Timedelta(hours=1)

    return hourly


def _prior_shift(p: np.ndarray, src: float, tgt: float) -> np.ndarray:
    eps = 1e-6
    pc = np.clip(p, eps, 1 - eps)
    sp, tp = np.clip(src, eps, 1 - eps), np.clip(tgt, eps, 1 - eps)
    logit = np.log(pc / (1 - pc)) + (np.log(tp / (1 - tp)) - np.log(sp / (1 - sp)))
    return 1.0 / (1.0 + np.exp(-logit))


def _metrics(y: np.ndarray, p: np.ndarray) -> dict:
    pc = np.clip(p, 1e-6, 1 - 1e-6)
    has_both = len(np.unique(y)) == 2
    return {
        "brier": round(float(brier_score_loss(y, pc)), 5),
        "log_loss": round(float(log_loss(y, pc)), 5) if has_both else None,
        "pr_auc": round(float(average_precision_score(y, pc)), 4) if has_both else None,
        "roc_auc": round(float(roc_auc_score(y, pc)), 4) if has_both else None,
    }


def _bootstrap(y: np.ndarray, p_ref: np.ndarray, p_mod: np.ndarray, dates: np.ndarray, n_boot: int = 10000) -> dict:
    rng = np.random.default_rng(42)
    uniq = np.unique(dates)
    diff = (p_ref - y) ** 2 - (p_mod - y) ** 2
    sums = np.array([diff[dates == d].sum() for d in uniq])
    cnts = np.array([(dates == d).sum() for d in uniq])
    n_d = len(uniq)
    boots = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n_d, size=n_d)
        boots[b] = sums[idx].sum() / cnts[idx].sum()
    p1 = float(np.mean(boots <= 0.0))
    p2 = float(min(1.0, 2.0 * min(p1, float(np.mean(boots >= 0.0)))))
    return {
        "n_days": int(n_d),
        "delta_brier_taf_minus_model": round(float(diff.mean()), 5),
        "ci_95_low": round(float(np.percentile(boots, 2.5)), 5),
        "ci_95_high": round(float(np.percentile(boots, 97.5)), 5),
        "p_value_two_sided": round(p2, 4),
    }


def _season(m: int) -> str:
    return "DJF" if m in (12, 1, 2) else ("MAM" if m in (3, 4, 5) else ("JJA" if m in (6, 7, 8) else "SON"))


def _eval_frame(df: pd.DataFrame) -> dict:
    y = df["lifr"].to_numpy(dtype=np.int32)
    pm_zs = df["p_zs"].to_numpy(dtype=np.float64)
    pm_ps = df["p_oos_ps"].to_numpy(dtype=np.float64)
    state = np.where(df["taf_base_lifr"] == 1, 2, np.where(df["taf_any_lifr"] == 1, 1, 0))
    rates = {s: float(y[state == s].mean()) if (state == s).any() else 0.0 for s in (0, 1, 2)}
    p_oracle = np.array([rates[int(s)] for s in state], dtype=np.float64)
    p_base = np.where(df["taf_base_lifr"] == 1, 0.95, 0.05).astype(np.float64)
    dates = df["valid_utc"].dt.date.to_numpy()
    models = {
        "kz_zero_shot": _metrics(y, pm_zs),
        "kz_oos_prior_shift": _metrics(y, pm_ps),
        "nws_taf_oracle_3state": _metrics(y, p_oracle),
        "nws_taf_base": _metrics(y, p_base),
    }
    out = {
        "n_rows": int(len(df)),
        "n_lifr": int(y.sum()),
        "lifr_rate": round(float(y.mean()), 4),
        "oracle_state_rates": {
            "clear": round(rates[0], 4),
            "tempo_only": round(rates[1], 4),
            "base": round(rates[2], 4),
        },
        "models": models,
        "bootstrap_vs_oracle_zero_shot": _bootstrap(y, p_oracle, pm_zs, dates),
        "bootstrap_vs_oracle_oos_ps": _bootstrap(y, p_oracle, pm_ps, dates),
    }
    if "p_nws_loso3" in df.columns:
        p_loso3 = df["p_nws_loso3"].to_numpy(dtype=np.float64)
        models["nws_taf_loso_3state"] = _metrics(y, p_loso3)
        out["bootstrap_vs_loso3_oos_ps"] = _bootstrap(y, p_loso3, pm_ps, dates)
    return out


def main() -> None:
    taf_raw = download_kjfk_tafs()
    print("Expanding KJFK NWS TAFs onto hourly grid...", flush=True)
    hourly_taf = expand_iem_tafs_hourly(taf_raw)
    print(f"  expanded {len(hourly_taf):,} distinct valid hours", flush=True)

    # Parse KJFK METARs with statute miles
    raw_metar = pd.read_parquet(DATA_DIR / "foreign_metar_1y.parquet")
    raw_metar = raw_metar[raw_metar["station"].isin(["JFK", "KJFK"])].copy()
    obs_rows = []
    for ts_s, raw in zip(raw_metar["valid"], raw_metar["metar"]):
        if not isinstance(raw, str) or not raw.strip():
            continue
        ts = pd.Timestamp(ts_s, tz="UTC")
        p = parse_metar(raw)
        vis_m = p.vis_m if p.vis_m is not None else _parse_us_sm_vis_m(raw)
        if vis_m is None:
            continue
        c = p.ceiling_ft
        obs_rows.append(
            {
                "station": "KJFK",
                "obs_utc": ts,
                "available_at_utc": ts + pd.Timedelta(minutes=15),
                "vis_m": vis_m,
                "ceiling_ft": c,
                "temp_c": p.temp_c,
                "dewpoint_c": p.dewpoint_c,
                "wind_speed_mps": p.wind_speed_mps,
                "has_fg": p.has_fg,
                "has_fzfg": p.has_fzfg,
                "has_br": p.has_br,
                "has_fu": p.has_fu,
                "cat_low": (vis_m < 800) or (c is not None and c < 200),
                "lifr": (vis_m < 1600) or (c is not None and c < 500),
                "ifr_or_worse": (vis_m < 5000) or (c is not None and c < 1000),
            }
        )
    obs = pd.DataFrame(obs_rows)
    obs_tgt = obs.copy()
    obs_tgt["valid_utc"] = obs_tgt["obs_utc"].dt.floor("h")
    hourly_y = obs_tgt.groupby(["station", "valid_utc"], as_index=False)["lifr"].max()

    physics.AIRPORTS_BY_ICAO["KJFK"] = Airport(
        "KJFK", KJFK_META["name"], KJFK_META["name"], KJFK_META["lat"], KJFK_META["lon"], KJFK_META["elev"], "foreign", KJFK_META["zone"]
    )
    physics._STATION_MAP["KJFK"] = 0

    gfs = pd.read_parquet(DATA_DIR / "foreign_gfs_1y.parquet")
    gfs = gfs[gfs["station"] == "KJFK"].copy()
    gfs = compute_nwp_features(gfs)
    gfs["issue_time"] = gfs["init_time"] + ISSUE_OFFSET
    gfs["horizon_from_issue_h"] = ((gfs["valid_utc"] - gfs["issue_time"]).dt.total_seconds() / 3600.0).astype("float32")
    gfs = gfs[
        (gfs["horizon_from_issue_h"] > 0.0)
        & (gfs["valid_utc"] >= pd.Timestamp("2025-12-01T00:00:00Z"))
        & (gfs["valid_utc"] < pd.Timestamp("2026-12-01T00:00:00Z"))
    ].copy()

    df = attach_obs_features_backward(gfs, obs)
    df = df.merge(hourly_y, on=["station", "valid_utc"], how="inner")

    # Strictly causal TAF pairing: latest NWS bulletin issued <= model issue_time
    keep_idx, tb, ta = [], [], []
    for idx, issue_ts, valid_ts in zip(df.index, df["issue_time"], df["valid_utc"]):
        choices = [r for r in hourly_taf.get(valid_ts, ()) if r[0] <= issue_ts]
        if not choices:
            continue
        _, b_l, a_l = max(choices, key=lambda r: r[0])
        keep_idx.append(idx)
        tb.append(b_l)
        ta.append(a_l)
    df = df.loc[keep_idx].copy()
    df["taf_base_lifr"] = tb
    df["taf_any_lifr"] = ta
    df["season"] = df["valid_utc"].dt.month.map(_season)
    print(f"Paired rows: {len(df):,} | LIFR: {int(df['lifr'].sum()):,} ({df['lifr'].mean()*100:.2f}%)", flush=True)

    # Marginalized frozen KZ nowcast predictions across all 19 KZ stations
    bundle = load_bundle(BUNDLE)
    m_cfg = bundle["modes"]["nowcast"]
    h = df["horizon_from_issue_h"].to_numpy(dtype=np.float32)
    X_base = df[FEATURES["nowcast"]].copy()
    acc = np.zeros(len(df), dtype=np.float64)
    for st_idx in range(len(AIRPORTS)):
        X_base["station_idx"] = np.int16(st_idx)
        cl = m_cfg["calibrators"]["cat_low"].predict(m_cfg["models"]["cat_low"].predict_proba(X_base)[:, 1], h)
        cf = m_cfg["calibrators"]["lifr"].predict(m_cfg["models"]["lifr"].predict_proba(X_base)[:, 1], h)
        ci = m_cfg["calibrators"]["ifr_or_worse"].predict(m_cfg["models"]["ifr_or_worse"].predict_proba(X_base)[:, 1], h)
        _, cf, _ = enforce_category_monotonicity(cl, cf, ci)
        acc += cf
    df["p_zs"] = acc / len(AIRPORTS)

    # Strict LOSO out-of-sample prior-shift (KZ model) AND LOSO 3-state NWS TAF calibration
    p_ps = np.empty(len(df), dtype=np.float64)
    p_nws_loso = np.empty(len(df), dtype=np.float64)
    taf_state = np.where(df["taf_base_lifr"] == 1, 2, np.where(df["taf_any_lifr"] == 1, 1, 0))
    for s in ("DJF", "MAM", "JJA", "SON"):
        val = (df["season"] == s).to_numpy()
        trn = ~val
        p_ps[val] = _prior_shift(
            df.loc[val, "p_zs"].to_numpy(dtype=np.float64),
            float(df.loc[trn, "p_zs"].mean()),
            float(df.loc[trn, "lifr"].mean()),
        )
        y_trn = df.loc[trn, "lifr"].to_numpy(dtype=np.int32)
        st_trn = taf_state[trn]
        rates_trn = {k: float(y_trn[st_trn == k].mean()) if (st_trn == k).any() else 0.0 for k in (0, 1, 2)}
        p_nws_loso[val] = [rates_trn[int(k)] for k in taf_state[val]]
    df["p_oos_ps"] = p_ps
    df["p_nws_loso3"] = p_nws_loso

    uniq = df.sort_values("issue_time").drop_duplicates(subset=["valid_utc"], keep="last").copy()

    out = {
        "description": (
            "12-month (4-season) head-to-head duel: frozen Kazakhstan nowcast model "
            "(marginalized over 19 KZ stations, zero retraining) vs official US National Weather Service TAFs at KJFK."
        ),
        "period_start": df["valid_utc"].min().isoformat(),
        "period_end": df["valid_utc"].max().isoformat(),
        "all_forecast_hours": _eval_frame(df),
        "unique_valid_hours": _eval_frame(uniq),
        "by_season": {s: _eval_frame(g) for s, g in sorted(df.groupby("season"))},
    }
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
