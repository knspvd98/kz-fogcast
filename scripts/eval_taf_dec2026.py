"""Reproducible December 2026 head-to-head evaluation: frozen v2_routed vs official KZ TAF.

Reads:
  - data/eval/awc_taf_dec2026.jsonl  (slim archived AWC TAF bulletins, committed to git)
  - data/processed/train_dataset.parquet  (local processed dataset, >= 2026-11-27)
  - models/bundle.pkl  (verified against models/bundle.json SHA-256)

Writes:
  - data/eval/dec2026_taf_duel.json
  - public/snapshots/dec2026_taf_duel.json
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

from kz_minima.features.physics import ifs_available
from kz_minima.ml.artifacts import FEATURES, load_bundle
from kz_minima.ml.calibrate import enforce_category_monotonicity
from kz_minima.taf_parser import expand_taf_hourly

TAF_JSONL = Path("data/eval/awc_taf_dec2026.jsonl")
DATASET = Path("data/processed/train_dataset.parquet")
BUNDLE = Path("models/bundle.pkl")
OUT_EVAL = Path("data/eval/dec2026_taf_duel.json")
OUT_PUBLIC = Path("public/snapshots/dec2026_taf_duel.json")


def _metrics(y: np.ndarray, p: np.ndarray) -> dict:
    p_clip = np.clip(p, 1e-6, 1.0 - 1e-6)
    return {
        "brier": round(float(brier_score_loss(y, p_clip)), 5),
        "log_loss": round(float(log_loss(y, p_clip)), 5),
        "pr_auc": round(float(average_precision_score(y, p_clip)), 4),
        "roc_auc": round(float(roc_auc_score(y, p_clip)), 4),
    }


def main() -> None:
    # 1. Expand all archived TAF bulletins with the repo's exact parser (conservative BECMG).
    taf_rows = []
    with TAF_JSONL.open(encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            query_issue = rec.get("query_issue_utc")
            issue_time = rec.get("issueTime")
            db_pop = rec.get("dbPopTime")
            raw = rec.get("rawTAF") or ""
            st = rec.get("icaoId")
            if not (query_issue and issue_time and raw and st):
                continue
            q_ts = pd.Timestamp(query_issue)
            avail_ts = pd.Timestamp(db_pop or issue_time)
            if avail_ts > q_ts:
                continue
            if "CNL" in raw.rstrip("= ").split() or "NIL" in raw.rstrip("= ").split():
                continue
            for hr in expand_taf_hourly(raw, issue_time):
                taf_rows.append(
                    {
                        "station": st,
                        "issue_time": q_ts,
                        "valid_utc": pd.Timestamp(hr["valid_utc"]),
                        "taf_base_lifr": int(hr["taf_base_lifr"]),
                        "taf_any_lifr": int(hr["taf_any_lifr"]),
                        "taf_issue_ts": pd.Timestamp(issue_time),
                    }
                )

    taf_df = (
        pd.DataFrame(taf_rows)
        .sort_values("taf_issue_ts")
        .drop_duplicates(subset=["station", "issue_time", "valid_utc"], keep="last")
        .drop(columns=["taf_issue_ts"])
    )

    # 2. Load frozen model bundle (SHA-256 verified) and December rows of dataset.
    bundle = load_bundle(BUNDLE)
    bundle_meta = json.loads(Path("models/bundle.json").read_text(encoding="utf-8"))
    ds = pd.read_parquet(DATASET)
    ds = ds[ds["issue_time"] >= pd.Timestamp("2026-11-27T00:00:00Z")].copy()
    ds = ds.dropna(subset=["lifr"])

    # 3. Inner-join strictly on (station, issue_time, valid_utc).
    df = ds.merge(taf_df, on=["station", "issue_time", "valid_utc"], how="inner")
    if df.empty:
        raise RuntimeError("No paired rows between dataset and TAF archive")

    # 4. Predict with frozen v2_routed matching run_live.py and evaluate.py identically.
    h = df["horizon_from_issue_h"].to_numpy(dtype=np.float32)
    preds = {}
    for mode in ("nowcast", "v2_nowcast_ifs"):
        m_cfg = bundle["modes"][mode]
        cols = FEATURES[mode]
        X = df[cols].to_numpy(dtype=np.float32)
        c_low = m_cfg["calibrators"]["cat_low"].predict(
            m_cfg["models"]["cat_low"].predict_proba(X)[:, 1], h
        )
        c_lifr = m_cfg["calibrators"]["lifr"].predict(
            m_cfg["models"]["lifr"].predict_proba(X)[:, 1], h
        )
        c_ifr = m_cfg["calibrators"]["ifr_or_worse"].predict(
            m_cfg["models"]["ifr_or_worse"].predict_proba(X)[:, 1], h
        )
        _, c_lifr, _ = enforce_category_monotonicity(c_low, c_lifr, c_ifr)
        preds[mode] = c_lifr

    ifs_ok = ifs_available(df)
    p_model = np.where(ifs_ok, preds["v2_nowcast_ifs"], preds["nowcast"]).astype(np.float64)
    y = df["lifr"].to_numpy(dtype=np.int32)

    # 5. Construct TAF baselines:
    #    - base: (0.05 / 0.95)
    #    - oracle_3state: empirical frequencies of {CLEAR, TEMPO-only, BASE} fit IN-SAMPLE on Dec 2026
    taf_state = np.where(
        df["taf_base_lifr"] == 1,
        2,
        np.where(df["taf_any_lifr"] == 1, 1, 0),
    )
    p_taf_base = np.where(df["taf_base_lifr"] == 1, 0.95, 0.05).astype(np.float64)
    oracle_rates = {
        s: float(y[taf_state == s].mean()) if (taf_state == s).any() else 0.0 for s in (0, 1, 2)
    }
    p_taf_oracle = np.array([oracle_rates[int(s)] for s in taf_state], dtype=np.float64)

    # 6. Day-blocked bootstrap (B=10,000) for dBrier = Brier(TAF_oracle) - Brier(model).
    rng = np.random.default_rng(42)
    days = df["valid_utc"].dt.date.to_numpy()
    unique_days = np.unique(days)
    diff_per_row = (p_taf_oracle - y) ** 2 - (p_model - y) ** 2
    day_sums = np.array([diff_per_row[days == d].sum() for d in unique_days])
    day_cnts = np.array([(days == d).sum() for d in unique_days])
    boot_diffs = np.empty(10000, dtype=np.float64)
    n_days = len(unique_days)
    for b in range(10000):
        idx = rng.integers(0, n_days, size=n_days)
        boot_diffs[b] = day_sums[idx].sum() / day_cnts[idx].sum()

    d_brier = float(diff_per_row.mean())
    ci_lo, ci_hi = float(np.percentile(boot_diffs, 2.5)), float(np.percentile(boot_diffs, 97.5))
    p_val_one_sided = float(np.mean(boot_diffs <= 0.0))

    n_unique_hours = int(df[["station", "valid_utc"]].drop_duplicates().shape[0])
    result = {
        "period_start": df["valid_utc"].min().isoformat(),
        "period_end": df["valid_utc"].max().isoformat(),
        "model_sha256": bundle_meta["model_sha256"],
        "dataset_sha256": bundle["dataset_sha256"],
        "taf_archive_file": str(TAF_JSONL),
        "n_forecast_hour_rows": int(len(df)),
        "n_unique_station_hours": n_unique_hours,
        "n_lifr_rows": int(y.sum()),
        "lifr_base_rate": round(float(y.mean()), 4),
        "n_days": int(n_days),
        "oracle_state_rates": {
            "clear": round(oracle_rates[0], 4),
            "tempo_only": round(oracle_rates[1], 4),
            "base": round(oracle_rates[2], 4),
        },
        "models": {
            "v2_routed": _metrics(y, p_model),
            "taf_oracle_3state": _metrics(y, p_taf_oracle),
            "taf_base": _metrics(y, p_taf_base),
        },
        "bootstrap_day_blocked": {
            "n_boot": 10000,
            "seed": 42,
            "delta_brier_taf_minus_model": round(d_brier, 5),
            "ci_95_low": round(ci_lo, 5),
            "ci_95_high": round(ci_hi, 5),
            "p_value_model_better": round(p_val_one_sided, 4),
        },
    }

    payload = json.dumps(result, indent=2) + "\n"
    OUT_EVAL.write_text(payload, encoding="utf-8")
    OUT_PUBLIC.write_text(payload, encoding="utf-8")
    print(payload)


if __name__ == "__main__":
    main()
