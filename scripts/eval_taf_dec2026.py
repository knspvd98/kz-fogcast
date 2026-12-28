"""Reproducible December 2026 head-to-head evaluation: frozen v2_routed vs official KZ TAF.

Matches src/kz_minima/duel/scorecard.py causality strictly:
  - Uses ALL unique uncancelled bulletins in data/eval/awc_taf_dec2026.jsonl.
  - For each (station, issue_time, valid_utc), selects the latest TAF bulletin covering
    valid_utc whose dbPopTime (or issueTime if absent) <= issue_time, honoring CNL order.
  - Verifies both bundle.pkl and train_dataset.parquet SHA-256 checksums via load_bundle().
  - Reports both forecast-hour rows and deduplicated unique (station, valid_utc) hours,
    with day-blocked bootstrap (B=10,000, two-sided p-value).

Writes:
  - data/eval/dec2026_taf_duel.json
  - public/snapshots/dec2026_taf_duel.json
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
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


def _day_blocked_bootstrap(
    y: np.ndarray, p_ref: np.ndarray, p_model: np.ndarray, dates: np.ndarray, n_boot: int = 10000
) -> dict:
    rng = np.random.default_rng(42)
    unique_days = np.unique(dates)
    diff_per_row = (p_ref - y) ** 2 - (p_model - y) ** 2
    day_sums = np.array([diff_per_row[dates == d].sum() for d in unique_days])
    day_cnts = np.array([(dates == d).sum() for d in unique_days])
    n_days = len(unique_days)
    boot_diffs = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n_days, size=n_days)
        boot_diffs[b] = day_sums[idx].sum() / day_cnts[idx].sum()

    d_brier = float(diff_per_row.mean())
    ci_lo = float(np.percentile(boot_diffs, 2.5))
    ci_hi = float(np.percentile(boot_diffs, 97.5))
    p_one_sided = float(np.mean(boot_diffs <= 0.0))
    p_two_sided = float(min(1.0, 2.0 * min(p_one_sided, float(np.mean(boot_diffs >= 0.0)))))
    return {
        "n_boot": n_boot,
        "seed": 42,
        "n_days": int(n_days),
        "delta_brier_taf_minus_model": round(d_brier, 5),
        "ci_95_low": round(ci_lo, 5),
        "ci_95_high": round(ci_hi, 5),
        "p_value_one_sided": round(p_one_sided, 4),
        "p_value_two_sided": round(p_two_sided, 4),
    }


def _evaluate_subset(frame: pd.DataFrame) -> dict:
    y = frame["lifr"].to_numpy(dtype=np.int32)
    p_model = frame["p_model"].to_numpy(dtype=np.float64)
    taf_state = np.where(
        frame["taf_base_lifr"] == 1,
        2,
        np.where(frame["taf_any_lifr"] == 1, 1, 0),
    )
    p_taf_base = np.where(frame["taf_base_lifr"] == 1, 0.95, 0.05).astype(np.float64)
    oracle_rates = {
        s: float(y[taf_state == s].mean()) if (taf_state == s).any() else 0.0 for s in (0, 1, 2)
    }
    p_taf_oracle = np.array([oracle_rates[int(s)] for s in taf_state], dtype=np.float64)
    dates = frame["valid_utc"].dt.date.to_numpy()
    return {
        "n_rows": int(len(frame)),
        "n_lifr": int(y.sum()),
        "lifr_base_rate": round(float(y.mean()), 4),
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
        "bootstrap_day_blocked": _day_blocked_bootstrap(y, p_taf_oracle, p_model, dates),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate v2_routed against December 2026 KZ AWC TAFs.")
    ap.add_argument("--taf-jsonl", type=Path, default=TAF_JSONL, help="Path to awc_taf_dec2026.jsonl")
    ap.add_argument("--dataset", type=Path, default=DATASET, help="Path to train_dataset.parquet")
    ap.add_argument("--bundle", type=Path, default=BUNDLE, help="Path to models/bundle.pkl")
    args = ap.parse_args()

    for label, p in (("TAF archive", args.taf_jsonl), ("dataset", args.dataset), ("model bundle", args.bundle)):
        if not p.exists():
            raise SystemExit(
                f"Missing {label}: {p}. Raw AWC bulletins and training parquet are omitted from main; "
                "pass --taf-jsonl / --dataset / --bundle or use the standalone Zenodo reproduction dataset."
            )

    # 1. Deduplicate unique bulletins and index hourly expansions + CNL timestamps.
    seen_bulletins = set()
    forecasts: dict[tuple[str, pd.Timestamp], list[tuple[pd.Timestamp, pd.Timestamp, int, int]]] = defaultdict(list)
    cancellations: dict[str, list[tuple[pd.Timestamp, pd.Timestamp]]] = defaultdict(list)

    with args.taf_jsonl.open(encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            st = rec.get("icaoId")
            issue_str = rec.get("issueTime")
            db_pop_str = rec.get("dbPopTime")
            raw = rec.get("rawTAF") or ""
            if not (st and issue_str and raw):
                continue
            key_b = (st, issue_str, raw)
            if key_b in seen_bulletins:
                continue
            seen_bulletins.add(key_b)
            issue_ts = pd.Timestamp(issue_str)
            avail_ts = pd.Timestamp(db_pop_str or issue_str)
            if "CNL" in raw.rstrip("= ").split():
                cancellations[st].append((issue_ts, avail_ts))
                continue
            if "NIL" in raw.rstrip("= ").split():
                continue
            for hr in expand_taf_hourly(raw, issue_str):
                forecasts[(st, pd.Timestamp(hr["valid_utc"]))].append(
                    (issue_ts, avail_ts, int(hr["taf_base_lifr"]), int(hr["taf_any_lifr"]))
                )

    # 2. Load frozen model bundle verifying BOTH bundle.pkl and train_dataset.parquet SHA-256.
    bundle = load_bundle(args.bundle, args.dataset)
    bundle_meta = json.loads(Path("models/bundle.json").read_text(encoding="utf-8"))
    ds = pd.read_parquet(args.dataset)
    ds = ds[ds["issue_time"] >= pd.Timestamp("2026-11-27T00:00:00Z")].dropna(subset=["lifr"]).copy()

    # 3. Pair against prior uncancelled bulletins available at issue_time (matches scorecard.py).
    keep_idx = []
    taf_base_list = []
    taf_any_list = []
    for idx, st, issue_ts, valid_ts in zip(
        ds.index, ds["station"], ds["issue_time"], ds["valid_utc"]
    ):
        choices = [r for r in forecasts.get((st, valid_ts), ()) if r[1] <= issue_ts]
        if not choices:
            continue
        issued, avail, b_lifr, a_lifr = max(choices, key=lambda r: (r[0], r[1]))
        if any(c >= (issued, avail) and c[1] <= issue_ts for c in cancellations.get(st, ())):
            continue
        keep_idx.append(idx)
        taf_base_list.append(b_lifr)
        taf_any_list.append(a_lifr)

    df = ds.loc[keep_idx].copy()
    df["taf_base_lifr"] = taf_base_list
    df["taf_any_lifr"] = taf_any_list
    if df.empty:
        raise RuntimeError("No causally paired rows between dataset and TAF archive")

    # 4. Predict with frozen v2_routed using DataFrames (exact feature-name parity, zero warnings).
    h = df["horizon_from_issue_h"].to_numpy(dtype=np.float32)
    preds = {}
    for mode in ("nowcast", "v2_nowcast_ifs"):
        m_cfg = bundle["modes"][mode]
        X = df[FEATURES[mode]]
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
    df["p_model"] = np.where(ifs_ok, preds["v2_nowcast_ifs"], preds["nowcast"]).astype(np.float64)

    # 5. Evaluate BOTH forecast-hour rows and deduplicated unique (station, valid_utc) hours.
    unique_latest = (
        df.sort_values("issue_time")
        .drop_duplicates(subset=["station", "valid_utc"], keep="last")
        .copy()
    )
    all_eval = _evaluate_subset(df)
    uniq_eval = _evaluate_subset(unique_latest)

    result = {
        "period_start": df["valid_utc"].min().isoformat(),
        "period_end": df["valid_utc"].max().isoformat(),
        "model_sha256": bundle_meta["model_sha256"],
        "dataset_sha256": bundle["dataset_sha256"],
        "taf_archive_file": str(TAF_JSONL),
        "n_unique_bulletins": len(seen_bulletins),
        "n_airports": int(df["station"].nunique()),
        "n_forecast_hour_rows": all_eval["n_rows"],
        "n_unique_station_hours": uniq_eval["n_rows"],
        "n_lifr_rows": all_eval["n_lifr"],
        "lifr_base_rate": all_eval["lifr_base_rate"],
        "n_days": all_eval["bootstrap_day_blocked"]["n_days"],
        "oracle_state_rates": all_eval["oracle_state_rates"],
        "models": all_eval["models"],
        "bootstrap_day_blocked": all_eval["bootstrap_day_blocked"],
        "unique_station_hours": uniq_eval,
    }

    payload = json.dumps(result, indent=2) + "\n"
    OUT_EVAL.write_text(payload, encoding="utf-8")
    OUT_PUBLIC.write_text(payload, encoding="utf-8")
    print(payload)


if __name__ == "__main__":
    main()
