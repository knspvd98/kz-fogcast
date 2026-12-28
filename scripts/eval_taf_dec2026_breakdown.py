"""Detailed horizon and per-airport breakdown for the reproducible Dec 2026 KZ TAF duel."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from kz_minima.features.physics import ifs_available
from kz_minima.ml.artifacts import FEATURES, load_bundle
from kz_minima.ml.calibrate import enforce_category_monotonicity
from kz_minima.taf_parser import expand_taf_hourly

TAF_JSONL = Path("data/eval/awc_taf_dec2026.jsonl")
DATASET = Path("data/processed/train_dataset.parquet")
BUNDLE = Path("models/bundle.pkl")
OUT_JSON = Path("data/eval/dec2026_taf_breakdown.json")


def _score_group(g: pd.DataFrame) -> dict:
    y = g["lifr"].to_numpy(dtype=np.int32)
    pm = g["p_model"].to_numpy(dtype=np.float64)
    pb = np.where(g["taf_base_lifr"] == 1, 0.95, 0.05)
    state = np.where(g["taf_base_lifr"] == 1, 2, np.where(g["taf_any_lifr"] == 1, 1, 0))
    rates = {s: float(y[state == s].mean()) if (state == s).any() else 0.0 for s in (0, 1, 2)}
    po = np.array([rates[int(s)] for s in state], dtype=np.float64)
    has_both = len(np.unique(y)) == 2
    return {
        "n_rows": int(len(g)),
        "n_lifr": int(y.sum()),
        "lifr_rate": round(float(y.mean()), 4),
        "model_brier": round(float(brier_score_loss(y, pm)), 5),
        "taf_oracle_brier": round(float(brier_score_loss(y, po)), 5),
        "taf_base_brier": round(float(brier_score_loss(y, pb)), 5),
        "delta_brier_oracle_minus_model": round(float(brier_score_loss(y, po) - brier_score_loss(y, pm)), 5),
        "model_pr_auc": round(float(average_precision_score(y, pm)), 4) if has_both else None,
        "model_roc_auc": round(float(roc_auc_score(y, pm)), 4) if has_both else None,
        "taf_oracle_pr_auc": round(float(average_precision_score(y, po)), 4) if has_both else None,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Horizon and per-airport breakdown for Dec 2026 KZ TAF duel.")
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

    seen = set()
    forecasts = defaultdict(list)
    cancellations = defaultdict(list)
    with args.taf_jsonl.open(encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            st, issue_s, db_pop_s, raw = rec.get("icaoId"), rec.get("issueTime"), rec.get("dbPopTime"), rec.get("rawTAF") or ""
            if not (st and issue_s and raw):
                continue
            kb = (st, issue_s, raw)
            if kb in seen:
                continue
            seen.add(kb)
            issue_ts = pd.Timestamp(issue_s)
            avail_ts = pd.Timestamp(db_pop_s or issue_s)
            if "CNL" in raw.rstrip("= ").split():
                cancellations[st].append((issue_ts, avail_ts))
                continue
            if "NIL" in raw.rstrip("= ").split():
                continue
            for hr in expand_taf_hourly(raw, issue_s):
                forecasts[(st, pd.Timestamp(hr["valid_utc"]))].append(
                    (issue_ts, avail_ts, int(hr["taf_base_lifr"]), int(hr["taf_any_lifr"]))
                )

    bundle = load_bundle(args.bundle, args.dataset)
    ds = pd.read_parquet(args.dataset)
    ds = ds[ds["issue_time"] >= pd.Timestamp("2026-11-27T00:00:00Z")].dropna(subset=["lifr"]).copy()

    keep_idx, tb, ta = [], [], []
    for idx, st, issue_ts, valid_ts in zip(ds.index, ds["station"], ds["issue_time"], ds["valid_utc"]):
        choices = [r for r in forecasts.get((st, valid_ts), ()) if r[1] <= issue_ts]
        if not choices:
            continue
        issued, avail, b_l, a_l = max(choices, key=lambda r: (r[0], r[1]))
        if any(c >= (issued, avail) and c[1] <= issue_ts for c in cancellations.get(st, ())):
            continue
        keep_idx.append(idx)
        tb.append(b_l)
        ta.append(a_l)

    df = ds.loc[keep_idx].copy()
    df["taf_base_lifr"] = tb
    df["taf_any_lifr"] = ta
    h = df["horizon_from_issue_h"].to_numpy(dtype=np.float32)
    preds = {}
    for mode in ("nowcast", "v2_nowcast_ifs"):
        m_cfg = bundle["modes"][mode]
        X = df[FEATURES[mode]]
        c_low = m_cfg["calibrators"]["cat_low"].predict(m_cfg["models"]["cat_low"].predict_proba(X)[:, 1], h)
        c_lifr = m_cfg["calibrators"]["lifr"].predict(m_cfg["models"]["lifr"].predict_proba(X)[:, 1], h)
        c_ifr = m_cfg["calibrators"]["ifr_or_worse"].predict(m_cfg["models"]["ifr_or_worse"].predict_proba(X)[:, 1], h)
        _, c_lifr, _ = enforce_category_monotonicity(c_low, c_lifr, c_ifr)
        preds[mode] = c_lifr
    df["p_model"] = np.where(ifs_available(df), preds["v2_nowcast_ifs"], preds["nowcast"]).astype(np.float64)

    # Half-open horizon bins (0, 6], (6, 12], (12, 24], (24, 48] so .75h rows are never dropped
    bins = [(0, 6, "00_06h"), (6, 12, "06_12h"), (12, 24, "12_24h"), (24, 48, "24_48h")]
    by_horizon = {}
    for lo, hi, label in bins:
        g = df[(df["horizon_from_issue_h"] > lo) & (df["horizon_from_issue_h"] <= hi)]
        if not g.empty:
            by_horizon[label] = _score_group(g)

    # Per-airport breakdown (sorted by n_lifr descending)
    by_airport = {
        st: _score_group(g)
        for st, g in sorted(df.groupby("station"), key=lambda kv: -kv[1]["lifr"].sum())
    }

    out = {"by_horizon": by_horizon, "by_airport": by_airport}
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out["by_horizon"], indent=2))
    wins = sum(1 for v in by_airport.values() if v["delta_brier_oracle_minus_model"] > 0)
    print(f"\nModel beats TAF 3-state oracle in {wins}/{len(by_airport)} airports (by Brier).")


if __name__ == "__main__":
    main()
