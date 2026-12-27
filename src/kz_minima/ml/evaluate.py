"""Locked holdout evaluation (all 3 categories) with zero valid_utc overlap."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from kz_minima.features.physics import ifs_available
from kz_minima.ml.artifacts import FEATURES, load_bundle
from kz_minima.ml.calibrate import HORIZON_BINS, enforce_category_monotonicity
from kz_minima.ml.train import CALIB_END


def expected_calibration_error(
    y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10
) -> tuple[float, list[dict]]:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    curve: list[dict] = []
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (y_prob >= lo) & (y_prob < hi if i < n_bins - 1 else y_prob <= hi)
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        p_mean = float(y_prob[mask].mean())
        y_mean = float(y_true[mask].mean())
        ece += (cnt / max(n, 1)) * abs(p_mean - y_mean)
        curve.append(
            {
                "bin_lo": float(lo),
                "bin_hi": float(hi),
                "count": cnt,
                "pred_mean": round(p_mean, 4),
                "obs_freq": round(y_mean, 4),
            }
        )
    return float(ece), curve


def _safe_metrics(y_true: np.ndarray, y_prob: np.ndarray, brier_clim: float, brier_pers: float) -> dict:
    brier = float(brier_score_loss(y_true, y_prob))
    has_both = len(np.unique(y_true)) == 2
    ece, curve = expected_calibration_error(y_true, y_prob)
    return {
        "n": int(len(y_true)),
        "base_rate": round(float(y_true.mean()), 4),
        "brier": round(brier, 5),
        "bss_vs_clim": round(1.0 - brier / max(brier_clim, 1e-6), 4),
        "bss_vs_persist": round(1.0 - brier / max(brier_pers, 1e-6), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4) if has_both else None,
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4) if has_both else None,
        "ece": round(ece, 4),
        "reliability_curve": curve,
    }


def evaluate_holdout(df: pd.DataFrame | Path, bundle: dict) -> dict:
    calib_end = pd.Timestamp(bundle.get("calib_end", CALIB_END))
    hist_cols = ["station", "valid_utc", "cat_low", "lifr", "ifr_or_worse"]
    if isinstance(df, Path):
        hist = pd.read_parquet(df, columns=hist_cols, filters=[("valid_utc", "<=", calib_end)])
        test = pd.read_parquet(
            df,
            columns=[*hist_cols, "issue_time", "obs_cat_low", *FEATURES["v2_nowcast_ifs"]],
            filters=[("issue_time", ">", calib_end)],
        )
    else:
        hist = df.loc[df.valid_utc <= calib_end, hist_cols]
        test = df.loc[df.issue_time > calib_end].copy()
    if test.empty or (test.valid_utc <= test.issue_time).any():
        raise ValueError("No valid prospective holdout")
    hist = hist.drop_duplicates(["station", "valid_utc"]).copy()

    # 1. Climatology baseline by (station, month, hour)
    hist["month"] = hist["valid_utc"].dt.month
    hist["hour"] = hist["valid_utc"].dt.hour
    clim_table = hist.groupby(["station", "month", "hour"])["lifr"].mean().rename("p_clim")
    test["month"] = test["valid_utc"].dt.month
    test["hour"] = test["valid_utc"].dt.hour
    test = test.merge(clim_table, on=["station", "month", "hour"], how="left")
    test["p_clim"] = test["p_clim"].fillna(float(hist["lifr"].mean()))

    # 2. Persistence baseline (current METAR LIFR at issue_time)
    p_pers = np.clip(test["obs_lifr"].fillna(test["p_clim"]).to_numpy(dtype=np.float32), 0.02, 0.98)

    # 3. Raw GFS heuristic baseline
    raw_gfs_lifr = (
        (test["gfs_ceiling_agl_m"].fillna(99999.0) < 155.0)
        | ((test["dew_point_dep"] < 1.5) & (test["ws_10m"] < 3.0))
    ).astype(np.float32)
    p_raw_gfs = np.clip(raw_gfs_lifr.to_numpy(), 0.05, 0.85)

    # 4. Calibrated ML predictions
    h_test = test["horizon_from_issue_h"].to_numpy()
    preds: dict[str, dict[str, np.ndarray]] = {}
    avail_modes = [m for m in ("nowcast", "pure_nwp", "v2_nowcast_ifs") if m in bundle["modes"]]
    for mode in avail_modes:
        m_cfg = bundle["modes"][mode]
        X_te = test[m_cfg["features"]]
        raw_low = m_cfg["models"]["cat_low"].predict_proba(X_te)[:, 1]
        raw_lifr = m_cfg["models"]["lifr"].predict_proba(X_te)[:, 1]
        raw_ifr = m_cfg["models"]["ifr_or_worse"].predict_proba(X_te)[:, 1]

        cal_low = m_cfg["calibrators"]["cat_low"].predict(raw_low, h_test)
        cal_lifr = m_cfg["calibrators"]["lifr"].predict(raw_lifr, h_test)
        cal_ifr = m_cfg["calibrators"]["ifr_or_worse"].predict(raw_ifr, h_test)
        cal_low, cal_lifr, cal_ifr = enforce_category_monotonicity(cal_low, cal_lifr, cal_ifr)
        preds[mode] = {"cat_low": cal_low, "lifr": cal_lifr, "ifr_or_worse": cal_ifr}

    y_lifr = test["lifr"].to_numpy(dtype=np.int32)
    b_clim = float(brier_score_loss(y_lifr, test["p_clim"].to_numpy()))
    b_pers = float(brier_score_loss(y_lifr, p_pers))

    # Build v2_routed matching run_live.py exactly (IFS_OK -> v2_nowcast_ifs, IFS_NULL -> nowcast)
    if "v2_nowcast_ifs" in preds and "nowcast" in preds and "ifs_t2m_mean" in test.columns:
        ifs_ok = ifs_available(test)
        preds["v2_routed"] = {
            cat: np.where(ifs_ok, preds["v2_nowcast_ifs"][cat], preds["nowcast"][cat]).astype(np.float32)
            for cat in ("cat_low", "lifr", "ifr_or_worse")
        }

    overall_lifr = {
        "climatology": _safe_metrics(y_lifr, test["p_clim"].to_numpy(), b_clim, b_pers),
        "persistence": _safe_metrics(y_lifr, p_pers, b_clim, b_pers),
        "raw_gfs_heuristic": _safe_metrics(y_lifr, p_raw_gfs, b_clim, b_pers),
        "pure_nwp_ml": _safe_metrics(y_lifr, preds["pure_nwp"]["lifr"], b_clim, b_pers),
        "nowcast_ml": _safe_metrics(y_lifr, preds["nowcast"]["lifr"], b_clim, b_pers),
    }
    if "v2_nowcast_ifs" in preds:
        overall_lifr["v2_nowcast_ifs"] = _safe_metrics(
            y_lifr, preds["v2_nowcast_ifs"]["lifr"], b_clim, b_pers
        )
    if "v2_routed" in preds:
        overall_lifr["v2_routed"] = _safe_metrics(y_lifr, preds["v2_routed"]["lifr"], b_clim, b_pers)

    # Evaluate CAT-LOW, LIFR, and IFR_OR_WORSE with proper (station, month, hour) climatology & persistence
    flagship = (
        "v2_routed"
        if "v2_routed" in preds
        else ("v2_nowcast_ifs" if "v2_nowcast_ifs" in preds else "nowcast")
    )
    by_category = {}
    baselines = {}
    for cat in ("cat_low", "lifr", "ifr_or_worse"):
        yc = test[cat].to_numpy(dtype=np.int32)
        c_clim_tbl = hist.groupby(["station", "month", "hour"])[cat].mean()
        p_c_clim = (
            test[["station", "month", "hour"]]
            .merge(c_clim_tbl.rename("p"), on=["station", "month", "hour"], how="left")["p"]
            .fillna(float(hist[cat].mean()))
            .to_numpy(dtype=np.float32)
        )
        bc = float(brier_score_loss(yc, p_c_clim))
        observed = test[{"cat_low": "obs_cat_low", "lifr": "obs_lifr", "ifr_or_worse": "obs_ifr"}[cat]]
        p_c_pers = np.clip(
            observed.fillna(pd.Series(p_c_clim, index=test.index)).to_numpy(dtype=np.float32), 0.02, 0.98
        )
        bp = float(brier_score_loss(yc, p_c_pers))
        baselines[cat] = {
            "climatology": _safe_metrics(yc, p_c_clim, bc, bp),
            "persistence": _safe_metrics(yc, p_c_pers, bc, bp),
            "persistence_missing": int(observed.isna().sum()),
        }
        by_category[cat] = _safe_metrics(yc, preds[flagship][cat], bc, bp)

    report: dict = {
        "holdout_start": test["issue_time"].min().isoformat(),
        "holdout_end": test["issue_time"].max().isoformat(),
        "model_sha256": bundle["model_sha256"],
        "dataset_sha256": bundle["dataset_sha256"],
        "ifs_rows": int(ifs_available(test).sum()),
        "baselines_by_category": baselines,
        "max_horizon_h": float(test["horizon_from_issue_h"].max()),
        "overall_lifr": overall_lifr,
        "flagship_by_category": by_category,
        "by_horizon": {},
        "by_airport": {},
    }

    for label, lo, hi in HORIZON_BINS:
        m = (h_test > lo) & (h_test <= hi)
        if not m.any():
            continue
        bc = float(brier_score_loss(y_lifr[m], test["p_clim"].to_numpy()[m]))
        bp = float(brier_score_loss(y_lifr[m], p_pers[m]))
        h_entry = {
            "nowcast_ml": _safe_metrics(y_lifr[m], preds["nowcast"]["lifr"][m], bc, bp),
            "pure_nwp_ml": _safe_metrics(y_lifr[m], preds["pure_nwp"]["lifr"][m], bc, bp),
            "persistence": _safe_metrics(y_lifr[m], p_pers[m], bc, bp),
        }
        if "v2_nowcast_ifs" in preds:
            h_entry["v2_nowcast_ifs"] = _safe_metrics(y_lifr[m], preds["v2_nowcast_ifs"]["lifr"][m], bc, bp)
        h_entry["climatology"] = _safe_metrics(y_lifr[m], test["p_clim"].to_numpy()[m], bc, bp)
        h_entry["raw_gfs_heuristic"] = _safe_metrics(y_lifr[m], p_raw_gfs[m], bc, bp)
        if "v2_routed" in preds:
            h_entry["v2_routed"] = _safe_metrics(y_lifr[m], preds["v2_routed"]["lifr"][m], bc, bp)
        report["by_horizon"][label] = h_entry

    for st, grp in test.groupby("station"):
        pos = test.index.get_indexer(grp.index)
        bc = float(brier_score_loss(y_lifr[pos], test["p_clim"].to_numpy()[pos]))
        bp = float(brier_score_loss(y_lifr[pos], p_pers[pos]))
        report["by_airport"][str(st)] = _safe_metrics(y_lifr[pos], preds[flagship]["lifr"][pos], bc, bp)

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate locked holdout 2025-2026")
    parser.add_argument("--dataset", type=Path, default=Path("data/processed/train_dataset.parquet"))
    parser.add_argument("--bundle", type=Path, default=Path("models/bundle.pkl"))
    parser.add_argument("--out", type=Path, default=Path("data/eval/holdout_metrics.json"))
    args = parser.parse_args()

    bundle = load_bundle(args.bundle, args.dataset)
    report = evaluate_holdout(args.dataset, bundle)
    outputs = [args.out]
    if args.out == Path("data/eval/holdout_metrics.json"):
        outputs.append(Path("public/snapshots/holdout_metrics.json"))
    for out in outputs:
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".tmp")
        tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        tmp.replace(out)
        print(f"Saved holdout evaluation -> {out}")


if __name__ == "__main__":
    main()
