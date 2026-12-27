"""Chronological LightGBM training (with dedicated early-stopping slice) & calibration."""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from kz_minima.ml.artifacts import CONTRACT, FEATURES, digest
from kz_minima.ml.calibrate import HorizonCalibrator

MODEL_TARGETS: tuple[str, ...] = ("cat_low", "lifr", "ifr_or_worse")

TRAIN_FIT_END = pd.Timestamp("2024-01-31T23:59:59Z")
EARLY_STOP_END = pd.Timestamp("2024-04-30T23:59:59Z")
CALIB_END = pd.Timestamp("2025-04-30T23:59:59Z")


def _fit_lgb(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
) -> lgb.LGBMClassifier:
    model = lgb.LGBMClassifier(
        objective="binary",
        n_estimators=1200,
        learning_rate=0.03,
        num_leaves=63,
        min_child_samples=80,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_alpha=1.0,
        reg_lambda=5.0,
        n_jobs=6,
        force_col_wise=True,
        random_state=42,
        verbose=-1,
    )
    model.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
    )
    return model


def train_bundle(
    df: pd.DataFrame,
    train_fit_end: pd.Timestamp = TRAIN_FIT_END,
    early_stop_end: pd.Timestamp = EARLY_STOP_END,
    calib_end: pd.Timestamp = CALIB_END,
) -> dict:
    df = df.copy(deep=False)
    df["issue_time"] = pd.to_datetime(df["issue_time"], utc=True)
    df["valid_utc"] = pd.to_datetime(df["valid_utc"], utc=True)

    # Strict non-overlapping target valid_utc splits across fit / early-stop / calib
    fit_mask = df["valid_utc"] <= train_fit_end
    es_mask = (df["issue_time"] > train_fit_end) & (df["valid_utc"] <= early_stop_end)
    calib_mask = (df["issue_time"] > early_stop_end) & (df["valid_utc"] <= calib_end)

    if not (df["valid_utc"] > df["issue_time"]).all():
        raise ValueError("Each target must follow its issue time")
    mode_specs = FEATURES.items()
    bundle: dict = {
        "contract": CONTRACT,
        "modes": {m: {"features": cols, "models": {}, "calibrators": {}} for m, cols in mode_specs},
        "train_fit_end": train_fit_end.isoformat(),
        "early_stop_end": early_stop_end.isoformat(),
        "calib_end": calib_end.isoformat(),
    }

    for mode, cols in mode_specs:
        X_tr = df.loc[fit_mask, cols]
        X_es = df.loc[es_mask, cols]
        X_ca = df.loc[calib_mask, cols]
        h_ca = df.loc[calib_mask, "horizon_from_issue_h"].to_numpy()
        for target in MODEL_TARGETS:
            y_tr = df.loc[fit_mask, target].to_numpy(dtype=np.int32)
            y_es = df.loc[es_mask, target].to_numpy(dtype=np.int32)
            y_ca = df.loc[calib_mask, target].to_numpy(dtype=np.int32)
            clf = _fit_lgb(X_tr, y_tr, X_es, y_es)
            raw_ca = clf.predict_proba(X_ca)[:, 1]
            cal = HorizonCalibrator.fit(raw_ca, y_ca, h_ca)
            bundle["modes"][mode]["models"][target] = clf
            bundle["modes"][mode]["calibrators"][target] = cal
            print(f"[{mode}/{target}] best_iter={clf.best_iteration_}")

    return bundle


def main() -> None:
    parser = argparse.ArgumentParser(description="Train & calibrate kz-aerodrome-minima models")
    parser.add_argument("--dataset", type=Path, default=Path("data/processed/train_dataset.parquet"))
    parser.add_argument("--out", type=Path, default=Path("models/bundle.pkl"))
    args = parser.parse_args()

    checksum = digest(args.dataset)
    df = pd.read_parquet(args.dataset, columns=["issue_time", "valid_utc", *FEATURES["v2_nowcast_ifs"], *MODEL_TARGETS],
                         filters=[("valid_utc", "<=", CALIB_END)])
    bundle = train_bundle(df)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    bundle["dataset_sha256"] = checksum
    tmp = args.out.with_suffix(".tmp")
    with tmp.open("wb") as f:
        pickle.dump(bundle, f)
    manifest = {"model_sha256": digest(tmp), "dataset_sha256": checksum, "contract": CONTRACT}
    tmp.replace(args.out)
    tmp.write_text(json.dumps(manifest, indent=2) + "\n")
    tmp.replace(args.out.with_suffix(".json"))
    print(f"Saved model bundle -> {args.out}")


if __name__ == "__main__":
    main()
