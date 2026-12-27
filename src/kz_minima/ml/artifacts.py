"""Model provenance and checked loading of the locally trusted release."""

import hashlib
import json
import pickle
from pathlib import Path

from kz_minima.features.physics import (
    IFS_ENS_FEATURE_COLS,
    NOWCAST_OBS_COLS,
    NWP_FEATURE_COLS,
)
from kz_minima.timing import ISSUE_OFFSET, MAX_GFS_LEAD, OBS_DELAY

NWP = [*NWP_FEATURE_COLS, "horizon_from_issue_h"]
NOWCAST = [*NWP, *NOWCAST_OBS_COLS]
FEATURES = {"nowcast": NOWCAST, "pure_nwp": NWP, "v2_nowcast_ifs": [*NOWCAST, *IFS_ENS_FEATURE_COLS]}
CONTRACT = {
    "version": 2,
    "issue_minutes": int(ISSUE_OFFSET.total_seconds() / 60),
    "obs_delay_minutes": int(OBS_DELAY.total_seconds() / 60),
    "max_gfs_lead_h": MAX_GFS_LEAD,
}


def digest(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load_bundle(path: Path, dataset: Path | None = None) -> dict:
    manifest = json.loads(path.with_suffix(".json").read_text())
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != manifest["model_sha256"] or manifest["contract"] != CONTRACT:
        raise ValueError("Model checksum or serving contract mismatch")
    if dataset and digest(dataset) != manifest["dataset_sha256"]:
        raise ValueError("Dataset differs from the training artifact")
    bundle = pickle.loads(payload)
    if (
        bundle["contract"] != CONTRACT
        or bundle["dataset_sha256"] != manifest["dataset_sha256"]
        or {k: v["features"] for k, v in bundle["modes"].items()} != FEATURES
    ):
        raise ValueError("Incompatible training bundle")
    bundle["model_sha256"] = manifest["model_sha256"]
    return bundle
