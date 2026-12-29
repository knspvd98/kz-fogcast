"""Strictly prospective TAF vs Model scorecard builder.

Only pairs forecasts that were issued BEFORE valid_utc (generated_at_utc < valid_utc)
and excludes synthetic dry-run / fallback / legacy snapshots. Uses PROB30/PROB40
probabilities honestly instead of binarizing them to 0.95.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from kz_minima.airports import ICAO_LIST
from kz_minima.metar_parser import parse_metar
from kz_minima.taf_parser import expand_taf_hourly

MIN_PAIRED_HOURS_ACTIVE = 24
MIN_SAMPLE_DAYS = 7
MIN_POSITIVE_EVENTS_ACTIVE = 10


def _iter_jsonl(path: Path):
    with path.open("rb") as f:
        for line in f:
            try:
                rec = json.loads(line)
                if isinstance(rec, dict) and rec.get("icaoId") in ICAO_LIST:
                    yield rec
            except (ValueError, RecursionError):
                continue


def _utc(value):
    if not isinstance(value, str):
        return None
    try:
        ts = pd.Timestamp(value)
        return ts.tz_convert("UTC") if ts.tzinfo and 2000 <= ts.year <= 2100 else None
    except (ValueError, OverflowError):
        return None


# Frozen 3-state TAF calibration from the Dec 2026 KZ evaluation (clear / TEMPO-only / base LIFR)
TAF_3STATE_FROZEN = {0: 0.0335, 1: 0.1803, 2: 0.5256}


def _taf_any_prob(hr: dict) -> float:
    if hr.get("taf_base_lifr"):
        return 0.95
    if hr.get("taf_any_lifr"):
        prob_pct = hr.get("tempo_prob_pct")
        if prob_pct is not None:
            return float(np.clip(float(prob_pct) / 100.0, 0.05, 0.95))
        return 0.95
    return 0.05


def build_scorecard(
    metar_dir: Path,
    taf_dir: Path,
    history_dir: Path,
    out_path: Path,
    model_sha256: str | None = None,
    now: pd.Timestamp | None = None,
) -> dict:
    now = pd.Timestamp.now(tz="UTC") if now is None else now
    if model_sha256 is None:
        model_sha256 = json.loads((history_dir.parent / "latest.json").read_text())["model_sha256"]
    if not re.fullmatch("[0-9a-f]{64}", model_sha256):
        raise ValueError("Invalid model ID")

    obs = {}
    for p in sorted(metar_dir.glob("*.jsonl")):
        for rec in _iter_jsonl(p):
            ts = _utc(rec.get("reportTime"))
            fetched = _utc(rec.get("fetched_at_utc"))
            raw = rec.get("rawOb")
            if ts is None or fetched is None or not ts <= fetched <= now:
                continue
            if not isinstance(raw, str) or rec["icaoId"] not in raw.split()[:4]:
                continue
            hour = ts.floor("h")
            if hour + pd.Timedelta(minutes=75) > now:
                continue
            y = parse_metar(raw).lifr
            if y is not None:
                key = (rec["icaoId"], hour)
                obs[key] = max(obs.get(key, 0), int(y))

    forecasts = defaultdict(list)
    cancellations = defaultdict(list)
    for p in sorted(taf_dir.glob("*.jsonl")):
        for rec in _iter_jsonl(p):
            issue = _utc(rec.get("issueTime"))
            fetched = _utc(rec.get("fetched_at_utc"))
            available = _utc(rec.get("dbPopTime")) or fetched
            st, raw = rec["icaoId"], rec.get("rawTAF")
            if issue is None or fetched is None or available is None or not issue <= fetched <= now:
                continue
            if not isinstance(raw, str) or st not in raw.split()[:4]:
                continue
            if "CNL" in raw.rstrip("= ").split():
                cancellations[st].append((issue, available))
                continue
            try:
                for hr in expand_taf_hourly(raw, issue.isoformat()):
                    forecasts[st, pd.Timestamp(hr["valid_utc"])].append((issue, available, hr))
            except (ValueError, OverflowError):
                continue

    # Keep one pair per station-hour. Only rank model runs after proving TAF availability.
    pairs = {}
    for p in sorted(history_dir.glob("*.json")):
        try:
            snap = json.loads(p.read_bytes())
        except (OSError, ValueError, RecursionError):
            continue
        if (
            not isinstance(snap, dict)
            or snap.get("is_synthetic") is not False
            or snap.get("model_mode") != "lightgbm_v2_routed"
            or snap.get("model_sha256") != model_sha256
            or not isinstance(snap.get("airports"), dict)
        ):
            continue
        generated = _utc(snap.get("generated_at_utc"))
        issue = _utc(snap.get("model_issue_utc"))
        if issue is None or generated is None or not issue <= generated <= now:
            continue
        for st, data in snap["airports"].items():
            if not isinstance(data, dict) or not isinstance(data.get("forecast"), list):
                continue
            for pt in data["forecast"]:
                if not isinstance(pt, dict):
                    continue
                valid = _utc(pt.get("valid_utc"))
                prob = pt.get("p_lifr")
                key = st, valid
                if (
                    key not in obs
                    or generated >= valid
                    or type(prob) not in (float, int)
                    or not 0 <= prob <= 1
                    or (key in pairs and pairs[key]["generated"] >= generated)
                ):
                    continue
                choices = [r for r in forecasts.get(key, ()) if r[1] <= issue]
                if not choices:
                    continue
                issued, received, hr = max(choices, key=lambda r: r[:2])
                if any(c >= (issued, received) and c[1] <= issue for c in cancellations[st]):
                    continue
                pairs[key] = dict(
                    station=st,
                    generated=generated,
                    obs_lifr=obs[key],
                    p_lifr=prob,
                    taf_base_lifr=int(hr["taf_base_lifr"]),
                    taf_any_lifr=int(hr["taf_any_lifr"]),
                    taf_any_prob=_taf_any_prob(hr),
                )

    paired = pd.DataFrame(pairs.values())
    sample_days = len({valid.date() for st, valid in pairs})

    def save(result):
        result["model_sha256"] = model_sha256
        if out_path.exists():
            try:
                prev = json.loads(out_path.read_text(encoding="utf-8"))
                prev_cmp = {k: v for k, v in prev.items() if k != "generated_at_utc"}
                if prev_cmp == result and isinstance(prev.get("generated_at_utc"), str):
                    result["generated_at_utc"] = prev["generated_at_utc"]
                    return result
            except (OSError, ValueError):
                pass
        result["generated_at_utc"] = now.isoformat()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_path.with_suffix(".tmp")
        tmp.write_text(
            json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        tmp.replace(out_path)
        return result

    n_positive = int(paired["obs_lifr"].sum()) if len(paired) else 0
    if (
        len(paired) < MIN_PAIRED_HOURS_ACTIVE
        or sample_days < MIN_SAMPLE_DAYS
        or n_positive < MIN_POSITIVE_EVENTS_ACTIVE
    ):
        return save(
            {
                "status": "accumulating",
                "n_paired_hours": len(paired),
                "sample_days": sample_days,
                "note": (
                    f"Requires >= {MIN_PAIRED_HOURS_ACTIVE} paired hours across "
                    f">= {MIN_SAMPLE_DAYS} days and >= {MIN_POSITIVE_EVENTS_ACTIVE} LIFR events."
                ),
                "by_airport": {},
            }
        )

    y = paired["obs_lifr"].to_numpy(dtype=float)
    pm = paired["p_lifr"].to_numpy(dtype=float)
    pt_base = np.clip(paired["taf_base_lifr"].to_numpy(dtype=float), 0.05, 0.95)
    pt_any = paired["taf_any_prob"].to_numpy(dtype=float)
    taf_state = np.where(
        paired["taf_base_lifr"].to_numpy(dtype=int) == 1,
        2,
        np.where(paired["taf_any_lifr"].to_numpy(dtype=int) == 1, 1, 0),
    )
    pt_3state = np.array([TAF_3STATE_FROZEN[int(s)] for s in taf_state], dtype=float)

    brier_m = float(np.mean((pm - y) ** 2))
    brier_taf_base = float(np.mean((pt_base - y) ** 2))
    brier_taf_any = float(np.mean((pt_any - y) ** 2))
    brier_taf_3state = float(np.mean((pt_3state - y) ** 2))

    by_airport = {}
    for st, grp in paired.groupby("station"):
        yg = grp["obs_lifr"].to_numpy(dtype=float)
        pmg = grp["p_lifr"].to_numpy(dtype=float)
        ptg = grp["taf_any_prob"].to_numpy(dtype=float)
        by_airport[str(st)] = {
            "n_hours": int(len(grp)),
            "obs_lifr_rate": round(float(yg.mean()), 4),
            "model_brier": round(float(np.mean((pmg - yg) ** 2)), 4),
            "taf_any_brier": round(float(np.mean((ptg - yg) ** 2)), 4),
        }

    scorecard = {
        "status": "active",
        "n_paired_hours": int(len(paired)),
        "sample_days": sample_days,
        "overall": {
            "obs_lifr_rate": round(float(y.mean()), 4),
            "model_brier": round(brier_m, 4),
            "taf_base_brier": round(brier_taf_base, 4),
            "taf_any_brier": round(brier_taf_any, 4),
            "taf_3state_brier": round(brier_taf_3state, 4),
            "bss_vs_taf_base": round(1.0 - brier_m / max(brier_taf_base, 1e-6), 4),
            "bss_vs_taf_any": round(1.0 - brier_m / max(brier_taf_any, 1e-6), 4),
            "bss_vs_taf_3state": round(1.0 - brier_m / max(brier_taf_3state, 1e-6), 4),
        },
        "by_airport": by_airport,
    }
    return save(scorecard)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--logger-data", type=Path, default=Path("../kz-taf-logger/data"))
    parser.add_argument("--snapshots", type=Path, default=Path("public/snapshots"))
    args = parser.parse_args()
    metar, taf = args.logger_data / "metar", args.logger_data / "taf"
    if not all(any(d.glob("*.jsonl")) for d in (metar, taf)):
        parser.error("Both logger archives are required")
    result = build_scorecard(metar, taf, args.snapshots / "history", args.snapshots / "scorecard.json")
    print(result["status"], result["n_paired_hours"], "station-hours")


if __name__ == "__main__":
    main()
