"""FastAPI backend serving 19-airport minima forecasts, TAF duel, and backtest metrics."""

from __future__ import annotations

import datetime as dt
import json
import math
import os
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from kz_minima.snapshot import _num, _time, valid_snapshot

SNAPSHOT_DIR = Path(os.getenv("KZ_SNAPSHOT_DIR", "public/snapshots"))
EVAL_PATH = Path(os.getenv("KZ_EVAL_PATH", SNAPSHOT_DIR / "holdout_metrics.json"))

app = FastAPI(title="KZ Aerodrome Minima API", version="0.2.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET"],
    allow_headers=["*"],
)


def _read_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    try:
        raw = path.read_text(encoding="utf-8").strip()
        if not raw:
            return None
        data = json.loads(raw)
        json.dumps(data, allow_nan=False, ensure_ascii=False).encode("utf-8")
        return data if isinstance(data, dict) else None
    except (OSError, ValueError, RecursionError):
        return None


@app.get("/api/v1/health")
def health() -> dict:
    latest = valid_snapshot(_read_json(SNAPSHOT_DIR / "latest.json"))
    age_hours = None
    if latest:
        age_hours = (dt.datetime.now(dt.timezone.utc) - _time(latest["generated_at_utc"])).total_seconds() / 3600
    return {
        "status": "ok" if latest and age_hours <= 8 else "degraded",
        "has_snapshot": latest is not None,
        "snapshot_age_hours": round(age_hours, 2) if age_hours is not None else None,
        "generated_at_utc": latest.get("generated_at_utc") if latest else None,
        "gfs_init_utc": latest.get("gfs_init_utc") if latest else None,
        "ifs_init_utc": latest.get("ifs_init_utc") if latest else None,
        "model_mode": latest.get("model_mode") if latest else None,
    }


@app.get("/api/v1/snapshot")
def full_snapshot() -> dict:
    latest = valid_snapshot(_read_json(SNAPSHOT_DIR / "latest.json"))
    if not latest:
        raise HTTPException(status_code=503, detail="No valid live snapshot available")
    if dt.datetime.now(dt.timezone.utc) - _time(latest["generated_at_utc"]) > dt.timedelta(hours=8):
        raise HTTPException(status_code=503, detail="Snapshot expired")
    return latest


def _current(data, now):
    points = [
        {**pt, "lead_h": max(1, math.ceil((_time(pt["valid_utc"]) - now).total_seconds() / 3600.0))}
        for pt in data["forecast"]
        if _time(pt["valid_utc"]) > now
    ]
    metar = data["current_metar"]
    if metar and now - _time(metar["report_time"]) > dt.timedelta(hours=2):
        metar = None
    return {
        **data,
        "forecast": points,
        "current_metar": metar,
        "peak_lifr_12h": max(
            pt["p_lifr"] for pt in points if _time(pt["valid_utc"]) <= now + dt.timedelta(hours=12)
        ),
        "peak_lifr_48h": max(pt["p_lifr"] for pt in points),
    }


@app.get("/api/v1/airports")
def list_airports() -> dict:
    latest = full_snapshot()
    summaries = []
    now = dt.datetime.now(dt.timezone.utc)
    for icao, data in latest["airports"].items():
        data = _current(data, now)
        summaries.append(
            {
                "icao": icao,
                "name_ru": data["name_ru"],
                "name_en": data["name_en"],
                "lat": data["lat"],
                "lon": data["lon"],
                "elevation_m": data["elevation_m"],
                "climate_zone": data["climate_zone"],
                "current_metar": data.get("current_metar"),
                "peak_lifr_12h": data["peak_lifr_12h"],
                "peak_lifr_48h": data["peak_lifr_48h"],
            }
        )
    return {
        "generated_at_utc": latest["generated_at_utc"],
        "gfs_init_utc": latest["gfs_init_utc"],
        "ifs_init_utc": latest.get("ifs_init_utc"),
        "model_mode": latest["model_mode"],
        "model_issue_utc": latest["model_issue_utc"],
        "model_sha256": latest["model_sha256"],
        "airports": summaries,
    }


@app.get("/api/v1/airports/{icao}/forecast")
def airport_forecast(icao: str) -> dict:
    code = icao.upper()
    latest = full_snapshot()
    data = latest["airports"].get(code)
    if not data:
        raise HTTPException(status_code=404, detail=f"Unknown ICAO code: {code}")
    return {
        "generated_at_utc": latest["generated_at_utc"],
        "gfs_init_utc": latest["gfs_init_utc"],
        "ifs_init_utc": latest.get("ifs_init_utc"),
        "model_mode": latest["model_mode"],
        "model_issue_utc": latest["model_issue_utc"],
        "model_sha256": latest["model_sha256"],
        **_current(data, dt.datetime.now(dt.timezone.utc)),
    }


@app.get("/api/v1/duel/scorecard")
def duel_scorecard() -> dict:
    sc = _read_json(SNAPSHOT_DIR / "scorecard.json")
    if (
        not sc
        or sc.get("status") not in ("active", "accumulating")
        or not isinstance(sc.get("by_airport"), dict)
        or type(sc.get("n_paired_hours")) is not int
        or type(sc.get("sample_days")) is not int
        or sc["n_paired_hours"] < 0 or sc["sample_days"] < 0
        or not _matches_model(sc)
        or (
            sc["status"] == "active"
            and (
                sc["n_paired_hours"] < 24 or sc["sample_days"] < 7 or not isinstance(sc.get("overall"), dict)
                or not all(
                    _num(sc["overall"].get(k))
                    for k in ("model_brier", "taf_base_brier", "taf_any_brier", "bss_vs_taf_any")
                )
            )
        )
    ):
        raise HTTPException(status_code=503, detail="Scorecard unavailable")
    return sc


@app.get("/api/v1/duel/dec2026")
def duel_dec2026() -> dict:
    data = _read_json(SNAPSHOT_DIR / "dec2026_taf_duel.json")
    if (
        not data
        or not _matches_model(data)
        or not isinstance(data.get("models"), dict)
        or not all(k in data["models"] for k in ("v2_routed", "taf_oracle_3state", "taf_base"))
    ):
        raise HTTPException(status_code=503, detail="Archive duel unavailable")
    return data


def _matches_model(payload):
    snap = _read_json(SNAPSHOT_DIR / "latest.json")
    return bool(
        snap
        and isinstance(snap.get("model_sha256"), str)
        and snap["model_sha256"] == payload.get("model_sha256")
    )


@app.get("/api/v1/backtest")
def backtest_metrics() -> dict:
    ev = _read_json(EVAL_PATH)
    try:
        if not ev or not _matches_model(ev):
            raise ValueError
        _time(ev["holdout_start"])
        _time(ev["holdout_end"])
        if "v2_routed" not in ev["overall_lifr"]:
            raise ValueError
        for metric in ev["overall_lifr"].values():
            if (
                not all(_num(metric[k]) for k in ("brier", "bss_vs_clim", "ece"))
                or not all(metric[k] is None or _num(metric[k]) for k in ("roc_auc", "pr_auc"))
                or not isinstance(metric["reliability_curve"], list)
                or not metric["reliability_curve"]
                or not all(
                    _num(pt[k])
                    for pt in metric["reliability_curve"]
                    for k in ("pred_mean", "obs_freq", "count")
                )
            ):
                raise ValueError
        return ev
    except (KeyError, ValueError, TypeError, AttributeError, OverflowError):
        raise HTTPException(status_code=503, detail="Backtest unavailable")
