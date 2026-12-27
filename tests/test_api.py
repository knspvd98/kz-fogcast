"""HTTP contract, including malformed payloads and stale reports."""

import datetime as dt
import json

import pytest
from fastapi.testclient import TestClient

from kz_minima.airports import ICAO_LIST
from kz_minima.api import main as api_main


@pytest.fixture
def snapshot(tmp_path, monkeypatch):
    monkeypatch.setattr(api_main, "SNAPSHOT_DIR", tmp_path)
    monkeypatch.setattr(api_main, "EVAL_PATH", tmp_path / "holdout_metrics.json")
    now = dt.datetime.now(dt.timezone.utc)
    start = now - dt.timedelta(hours=5, minutes=15)
    init = start.replace(hour=start.hour // 6 * 6, minute=0, second=0, microsecond=0)
    base = now.replace(minute=0, second=0, microsecond=0)
    count = 48 - int((base - init).total_seconds() / 3600)
    points = [
        dict(
            valid_utc=(base + dt.timedelta(hours=h)).isoformat(),
            lead_h=h,
            p_cat_low=0.1,
            p_lifr=0.42,
            p_ifr=0.61,
            uses_ifs=False,
            taf_base_lifr=None,
            taf_any_lifr=None,
            inv_80m_2m=0,
            ws_10m=1,
            dew_dep=2,
            gfs_lead_h=48 - count + h,
        )
        for h in range(1, count + 1)
    ]
    return dict(
        generated_at_utc=now.isoformat(),
        gfs_init_utc=init.isoformat(),
        model_sha256="1" * 64,
        model_issue_utc=(init + dt.timedelta(hours=5, minutes=15)).isoformat(),
        ifs_init_utc=None,
        model_mode="lightgbm_nowcast",
        is_synthetic=False,
        forecast_rows=len(points) * 19,
        ifs_rows=0,
        airports={
            code: dict(
                icao=code,
                name_ru="Алматы",
                name_en="Almaty",
                lat=43.352,
                lon=77.041,
                elevation_m=681,
                climate_zone="basin",
                current_metar=None,
                current_taf={"issue_time": now.isoformat(), "raw": "TAF UAAA ..."},
                peak_lifr_12h=0.42,
                peak_lifr_48h=0.42,
                forecast=points,
            )
            for code in ICAO_LIST
        },
    )


def test_api_endpoints_with_snapshot(tmp_path, snapshot):
    (tmp_path / "latest.json").write_text(json.dumps(snapshot))
    client = TestClient(api_main.app)
    assert client.get("/api/v1/health").json()["has_snapshot"] is True
    assert client.get("/api/v1/snapshot").json()["airports"]["UAAA"]["current_taf"]["raw"] == "TAF UAAA ..."
    assert len(client.get("/api/v1/airports").json()["airports"]) == 19
    assert client.get("/api/v1/airports/uaaa/forecast").json()["icao"] == "UAAA"
    assert client.get("/api/v1/airports/XXXX/forecast").status_code == 404


@pytest.mark.parametrize(
    "payload", [b"", b"\xff", b"{corrupt", b"null", b"[]", b'{"airports":{"UAAA":{}}}', b'{"x":NaN}']
)
def test_api_handles_empty_or_corrupt_json_gracefully(tmp_path, snapshot, payload):
    for file in ("latest", "scorecard", "holdout_metrics"):
        (tmp_path / f"{file}.json").write_bytes(payload)
    client = TestClient(api_main.app)
    assert client.get("/api/v1/health").status_code == 200
    assert client.get("/api/v1/health").json()["has_snapshot"] is False
    for suffix in ("snapshot", "airports", "airports/UAAA/forecast", "duel/scorecard", "backtest"):
        assert client.get("/api/v1/" + suffix).status_code == 503


def test_unknown_and_invalid_probabilities(tmp_path, snapshot):
    client = TestClient(api_main.app)
    for bad in (None, float("nan"), -0.01, 1.1, 0.8, "0.2"):
        snapshot["airports"]["UAAA"]["forecast"][0]["p_lifr"] = bad
        (tmp_path / "latest.json").write_text(json.dumps(snapshot))
        assert client.get("/api/v1/health").json()["status"] == "degraded"
        assert client.get("/api/v1/airports").status_code == 503
