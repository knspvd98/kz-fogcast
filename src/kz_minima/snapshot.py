"""Validate a full publication at creation and before serving it."""

import datetime as dt
import math
import re

from kz_minima.airports import ICAO_LIST


def _time(value):
    if not isinstance(value, str):
        raise ValueError("Missing timestamp")
    ts = dt.datetime.fromisoformat(value)
    if not ts.tzinfo:
        raise ValueError("Naive timestamp")
    return ts.astimezone(dt.timezone.utc)


def _num(v):
    return type(v) in (int, float) and math.isfinite(v)


def valid_snapshot(snap: dict | None) -> dict | None:
    try:
        if (
            not snap
            or snap["is_synthetic"] is not False
            or not isinstance(snap["airports"],dict)
            or set(snap["airports"]) != set(ICAO_LIST)
            or snap["model_mode"] not in ("lightgbm_v2_routed", "lightgbm_nowcast")
            or not re.fullmatch("[a-f0-9]{64}", snap["model_sha256"])
        ):
            return None
        gen, init, issue = map(
            _time, (snap["generated_at_utc"], snap["gfs_init_utc"], snap["model_issue_utc"])
        )
        if (
            init.hour % 6
            or init.minute
            or init.second
            or init.microsecond
            or issue != init + dt.timedelta(hours=5, minutes=15)
            or not issue <= gen < issue + dt.timedelta(hours=6)
            or gen > dt.datetime.now(dt.timezone.utc) + dt.timedelta(minutes=1)
        ):
            return None
        if snap["ifs_init_utc"] is not None and _time(snap["ifs_init_utc"]) > issue - dt.timedelta(hours=7):
            return None
        n = n_ifs = 0
        for code, a in snap["airports"].items():
            if (
                a["icao"] != code
                or not all(isinstance(a[k], str) and a[k] for k in ("name_ru", "name_en", "climate_zone"))
                or not all(
                    _num(a[k]) for k in ("lat", "lon", "elevation_m", "peak_lifr_12h", "peak_lifr_48h")
                )
                or not (-90 <= a["lat"] <= 90 and -180 <= a["lon"] <= 180)
            ):
                return None
            m = a["current_metar"]
            if a.get("model_obs_utc") is not None and _time(a["model_obs_utc"]) > issue:
                return None
            if m is not None and (
                any(
                    m[k] is not None and not _num(m[k])
                    for k in ("vis_m", "temp_c", "ceiling_ft", "wind_speed_mps")
                )
                or _time(m["report_time"]) > gen
                or not isinstance(m["raw"], str)
                or any(
                    m[k] is not None and type(m[k]) is not bool for k in ("lifr", "cat_low", "ifr_or_worse")
                )
            ):
                return None
            taf = a["current_taf"]
            if taf["raw"] is not None and (not isinstance(taf["raw"], str) or _time(taf["issue_time"]) > gen):
                return None
            points = a["forecast"]
            if not isinstance(points, list) or not points:
                return None
            expected = gen.replace(minute=0, second=0, microsecond=0)
            for pt in points:
                expected += dt.timedelta(hours=1)
                if (
                    _time(pt["valid_utc"]) != expected
                    or type(pt["lead_h"]) is not int
                    or pt["gfs_lead_h"] != (expected - init).total_seconds() / 3600
                    or pt["lead_h"] != math.ceil((expected - gen).total_seconds() / 3600)
                    or type(pt["uses_ifs"]) is not bool
                    or (pt["uses_ifs"] and not snap["ifs_init_utc"])
                    or any(
                        not _num(pt[k])
                        for k in ("p_cat_low", "p_lifr", "p_ifr", "ws_10m", "dew_dep", "inv_80m_2m")
                    )
                    or not 0 <= pt["p_cat_low"] <= pt["p_lifr"] <= pt["p_ifr"] <= 1
                    or any(
                        pt[k] is not None and type(pt[k]) is not bool
                        for k in ("taf_base_lifr", "taf_any_lifr")
                    )
                ):
                    return None
                n += 1
                n_ifs += int(pt["uses_ifs"])
            if (
                expected != init + dt.timedelta(hours=48)
                or a["peak_lifr_12h"] != max(pt["p_lifr"] for pt in points[:12])
                or a["peak_lifr_48h"] != max(pt["p_lifr"] for pt in points)
            ):
                return None
        if (
            n != snap["forecast_rows"]
            or n_ifs != snap["ifs_rows"]
            or (n_ifs > 0) != (snap["model_mode"] == "lightgbm_v2_routed")
        ):
            return None
        return snap
    except (KeyError, AttributeError, TypeError, ValueError, OverflowError):
        return None
