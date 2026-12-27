"""Tests guaranteeing zero temporal leakage in obs & IFS alignment."""

import numpy as np
import pandas as pd

from kz_minima.features.dataset_builder import (
    GFS_PUBLICATION_DELAY,
    attach_ifs_features,
    build_training_dataset,
)


def _make_gfs(init: pd.Timestamp, station: str = "UATT") -> pd.DataFrame:
    rows = []
    for lh in range(1, 30):
        rows.append(
            {
                "station": station,
                "init_time": init,
                "lead_h": int(lh),
                "valid_utc": init + pd.Timedelta(hours=int(lh)),
                "temperature_2m": -5.0,
                "temperature_80m": 0.0,
                "relative_humidity_2m": 92.0,
                "geopotential_height_cloud_ceiling": np.nan,
                "total_cloud_cover_atmosphere": 10.0,
                "wind_u_10m": 0.5,
                "wind_v_10m": 0.5,
                "wind_u_80m": 1.0,
                "wind_v_80m": 1.0,
                "wind_u_100m": 1.2,
                "wind_v_100m": 1.2,
                "pressure_surface": 94000.0,
                "pressure_reduced_to_mean_sea_level": 102500.0,
                "downward_short_wave_radiation_flux_surface": 0.0,
                "downward_long_wave_radiation_flux_surface": 220.0,
                "categorical_freezing_rain_surface": 0.0,
                "categorical_snow_surface": 0.0,
                "precipitation_surface": 0.0,
                "precipitable_water_atmosphere": 5.0,
            }
        )
    return pd.DataFrame(rows)


def test_uatt_1726z_speci_never_leaks_into_1700z_issue():
    # Regression test for P0-1 (UATT 2026-12-25: 17:00Z=10000m, 17:26Z=600m FZFG)
    init = pd.Timestamp("2026-12-25T12:00:00Z")  # issue_time = 17:00Z
    gfs = _make_gfs(init, station="UATT")

    obs = pd.DataFrame(
        [
            {
                "station": "UATT",
                "obs_utc": pd.Timestamp("2026-12-25T17:00:00Z"),
                "vis_m": 10000,
                "ceiling_ft": 500,
                "temp_c": -6.0,
                "dewpoint_c": -7.0,
                "wind_speed_mps": 2.0,
                "has_fg": False,
                "has_fzfg": False,
                "has_br": False,
                "has_fu": False,
                "cat_low": False,
                "lifr": False,
                "ifr_or_worse": False,
            },
            {
                "station": "UATT",
                "obs_utc": pd.Timestamp("2026-12-25T17:26:00Z"),
                "vis_m": 600,
                "ceiling_ft": 300,
                "temp_c": -6.0,
                "dewpoint_c": -6.0,
                "wind_speed_mps": 1.0,
                "has_fg": False,
                "has_fzfg": True,
                "has_br": False,
                "has_fu": False,
                "cat_low": True,
                "lifr": True,
                "ifr_or_worse": True,
            },
        ]
    )
    hourly = pd.DataFrame(
        [
            {
                "station": "UATT",
                "valid_utc": init + pd.Timedelta(hours=h),
                "cat_low": h == 5,
                "lifr": h == 5,
                "ifr_or_worse": h == 5,
                "vis_lt_800": h == 5,
                "vis_lt_1600": h == 5,
                "vis_lt_5000": h == 5,
                "ceil_lt_500": h == 5,
                "ceil_lt_1000": True,
            }
            for h in range(6, 28)
        ]
    )

    ds = build_training_dataset(gfs, hourly, metar_obs_df=obs)
    assert not ds.empty
    assert (ds["init_time"] <= ds["issue_time"] - GFS_PUBLICATION_DELAY).all()
    assert (ds["valid_utc"] > ds["issue_time"]).all()
    # Must see 17:00Z obs (10000m, lifr=0, fzfg=0), NEVER 17:26Z (600m, fzfg=1)
    assert (ds["obs_vis_m"] == 10000).all()
    assert (ds["obs_lifr"] == 0).all()
    assert (ds["obs_has_fzfg"] == 0).all()


def test_attach_ifs_features_single_cycle_no_mixing():
    feat_df = pd.DataFrame(
        [
            {
                "station": "UAAA",
                "issue_time": pd.Timestamp("2024-04-01T11:00:00Z"),
                "valid_utc": pd.Timestamp("2024-04-01T13:00:00Z"),
            }
        ]
    )
    ifs_df = pd.DataFrame(
        [
            {
                "station": "UAAA",
                "init_time": pd.Timestamp("2024-03-31T00:00:00Z"),
                "valid_utc": pd.Timestamp("2024-04-01T12:00:00Z"),
                "ifs_t2m_mean": 5.0,
                "ifs_tcc_mean": 80.0,
            },
            {
                "station": "UAAA",
                "init_time": pd.Timestamp("2024-04-01T00:00:00Z"),
                "valid_utc": pd.Timestamp("2024-04-01T12:00:00Z"),
                "ifs_t2m_mean": 10.0,
                "ifs_tcc_mean": np.nan,  # 2024-04 outage
            },
        ]
    )
    res = attach_ifs_features(feat_df, ifs_df)
    assert float(res.loc[0, "ifs_t2m_mean"]) == 10.0
    # Must NOT fall back to 2024-03-31 TCC when 2024-04-01 cycle is selected
    assert np.isnan(res.loc[0, "ifs_tcc_mean"])


def test_delayed_receipts_and_stale_reports():
    from kz_minima.features.dataset_builder import attach_obs_features_backward

    issue = pd.Timestamp("2026-12-25T17:15Z")
    obs = pd.DataFrame(
        [
            dict(
                station="UATT",
                obs_utc=issue - pd.Timedelta(minutes=ago),
                available_at_utc=issue - pd.Timedelta(minutes=received),
                vis_m=vis,
                temp_c=0,
                dewpoint_c=0,
                ceiling_ft=np.nan,
                wind_speed_mps=1,
                has_fg=False,
                has_fzfg=False,
                has_br=False,
                has_fu=False,
                lifr=False,
                ifr_or_worse=False,
            )
            for ago, received, vis in [
                (195, 180, 9000),
                (60, 38, 8000),
                (120, 12, 6000),
                (15, -2, 2000),
                (5, 2, 3000),
            ]
        ]
    )
    df = pd.DataFrame(
        dict(station=["UATT", "UATT", "UAAA"], issue_time=[issue, issue + pd.Timedelta("4h"), issue])
    )
    attached = attach_obs_features_backward(df, obs)
    assert attached.obs_vis_m.iloc[0] == 8000
    assert attached.obs_vis_trend_3h.iloc[0] == -1000
    assert attached.obs_vis_m.iloc[1:].isna().all()
    assert attach_obs_features_backward(df, pd.DataFrame()).obs_utc.isna().all()


def test_grid_and_missing_ifs_fields():
    from kz_minima.features.dataset_builder import forecast_grid
    from kz_minima.features.physics import IFS_ENS_FEATURE_COLS, ifs_available

    raw = _make_gfs(pd.Timestamp("2025-03-01T00:00Z"))
    feat = forecast_grid(raw)
    assert feat.iloc[0].horizon_from_issue_h == 0.75
    assert feat.iloc[0].calm_10m_streak_h == 6
    assert feat.iloc[0].issue_time == pd.Timestamp("2025-03-01T05:15Z")
    frame = pd.DataFrame([{k: 1.0 for k in IFS_ENS_FEATURE_COLS}])
    frame["ifs_tcc_mean"] = np.nan
    assert ifs_available(frame).all()
    assert not ifs_available(frame.drop(columns="ifs_ws10m_mean")).any()
