"""Unit tests for v2 ECMWF IFS ENS ensemble aggregation."""

import numpy as np
import pandas as pd
import xarray as xr

from kz_minima.etl.extract_ifs_ens import aggregate_ifs_members


def test_aggregate_ifs_members_handles_tcc_nan_outage():
    init = pd.date_range("2025-01-15", periods=1, freq="D")
    lead = pd.to_timedelta([3, 6], unit="h")
    ens = np.arange(51)
    stations = ["UAAA", "UACC"]

    shape = (1, 2, 51, 2)
    rng = np.random.default_rng(42)
    t2m = rng.normal(-5.0, 1.5, size=shape)
    td2m = t2m - rng.uniform(0.2, 2.0, size=shape)
    t925 = t2m + 3.0
    u10 = rng.normal(0.5, 0.8, size=shape)
    v10 = rng.normal(0.5, 0.8, size=shape)
    tcc = np.full(shape, np.nan)  # Simulate 2024-04..2025-11 TCC NaN outage

    ds = xr.Dataset(
        {
            "temperature_2m": (("init_time", "lead_time", "ensemble_member", "station"), t2m),
            "dew_point_temperature_2m": (("init_time", "lead_time", "ensemble_member", "station"), td2m),
            "temperature_925hpa": (("init_time", "lead_time", "ensemble_member", "station"), t925),
            "wind_u_10m": (("init_time", "lead_time", "ensemble_member", "station"), u10),
            "wind_v_10m": (("init_time", "lead_time", "ensemble_member", "station"), v10),
            "total_cloud_cover_atmosphere": (("init_time", "lead_time", "ensemble_member", "station"), tcc),
        },
        coords={"init_time": init, "lead_time": lead, "ensemble_member": ens, "station": stations},
    )

    df = aggregate_ifs_members(ds)
    assert len(df) == 4
    assert (df["ifs_prob_sat"] >= 0.0).all() and (df["ifs_prob_sat"] <= 1.0).all()
    assert (df["ifs_prob_fog_cond"] <= df["ifs_prob_sat"]).all()
    assert df["ifs_tcc_mean"].isna().all()
    assert df["ifs_t2m_std"].notna().all()


def test_cache_requires_complete_month_and_correct_fields(tmp_path):
    from kz_minima.airports import ICAO_LIST
    from kz_minima.etl.cache import cached_month, write_parquet

    path = tmp_path / "ifs.parquet"
    start = pd.Timestamp("2024-04-01")
    df = pd.DataFrame(
        {
            "station": ICAO_LIST,
            "init_time": start.tz_localize("UTC"),
            "lead_h": 3,
            "valid_utc": start.tz_localize("UTC") + pd.Timedelta(hours=3),
            "ifs_t2m_mean": 1.0,
        }
    )
    args = (path, start, start, 3, 3, ["ifs_t2m_mean"])
    path.write_bytes(b"truncated")
    assert not cached_month(*args)
    write_parquet(df, path)
    assert cached_month(*args)
    assert not cached_month(path, start, start + pd.Timedelta(days=1), 3, 3, ["ifs_t2m_mean"])
    assert not cached_month(path, start, start, 3, 3, ["wrong_column"])
    write_parquet(df.iloc[:-1], path)
    assert not cached_month(*args)
