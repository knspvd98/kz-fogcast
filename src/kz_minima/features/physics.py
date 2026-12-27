"""Shared physical and time-series features for hourly GFS cycles."""

from __future__ import annotations

import numpy as np
import pandas as pd

from kz_minima.airports import AIRPORTS_BY_ICAO, ICAO_LIST

_ZONE_MAP = {"basin": 0, "steppe": 1, "caspian": 2, "south": 3}
_STATION_MAP = {icao: i for i, icao in enumerate(ICAO_LIST)}


def magnus_dewpoint_c(temp_c: np.ndarray, rh_pct: np.ndarray) -> np.ndarray:
    """Compute dew point (deg C) from T (deg C) and RH (%) via Magnus-Tetens."""
    rh = np.clip(rh_pct, 1.0, 100.0)
    a, b = 17.625, 243.04
    gamma = np.log(rh / 100.0) + (a * temp_c) / (b + temp_c)
    return (b * gamma) / (a - gamma)


def solar_elevation_deg(lat_deg: np.ndarray, lon_deg: np.ndarray, valid_utc: pd.Series) -> np.ndarray:
    """Vectorized solar elevation angle (degrees) for UTC timestamps."""
    dt_utc = pd.to_datetime(valid_utc, utc=True)
    doy = dt_utc.dt.day_of_year.to_numpy(dtype=float)
    frac_hour = dt_utc.dt.hour.to_numpy(dtype=float) + dt_utc.dt.minute.to_numpy(dtype=float) / 60.0
    decl_rad = np.deg2rad(23.44) * np.sin(2.0 * np.pi * (doy - 81.0) / 365.25)
    solar_time_h = (frac_hour + lon_deg / 15.0) % 24.0
    ha_rad = np.deg2rad(15.0 * (solar_time_h - 12.0))
    lat_rad = np.deg2rad(lat_deg)
    sin_el = np.sin(lat_rad) * np.sin(decl_rad) + np.cos(lat_rad) * np.cos(decl_rad) * np.cos(ha_rad)
    return np.rad2deg(np.arcsin(np.clip(sin_el, -1.0, 1.0)))


def compute_nwp_features(gfs_df: pd.DataFrame) -> pd.DataFrame:
    """Compute physical, inversion, stagnation, and astronomical features on GFS rows.

    Expects columns: station, init_time, lead_h, valid_utc, and GFS_VARS.
    """
    from kz_minima.timing import MAX_GFS_LEAD

    df = (
        gfs_df.loc[gfs_df["lead_h"].between(1, MAX_GFS_LEAD)]
        .sort_values(["station", "init_time", "lead_h"])
        .reset_index(drop=True)
    )
    # Missing hours would make shift(6) and rolling(12) measure rows instead of hours.
    keys = ["station", "init_time"]
    required = [
        "temperature_2m",
        "temperature_80m",
        "relative_humidity_2m",
        "pressure_surface",
        "pressure_reduced_to_mean_sea_level",
        "total_cloud_cover_atmosphere",
        "precipitable_water_atmosphere",
        "downward_short_wave_radiation_flux_surface",
        "downward_long_wave_radiation_flux_surface",
        "categorical_freezing_rain_surface",
        "categorical_snow_surface",
        "precipitation_surface",
        *[f"wind_{axis}_{height}m" for axis in ("u", "v") for height in (10, 80, 100)],
    ]
    valid = np.isfinite(df[required]).all(axis=1) & df.lead_h.eq(df.groupby(keys).cumcount() + 1)
    valid &= pd.to_datetime(df.valid_utc, utc=True).eq(
        pd.to_datetime(df.init_time, utc=True) + pd.to_timedelta(df.lead_h, unit="h")
    )
    df = df.loc[valid.groupby([df.station, df.init_time]).transform("all")].reset_index(drop=True)
    if df.empty:
        raise ValueError("No usable GFS cycles")
    df.loc[df.geopotential_height_cloud_ceiling > 19000, "geopotential_height_cloud_ceiling"] = np.nan

    # Static airport metadata
    lat = df["station"].map(lambda s: AIRPORTS_BY_ICAO[s].lat).to_numpy(dtype=np.float32)
    lon = df["station"].map(lambda s: AIRPORTS_BY_ICAO[s].lon).to_numpy(dtype=np.float32)
    elev = df["station"].map(lambda s: AIRPORTS_BY_ICAO[s].elevation_m).to_numpy(dtype=np.float32)
    df["station_idx"] = df["station"].map(_STATION_MAP).astype("int16")
    df["climate_zone_idx"] = (
        df["station"].map(lambda s: _ZONE_MAP[AIRPORTS_BY_ICAO[s].climate_zone]).astype("int8")
    )
    df["elevation_m"] = elev

    # Temperature, humidity, dew point depression (handles both C and K if needed)
    t2m = df["temperature_2m"].to_numpy(dtype=np.float32)
    t80m = df["temperature_80m"].to_numpy(dtype=np.float32)
    if np.nanmedian(t2m) > 150.0:
        t2m = t2m - 273.15
        t80m = t80m - 273.15
        df["temperature_2m"] = t2m
        df["temperature_80m"] = t80m

    rh2m = df["relative_humidity_2m"].to_numpy(dtype=np.float32)
    td2m = magnus_dewpoint_c(t2m, rh2m)
    df["dew_point_2m"] = td2m
    df["dew_point_dep"] = t2m - td2m
    df["fzfg_proxy"] = ((t2m <= 0.5) & (rh2m >= 88.0)).astype("float32")

    # Inversion & wind
    inv = t80m - t2m
    df["inv_80m_2m"] = inv
    df["pos_inv_80m_2m"] = np.maximum(0.0, inv)

    u10, v10 = df["wind_u_10m"].to_numpy(dtype=np.float32), df["wind_v_10m"].to_numpy(dtype=np.float32)
    u80, v80 = df["wind_u_80m"].to_numpy(dtype=np.float32), df["wind_v_80m"].to_numpy(dtype=np.float32)
    u100, v100 = df["wind_u_100m"].to_numpy(dtype=np.float32), df["wind_v_100m"].to_numpy(dtype=np.float32)

    df["ws_10m"] = np.hypot(u10, v10)
    df["ws_80m"] = np.hypot(u80, v80)
    df["ws_100m"] = np.hypot(u100, v100)
    df["wind_shear_80_10"] = df["ws_80m"] - df["ws_10m"]
    df["wdir_10m_sin"] = np.where(df["ws_10m"] > 0.1, -u10 / np.maximum(df["ws_10m"], 0.1), 0.0)
    df["wdir_10m_cos"] = np.where(df["ws_10m"] > 0.1, -v10 / np.maximum(df["ws_10m"], 0.1), 0.0)
    df["wdir_80m_sin"] = np.where(df["ws_80m"] > 0.1, -u80 / np.maximum(df["ws_80m"], 0.1), 0.0)
    df["wdir_80m_cos"] = np.where(df["ws_80m"] > 0.1, -v80 / np.maximum(df["ws_80m"], 0.1), 0.0)

    # Ventilation & cloud ceiling
    df["ventilation_index"] = df["ws_80m"] * np.maximum(0.5, 5.0 - df["pos_inv_80m_2m"])
    ceil = df["geopotential_height_cloud_ceiling"].to_numpy(dtype=np.float32)
    df["gfs_ceiling_agl_m"] = np.where(np.isfinite(ceil), np.maximum(0.0, ceil - elev), np.nan)
    df["gfs_has_ceiling"] = np.isfinite(ceil).astype("float32")

    # Cumulative stagnation & tendency per (station, init_time)
    grp = df.groupby(["station", "init_time"], sort=False)
    for height, limit in ((10, 2.0), (80, 3.0)):
        calm = df[f"ws_{height}m"].to_numpy() < limit
        idx = np.arange(len(df))
        reset = (~calm) | (df["lead_h"].to_numpy() == 1)
        start = np.maximum.accumulate(np.where(reset, idx, 0))
        df[f"calm_{height}m_streak_h"] = (idx - start + calm[start]).astype("float32")
    integral = grp["pos_inv_80m_2m"].cumsum()
    for hours in (12, 24):
        prior = integral.groupby([df.station, df.init_time]).shift(hours, fill_value=0)
        df[f"inv_integral_{hours}h"] = (integral - prior).astype("float32")
    df["dp_6h"] = grp["pressure_reduced_to_mean_sea_level"].diff(6).fillna(0.0)
    df["dp_12h"] = grp["pressure_reduced_to_mean_sea_level"].diff(12).fillna(0.0)

    # Solar elevation & cyclic calendar
    sol = solar_elevation_deg(lat, lon, df["valid_utc"]).astype(np.float32)
    df["solar_elevation_deg"] = sol
    df["is_dawn_window"] = ((sol >= -6.0) & (sol <= 10.0)).astype("float32")
    df["clear_night_score"] = (
        1.0 - np.clip(df["total_cloud_cover_atmosphere"].fillna(50.0) / 100.0, 0.0, 1.0)
    ) * (sol < 0.0).astype(np.float32)

    dt_utc = pd.to_datetime(df["valid_utc"], utc=True)
    doy = dt_utc.dt.day_of_year.to_numpy(dtype=np.float32)
    hr = dt_utc.dt.hour.to_numpy(dtype=np.float32)
    df["doy_sin"] = np.sin(2.0 * np.pi * doy / 365.25)
    df["doy_cos"] = np.cos(2.0 * np.pi * doy / 365.25)
    df["hour_sin"] = np.sin(2.0 * np.pi * hr / 24.0)
    df["hour_cos"] = np.cos(2.0 * np.pi * hr / 24.0)

    return df


NWP_FEATURE_COLS: list[str] = [
    "station_idx",
    "climate_zone_idx",
    "elevation_m",
    "lead_h",
    "temperature_2m",
    "temperature_80m",
    "relative_humidity_2m",
    "dew_point_2m",
    "dew_point_dep",
    "fzfg_proxy",
    "inv_80m_2m",
    "pos_inv_80m_2m",
    "ws_10m",
    "ws_80m",
    "ws_100m",
    "wind_shear_80_10",
    "wdir_10m_sin",
    "wdir_10m_cos",
    "wdir_80m_sin",
    "wdir_80m_cos",
    "ventilation_index",
    "gfs_ceiling_agl_m",
    "gfs_has_ceiling",
    "total_cloud_cover_atmosphere",
    "downward_short_wave_radiation_flux_surface",
    "downward_long_wave_radiation_flux_surface",
    "categorical_freezing_rain_surface",
    "categorical_snow_surface",
    "precipitation_surface",
    "precipitable_water_atmosphere",
    "pressure_surface",
    "pressure_reduced_to_mean_sea_level",
    "calm_10m_streak_h",
    "calm_80m_streak_h",
    "inv_integral_12h",
    "inv_integral_24h",
    "dp_6h",
    "dp_12h",
    "solar_elevation_deg",
    "is_dawn_window",
    "clear_night_score",
    "doy_sin",
    "doy_cos",
    "hour_sin",
    "hour_cos",
]

NOWCAST_OBS_COLS: list[str] = [
    "obs_vis_m",
    "obs_ceiling_ft",
    "obs_dew_dep",
    "obs_ws_mps",
    "obs_lifr",
    "obs_ifr",
    "obs_has_fg",
    "obs_has_fzfg",
    "obs_has_br",
    "obs_has_fu",
    "obs_vis_trend_3h",
]

IFS_ENS_FEATURE_COLS: list[str] = [
    "ifs_t2m_mean",
    "ifs_t2m_std",
    "ifs_t2m_p10",
    "ifs_t2m_p90",
    "ifs_dew_dep_mean",
    "ifs_dew_dep_std",
    "ifs_dew_dep_p10",
    "ifs_dew_dep_p90",
    "ifs_ws10m_mean",
    "ifs_ws10m_std",
    "ifs_ws10m_p10",
    "ifs_ws10m_p90",
    "ifs_inv925_mean",
    "ifs_inv925_std",
    "ifs_tcc_mean",
    "ifs_tcc_std",
    "ifs_prob_sat",
    "ifs_prob_calm",
    "ifs_prob_fog_cond",
]


def ifs_available(df: pd.DataFrame) -> np.ndarray:
    """Only cloud cover is optional due to the documented archive outage."""
    core = [c for c in IFS_ENS_FEATURE_COLS if not c.startswith("ifs_tcc_")]
    return np.isfinite(df.reindex(columns=core).to_numpy(dtype=float)).all(axis=1)
