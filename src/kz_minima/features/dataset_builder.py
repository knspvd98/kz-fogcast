"""Anti-leakage dataset builder with exact backward as-of METAR & unified IFS alignment."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from kz_minima.features.physics import IFS_ENS_FEATURE_COLS, compute_nwp_features
from kz_minima.timing import (
    GFS_PUBLICATION_DELAY,
    IFS_PUBLICATION_DELAY,
    ISSUE_OFFSET,
    OBS_DELAY,
)

TARGET_COLS: list[str] = [
    "cat_low",
    "lifr",
    "ifr_or_worse",
    "vis_lt_800",
    "vis_lt_1600",
    "vis_lt_5000",
    "ceil_lt_500",
    "ceil_lt_1000",
]


def attach_ifs_features(
    feat_df: pd.DataFrame,
    ifs_df: pd.DataFrame | None,
    ifs_delay: pd.Timedelta = IFS_PUBLICATION_DELAY,
) -> pd.DataFrame:
    """Shared offline/live IFS ENS alignment onto hourly GFS valid_utc grid.

    1. For each (station, issue_time), selects a SINGLE causal IFS init_time
       (max init_time <= issue_time - 7h) so columns from different cycles never mix.
    2. Joins onto hourly valid_utc via merge_asof(tolerance=2h, direction="nearest").
    """
    if ifs_df is None or ifs_df.empty:
        return feat_df

    ifs = ifs_df.copy()
    ifs["init_time"] = pd.to_datetime(ifs["init_time"], utc=True).astype("datetime64[ns, UTC]")
    ifs["valid_utc"] = pd.to_datetime(ifs["valid_utc"], utc=True).astype("datetime64[ns, UTC]")
    ifs_cols = [c for c in IFS_ENS_FEATURE_COLS if c in ifs.columns]

    out = feat_df.copy()
    out["issue_time"] = pd.to_datetime(out["issue_time"], utc=True).astype("datetime64[ns, UTC]")
    out["valid_utc"] = pd.to_datetime(out["valid_utc"], utc=True).astype("datetime64[ns, UTC]")

    # Map each unique (station, issue_time) to its latest single causal ifs_init_time
    ifs_inits = ifs[["station", "init_time"]].drop_duplicates().sort_values("init_time")
    issues = out[["station", "issue_time"]].drop_duplicates().copy()
    issues["cutoff_ifs"] = issues["issue_time"] - ifs_delay
    issues = issues.sort_values("cutoff_ifs")

    issue_to_ifs = pd.merge_asof(
        issues,
        ifs_inits.rename(columns={"init_time": "ifs_init_time"}),
        left_on="cutoff_ifs",
        right_on="ifs_init_time",
        by="station",
        direction="backward",
    )[["station", "issue_time", "ifs_init_time"]]

    out = out.merge(issue_to_ifs, on=["station", "issue_time"], how="left")

    # Join by (station, ifs_init_time) and nearest valid_utc within 2h
    out = out.sort_values("valid_utc").reset_index(drop=True)
    ifs_renamed = ifs.rename(columns={"init_time": "ifs_init_time"})
    ifs_sorted = ifs_renamed[["station", "ifs_init_time", "valid_utc", *ifs_cols]].sort_values("valid_utc")

    has_ifs_mask = out["ifs_init_time"].notna()
    with_ifs = pd.merge_asof(
        out.loc[has_ifs_mask],
        ifs_sorted,
        on="valid_utc",
        by=["station", "ifs_init_time"],
        tolerance=pd.Timedelta(hours=2),
        direction="nearest",
    )
    without_ifs = out.loc[~has_ifs_mask].copy()
    for c in ifs_cols:
        without_ifs[c] = np.nan

    combined = pd.concat([with_ifs, without_ifs], ignore_index=True)
    return combined.sort_values(["station", "issue_time", "valid_utc"]).reset_index(drop=True)


def attach_obs_features_backward(
    feat_df: pd.DataFrame,
    obs_df: pd.DataFrame,
) -> pd.DataFrame:
    """Attach latest METAR/SPECI strictly observed at obs_utc <= issue_time."""
    if obs_df.empty:
        obs_df = pd.DataFrame(
            columns=[
                "station",
                "obs_utc",
                "temp_c",
                "dewpoint_c",
                "vis_m",
                "ceiling_ft",
                "wind_speed_mps",
                "lifr",
                "ifr_or_worse",
                "has_fg",
                "has_fzfg",
                "has_br",
                "has_fu",
            ]
        )
    m = obs_df.copy()
    m["station"] = m["station"].astype(feat_df.station.dtype)
    if "cat_low" not in m:
        m["cat_low"] = np.nan
    m["obs_utc"] = pd.to_datetime(m["obs_utc"], utc=True).astype("datetime64[ns, UTC]")
    m["obs_dew_dep"] = m["temp_c"] - m["dewpoint_c"]
    earliest = m["obs_utc"] + OBS_DELAY
    receipt = pd.to_datetime(m.get("available_at_utc", earliest), utc=True)
    m["available_at_utc"] = receipt.where(receipt > earliest, earliest).astype("datetime64[ns, UTC]")
    m = m.sort_values(["available_at_utc", "obs_utc"]).reset_index(drop=True)
    # Late arrivals cannot displace more recent observations already available.
    m = m[m.obs_utc.eq(m.groupby("station").obs_utc.cummax())]

    obs_rename = {
        "vis_m": "obs_vis_m",
        "ceiling_ft": "obs_ceiling_ft",
        "wind_speed_mps": "obs_ws_mps",
        "cat_low": "obs_cat_low",
        "lifr": "obs_lifr",
        "ifr_or_worse": "obs_ifr",
        "has_fg": "obs_has_fg",
        "has_fzfg": "obs_has_fzfg",
        "has_br": "obs_has_br",
        "has_fu": "obs_has_fu",
    }
    obs_cols = [
        "obs_cat_low",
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
    ]
    m_sub = m.rename(columns=obs_rename)[["station", "obs_utc", "available_at_utc", *obs_cols]]

    # Compute unique (station, issue_time) snapshot via strict backward asof (obs_utc <= issue_time)
    feat_df = feat_df.copy()
    feat_df["issue_time"] = pd.to_datetime(feat_df["issue_time"], utc=True).astype("datetime64[ns, UTC]")
    issues = (
        feat_df[["station", "issue_time"]].drop_duplicates().sort_values("issue_time").reset_index(drop=True)
    )
    cur_obs = pd.merge_asof(
        issues,
        m_sub,
        left_on="issue_time",
        right_on="available_at_utc",
        by="station",
        direction="backward",
        tolerance=pd.Timedelta(hours=2),
    )

    stale = cur_obs.obs_utc < cur_obs.issue_time - pd.Timedelta(hours=2)
    for c in obs_cols:
        cur_obs[c] = pd.to_numeric(cur_obs[c], errors="coerce").astype("float32")
    cur_obs.loc[stale, obs_cols] = np.nan
    cur_obs.loc[stale, ["obs_utc", "available_at_utc"]] = pd.NaT

    # Compute 3h visibility trend identically to live: vis(<=issue_time) - vis(<=issue_time - 3h)
    issues_3h = issues.copy()
    issues_3h["issue_3h"] = issues_3h["issue_time"] - pd.Timedelta(hours=3)
    issues_3h = issues_3h.sort_values("issue_3h")
    prev_obs = pd.merge_asof(
        issues_3h,
        m_sub[["station", "obs_utc", "available_at_utc", "obs_vis_m"]].rename(
            columns={"obs_vis_m": "prev_vis_m"}
        ),
        left_on="issue_3h",
        right_on="available_at_utc",
        by="station",
        direction="backward",
        tolerance=pd.Timedelta(hours=2),
    )
    stale = prev_obs.obs_utc < prev_obs.issue_3h - pd.Timedelta(hours=2)
    prev_obs.loc[stale, "prev_vis_m"] = np.nan
    prev_obs.loc[stale, ["obs_utc", "available_at_utc"]] = pd.NaT
    prev_obs = prev_obs.drop(columns="issue_3h").rename(
        columns={"obs_utc": "prev_obs_utc", "available_at_utc": "prev_available_at_utc"}
    )

    cur_obs = cur_obs.merge(prev_obs, on=["station", "issue_time"], how="left")
    cur_obs["obs_vis_trend_3h"] = np.where(
        cur_obs["obs_vis_m"].notna() & cur_obs["prev_vis_m"].notna(),
        cur_obs["obs_vis_m"] - cur_obs["prev_vis_m"],
        np.nan,
    )
    cur_obs = cur_obs.drop(columns=["prev_vis_m"])

    merged = feat_df.merge(cur_obs, on=["station", "issue_time"], how="left")
    for col in (*obs_cols, "obs_vis_trend_3h"):
        merged[col] = pd.to_numeric(merged[col], errors="coerce").astype("float32")
    return merged


def forecast_grid(gfs_df: pd.DataFrame) -> pd.DataFrame:
    """Compute rolling features before truncating to future hours."""
    feat_df = compute_nwp_features(gfs_df)
    feat_df["init_time"] = pd.to_datetime(feat_df["init_time"], utc=True).astype("datetime64[ns, UTC]")
    feat_df["valid_utc"] = pd.to_datetime(feat_df["valid_utc"], utc=True).astype("datetime64[ns, UTC]")
    feat_df["issue_time"] = (feat_df["init_time"] + ISSUE_OFFSET).astype("datetime64[ns, UTC]")
    feat_df["horizon_from_issue_h"] = (
        (feat_df["valid_utc"] - feat_df["issue_time"]).dt.total_seconds() / 3600.0
    ).astype("float32")

    return feat_df[feat_df["horizon_from_issue_h"] > 0].copy()


def build_training_dataset(
    gfs_df: pd.DataFrame,
    metar_hourly_df: pd.DataFrame,
    metar_obs_df: pd.DataFrame | None = None,
    ifs_df: pd.DataFrame | None = None,
    issue_delay: pd.Timedelta = GFS_PUBLICATION_DELAY,
) -> pd.DataFrame:
    """Construct operational training table with strict issue_time causality."""
    if metar_obs_df is None or metar_obs_df.empty:
        raise ValueError("Exact METAR observations required. Hourly targets cannot be used as observations.")
    feat_df = forecast_grid(gfs_df)
    if (feat_df["init_time"] > feat_df["issue_time"] - issue_delay).any():
        raise ValueError("GFS issue before publication")
    merged = attach_obs_features_backward(feat_df, metar_obs_df)
    merged = attach_ifs_features(merged, ifs_df)

    # Join future ground-truth targets at valid_utc
    mh = metar_hourly_df.copy()
    mh["valid_utc"] = pd.to_datetime(mh["valid_utc"], utc=True).astype("datetime64[ns, UTC]")
    targets = mh[["station", "valid_utc", *TARGET_COLS]].copy()
    merged = merged.merge(targets, on=["station", "valid_utc"], how="inner", validate="many_to_one")

    merged = merged[merged[TARGET_COLS[:3]].notna().all(axis=1)].reset_index(drop=True)
    for col in TARGET_COLS:
        merged[col] = merged[col].astype("float32")
    return merged


def main() -> None:
    parser = argparse.ArgumentParser(description="Build anti-leakage ML dataset")
    parser.add_argument("--gfs", type=Path, default=Path("data/processed/gfs_kz.parquet"))
    parser.add_argument("--metar-hourly", type=Path, default=Path("data/processed/metar_hourly.parquet"))
    parser.add_argument("--metar-obs", type=Path, default=Path("data/processed/metar_obs.parquet"))
    parser.add_argument("--ifs", type=Path, default=Path("data/processed/ifs_ens_kz.parquet"))
    parser.add_argument("--out", type=Path, default=Path("data/processed/train_dataset.parquet"))
    args = parser.parse_args()

    import pyarrow as pa
    import pyarrow.parquet as pq

    from kz_minima.airports import ICAO_LIST

    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(".tmp")
    total = 0
    writer = None
    try:
        for st in ICAO_LIST:

            def read(path, station=st):
                return pd.read_parquet(path, filters=[("station", "=", station)])

            ds = build_training_dataset(
                read(args.gfs), read(args.metar_hourly), read(args.metar_obs), read(args.ifs)
            )
            if ds.empty:
                raise ValueError(f"No labels for {st}")
            ds = ds.drop(
                columns=[
                    "ingested_forecast_length",
                    "expected_forecast_length",
                    "valid_time",
                    "spatial_ref",
                    "ifs_inv925_p10",
                    "ifs_inv925_p90",
                ],
                errors="ignore",
            )
            table = pa.Table.from_pandas(ds, preserve_index=False)
            if writer is None:
                writer = pq.ParquetWriter(tmp, table.schema, compression="zstd")
            writer.write_table(table)
            total += len(ds)
            print(f"{st}: {len(ds):,} rows", flush=True)
    finally:
        if writer is not None:
            writer.close()
    tmp.replace(args.out)
    print(f"Built training dataset: {total:,} rows -> {args.out}")


if __name__ == "__main__":
    main()
