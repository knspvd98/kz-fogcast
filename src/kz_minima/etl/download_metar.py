"""Download and parse raw IEM KZ__ASOS METAR/SPECI into:
1. metar_obs.parquet    — exact-timestamp observations (for anti-leakage backward as-of nowcast)
2. metar_hourly.parquet — hourly target labels using [hour, hour+1h) floor binning
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import io
import time
from pathlib import Path

import pandas as pd
import requests

from kz_minima.airports import ICAO_LIST
from kz_minima.etl.cache import write_parquet
from kz_minima.metar_parser import parse_metar
from kz_minima.timing import OBS_DELAY

IEM_URL = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py"


def download_half_year(
    year: int,
    half: int,
    stations: tuple[str, ...],
    cache_dir: Path,
) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_csv = cache_dir / f"iem_raw_{year}_H{half}.csv"
    today = dt.datetime.now(dt.timezone.utc).date()
    start_dt = dt.date(year, 1, 1) if half == 1 else dt.date(year, 7, 1)
    end_dt = dt.date(year, 6, 30) if half == 1 else dt.date(year, 12, 31)
    if start_dt > today:
        return out_csv
    end_dt = min(end_dt, today)
    # IEM day2 is exclusive: request end_dt + 1 day so Dec 31 / Jun 30 are included!
    query_end = end_dt + dt.timedelta(days=1)

    if out_csv.exists() and end_dt < today:
        # Check if cached file already covers end_dt; if not, re-fetch
        tail_txt = out_csv.read_text(encoding="utf-8")[-4000:]
        if end_dt.strftime("%Y-%m-%d") in tail_txt:
            return out_csv

    params = [
        *[("station", s) for s in stations],
        ("data", "metar"),
        ("year1", str(start_dt.year)),
        ("month1", str(start_dt.month)),
        ("day1", str(start_dt.day)),
        ("year2", str(query_end.year)),
        ("month2", str(query_end.month)),
        ("day2", str(query_end.day)),
        ("tz", "Etc/UTC"),
        ("format", "onlycomma"),
        ("missing", "M"),
        ("trace", "T"),
        ("direct", "no"),
        ("report_type", "3"),
        ("report_type", "4"),
    ]
    last_err: Exception | None = None
    for attempt in range(4):
        try:
            resp = requests.get(IEM_URL, params=params, timeout=(30, 180))
            if resp.ok and "station,valid,metar" in resp.text[:120]:
                tmp = out_csv.with_suffix(".tmp")
                tmp.write_text(resp.text, encoding="utf-8")
                tmp.replace(out_csv)
                return out_csv
            last_err = RuntimeError(f"HTTP {resp.status_code}")
        except requests.RequestException as exc:
            last_err = exc
        time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"Failed to download IEM METAR for {year} H{half}: {last_err}")


def parse_csv_to_obs_and_hourly(csv_paths: list[Path]) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for path in csv_paths:
        text = path.read_text(encoding="utf-8")
        reader = csv.DictReader(io.StringIO(text))
        for rec in reader:
            raw = (rec.get("metar") or "").strip()
            if not raw or raw == "M":
                continue
            p = parse_metar(raw)
            rows.append({
                "station": rec["station"],
                "obs_utc": rec["valid"],
                "speci_explicit": p.is_speci,
                "is_cavok": p.is_cavok,
                "vis_m": p.vis_m,
                "ceiling_ft": p.ceiling_ft,
                "temp_c": p.temp_c,
                "dewpoint_c": p.dewpoint_c,
                "wind_dir_deg": p.wind_dir_deg,
                "wind_speed_mps": p.wind_speed_mps,
                "qnh_hpa": p.qnh_hpa,
                "has_fg": p.has_fg,
                "has_fzfg": p.has_fzfg,
                "has_br": p.has_br,
                "has_fu": p.has_fu,
                "has_sn": p.has_sn,
                "has_fzra": p.has_fzra,
                "vis_lt_800": p.vis_lt_800,
                "vis_lt_1600": p.vis_lt_1600,
                "vis_lt_5000": p.vis_lt_5000,
                "ceil_lt_500": p.ceil_lt_500,
                "ceil_lt_1000": p.ceil_lt_1000,
                "cat_low": p.cat_low,
                "lifr": p.lifr,
                "ifr_or_worse": p.ifr_or_worse,
            })

    obs_df = pd.DataFrame(rows)
    if obs_df.empty:
        return obs_df, obs_df

    del rows
    obs_df["obs_utc"] = pd.to_datetime(obs_df["obs_utc"], utc=True)
    obs_df["valid_utc"] = obs_df["obs_utc"].dt.floor("h")
    # IEM lacks historical receipt timestamps. Apply the same minimum delay as live.
    obs_df["available_at_utc"] = obs_df["obs_utc"] + OBS_DELAY
    obs_df = obs_df.sort_values(["station", "obs_utc"]).drop_duplicates(["station", "obs_utc"], keep="last").reset_index(drop=True)

    # Hourly target table (worst operational condition within [HH:00, HH:59])
    hourly_df = obs_df.groupby(["station", "valid_utc"], as_index=False).agg(
        obs_count=("obs_utc", "count"),
        any_explicit_speci=("speci_explicit", "max"),
        vis_m_min=("vis_m", "min"),
        ceiling_ft_min=("ceiling_ft", "min"),
        vis_lt_800=("vis_lt_800", "max"),
        vis_lt_1600=("vis_lt_1600", "max"),
        vis_lt_5000=("vis_lt_5000", "max"),
        ceil_lt_500=("ceil_lt_500", "max"),
        ceil_lt_1000=("ceil_lt_1000", "max"),
        cat_low=("cat_low", "max"),
        lifr=("lifr", "max"),
        ifr_or_worse=("ifr_or_worse", "max"),
    )
    closed = hourly_df["valid_utc"] + pd.Timedelta(hours=1) <= obs_df["obs_utc"].max()
    return obs_df, hourly_df.loc[closed].reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download & parse IEM KZ__ASOS METARs")
    parser.add_argument("--start-year", type=int, default=2021)
    parser.add_argument("--end-year", type=int, default=dt.datetime.now(dt.timezone.utc).year)
    parser.add_argument("--out-obs", type=Path, default=Path("data/processed/metar_obs.parquet"))
    parser.add_argument("--out-hourly", type=Path, default=Path("data/processed/metar_hourly.parquet"))
    parser.add_argument("--cache-dir", type=Path, default=Path("data/raw/iem_metar"))
    args = parser.parse_args()

    csvs: list[Path] = []
    today = dt.datetime.now(dt.timezone.utc).date()
    for y in range(args.start_year, args.end_year + 1):
        for half in (1, 2):
            start_dt = dt.date(y, 1, 1) if half == 1 else dt.date(y, 7, 1)
            if start_dt <= today:
                print(f"[iem] ensuring {y} H{half}...")
                csvs.append(download_half_year(y, half, ICAO_LIST, args.cache_dir))

    obs_df, hourly_df = parse_csv_to_obs_and_hourly(csvs)
    if hourly_df.empty:
        raise ValueError("No complete METAR hours")
    args.out_obs.parent.mkdir(parents=True, exist_ok=True)
    write_parquet(obs_df, args.out_obs)
    write_parquet(hourly_df, args.out_hourly)
    print(f"Saved {len(obs_df):,} obs -> {args.out_obs} | {len(hourly_df):,} hourly targets -> {args.out_hourly}")


if __name__ == "__main__":
    main()
