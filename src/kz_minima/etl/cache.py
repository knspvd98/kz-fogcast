"""Validation of monthly station/initialization/lead grids."""

from pathlib import Path

import pandas as pd

from kz_minima.airports import ICAO_LIST


def complete_grid(frame, start, end, max_lead, step, columns):
    if not {"station", "init_time", "lead_h", "valid_utc", *columns}.issubset(frame):
        return False
    cycles = pd.date_range(start, end, freq="6h" if step == 1 else "24h", tz="UTC")
    leads = range(step, max_lead + 1, step)
    keys = ["station", "init_time", "lead_h"]
    return (
        len(frame) == len(ICAO_LIST) * len(leads) * len(cycles) > 0
        and frame.station.isin(ICAO_LIST).all()
        and frame.init_time.isin(cycles).all()
        and frame.lead_h.isin(leads).all()
        and not frame.duplicated(keys).any()
        and frame.valid_utc.eq(frame.init_time + pd.to_timedelta(frame.lead_h, unit="h")).all()
    )


def cached_month(path: Path, *args):
    if not path.is_file():
        return False
    try:
        return complete_grid(pd.read_parquet(path), *args)
    except (OSError, TypeError, ValueError, OverflowError):
        return False


def write_parquet(df, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    df.to_parquet(tmp, index=False)
    tmp.replace(path)
