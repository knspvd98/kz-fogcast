"""Metric raw METAR/SPECI parser for Kazakhstan aerodromes.

Parses raw METAR strings directly in meters and feet to avoid IEM's
statute-mile rounding artifacts (e.g. 1600m -> 0.994 SM) and IEM's
`CAVOK -> M` sky-condition omission.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_WIND_RE = re.compile(r"^(?:VRB|///|\d{3})(\d{2,3}|//)(?:G(\d{2,3}))?(MPS|KT)$")
_WIND_VAR_RE = re.compile(r"^\d{3}V\d{3}$")
_VIS_M_RE = re.compile(r"^(\d{4})(?:[NSWE]{1,2})?$")
_RVR_RE = re.compile(r"^R\d{2}[LRC]?/")
_CLOUD_RE = re.compile(r"^(FEW|SCT|BKN|OVC|VV)(\d{3}|///)(?:CB|TCU|///)?$")
_TEMP_DEW_RE = re.compile(r"^(M?\d{2})/(M?\d{2}|//)$")
_QNH_RE = re.compile(r"^Q(\d{4})$")

_CLEAR_SKY_TOKENS = {"CAVOK", "NSC", "SKC", "CLR", "NCD"}
_CEILING_COVERS = {"BKN", "OVC", "VV"}
_TREND_MARKERS = {"TEMPO", "BECMG", "NOSIG", "RMK"}

_WX_TOKENS = (
    "FZFG",
    "FG",
    "BR",
    "FU",
    "HZ",
    "BLSN",
    "DRSN",
    "FZRA",
    "FZDZ",
    "SN",
    "SHSN",
    "RA",
    "TS",
)


@dataclass(frozen=True)
class ParsedMetar:
    raw: str
    is_speci: bool
    is_cavok: bool
    vis_m: int | None
    ceiling_ft: int | None
    temp_c: float | None
    dewpoint_c: float | None
    wind_dir_deg: int | None
    wind_speed_mps: float | None
    wind_gust_mps: float | None
    qnh_hpa: int | None
    wx_codes: tuple[str, ...]
    has_fg: bool
    has_fzfg: bool
    has_br: bool
    has_fu: bool
    has_sn: bool
    has_fzra: bool
    # Operational metric targets
    vis_lt_800: bool | None
    vis_lt_1600: bool | None
    vis_lt_5000: bool | None
    ceil_lt_500: bool | None
    ceil_lt_1000: bool | None
    cat_low: bool | None       # vis < 800m OR ceil < 200ft
    lifr: bool | None          # vis < 1600m OR ceil < 500ft
    ifr_or_worse: bool | None  # vis < 5000m OR ceil < 1000ft


def _signed_temp(tok: str) -> float:
    return -float(tok[1:]) if tok.startswith("M") else float(tok)


def _to_mps(val: int, unit: str) -> float:
    return float(val) if unit == "MPS" else round(val * 0.514444, 2)


def parse_metar(raw: str) -> ParsedMetar:
    """Parse main body of a raw METAR/SPECI string (stops before TEMPO/BECMG/RMK)."""
    text = (raw or "").strip()
    tokens = [t.rstrip("=") for t in text.split() if t.rstrip("=")]
    is_speci = "SPECI" in tokens[:3]

    body: list[str] = []
    for tok in tokens:
        if tok in _TREND_MARKERS:
            break
        body.append(tok)

    is_cavok = "CAVOK" in body
    vis_m: int | None = 10000 if is_cavok else None
    ceilings: list[int] = []
    saw_clear_sky = is_cavok
    temp_c: float | None = None
    dewpoint_c: float | None = None
    wind_dir_deg: int | None = None
    wind_speed_mps: float | None = None
    wind_gust_mps: float | None = None
    qnh_hpa: int | None = None
    wx_found: list[str] = []

    saw_wind = False
    for idx, tok in enumerate(body):
        m_wind = _WIND_RE.match(tok)
        if m_wind and not saw_wind:
            saw_wind = True
            dir_part = tok[:3]
            wind_dir_deg = None if dir_part in ("VRB", "///") else int(dir_part)
            if m_wind.group(1) != "//":
                wind_speed_mps = _to_mps(int(m_wind.group(1)), m_wind.group(3))
            if m_wind.group(2):
                wind_gust_mps = _to_mps(int(m_wind.group(2)), m_wind.group(3))
            continue

        if _WIND_VAR_RE.match(tok):
            continue

        if vis_m is None and saw_wind and not _RVR_RE.match(tok):
            m_vis = _VIS_M_RE.match(tok)
            if m_vis:
                v = int(m_vis.group(1))
                vis_m = 10000 if v == 9999 else v
                continue

        if tok in _CLEAR_SKY_TOKENS:
            saw_clear_sky = True
            continue

        m_cld = _CLOUD_RE.match(tok)
        if m_cld:
            cover, h_str = m_cld.group(1), m_cld.group(2)
            if cover in _CEILING_COVERS and h_str != "///":
                ceilings.append(int(h_str) * 100)
            continue

        m_td = _TEMP_DEW_RE.match(tok)
        if m_td and temp_c is None:
            temp_c = _signed_temp(m_td.group(1))
            if m_td.group(2) != "//":
                dewpoint_c = _signed_temp(m_td.group(2))
            continue

        m_qnh = _QNH_RE.match(tok)
        if m_qnh and qnh_hpa is None:
            qnh_hpa = int(m_qnh.group(1))
            continue

        # Present weather tokens (skip station ICAO, timestamp, RVR, QNH, and RE* recent weather)
        if idx >= 2 and not _RVR_RE.match(tok) and not _QNH_RE.match(tok) and not tok.startswith("RE"):
            if any(w in tok for w in _WX_TOKENS):
                wx_found.append(tok)

    # Physical sanity bounds to reject rare station typos (e.g. 88/05, VRB81MPS, Q0003)
    if temp_c is not None and not (-65.0 <= temp_c <= 55.0):
        temp_c = None
        dewpoint_c = None
    if dewpoint_c is not None and not (-80.0 <= dewpoint_c <= 40.0):
        dewpoint_c = None
    if temp_c is not None and dewpoint_c is not None and dewpoint_c > temp_c + 1.0:
        dewpoint_c = None
    if wind_speed_mps is not None and not (0.0 <= wind_speed_mps <= 60.0):
        wind_speed_mps = None
    if qnh_hpa is not None and not (850 <= qnh_hpa <= 1080):
        qnh_hpa = None

    ceiling_ft: int | None = min(ceilings) if ceilings else None
    sky_known = bool(ceilings) or saw_clear_sky or any(
        tok.startswith(("FEW", "SCT")) for tok in body
    )

    vis_lt_800 = (vis_m < 800) if vis_m is not None else None
    vis_lt_1600 = (vis_m < 1600) if vis_m is not None else None
    vis_lt_5000 = (vis_m < 5000) if vis_m is not None else None

    if ceiling_ft is not None:
        ceil_lt_200: bool | None = ceiling_ft < 200
        ceil_lt_500: bool | None = ceiling_ft < 500
        ceil_lt_1000: bool | None = ceiling_ft < 1000
    elif sky_known:
        ceil_lt_200 = False
        ceil_lt_500 = False
        ceil_lt_1000 = False
    else:
        ceil_lt_200 = ceil_lt_500 = ceil_lt_1000 = None

    def _combine(v_flag: bool | None, c_flag: bool | None) -> bool | None:
        if v_flag is True or c_flag is True:
            return True
        if v_flag is False and c_flag is False:
            return False
        return None

    # Exclude vicinity/shallow fog (VCFG, MIFG) and match exact FG/BCFG/PRFG tokens
    has_fg = any(
        re.match(r"^[+-]?(?:BC|PR)?FG$", tok) is not None for tok in wx_found
    )
    has_fzfg = any("FZFG" in tok for tok in wx_found)
    has_br = any("BR" in tok for tok in wx_found)
    has_fu = any("FU" in tok for tok in wx_found)
    has_sn = any("SN" in tok for tok in wx_found)
    has_fzra = any("FZRA" in tok for tok in wx_found)

    return ParsedMetar(
        raw=text,
        is_speci=is_speci,
        is_cavok=is_cavok,
        vis_m=vis_m,
        ceiling_ft=ceiling_ft,
        temp_c=temp_c,
        dewpoint_c=dewpoint_c,
        wind_dir_deg=wind_dir_deg,
        wind_speed_mps=wind_speed_mps,
        wind_gust_mps=wind_gust_mps,
        qnh_hpa=qnh_hpa,
        wx_codes=tuple(wx_found),
        has_fg=has_fg,
        has_fzfg=has_fzfg,
        has_br=has_br,
        has_fu=has_fu,
        has_sn=has_sn,
        has_fzra=has_fzra,
        vis_lt_800=vis_lt_800,
        vis_lt_1600=vis_lt_1600,
        vis_lt_5000=vis_lt_5000,
        ceil_lt_500=ceil_lt_500,
        ceil_lt_1000=ceil_lt_1000,
        cat_low=_combine(vis_lt_800, ceil_lt_200),
        lifr=_combine(vis_lt_1600, ceil_lt_500),
        ifr_or_worse=_combine(vis_lt_5000, ceil_lt_1000),
    )
