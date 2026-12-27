"""Hourly TAF parser supporting BASE, FM, BECMG, TEMPO, PROB, and CNL groups."""

from __future__ import annotations

import datetime as dt
import re
from dataclasses import dataclass

_VALID_WIN_RE = re.compile(r"^(\d{2})(\d{2})/(\d{2})(\d{2})$")
_FM_RE = re.compile(r"^FM(\d{2})(\d{2})(\d{2})$")
_VIS_RE = re.compile(r"^(\d{4})$")
_CLOUD_RE = re.compile(r"^(FEW|SCT|BKN|OVC|VV)(\d{3}|///)(?:CB|TCU)?$")
_CEILING_COVERS = {"BKN", "OVC", "VV"}


@dataclass(frozen=True)
class TafSegment:
    kind: str  # BASE | FM | BECMG | TEMPO
    start_utc: dt.datetime
    end_utc: dt.datetime
    vis_m: int | None
    ceiling_ft: int | None
    sky_cleared: bool
    prob_pct: int | None


def _resolve_day_hour(ref: dt.datetime, day: int, hour: int) -> dt.datetime:
    if hour > 24:
        raise ValueError("Invalid TAF hour")
    candidates = []
    for delta_m in (-1, 0, 1):
        yr = ref.year + (ref.month - 1 + delta_m) // 12
        mo = (ref.month - 1 + delta_m) % 12 + 1
        try:
            base = dt.datetime(yr, mo, day, 0, 0, tzinfo=dt.timezone.utc)
            candidates.append(base + dt.timedelta(hours=hour))
        except ValueError:
            continue
    return min(candidates, key=lambda c: abs((c - ref).total_seconds()))


def _parse_conditions(tokens: list[str]) -> tuple[int | None, int | None, bool]:
    if "CAVOK" in tokens:
        return 10000, None, True
    vis_m: int | None = None
    ceils: list[int] = []
    sky_cleared = False
    for tok in tokens:
        if tok.startswith(("TX", "TN", "Q", "WS")):
            continue
        if vis_m is None and _VIS_RE.match(tok):
            v = int(tok)
            vis_m = 10000 if v == 9999 else v
            continue
        if tok in ("NSC", "SKC", "CLR", "NCD"):
            sky_cleared = True
            continue
        m_cld = _CLOUD_RE.match(tok)
        if m_cld:
            cover, h_str = m_cld.group(1), m_cld.group(2)
            if cover in _CEILING_COVERS and h_str != "///":
                ceils.append(int(h_str) * 100)
            elif cover in ("FEW", "SCT"):
                sky_cleared = True
    return vis_m, (min(ceils) if ceils else None), (sky_cleared and not ceils)


def expand_taf_hourly(raw_taf: str, issue_time_iso: str) -> list[dict]:
    """Expand a raw TAF string into hourly valid_utc rows with BASE & TEMPO flags."""
    if not issue_time_iso:
        return []
    issue_dt = dt.datetime.fromisoformat(issue_time_iso.replace("Z", "+00:00"))
    tokens = [t.rstrip("=") for t in (raw_taf or "").strip().split() if t.rstrip("=")]
    if issue_dt.tzinfo is None:
        return []
    if "RMK" in tokens:
        tokens = tokens[: tokens.index("RMK")]
    if not tokens or "CNL" in tokens or "NIL" in tokens:
        return []

    win_idx = None
    win_start = win_end = None
    for i, t in enumerate(tokens):
        m = _VALID_WIN_RE.match(t)
        if m:
            win_idx = i
            win_start = _resolve_day_hour(issue_dt, int(m.group(1)), int(m.group(2)))
            win_end = _resolve_day_hour(win_start, int(m.group(3)), int(m.group(4)))
            break
    if win_idx is None or win_start is None or win_end is None:
        return []

    if not dt.timedelta(0) < win_end - win_start <= dt.timedelta(hours=36):
        return []

    groups: list[tuple[str, dt.datetime, dt.datetime, list[str], int | None]] = []
    cur_kind = "BASE"
    cur_start, cur_end = win_start, win_end
    cur_toks: list[str] = []
    cur_prob: int | None = None

    i = win_idx + 1
    active_fm_start = win_start
    while i < len(tokens):
        t = tokens[i]
        m_fm = _FM_RE.match(t)
        if m_fm:
            groups.append((cur_kind, cur_start, cur_end, cur_toks, cur_prob))
            cur_kind = "FM"
            cur_start = _resolve_day_hour(win_start, int(m_fm.group(1)), int(m_fm.group(2)))
            cur_start = cur_start.replace(minute=int(m_fm.group(3)))
            active_fm_start = cur_start
            cur_end = win_end
            cur_toks = []
            cur_prob = None
            i += 1
            continue
        if t in ("TEMPO", "BECMG") or t.startswith("PROB"):
            prob_val: int | None = None
            if t.startswith("PROB") and t not in ("PROB30", "PROB40"):
                return []
            if t.startswith("PROB"):
                prob_val = int(t[4:6])
                if i + 1 < len(tokens) and tokens[i + 1] == "TEMPO":
                    i += 1
                t = "TEMPO"
            groups.append((cur_kind, cur_start, cur_end, cur_toks, cur_prob))
            cur_kind = "BECMG" if t == "BECMG" else "TEMPO"
            cur_prob = prob_val
            cur_start, cur_end = active_fm_start, win_end
            if i + 1 < len(tokens):
                m_w = _VALID_WIN_RE.match(tokens[i + 1])
                if m_w:
                    cur_start = _resolve_day_hour(win_start, int(m_w.group(1)), int(m_w.group(2)))
                    cur_end = _resolve_day_hour(cur_start, int(m_w.group(3)), int(m_w.group(4)))
                    i += 1
            cur_toks = []
            i += 1
            continue
        cur_toks.append(t)
        i += 1
    groups.append((cur_kind, cur_start, cur_end, cur_toks, cur_prob))

    segments: list[TafSegment] = []
    for kind, st, en, toks, prob in groups:
        vis_m, ceil_ft, sky_cleared = _parse_conditions(toks)
        segments.append(TafSegment(kind, st, en, vis_m, ceil_ft, sky_cleared, prob))

    if segments[0].vis_m is None and segments[0].ceiling_ft is None:
        return []

    def minimum(values):
        return min((v for v in values if v is not None), default=None)

    def prevailing(at):
        vis = ceil = None
        for seg in segments:
            if seg.kind in ("BASE", "FM") and seg.start_utc <= at:
                vis, ceil = seg.vis_m, seg.ceiling_ft
            elif seg.kind == "BECMG" and seg.end_utc <= at:
                if seg.vis_m is not None:
                    vis = seg.vis_m
                if seg.ceiling_ft is not None or seg.sky_cleared:
                    ceil = seg.ceiling_ft
            elif seg.kind == "BECMG" and seg.start_utc <= at < seg.end_utc:
                # Apply worsening conservatively from the start of the BECMG window.
                if seg.vis_m is not None and (vis is None or seg.vis_m < vis):
                    vis = seg.vis_m
                if seg.ceiling_ft is not None and (ceil is None or seg.ceiling_ft < ceil):
                    ceil = seg.ceiling_ft
        return vis, ceil

    def below(vis, ceil, v_limit=1600, c_limit=500):
        return (vis is not None and vis < v_limit) or (ceil is not None and ceil < c_limit)

    rows = []
    h = win_start
    while h < win_end:
        # Match the worst observation during [h,h+1), including minute-specific FM changes.
        end = h + dt.timedelta(hours=1)
        states = [prevailing(h)]
        states.extend(prevailing(s.start_utc) for s in segments if s.kind == "FM" and h < s.start_utc < end)
        base_vis, base_ceil = (minimum(v) for v in zip(*states))
        tempo = [s for s in segments if s.kind == "TEMPO" and s.start_utc <= h < s.end_utc]
        tempo_vis = minimum(s.vis_m for s in tempo)
        tempo_ceil = minimum(s.ceiling_ft for s in tempo)
        probs = [s.prob_pct for s in tempo if below(s.vis_m, s.ceiling_ft)]
        max_tempo_prob = None if None in probs else max(probs, default=None)
        base_lifr = below(base_vis, base_ceil)
        tempo_lifr = base_lifr or bool(probs)
        base_ifr = below(base_vis, base_ceil, 5000, 1000)
        tempo_ifr = base_ifr or below(tempo_vis, tempo_ceil, 5000, 1000)

        rows.append(
            {
                "valid_utc": h.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "base_vis_m": base_vis,
                "base_ceiling_ft": base_ceil,
                "tempo_vis_m": tempo_vis,
                "tempo_ceiling_ft": tempo_ceil,
                "tempo_prob_pct": max_tempo_prob,
                "taf_base_lifr": base_lifr,
                "taf_any_lifr": tempo_lifr,
                "taf_base_ifr": base_ifr,
                "taf_any_ifr": tempo_ifr,
            }
        )
        h += dt.timedelta(hours=1)
    return rows
