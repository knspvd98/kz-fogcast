import json

import pandas as pd

from kz_minima.duel.scorecard import _taf_any_prob, build_scorecard


def test_pair_selection_and_cancellation(tmp_path):
    metar, taf, history = [tmp_path / k for k in ["metar", "taf", "history"]]
    for folder in metar, taf, history:
        folder.mkdir()
    model_id = "e" * 64

    def t(hour):
        return f"2026-12-26T{hour:02}:00:00Z"

    def write(path, *records):
        path.write_bytes(b"null\n[]\n{junk\n\xff\n" + b"\n".join(json.dumps(r).encode() for r in records))

    def score(now=20):
        return build_scorecard(metar, taf, history, tmp_path / "score.json", model_id, pd.Timestamp(t(now)))[
            "n_paired_hours"
        ]

    obs = dict(
        icaoId="UAAA",
        reportTime=t(18),
        fetched_at_utc=t(19),
        rawOb="METAR UAAA 261800Z VRB01MPS 0400 FG VV001",
    )
    write(metar / "log.jsonl", obs, dict(obs, reportTime=None), dict(obs, reportTime="bad"))
    bulletin = dict(
        icaoId="UAAA", issueTime=t(11), fetched_at_utc=t(12), rawTAF="TAF UAAA 261100Z 2612/2712 CAVOK"
    )
    write(taf / "log.jsonl", bulletin)

    def add(h, **edits):
        snap = dict(
            generated_at_utc=t(h),
            model_issue_utc=t(h),
            model_mode="lightgbm_v2_routed",
            model_sha256=model_id,
            is_synthetic=False,
            airports={"UAAA": {"forecast": [dict(valid_utc=t(18), p_lifr=0.5)]}},
        )
        (history / f"{h}.json").write_text(json.dumps({**snap, **edits}))

    add(6)
    add(13, is_synthetic=True)
    add(14, model_mode="physics_fallback")
    add(15, model_sha256="1" * 64)
    add(18)
    assert score() == 0
    add(16)
    assert score(19) == 0
    assert score() == 1
    write(taf / "log.jsonl", dict(bulletin, fetched_at_utc=t(17)))
    assert score() == 0
    write(
        taf / "log.jsonl",
        bulletin,
        dict(bulletin, issueTime=t(14), fetched_at_utc=t(15), rawTAF="TAF UAAA 261400Z 2612/2712 CNL"),
    )
    assert score() == 0
    for pct in (30, 40):
        assert _taf_any_prob(dict(taf_base_lifr=False, taf_any_lifr=True, tempo_prob_pct=pct)) == pct / 100


def test_dbpoptime_and_zero_event_guard(tmp_path):
    metar, taf, history = [tmp_path / k for k in ["metar", "taf", "history"]]
    for folder in metar, taf, history:
        folder.mkdir()
    model_id = "f" * 64
    metar_rows, taf_rows = [], []
    for day in range(1, 9):
        issue = f"2026-12-{day:02}T05:15:00Z"
        valid = f"2026-12-{day:02}T06:00:00Z"
        obs_fetched = f"2026-12-{day:02}T07:30:00Z"
        # Released and ingested at AWC before 05:15Z, even though poller fetched at 07:59Z
        taf_rows.append(
            dict(
                icaoId="UAAA",
                issueTime=f"2026-12-{day:02}T05:05:00Z",
                dbPopTime=f"2026-12-{day:02}T05:08:00Z",
                fetched_at_utc=f"2026-12-{day:02}T07:59:00Z",
                rawTAF=f"TAF UAAA {day:02}0505Z {day:02}06/{day + 1:02}06 9999 CAVOK",
            )
        )
        for j in range(4):
            h = 6 + j
            v = f"2026-12-{day:02}T{h:02}:00:00Z"
            metar_rows.append(
                dict(
                    icaoId="UAAA",
                    reportTime=v,
                    fetched_at_utc=f"2026-12-{day:02}T{h + 1:02}:00:00Z",
                    rawOb=f"METAR UAAA {day:02}{h:02}00Z 10002MPS 9999 CAVOK",
                )
            )
        snap = dict(
            generated_at_utc=issue,
            model_issue_utc=issue,
            model_mode="lightgbm_v2_routed",
            model_sha256=model_id,
            is_synthetic=False,
            airports={
                "UAAA": {
                    "forecast": [
                        dict(valid_utc=f"2026-12-{day:02}T{6 + j:02}:00:00Z", p_lifr=0.01) for j in range(4)
                    ]
                }
            },
        )
        (history / f"d{day}.json").write_text(json.dumps(snap))
    (metar / "m.jsonl").write_text("\n".join(json.dumps(r) for r in metar_rows))
    (taf / "t.jsonl").write_text("\n".join(json.dumps(r) for r in taf_rows))
    out = build_scorecard(
        metar, taf, history, tmp_path / "score.json", model_id, pd.Timestamp("2026-12-20T00:00:00Z")
    )
    assert out["n_paired_hours"] == 32
    assert out["status"] == "accumulating"


def test_active_scorecard_includes_frozen_3state_taf(tmp_path):
    metar, taf, history = [tmp_path / k for k in ["metar", "taf", "history"]]
    for folder in metar, taf, history:
        folder.mkdir()
    model_id = "a" * 64
    metar_rows, taf_rows = [], []
    # 7 days * 20 hours = 140 paired hours (>= 100), 14 LIFR positives (>= 10)
    for day in range(1, 8):
        issue = f"2026-12-{day:02}T01:15:00Z"
        taf_rows.append(
            dict(
                icaoId="UAAA",
                issueTime=f"2026-12-{day:02}T01:05:00Z",
                dbPopTime=f"2026-12-{day:02}T01:08:00Z",
                fetched_at_utc=f"2026-12-{day:02}T01:10:00Z",
                rawTAF=f"TAF UAAA {day:02}0105Z {day:02}02/{day + 1:02}02 9999 CAVOK",
            )
        )
        fcst = []
        for h in range(2, 22):
            v = f"2026-12-{day:02}T{h:02}:00:00Z"
            is_fog = h in (2, 3)
            raw_ob = f"METAR UAAA {day:02}{h:02}00Z 00000MPS {'0400 FG VV001' if is_fog else '9999 CAVOK'}"
            metar_rows.append(
                dict(
                    icaoId="UAAA",
                    reportTime=v,
                    fetched_at_utc=f"2026-12-{day:02}T{h:02}:30:00Z",
                    rawOb=raw_ob,
                )
            )
            fcst.append(dict(valid_utc=v, p_lifr=0.5 if is_fog else 0.05))
        snap = dict(
            generated_at_utc=issue,
            model_issue_utc=issue,
            model_mode="lightgbm_v2_routed",
            model_sha256=model_id,
            is_synthetic=False,
            airports={"UAAA": {"forecast": fcst}},
        )
        (history / f"d{day}.json").write_text(json.dumps(snap))
    (metar / "m.jsonl").write_text("\n".join(json.dumps(r) for r in metar_rows))
    (taf / "t.jsonl").write_text("\n".join(json.dumps(r) for r in taf_rows))
    out = build_scorecard(
        metar, taf, history, tmp_path / "score.json", model_id, pd.Timestamp("2026-12-20T00:00:00Z")
    )
    assert out["status"] == "active"
    assert "taf_3state_brier" in out["overall"]
    assert "bss_vs_taf_3state" in out["overall"]
    assert 0.0 <= out["overall"]["taf_3state_brier"] <= 1.0
