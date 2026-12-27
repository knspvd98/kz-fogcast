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
