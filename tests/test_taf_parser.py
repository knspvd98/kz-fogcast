"""Unit tests for the hourly TAF parser."""

from kz_minima.taf_parser import expand_taf_hourly


def test_uaaa_tempo_fzfg_expansion():
    raw = (
        "TAF UAAA 261102Z 2612/2712 VRB01MPS 3100 BR FU SCT011 BKN050 "
        "TEMPO 2612/2618 0500 FZFG BKN005 TEMPO 2618/2706 0200 FZFG VV002"
    )
    rows = expand_taf_hourly(raw, "2026-12-26T11:02:00Z")
    assert len(rows) == 24
    r0 = rows[0]
    assert r0["valid_utc"] == "2026-12-26T12:00:00Z"
    assert r0["base_vis_m"] == 3100
    assert r0["tempo_vis_m"] == 500
    assert r0["taf_base_lifr"] is False
    assert r0["taf_any_lifr"] is True
    assert r0["taf_base_ifr"] is True
    r8 = rows[8]
    assert r8["tempo_vis_m"] == 200
    assert r8["tempo_ceiling_ft"] == 200
    assert r8["taf_any_lifr"] is True


def test_fm_cavok_and_becmg_nsc_clear_old_ceiling_and_cnl():
    raw = "TAF UACC 010000Z 0100/0106 0500 FZFG BKN002 FM010200 20005MPS CAVOK"
    rows = expand_taf_hourly(raw, "2026-01-01T00:00:00Z")
    assert len(rows) == 6
    assert rows[0]["taf_base_lifr"] is True
    assert rows[2]["base_vis_m"] == 10000
    assert rows[2]["base_ceiling_ft"] is None
    assert rows[2]["taf_base_lifr"] is False

    raw_becmg = "TAF UACC 010000Z 0100/0106 0500 BKN002 BECMG 0102/0103 9999 NSC"
    rows_b = expand_taf_hourly(raw_becmg, "2026-01-01T00:00:00Z")
    assert rows_b[3]["base_ceiling_ft"] is None
    assert rows_b[3]["taf_base_lifr"] is False

    assert expand_taf_hourly("TAF UACC 010000Z 0100/0106 CNL", "2026-01-01T00:00:00Z") == []
    assert expand_taf_hourly("TAF UACC 010000Z 0100/0106 9999", "") == []

    # FM without clouds resets prior BKN002 ceiling
    rows_fm = expand_taf_hourly(
        "TAF UACC 010000Z 0100/0106 0500 BKN002 FM010200 20005MPS 9999",
        "2026-01-01T00:00:00Z",
    )
    assert rows_fm[0]["base_ceiling_ft"] == 200
    assert rows_fm[2]["base_ceiling_ft"] is None
    assert rows_fm[2]["taf_base_lifr"] is False

    # BECMG worsening applies conservatively from the start of the transition window
    rows_worsen = expand_taf_hourly(
        "TAF UACC 010000Z 0100/0106 9999 SCT030 BECMG 0102/0104 0300 FZFG VV001",
        "2026-01-01T00:00:00Z",
    )
    assert rows_worsen[1]["taf_base_lifr"] is False
    assert rows_worsen[2]["taf_base_lifr"] is True
    assert rows_worsen[3]["taf_base_lifr"] is True
    assert rows_worsen[4]["taf_base_lifr"] is True


def test_fm_inside_hour_at_year_boundary_and_probability_binding():
    issue = "2026-12-31T23:00:00Z"
    rows = expand_taf_hourly("TAF UACC 312300Z 3123/0104 0500 FG VV002 FM010115 CAVOK", issue)
    assert rows[2]["valid_utc"] == "2027-01-01T01:00:00Z"
    assert rows[2]["taf_base_lifr"] and not rows[3]["taf_base_lifr"]
    base = "TAF UACC 312300Z 3123/0104 CAVOK "
    for group, pct in [
        ("PROB30 0101/0103 0400 FG PROB40 0101/0103 5000 RA", 30),
        ("PROB40 TEMPO 0101/0103 1400 BR", 40),
        ("TEMPO 0101/0103 0400 FG PROB30 0101/0103 8000 RA", None),
    ]:
        hr = expand_taf_hourly(base + group, issue)[2]
        assert hr["taf_any_lifr"]
        assert hr["tempo_prob_pct"] == pct
