"""Unit tests for the metric raw METAR/SPECI parser."""

from kz_minima.metar_parser import parse_metar


def test_cavok_sets_10000m_and_not_missing():
    p = parse_metar("UACC 010030Z 25002MPS CAVOK 17/14 Q1004 NOSIG RMK QFE722/0963")
    assert p.is_cavok is True
    assert p.vis_m == 10000
    assert p.ceiling_ft is None
    assert p.lifr is False
    assert p.ifr_or_worse is False
    assert p.ceil_lt_500 is False
    assert p.temp_c == 17.0
    assert p.dewpoint_c == 14.0
    assert p.qnh_hpa == 1004


def test_uaaa_winter_smog_1600m_boundary_and_tempo_ignored():
    p = parse_metar(
        "UAAA 011500Z 18002MPS 150V210 1600 R23R/P2000D R23L/P2000D BR FU SCT200 M03/M05 Q1017 TEMPO 0500 FZFG"
    )
    assert p.vis_m == 1600
    assert p.vis_lt_1600 is False
    assert p.vis_lt_5000 is True
    assert p.lifr is False
    assert p.ifr_or_worse is True
    assert p.has_br is True
    assert p.has_fu is True
    assert p.has_fzfg is False
    assert p.temp_c == -3.0
    assert p.dewpoint_c == -5.0


def test_fzfg_and_vertical_visibility_vv002():
    p = parse_metar("SPECI UACC 261130Z VRB01MPS 0500 R23R/1500 FZFG VV002 M12/M13 Q1039 NOSIG")
    assert p.is_speci is True
    assert p.vis_m == 500
    assert p.ceiling_ft == 200
    assert p.vis_lt_800 is True
    assert p.ceil_lt_500 is True
    assert p.cat_low is True
    assert p.lifr is True
    assert p.ifr_or_worse is True
    assert p.has_fzfg is True
    assert p.wind_dir_deg is None
    assert p.wind_speed_mps == 1.0


def test_nsc_and_few_sct_no_ceiling():
    p = parse_metar("UACC 010000Z 20003MPS 7000 NSC 16/15 Q1001 NOSIG")
    assert p.vis_m == 7000
    assert p.ceiling_ft is None
    assert p.lifr is False
    assert p.ifr_or_worse is False
    assert p.ceil_lt_1000 is False


def test_bkn_ovc_picks_lowest_ceiling_and_knots_converted():
    p = parse_metar("UATT 010500Z 23014G22KT 2800 SHSN DRSN SCT022CB BKN004 OVC039 M03/M05 Q1008")
    assert p.vis_m == 2800
    assert p.ceiling_ft == 400
    assert p.ceil_lt_500 is True
    assert p.lifr is True
    assert p.wind_speed_mps > 7.0
    assert p.wind_gust_mps > 11.0


def test_missing_wind_trailing_equals_and_ra_weather():
    p = parse_metar("UAAA 101200Z /////MPS 9999 RA BKN004= M01/M02 Q1015")
    assert p.vis_m == 10000
    assert p.ceiling_ft == 400
    assert p.lifr is True
    assert "RA" in p.wx_codes


def test_recent_weather_vcfg_and_sanity_bounds():
    p = parse_metar("UAAA 101200Z VRB81MPS 9999 VCFG RESN REFZRA 88/05 Q0003")
    assert p.has_fg is False
    assert p.has_sn is False
    assert p.has_fzra is False
    assert p.temp_c is None
    assert p.dewpoint_c is None
    assert p.wind_speed_mps is None
    assert p.qnh_hpa is None

    p_bcfg = parse_metar("UAAA 101200Z 02002MPS 0500 FZFG BCFG M05/M05 Q1020")
    assert p_bcfg.has_fzfg is True
    assert p_bcfg.has_fg is True


def test_auto_cloud_triple_slash_suffix_parsed():
    p = parse_metar("LIML 240050Z AUTO VRB02KT 2900 BR BKN002/// BKN081/// 08/08 Q1009")
    assert p.vis_m == 2900
    assert p.ceiling_ft == 200
    assert p.lifr is True
    assert p.cat_low is False
