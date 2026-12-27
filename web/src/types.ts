export interface MetarObs {
  icao: string;
  report_time: string;
  raw: string;
  is_speci: boolean;
  vis_m: number | null;
  ceiling_ft: number | null;
  temp_c: number | null;
  dewpoint_c: number | null;
  wind_speed_mps: number | null;
  wx_codes: string[];
  cat_low: boolean | null;
  lifr: boolean | null;
  ifr_or_worse: boolean | null;
}

export interface ForecastPoint {
  valid_utc: string;
  lead_h: number;
  uses_ifs: boolean;
  gfs_lead_h: number;
  p_cat_low: number;
  p_lifr: number;
  p_ifr: number;
  t_2m: number | null;
  inv_80m_2m: number | null;
  dew_dep: number | null;
  ws_10m: number | null;
  ws_80m: number | null;
  calm_streak_h: number;
  taf_base_lifr: boolean | null;
  taf_any_lifr: boolean | null;
}

export interface AirportData {
  icao: string;
  name_ru: string;
  name_en: string;
  lat: number;
  lon: number;
  elevation_m: number;
  climate_zone: string;
  current_metar: MetarObs | null;
  current_taf: { issue_time: string | null; raw: string | null };
  peak_lifr_12h: number;
  peak_lifr_48h: number;
  forecast: ForecastPoint[];
}

export interface Snapshot {
  generated_at_utc: string;
  gfs_init_utc: string;
  ifs_init_utc: string | null;
  model_mode: string;
  is_synthetic: boolean;
  model_issue_utc: string;
  model_sha256: string;
  forecast_rows: number;
  ifs_rows: number;
  airports: Record<string, AirportData>;
}

export interface Scorecard {
  model_sha256: string;
  status: "active" | "accumulating";
  n_paired_hours: number;
  sample_days?: number;
  note?: string;
  overall?: {
    obs_lifr_rate: number;
    model_brier: number;
    taf_base_brier: number;
    taf_any_brier: number;
    bss_vs_taf_base?: number;
    bss_vs_taf_any: number;
  };
  by_airport: Record<
    string,
    {
      n_hours: number;
      obs_lifr_rate: number;
      model_brier: number;
      taf_any_brier: number;
    }
  >;
}

export interface EvalMetric {
  n: number;
  base_rate: number;
  brier: number;
  bss_vs_clim: number;
  bss_vs_persist: number;
  pr_auc: number | null;
  roc_auc: number | null;
  ece: number;
  reliability_curve: Array<{
    bin_lo: number;
    bin_hi: number;
    count: number;
    pred_mean: number;
    obs_freq: number;
  }>;
}

export interface BacktestReport {
  model_sha256: string;
  holdout_start?: string;
  holdout_end?: string;
  max_horizon_h?: number;
  overall_lifr?: Record<string, EvalMetric>;
  flagship_by_category?: Record<string, EvalMetric>;
  by_horizon?: Record<string, Record<string, EvalMetric>>;
  by_airport?: Record<string, EvalMetric>;
}
