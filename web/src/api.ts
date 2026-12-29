import type { ArchiveDuelReport, BacktestReport, Scorecard, Snapshot } from "./types";

const API_BASE = import.meta.env.VITE_API_URL ?? "";
export const HOUR = 3600000;

function timestamp(t: unknown): t is string {
  return typeof t === "string" && /(?:Z|[+-]\d\d:\d\d)$/.test(t) && Number.isFinite(Date.parse(t));
}

function isValidSnapshot(data: unknown): data is Snapshot {
  const s = data as Snapshot;
  if (!s || !timestamp(s.generated_at_utc) || !timestamp(s.model_issue_utc) || !timestamp(s.gfs_init_utc)
      || !/^[a-f0-9]{64}$/.test(s.model_sha256) || s.is_synthetic !== false
      || !["lightgbm_v2_routed", "lightgbm_nowcast"].includes(s.model_mode)
      || !s.airports || Object.keys(s.airports).length !== 19 || !s.airports.UAAA) return false;
  const gen = Date.parse(s.generated_at_utc);
  const issue = Date.parse(s.model_issue_utc);
  if (gen > Date.now() + 60000 || issue > gen || gen >= issue + HOUR * 6 || issue !== Date.parse(s.gfs_init_utc) + HOUR * 5.25
      || (s.ifs_init_utc !== null && (!timestamp(s.ifs_init_utc) || Date.parse(s.ifs_init_utc) > issue - HOUR * 7))) return false;
  let n = 0, withIfs = 0;
  const ok = Object.entries(s.airports).every(([code, a]) => {
    if (!a || a.icao !== code || !/^UA[A-Z]{2}$/.test(code) || typeof a.name_ru !== "string"
        || typeof a.name_en !== "string" || ![a.lat, a.lon, a.elevation_m].every(Number.isFinite)
        || !a.current_taf || (a.current_taf.raw !== null && typeof a.current_taf.raw !== "string")
        || !Array.isArray(a.forecast) || !a.forecast.length
        || Date.parse(a.forecast[a.forecast.length - 1].valid_utc) !== Date.parse(s.gfs_init_utc) + HOUR * 48) return false;
    const m = a.current_metar;
    if (m !== null && (!m || !timestamp(m.report_time) || Date.parse(m.report_time) > gen || typeof m.raw !== "string"
        || ![m.cat_low, m.lifr, m.ifr_or_worse].every(x => x === null || typeof x === "boolean")
        || ![m.temp_c, m.vis_m].every(x => x === null || Number.isFinite(x)))) return false;
    return a.forecast.every((p, i) => {
      n++;
      if (p?.uses_ifs) withIfs++;
      return p && timestamp(p.valid_utc) && Date.parse(p.valid_utc) === (Math.floor(gen / HOUR) + i + 1) * HOUR
        && p.lead_h === i + 1 && typeof p.uses_ifs === "boolean" && (!p.uses_ifs || s.ifs_init_utc !== null)
        && p.gfs_lead_h === (Date.parse(p.valid_utc) - Date.parse(s.gfs_init_utc)) / HOUR
        && [p.p_cat_low, p.p_lifr, p.p_ifr, p.ws_10m, p.dew_dep, p.inv_80m_2m].every(Number.isFinite)
        && 0 <= p.p_cat_low && p.p_cat_low <= p.p_lifr && p.p_lifr <= p.p_ifr && p.p_ifr <= 1
        && [p.taf_any_lifr, p.taf_base_lifr].every(x => x === null || typeof x === "boolean");
    });
  });
  return ok && n === s.forecast_rows && withIfs === s.ifs_rows && (withIfs > 0) === (s.model_mode === "lightgbm_v2_routed");
}

async function load<T>(path: string, file: string, valid: (data: T) => boolean): Promise<T> {
  const sources = [`${import.meta.env.BASE_URL}snapshots/${file}`];
  if (API_BASE) sources.unshift(API_BASE + "/api/v1/" + path);
  for (const url of sources) {
    try {
      const response = await fetch(url, { signal: AbortSignal.timeout(8000), cache: "no-store" });
      if (!response.ok) continue;
      const data: T = await response.json();
      if (valid(data)) return data;
    } catch {
      // A static deployment may still have a usable snapshot.
    }
  }
  throw new Error("No valid data for " + file);
}

export function loadSnapshot() {
  return load<Snapshot>("snapshot", "latest.json", isValidSnapshot);
}

export function loadScorecard() {
  return load<Scorecard>("duel/scorecard", "scorecard.json", s =>
    Number.isInteger(s.n_paired_hours) && Number.isInteger(s.sample_days)
    && (s.status === "accumulating" || (s.status === "active" && !!s.overall
      && [s.overall.model_brier, s.overall.taf_base_brier, s.overall.taf_any_brier, s.overall.bss_vs_taf_any].every(Number.isFinite)))
  ).catch(() => null);
}

export function loadArchiveDuel() {
  return load<ArchiveDuelReport>("duel/dec2026", "dec2026_taf_duel.json", r =>
    timestamp(r.period_start) && timestamp(r.period_end)
    && Number.isInteger(r.n_forecast_hour_rows) && Number.isInteger(r.n_unique_station_hours)
    && !!r.models?.v2_routed && !!r.models?.taf_oracle_3state && !!r.models?.taf_base
  ).catch(() => null);
}

export function loadBacktest() {
  return load<BacktestReport>("backtest", "holdout_metrics.json", r =>
    timestamp(r.holdout_start) && timestamp(r.holdout_end) && !!r.overall_lifr?.v2_routed
    && Object.values(r.overall_lifr).every(m =>
      [m.brier, m.ece, m.bss_vs_clim].every(Number.isFinite)
      && [m.pr_auc, m.roc_auc].every(v => v === null || Number.isFinite(v))
      && Array.isArray(m.reliability_curve) && m.reliability_curve.every(p =>
        [p.pred_mean, p.obs_freq, p.count].every(Number.isFinite)))
  ).catch(() => null);
}

export function snapshotAgeHours(s: Snapshot, now: number): number {
  return Math.max(0, (now - Date.parse(s.generated_at_utc)) / HOUR);
}

export function currentView(s: Snapshot, now: number): Snapshot | null {
  if (now - Date.parse(s.generated_at_utc) > 24 * HOUR) return null;
  const airports: Snapshot["airports"] = {};
  for (const a of Object.values(s.airports)) {
    const forecast = a.forecast
      .filter(p => Date.parse(p.valid_utc) > now)
      .map(p => ({ ...p, lead_h: Math.max(1, Math.ceil((Date.parse(p.valid_utc) - now) / HOUR)) }));
    if (!forecast.length) return null;
    const near = forecast.filter(p => Date.parse(p.valid_utc) <= now + 12 * HOUR);
    const m = a.current_metar;
    airports[a.icao] = {
      ...a, forecast,
      current_metar: m && now - Date.parse(m.report_time) <= 2 * HOUR ? m : null,
      peak_lifr_12h: Math.max(...(near.length ? near : forecast).map(p => p.p_lifr)),
      peak_lifr_48h: Math.max(...forecast.map(p => p.p_lifr)),
    };
  }
  return { ...s, airports };
}
