import { useEffect, useMemo, useState } from "react";
import { ChevronRight } from "lucide-react";
import {
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { currentView, loadArchiveDuel, loadBacktest, loadScorecard, loadSnapshot, snapshotAgeHours } from "./api";
import { ForecastChart } from "./components/ForecastChart";
import { KzMap } from "./components/KzMap";
import type { AirportData, ArchiveDuelReport, BacktestReport, Scorecard, Snapshot } from "./types";

type Tab = "map" | "airport" | "duel" | "accuracy";

const MODEL_LABELS: Record<string, string> = {
  v2_routed: "Model (GFS + IFS ensemble)",
  nowcast_ml: "Model (GFS + METAR)",
  pure_nwp_ml: "Model (GFS only)",
  climatology: "Seasonal climatology",
  persistence: "Persistence (last observation)",
  raw_gfs_heuristic: "Raw GFS rule",
};

function exceptionBadge(a: AirportData): { label: string; cls: string } | null {
  const m = a.current_metar;
  if (!m) return null;
  if (m.cat_low) return { label: "CAT-LOW", cls: "bg-[#fef2f2] text-[#b91c1c]" };
  if (m.lifr) return { label: "LIFR", cls: "bg-[#fff7ed] text-[#c2410c]" };
  if (m.ifr_or_worse) return { label: "IFR", cls: "bg-[#fefce8] text-[#a16207]" };
  return null;
}

function shortUtc(iso: string) {
  return `${iso.slice(5, 10)} ${iso.slice(11, 16)}Z`;
}

export function App() {
  const [tab, setTab] = useState<Tab>("map");
  const [source, setSnapshot] = useState<Snapshot | null>(null);
  const [score, setScorecard] = useState<Scorecard | null>(null);
  const [archiveDuelRaw, setArchiveDuel] = useState<ArchiveDuelReport | null>(null);
  const [report, setBacktest] = useState<BacktestReport | null>(null);
  const [selectedIcao, setSelectedIcao] = useState<string>("UAAA");
  const [query, setQuery] = useState<string>("");
  const [error, setError] = useState<string | null>(null);

  const [now, setNow] = useState(Date.now);
  const snapshot = useMemo(() => source && currentView(source, now), [source, now]);
  const scorecard = score && (!source || source.model_sha256 === score.model_sha256) ? score : null;
  const archiveDuel =
    archiveDuelRaw && (!source || source.model_sha256 === archiveDuelRaw.model_sha256)
      ? archiveDuelRaw
      : null;
  const backtest = report && (!source || source.model_sha256 === report.model_sha256) ? report : null;

  useEffect(() => {
    let active = true;
    function refresh() {
      loadSnapshot()
        .then((s) => {
          if (active) {
            setSnapshot((previous) =>
              previous && Date.parse(previous.generated_at_utc) > Date.parse(s.generated_at_utc)
                ? previous
                : s
            );
            setError(null);
            setNow(Date.now());
          }
        })
        .catch((e) => {
          if (active) setError(String(e));
        });
      loadScorecard().then((data) => {
        if (active) setScorecard(data);
      });
      loadArchiveDuel().then((data) => {
        if (active) setArchiveDuel(data);
      });
      loadBacktest().then((data) => {
        if (active) setBacktest(data);
      });
    }
    refresh();
    const timer = setInterval(refresh, 300000);
    const clock = setInterval(() => setNow(Date.now()), 30000);
    return () => {
      active = false;
      clearInterval(timer);
      clearInterval(clock);
    };
  }, []);

  const airports = useMemo(() => {
    if (!snapshot) return [];
    const q = query.trim().toLowerCase();
    return Object.values(snapshot.airports)
      .filter((a) => !q || `${a.icao} ${a.name_en}`.toLowerCase().includes(q))
      .sort((a, b) => b.peak_lifr_12h - a.peak_lifr_12h);
  }, [snapshot, query]);

  const activeAirport = snapshot?.airports[selectedIcao] ?? airports[0] ?? null;

  const reliabilityData = useMemo(() => {
    const curve =
      (backtest?.overall_lifr?.v2_routed ?? backtest?.overall_lifr?.nowcast_ml)
        ?.reliability_curve ?? [];
    if (!curve.length) return [];
    return [
      { pred: 0, obs: null as number | null, ideal: 0, count: 0 },
      ...curve.map((pt) => ({
        pred: Math.round(pt.pred_mean * 1000) / 10,
        obs: Math.round(pt.obs_freq * 1000) / 10,
        ideal: Math.round(pt.pred_mean * 1000) / 10,
        count: pt.count,
      })),
      { pred: 100, obs: null as number | null, ideal: 100, count: 0 },
    ];
  }, [backtest]);

  const orderedBacktestRows = useMemo(() => {
    if (!backtest?.overall_lifr) return [];
    const order = [
      "v2_routed",
      "nowcast_ml",
      "pure_nwp_ml",
      "climatology",
      "persistence",
      "raw_gfs_heuristic",
    ];
    return order
      .filter((k) => k in backtest.overall_lifr!)
      .map((k) => [k, backtest.overall_lifr![k]] as const);
  }, [backtest]);

  const tabs: Array<[Tab, string]> = [
    ["map", "Map"],
    ["airport", "Airport"],
    ["duel", "vs TAF"],
    ["accuracy", "Accuracy"],
  ];

  return (
    <div className="min-h-screen bg-[#fbfbfc] text-[#141415]">
      <header className="border-b border-black/8 bg-white">
        <div className="mx-auto flex max-w-6xl flex-wrap items-center justify-between gap-4 px-6 py-3.5">
          <nav className="flex items-center gap-6" aria-label="Sections">
            {tabs.map(([id, label]) => (
              <button
                key={id}
                onClick={() => setTab(id)}
                className={`relative rounded py-1 text-[13px] font-medium transition-colors duration-150 focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-[#141415]/30 ${
                  tab === id ? "text-[#141415]" : "text-[#737373] hover:text-[#141415]"
                }`}
              >
                {label}
                {tab === id && (
                  <span className="absolute inset-x-0 -bottom-[15px] h-[1.5px] bg-[#141415]" />
                )}
              </button>
            ))}
          </nav>

          {snapshot && (
            <div className="font-mono text-xs text-[#737373] tabular-nums">
              {shortUtc(snapshot.generated_at_utc)}
              {" · GFS "}
              {snapshot.gfs_init_utc.slice(11, 16)}Z
              {snapshot.ifs_init_utc ? ` · IFS ${snapshot.ifs_init_utc.slice(11, 16)}Z` : ""}
            </div>
          )}
        </div>
      </header>

      <main className="mx-auto max-w-6xl px-6 py-6">
        {source && !snapshot && (
          <div
            role="alert"
            className="mb-4 rounded-xl border border-[#fde68a] bg-[#fffbeb] px-4 py-3 text-[13px] text-[#92400e]"
          >
            Snapshot is stale. Last update {shortUtc(source.generated_at_utc)}
          </div>
        )}

        {snapshot && snapshotAgeHours(snapshot, now) > 8 && (
          <div
            role="status"
            className="mb-4 rounded-xl border border-[#fde68a] bg-[#fffbeb] px-4 py-2.5 text-[13px] text-[#92400e]"
          >
            Scheduled cycle delayed ({Math.floor(snapshotAgeHours(snapshot, now))}h since{" "}
            {shortUtc(snapshot.generated_at_utc)}). Showing remaining valid forecast hours.
          </div>
        )}

        {error && (
          <div className="mb-4 rounded-xl border border-[#fecaca] bg-[#fef2f2] px-4 py-3 text-[13px] text-[#991b1b]">
            {error}
          </div>
        )}

        {!source && !error && (
          <div className="py-24 text-center text-[13px] text-[#737373]">Loading…</div>
        )}

        {snapshot && tab === "map" && (
          <div className="grid gap-6 lg:grid-cols-12">
            <div className="space-y-3 lg:col-span-7">
              <KzMap
                airports={Object.values(snapshot.airports)}
                selectedIcao={selectedIcao}
                onSelect={(icao) => {
                  setSelectedIcao(icao);
                  setTab("airport");
                }}
              />
              <div className="flex flex-wrap items-center gap-4 text-xs text-[#64748b]">
                <span className="flex items-center gap-1.5">
                  <span className="h-2.5 w-2.5 rounded-full bg-[#dc2626]" />
                  CAT-LOW
                </span>
                <span className="flex items-center gap-1.5">
                  <span className="h-2.5 w-2.5 rounded-full bg-[#ea580c]" />
                  LIFR
                </span>
                <span className="flex items-center gap-1.5">
                  <span className="h-2.5 w-2.5 rounded-full bg-[#ca8a04]" />
                  IFR
                </span>
                <span className="flex items-center gap-1.5">
                  <span className="h-2.5 w-2.5 rounded-full bg-[#2563eb]" />
                  LIFR ≥30% (12h)
                </span>
                <span className="flex items-center gap-1.5">
                  <span className="h-2.5 w-2.5 rounded-full bg-[#475569]" />
                  No active alert
                </span>
              </div>
            </div>

            <section className="flex flex-col rounded-xl border border-black/8 bg-white lg:col-span-5">
              <div className="flex items-center justify-between gap-3 border-b border-black/6 px-4 py-3">
                <h2 className="text-sm font-medium text-[#141415]">Airports</h2>
                <input
                  value={query}
                  onChange={(e) => setQuery(e.target.value)}
                  placeholder="Search"
                  aria-label="Search airport"
                  className="w-36 rounded-lg border border-black/10 bg-[#fbfbfc] px-2.5 py-1 text-xs text-[#141415] placeholder-[#85858b] outline-none transition-colors duration-150 focus:border-[#141415]/40 focus:bg-white"
                />
              </div>
              <div className="max-h-[420px] overflow-y-auto divide-y divide-black/6">
                {airports.map((a) => {
                  const badge = exceptionBadge(a);
                  const vis = a.current_metar?.vis_m;
                  return (
                    <button
                      key={a.icao}
                      onClick={() => {
                        setSelectedIcao(a.icao);
                        setTab("airport");
                      }}
                      className={`group flex w-full items-center justify-between px-4 py-2.5 text-left transition-colors duration-150 hover:bg-[#f8fafc] ${
                        a.icao === selectedIcao ? "bg-[#f8fafc]" : ""
                      }`}
                    >
                      <div className="min-w-0">
                        <div className="flex items-center gap-2">
                          <span className="font-mono text-[13px] font-medium text-[#141415]">
                            {a.icao}
                          </span>
                          <span className="truncate text-[13px] text-[#525252]">{a.name_en}</span>
                          {badge && (
                            <span
                              className={`shrink-0 rounded px-1.5 py-0.5 font-mono text-[10px] font-medium ${badge.cls}`}
                            >
                              {badge.label}
                            </span>
                          )}
                        </div>
                        {(vis != null || a.current_metar?.temp_c != null) && (
                          <div className="mt-0.5 font-mono text-[11px] text-[#737373] tabular-nums">
                            {[
                              vis != null ? `${vis} m` : null,
                              a.current_metar?.temp_c != null ? `${a.current_metar.temp_c}°C` : null,
                            ]
                              .filter(Boolean)
                              .join(" · ")}
                          </div>
                        )}
                      </div>
                      <div className="flex shrink-0 items-center gap-2 pl-3">
                        <span
                          className={`font-mono text-[13px] font-medium tabular-nums ${
                            a.peak_lifr_12h >= 0.5
                              ? "text-[#ea580c]"
                              : a.peak_lifr_12h >= 0.3
                                ? "text-[#2563eb]"
                                : "text-[#737373]"
                          }`}
                        >
                          {(a.peak_lifr_12h * 100).toFixed(0)}%
                        </span>
                        <ChevronRight
                          className="h-3.5 w-3.5 text-[#a1a1aa] transition-transform duration-150 group-hover:translate-x-0.5"
                          strokeWidth={1.5}
                        />
                      </div>
                    </button>
                  );
                })}
              </div>
            </section>
          </div>
        )}

        {snapshot && tab === "airport" && activeAirport && (
          <div className="space-y-4">
            <section className="rounded-xl border border-black/8 bg-white p-5">
              <div className="flex flex-col gap-4 sm:flex-row sm:items-start sm:justify-between sm:gap-6">
                <div className="min-w-0 flex-1">
                  <div className="flex flex-wrap items-center gap-3">
                    <select
                      aria-label="Airport"
                      value={activeAirport.icao}
                      onChange={(e) => setSelectedIcao(e.target.value)}
                      className="rounded-lg border border-black/12 bg-white px-3 py-1.5 font-mono text-sm font-medium text-[#141415] outline-none transition-colors duration-150 hover:border-black/25 focus:border-[#141415]"
                    >
                      {Object.values(snapshot.airports).map((a) => (
                        <option key={a.icao} value={a.icao}>
                          {a.icao} — {a.name_en}
                        </option>
                      ))}
                    </select>
                    <span className="font-mono text-xs text-[#737373] tabular-nums">
                      {activeAirport.elevation_m} m
                    </span>
                    {exceptionBadge(activeAirport) && (
                      <span
                        className={`rounded px-1.5 py-0.5 font-mono text-[10px] font-medium ${exceptionBadge(activeAirport)!.cls}`}
                      >
                        {exceptionBadge(activeAirport)!.label}
                      </span>
                    )}
                  </div>
                </div>

                <div className="flex items-baseline gap-8">
                  <div>
                    <div className="text-xs text-[#737373]">12h LIFR peak</div>
                    <div className="mt-0.5 font-mono text-2xl font-medium text-[#ea580c] tabular-nums">
                      {(activeAirport.peak_lifr_12h * 100).toFixed(0)}%
                    </div>
                  </div>
                  <div>
                    <div className="text-xs text-[#737373]">Cycle peak</div>
                    <div className="mt-0.5 font-mono text-2xl font-medium text-[#141415] tabular-nums">
                      {(activeAirport.peak_lifr_48h * 100).toFixed(0)}%
                    </div>
                  </div>
                </div>
              </div>

              <div className="mt-4 space-y-2 border-t border-black/6 pt-4 text-xs">
                <div className="flex gap-3">
                  <span className="w-24 shrink-0 text-[#737373]">METAR (obs)</span>
                  <span className="break-words font-mono text-[#141415]">
                    {activeAirport.current_metar?.raw ?? "No observation within the last 2 h"}
                  </span>
                </div>
                <div className="flex gap-3">
                  <span className="w-24 shrink-0 text-[#737373]">TAF (ICAO)</span>
                  <span className="break-words font-mono text-[#525252]">
                    {activeAirport.current_taf?.raw ?? "No active forecast"}
                  </span>
                </div>
              </div>
            </section>

            <ForecastChart forecast={activeAirport.forecast} />
          </div>
        )}

        {tab === "duel" && (
          <div className="space-y-4">
            {archiveDuel && (
              <section className="rounded-xl border border-black/8 bg-white p-6">
                <div className="flex flex-wrap items-baseline justify-between gap-2">
                  <h2 className="text-sm font-medium text-[#141415]">
                    Reproducible archive comparison vs official TAF
                  </h2>
                  <span className="font-mono text-xs text-[#737373] tabular-nums">
                    {archiveDuel.period_start.slice(0, 10)} – {archiveDuel.period_end.slice(0, 10)}
                    {" · "}
                    {archiveDuel.n_forecast_hour_rows.toLocaleString()} forecast-hour rows (
                    {archiveDuel.n_unique_station_hours.toLocaleString()} unique hours)
                  </span>
                </div>
                <p className="mt-2 text-[13px] text-[#525252] tabular-nums">
                  {(() => {
                    const boot = archiveDuel.bootstrap_day_blocked;
                    const pVal = boot?.p_value_two_sided ?? boot?.p_value_model_better;
                    if (
                      !boot ||
                      !Number.isFinite(boot.n_boot) ||
                      !Number.isFinite(boot.delta_brier_taf_minus_model) ||
                      !Number.isFinite(boot.ci_95_low) ||
                      !Number.isFinite(boot.ci_95_high)
                    ) {
                      return "Frozen model vs official KZ TAF with dbPopTime causality, prior-TAF fallback, and conservative BECMG.";
                    }
                    const pText = Number.isFinite(pVal)
                      ? `, two-sided p = ${pVal!.toFixed(4)}`
                      : "";
                    return `Frozen model vs official KZ TAF with dbPopTime causality, prior-TAF fallback, and conservative BECMG. Day-blocked bootstrap (${boot.n_boot.toLocaleString()} resamples): ΔBrier = +${boot.delta_brier_taf_minus_model.toFixed(5)} (95% CI [${boot.ci_95_low.toFixed(5)}, ${boot.ci_95_high.toFixed(5)}]${pText}).`;
                  })()}
                </p>

                <div className="mt-5 overflow-x-auto">
                  <table className="w-full text-left text-xs tabular-nums">
                    <thead className="border-b border-black/8 text-[#737373]">
                      <tr>
                        <th className="py-2 pr-4 font-normal">Source</th>
                        <th className="py-2 px-3 text-right font-normal">Brier ↓</th>
                        <th className="py-2 px-3 text-right font-normal">LogLoss ↓</th>
                        <th className="py-2 px-3 text-right font-normal">PR-AUC ↑</th>
                        <th className="py-2 pl-3 text-right font-normal">ROC-AUC ↑</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-black/6">
                      {(
                        [
                          ["v2_routed", "Model (v2_routed)", "Frozen on 2025-04-30", true],
                          [
                            "taf_oracle_3state",
                            "TAF optimal (3-state oracle)",
                            `Fit in-sample: CLEAR ${(archiveDuel.oracle_state_rates.clear * 100).toFixed(1)}% / TEMPO ${(archiveDuel.oracle_state_rates.tempo_only * 100).toFixed(1)}% / BASE ${(archiveDuel.oracle_state_rates.base * 100).toFixed(1)}%`,
                            false,
                          ],
                          ["taf_base", "TAF base", "Base forecast only (0.05 / 0.95)", false],
                        ] as const
                      ).map(([key, label, note, hl]) => {
                        const m = archiveDuel.models[key];
                        return (
                          <tr
                            key={key}
                            className={hl ? "font-medium text-[#141415]" : "text-[#525252]"}
                          >
                            <td className="py-3 pr-4">
                              <div>{label}</div>
                              <div className="mt-0.5 text-[11px] font-normal text-[#737373]">
                                {note}
                              </div>
                            </td>
                            <td className="py-3 px-3 text-right font-mono">{m.brier.toFixed(5)}</td>
                            <td className="py-3 px-3 text-right font-mono">{m.log_loss.toFixed(5)}</td>
                            <td className="py-3 px-3 text-right font-mono">{m.pr_auc.toFixed(4)}</td>
                            <td className="py-3 pl-3 text-right font-mono">{m.roc_auc.toFixed(4)}</td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
                <p className="mt-3 font-mono text-[11px] text-[#737373]">
                  Source: scripts/eval_taf_dec2026.py · {archiveDuel.taf_archive_file}
                </p>
              </section>
            )}

            <section className="rounded-xl border border-black/8 bg-white px-6 py-4">
              <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                <span className="text-[#525252]">Live prospective tracker</span>
                <span className="font-mono text-[#737373] tabular-nums">
                  {!scorecard
                    ? "Unavailable"
                    : scorecard.status === "active" && scorecard.overall
                      ? `${scorecard.n_paired_hours} h · Brier ${scorecard.overall.model_brier.toFixed(4)}`
                      : `${scorecard.n_paired_hours} h · ${scorecard.sample_days ?? 0} days (needs 24h / 7d / 10 LIFR)`}
                </span>
              </div>
            </section>
          </div>
        )}

        {tab === "accuracy" && (
          <div className="space-y-4">
            <section className="rounded-xl border border-black/8 bg-white p-6">
              <div className="flex flex-wrap items-baseline justify-between gap-2">
                <h2 className="text-sm font-medium text-[#141415]">Holdout accuracy (LIFR)</h2>
                {backtest?.holdout_start && backtest?.holdout_end && (
                  <span className="font-mono text-xs text-[#737373] tabular-nums">
                    {backtest.holdout_start.slice(0, 7)} – {backtest.holdout_end.slice(0, 7)}
                    {backtest.overall_lifr?.v2_routed?.n
                      ? ` · ${backtest.overall_lifr.v2_routed.n.toLocaleString()} rows`
                      : ""}
                  </span>
                )}
              </div>
              <p className="mt-2 text-[13px] text-[#525252]">
                Holdout period predicting LIFR (visibility &lt;1600 m or ceiling &lt;500 ft). Inspected
                during development; not a blind final test set.
              </p>

              {orderedBacktestRows.length > 0 ? (
                <div className="mt-5 overflow-x-auto">
                  <table className="w-full text-left text-xs tabular-nums">
                    <thead className="border-b border-black/8 text-[#737373]">
                      <tr>
                        <th className="py-2 pr-4 font-normal">Model</th>
                        <th className="py-2 px-3 text-right font-normal">Brier ↓</th>
                        <th className="py-2 px-3 text-right font-normal">Skill vs clim ↑</th>
                        <th className="py-2 px-3 text-right font-normal">PR-AUC ↑</th>
                        <th className="py-2 px-3 text-right font-normal">ROC-AUC ↑</th>
                        <th className="py-2 pl-3 text-right font-normal">ECE ↓</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-black/6">
                      {orderedBacktestRows.map(([name, m]) => (
                        <tr
                          key={name}
                          className={
                            name === "v2_routed" ? "font-medium text-[#141415]" : "text-[#525252]"
                          }
                        >
                          <td className="py-2.5 pr-4">{MODEL_LABELS[name] ?? name}</td>
                          <td className="py-2.5 px-3 text-right font-mono">{m.brier.toFixed(5)}</td>
                          <td className="py-2.5 px-3 text-right font-mono">
                            {(m.bss_vs_clim * 100).toFixed(1)}%
                          </td>
                          <td className="py-2.5 px-3 text-right font-mono">
                            {m.pr_auc != null ? m.pr_auc.toFixed(4) : "—"}
                          </td>
                          <td className="py-2.5 px-3 text-right font-mono">
                            {m.roc_auc != null ? m.roc_auc.toFixed(4) : "—"}
                          </td>
                          <td className="py-2.5 pl-3 text-right font-mono">{m.ece.toFixed(4)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              ) : (
                <p className="mt-4 text-[13px] text-[#737373]">Metrics unavailable</p>
              )}
            </section>

            {reliabilityData.length > 0 && (
              <section className="rounded-xl border border-black/8 bg-white p-6">
                <div className="flex flex-wrap items-baseline justify-between gap-2">
                  <h3 className="text-sm font-medium text-[#141415]">Reliability diagram</h3>
                  <span className="font-mono text-xs text-[#737373]">LIFR calibration</span>
                </div>
                <p className="mt-1 mb-4 text-[12px] text-[#64748b]">
                  A perfectly calibrated model follows the dashed diagonal line.
                </p>
                <div className="h-72 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart
                      data={reliabilityData}
                      margin={{ top: 8, right: 16, bottom: 24, left: 12 }}
                    >
                      <CartesianGrid stroke="#ebedf0" strokeDasharray="3 3" vertical={false} />
                      <XAxis
                        type="number"
                        dataKey="pred"
                        domain={[0, 100]}
                        stroke="#a1a1aa"
                        unit="%"
                        tick={{
                          fontSize: 11,
                          fill: "#64748b",
                          fontFamily: "IBM Plex Mono, monospace",
                        }}
                        tickLine={false}
                        axisLine={{ stroke: "#e2e8f0" }}
                        label={{
                          value: "Predicted probability (%)",
                          position: "insideBottom",
                          offset: -14,
                          style: { fontSize: 11, fill: "#64748b" },
                        }}
                      />
                      <YAxis
                        type="number"
                        domain={[0, 100]}
                        stroke="#a1a1aa"
                        unit="%"
                        tick={{
                          fontSize: 11,
                          fill: "#64748b",
                          fontFamily: "IBM Plex Mono, monospace",
                        }}
                        tickLine={false}
                        axisLine={false}
                        label={{
                          value: "Observed LIFR frequency (%)",
                          angle: -90,
                          position: "insideLeft",
                          style: { textAnchor: "middle", fontSize: 11, fill: "#64748b" },
                          offset: 2,
                        }}
                      />
                      <Tooltip
                        formatter={(value, name) => [
                          value != null ? `${value}%` : "—",
                          name === "obs" ? "Observed LIFR" : "Perfect calibration",
                        ]}
                        labelFormatter={(label) => `Predicted: ${label}%`}
                        contentStyle={{
                          backgroundColor: "#ffffff",
                          borderColor: "rgba(20, 20, 21, 0.12)",
                          borderRadius: "8px",
                          fontSize: "12px",
                          color: "#141415",
                          fontFamily: "IBM Plex Mono, monospace",
                        }}
                      />
                      <Line
                        type="linear"
                        dataKey="ideal"
                        name="ideal"
                        stroke="#94a3b8"
                        strokeDasharray="4 4"
                        dot={false}
                        isAnimationActive={false}
                      />
                      <Line
                        type="linear"
                        dataKey="obs"
                        name="obs"
                        stroke="#0f172a"
                        strokeWidth={2}
                        dot={{ r: 3, fill: "#0f172a" }}
                        connectNulls={false}
                        isAnimationActive={false}
                      />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              </section>
            )}
          </div>
        )}
      </main>

      <footer className="mx-auto max-w-6xl px-6 pb-8 pt-2 text-[11px] text-[#737373]">
        Research prototype · Data: NOAA GFS &amp; ECMWF IFS via dynamical.org (CC BY 4.0), IEM ASOS, AWC
      </footer>
    </div>
  );
}

export default App;
