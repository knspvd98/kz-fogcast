import {
  Area,
  CartesianGrid,
  ComposedChart,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { ForecastPoint } from "../types";

interface Props {
  forecast: ForecastPoint[];
}

const tooltipStyle = {
  backgroundColor: "#ffffff",
  borderColor: "rgba(20, 20, 21, 0.12)",
  borderRadius: "8px",
  boxShadow: "0 4px 16px rgba(0, 0, 0, 0.08)",
  fontSize: "12px",
  color: "#141415",
  fontFamily: "IBM Plex Mono, monospace",
};

export function ForecastChart({ forecast }: Props) {
  const data = forecast.map((p) => ({
    label: `${p.valid_utc.slice(5, 10)} ${p.valid_utc.slice(11, 13)}Z`,
    catLowPct: p.p_cat_low != null ? Math.round(p.p_cat_low * 100) : null,
    lifrPct: p.p_lifr != null ? Math.round(p.p_lifr * 100) : null,
    ifrPct: p.p_ifr != null ? Math.round(p.p_ifr * 100) : null,
    tafLifr: p.taf_any_lifr === null ? null : p.taf_any_lifr ? 100 : 0,
    inv: p.inv_80m_2m != null ? Math.round(p.inv_80m_2m * 10) / 10 : null,
    dewDep: p.dew_dep != null ? Math.round(p.dew_dep * 10) / 10 : null,
    ws10: p.ws_10m != null ? Math.round(p.ws_10m * 10) / 10 : null,
  }));

  return (
    <div className="space-y-4">
      <section className="rounded-xl border border-black/8 bg-white p-5">
        <div className="mb-4 flex flex-wrap items-baseline justify-between gap-2">
          <h3 className="text-sm font-medium text-[#141415]">Probabilities vs TAF</h3>
          <span className="font-mono text-xs text-[#737373] tabular-nums">
            {forecast.length} h · UTC
          </span>
        </div>
        <div className="h-[320px] w-full">
          <ResponsiveContainer width="100%" height="100%">
            <ComposedChart data={data} margin={{ top: 8, right: 12, bottom: 8, left: 4 }}>
              <CartesianGrid stroke="#ebedf0" strokeDasharray="3 3" vertical={false} />
              <XAxis
                dataKey="label"
                stroke="#a1a1aa"
                tick={{ fontSize: 11, fill: "#64748b", fontFamily: "IBM Plex Mono, monospace" }}
                tickLine={false}
                axisLine={{ stroke: "#e2e8f0" }}
                minTickGap={28}
              />
              <YAxis
                stroke="#a1a1aa"
                tick={{ fontSize: 11, fill: "#64748b", fontFamily: "IBM Plex Mono, monospace" }}
                tickLine={false}
                axisLine={false}
                domain={[0, 100]}
                unit="%"
                label={{
                  value: "Probability (%)",
                  angle: -90,
                  position: "insideLeft",
                  style: { textAnchor: "middle", fontSize: 11, fill: "#64748b" },
                  offset: 6,
                }}
              />
              <Tooltip contentStyle={tooltipStyle} />
              <Legend wrapperStyle={{ fontSize: "12px", paddingTop: "8px" }} iconType="plainline" />
              <Area
                type="linear"
                dataKey="ifrPct"
                name="IFR (<5000 m / <1000 ft)"
                stroke="#ca8a04"
                strokeWidth={1.5}
                fill="#eab308"
                fillOpacity={0.08}
                isAnimationActive={false}
              />
              <Area
                type="linear"
                dataKey="lifrPct"
                name="LIFR (<1600 m / <500 ft)"
                stroke="#ea580c"
                strokeWidth={2}
                fill="#f97316"
                fillOpacity={0.14}
                isAnimationActive={false}
              />
              <Area
                type="linear"
                dataKey="catLowPct"
                name="CAT-LOW (<800 m / <200 ft)"
                stroke="#dc2626"
                strokeWidth={1.5}
                fill="#ef4444"
                fillOpacity={0.18}
                isAnimationActive={false}
              />
              <Line
                type="stepAfter"
                dataKey="tafLifr"
                name="TAF LIFR (binary 0/100%)"
                stroke="#0f172a"
                strokeWidth={1.5}
                strokeDasharray="4 3"
                dot={false}
                connectNulls={false}
                isAnimationActive={false}
              />
            </ComposedChart>
          </ResponsiveContainer>
        </div>
      </section>

      <section className="rounded-xl border border-black/8 bg-white p-5">
        <div className="mb-4 flex flex-wrap items-baseline justify-between gap-2">
          <h3 className="text-sm font-medium text-[#141415]">Atmospheric drivers</h3>
          <span className="font-mono text-xs text-[#737373]">°C · m/s</span>
        </div>
        <div className="h-[220px] w-full">
          <ResponsiveContainer width="100%" height="100%">
            <LineChart data={data} margin={{ top: 8, right: 12, bottom: 8, left: 4 }}>
              <CartesianGrid stroke="#ebedf0" strokeDasharray="3 3" vertical={false} />
              <XAxis
                dataKey="label"
                stroke="#a1a1aa"
                tick={{ fontSize: 11, fill: "#64748b", fontFamily: "IBM Plex Mono, monospace" }}
                tickLine={false}
                axisLine={{ stroke: "#e2e8f0" }}
                minTickGap={28}
              />
              <YAxis
                stroke="#a1a1aa"
                tick={{ fontSize: 11, fill: "#64748b", fontFamily: "IBM Plex Mono, monospace" }}
                tickLine={false}
                axisLine={false}
                label={{
                  value: "°C / m/s",
                  angle: -90,
                  position: "insideLeft",
                  style: { textAnchor: "middle", fontSize: 11, fill: "#64748b" },
                  offset: 6,
                }}
              />
              <Tooltip contentStyle={tooltipStyle} />
              <Legend wrapperStyle={{ fontSize: "12px", paddingTop: "8px" }} iconType="plainline" />
              <Line
                type="linear"
                dataKey="inv"
                name="Inversion T80 − T2 (°C)"
                stroke="#dc2626"
                strokeWidth={1.5}
                dot={false}
                isAnimationActive={false}
              />
              <Line
                type="linear"
                dataKey="dewDep"
                name="Dew point spread T − Td (°C)"
                stroke="#2563eb"
                strokeWidth={1.5}
                dot={false}
                isAnimationActive={false}
              />
              <Line
                type="linear"
                dataKey="ws10"
                name="Wind 10 m (m/s)"
                stroke="#475569"
                strokeWidth={1.5}
                dot={false}
                isAnimationActive={false}
              />
            </LineChart>
          </ResponsiveContainer>
        </div>
      </section>
    </div>
  );
}
