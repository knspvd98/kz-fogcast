import { useEffect, useRef } from "react";
import L from "leaflet";
import kzGeoJson from "../data/kazakhstan.json";
import type { AirportData } from "../types";

interface Props {
  airports: AirportData[];
  selectedIcao: string;
  onSelect: (icao: string) => void;
}

function markerColor(a: AirportData): string {
  const m = a.current_metar;
  if (m?.cat_low) return "#dc2626";
  if (m?.lifr) return "#ea580c";
  if (m?.ifr_or_worse) return "#ca8a04";
  if (a.peak_lifr_12h >= 0.3) return "#2563eb";
  return "#475569";
}

function buildMaskCoordinates(): L.LatLngExpression[][] {
  const worldRing: L.LatLngExpression[] = [
    [-85, -180],
    [-85, 180],
    [85, 180],
    [85, -180],
  ];
  const holes: L.LatLngExpression[][] = [];
  const feature = (kzGeoJson as GeoJSON.FeatureCollection).features[0];
  const geom = feature?.geometry;
  if (geom?.type === "MultiPolygon") {
    for (const poly of geom.coordinates) {
      if (poly[0]) {
        holes.push(poly[0].map(([lon, lat]) => [lat, lon] as L.LatLngExpression));
      }
    }
  } else if (geom?.type === "Polygon") {
    if (geom.coordinates[0]) {
      holes.push(geom.coordinates[0].map(([lon, lat]) => [lat, lon] as L.LatLngExpression));
    }
  }
  return [worldRing, ...holes];
}

export function KzMap({ airports, selectedIcao, onSelect }: Props) {
  const containerRef = useRef<HTMLDivElement>(null);
  const mapRef = useRef<L.Map | null>(null);
  const layerRef = useRef<L.LayerGroup | null>(null);
  const fittedRef = useRef(false);

  useEffect(() => {
    if (!containerRef.current || mapRef.current) return;
    const map = L.map(containerRef.current, {
      center: [48.0, 66.5],
      zoom: 4,
      zoomControl: true,
    });

    L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", {
      attribution: "&copy; OpenStreetMap",
      maxZoom: 12,
      minZoom: 3,
      className: "kz-map-tiles",
    }).addTo(map);

    // Fade neighboring countries so Kazakhstan stands out clearly
    L.polygon(buildMaskCoordinates(), {
      stroke: false,
      fillColor: "#f4f6f9",
      fillOpacity: 0.72,
      interactive: false,
    }).addTo(map);

    // Crisp outline around Kazakhstan
    L.geoJSON(kzGeoJson as GeoJSON.GeoJsonObject, {
      style: {
        color: "#0f172a",
        weight: 1.5,
        opacity: 0.7,
        fillColor: "#ffffff",
        fillOpacity: 0.08,
      },
      interactive: false,
    }).addTo(map);

    layerRef.current = L.layerGroup().addTo(map);
    mapRef.current = map;

    return () => {
      map.stop();
      map.remove();
      layerRef.current = null;
      mapRef.current = null;
    };
  }, []);

  useEffect(() => {
    const group = layerRef.current;
    const map = mapRef.current;
    if (!group || !map) return;
    group.clearLayers();

    const bounds = L.latLngBounds([]);
    for (const a of airports) {
      bounds.extend([a.lat, a.lon]);
      const isSelected = a.icao === selectedIcao;
      const isHighRisk = a.peak_lifr_12h >= 0.3 || Boolean(a.current_metar?.lifr) || Boolean(a.current_metar?.cat_low);
      const color = markerColor(a);
      const marker = L.circleMarker([a.lat, a.lon], {
        radius: isSelected ? 9 : isHighRisk ? 8 : 6,
        color: isSelected ? "#0f172a" : "#ffffff",
        weight: isSelected ? 2 : 1.5,
        fillColor: color,
        fillOpacity: 0.95,
      });

      const visStr = a.current_metar?.vis_m != null ? `${a.current_metar.vis_m} m` : "no recent METAR";
      const tooltip = document.createElement("div");
      tooltip.style.whiteSpace = "pre-line";
      tooltip.style.fontFamily = "IBM Plex Sans, sans-serif";
      tooltip.style.fontSize = "12px";
      tooltip.style.lineHeight = "1.45";
      tooltip.textContent = `${a.icao} · ${a.name_en}\n12h LIFR risk: ${(a.peak_lifr_12h * 100).toFixed(0)}%\nVisibility: ${visStr}`;
      marker.bindTooltip(tooltip, { direction: "top", offset: [0, -6] });

      if (isHighRisk || isSelected) {
        L.marker([a.lat, a.lon], {
          interactive: false,
          icon: L.divIcon({
            className: "kz-airport-label",
            html: `${a.icao} ${(a.peak_lifr_12h * 100).toFixed(0)}%`,
            iconSize: [72, 14],
            iconAnchor: [-10, 7],
          }),
        }).addTo(group);
      }

      marker.on("click", () => onSelect(a.icao));
      marker.addTo(group);
    }

    if (!fittedRef.current && bounds.isValid()) {
      map.fitBounds(bounds, { padding: [36, 36], maxZoom: 6, animate: false });
      fittedRef.current = true;
    }
  }, [airports, selectedIcao, onSelect]);

  return (
    <div
      ref={containerRef}
      className="h-[468px] w-full overflow-hidden rounded-xl border border-black/8 bg-[#edf2f7]"
    />
  );
}
