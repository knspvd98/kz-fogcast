import { readFileSync } from "node:fs";
import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";

export default defineConfig(({ command }) => ({
  base: process.env.VITE_BASE_PATH || "/",
  plugins: [
    react(),
    tailwindcss(),
    {
      name: "current-snapshots",
      generateBundle() {
        for (const name of ["latest", "holdout_metrics", "scorecard", "dec2026_taf_duel"]) {
          const fileName = `snapshots/${name}.json`;
          this.emitFile({ type: "asset", fileName, source: readFileSync(`../public/${fileName}`) });
        }
      },
    },
  ],
  publicDir: command === "serve" ? "../public" : false,
  server: { port: 5173, proxy: { "/api": "http://localhost:8000" } },
}));
