import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// In dev, the API runs on :8000 (uv run fastapi dev api/main.py) and Vite proxies /api to it.
// In production, FastAPI serves the built files from web/dist, so the app is same-origin.
export default defineConfig({
  plugins: [react()],
  server: { proxy: { "/api": "http://127.0.0.1:8000" } },
});
