import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// Üretimde arayüz FastAPI tarafından aynı adresten sunulur (base "./").
export default defineConfig({
  plugins: [react()],
  base: "./",
  server: { port: 5173 },
  test: { environment: "node" },
} as any);
