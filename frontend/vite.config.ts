import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

const apiRoutes = ["health", "map", "predict", "explore", "resolve", "resolve/suggestions", "conformer", "mutate", "structure", "benchmarks", "blend"];

export default defineConfig({
  plugins: [react()],
  server: {
    host: "127.0.0.1",
    port: 5173,
    proxy: Object.fromEntries(apiRoutes.map((route) => ["/" + route, "http://127.0.0.1:8000"])),
  },
  build: {
    outDir: "dist",
    sourcemap: false,
    chunkSizeWarningLimit: 1200,
    rollupOptions: { output: { manualChunks: { three: ["three", "@react-three/fiber", "@react-three/drei"] } } },
  },
});
