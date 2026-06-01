import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
// 백엔드(backend.api.app)는 127.0.0.1:8000 에서 동작 (scripts/dev_backend.sh).
export default defineConfig({
    plugins: [react()],
    server: {
        port: 5173,
        proxy: {
            "/api": {
                target: "http://127.0.0.1:8000",
                changeOrigin: true,
            },
        },
    },
});
