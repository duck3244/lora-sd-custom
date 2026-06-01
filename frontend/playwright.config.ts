import { defineConfig, devices } from "@playwright/test";

/**
 * E2E config. Boots BOTH servers automatically:
 *  - backend FastAPI on :8000 (torch 미import, 빠르게 기동) with an isolated
 *    LORASD_API_DATA_ROOT so tests never touch real datasets/jobs.
 *  - Vite dev server on :5173 (proxies /api → :8000).
 *
 * Run:  npm run e2e          (deterministic UI suite, no GPU)
 *       E2E_GPU=1 npm run e2e (also runs the full train→generate GPU flow)
 */

const PROJECT_ROOT = new URL("..", import.meta.url).pathname;
const PY = `${process.env.HOME}/miniconda3/envs/py311_pt/bin/python`;
const DATA_ROOT = process.env.LORASD_E2E_DATA_ROOT ?? "/tmp/lorasd_e2e_data";
// SDXL GPU 풀 플로우는 실제 SDXL-base(13GB·8GB OOM) 대신 캐시된 tiny-SDXL을 쓴다.
// arch=sdxl 학습/추론의 실제 API·워커·SSE 경로를 빠르게 검증하기 위함.
const TINY_SDXL = "hf-internal-testing/tiny-stable-diffusion-xl-pipe";

export default defineConfig({
  testDir: "./e2e",
  fullyParallel: false,
  workers: 1,
  forbidOnly: !!process.env.CI,
  retries: 0,
  reporter: [["list"]],
  timeout: 30_000,
  expect: { timeout: 10_000 },
  use: {
    baseURL: "http://127.0.0.1:5173",
    trace: "retain-on-failure",
    screenshot: "only-on-failure",
  },
  projects: [{ name: "chromium", use: { ...devices["Desktop Chrome"] } }],
  webServer: [
    {
      command: `bash -c 'cd ${PROJECT_ROOT} && LORASD_API_DATA_ROOT=${DATA_ROOT} LORASD_EXTERNAL_MODELS_DIR=${DATA_ROOT}/external LORASD_DEFAULT_SDXL=${TINY_SDXL} ${PY} -m uvicorn backend.api.app:app --host 127.0.0.1 --port 8000'`,
      url: "http://127.0.0.1:8000/api/health",
      reuseExistingServer: !process.env.CI,
      timeout: 60_000,
    },
    {
      command: "npm run dev",
      url: "http://127.0.0.1:5173",
      reuseExistingServer: !process.env.CI,
      timeout: 60_000,
    },
  ],
});
