import { expect, test, type Page } from "@playwright/test";

import { pngFile, wipeServerState } from "./helpers";

/**
 * Real GPU SDXL happy-path through the browser: dataset → train (tiny SDXL) →
 * model appears → generate → image. Skipped unless E2E_GPU=1.
 *
 * The backend is launched with LORASD_DEFAULT_SDXL=tiny-stable-diffusion-xl-pipe
 * (see playwright.config.ts) so arch=sdxl exercises the real API/worker/SSE path
 * without the 13GB SDXL-base download or 8GB OOM.
 *
 * Two variants cover both new code paths:
 *   - lora        → diffusers save_lora_weights / load_lora_weights (SDXL)
 *   - lokr + TE   → LyCORIS-SDXL + text-encoder LoRA on BOTH encoders,
 *                   PEFT-native save + load (the headline of this stage)
 */

type Variant = { name: string; adapter: "lora" | "lokr"; te: boolean };

const VARIANTS: Variant[] = [
  { name: "lora", adapter: "lora", te: false },
  { name: "lokr+TE", adapter: "lokr", te: true },
];

async function makeDataset(page: Page, name: string) {
  await page.goto("/datasets");
  await page.getByPlaceholder("my_style_dataset").fill(name);
  await page.getByRole("button", { name: "Create" }).click();
  await expect(page.getByRole("heading", { name: /Upload to/ })).toBeVisible();
  await page
    .locator('input[type="file"]')
    .setInputFiles([pngFile("1.png"), pngFile("2.png"), pngFile("3.png")]);
  await expect(page.getByText(/Added 3 ·/)).toBeVisible();
}

test.describe("SDXL full flow (GPU)", () => {
  test.skip(!process.env.E2E_GPU, "set E2E_GPU=1 to run the real SDXL train→generate flow");
  test.setTimeout(12 * 60_000);

  // Leave the shared backend with an empty models/datasets list for the
  // deterministic "empty state" tests that run afterwards.
  test.afterEach(async ({ request }) => {
    await wipeServerState(request);
  });

  for (const v of VARIANTS) {
    test(`SDXL ${v.name}: train → model → generate`, async ({ page }) => {
      page.on("dialog", (d) => d.accept());
      const name = `e2e_sdxl_${v.adapter}_${Date.now()}`;

      // 1) Dataset
      await makeDataset(page, name);

      // 2) Train — SDXL + variant adapter/TE, tiny steps & resolution for speed
      await page.goto("/train/new");
      await page.getByLabel("Preset").selectOption("fast");
      await page.getByLabel("Base architecture").selectOption("sdxl");
      await page.getByLabel("Adapter type").selectOption(v.adapter);
      if (v.te) await page.locator("#train_te").check();
      await page.getByLabel("Resolution").selectOption("256");
      await page.getByLabel("Max train steps").fill("4");

      const dsSelect = page.getByLabel("Dataset");
      const dsValue = await dsSelect.locator("option", { hasText: name }).getAttribute("value");
      await dsSelect.selectOption(dsValue!);

      // SDXL OOM warning is shown but must not block submission
      await expect(page.getByText(/SDXL 학습은 RTX 4060 8GB/)).toBeVisible();

      // Start. A lingering inference subprocess from a prior test can still own
      // the single GPU → POST /train returns 409 and we stay on /train/new.
      // Retry the click until it navigates (the GPU frees within seconds).
      await expect(async () => {
        if (page.url().endsWith("/train/new")) {
          await page.getByRole("button", { name: "Start training" }).click();
        }
        await expect(page).toHaveURL(/\/train\/[a-f0-9]+$/, { timeout: 3000 });
      }).toPass({ timeout: 90_000 });

      // 3) Train Live → completion. Capture the job id from the URL.
      const jobId = page.url().split("/").pop()!;
      await expect(page.getByText("completed", { exact: false })).toBeVisible({
        timeout: 10 * 60_000,
      });

      // 4) Model (this exact job) shows up — reload /models until present.
      await expect
        .poll(
          async () => {
            await page.goto("/models");
            return page.getByRole("row").filter({ hasText: jobId }).count();
          },
          { timeout: 60_000, intervals: [2000] },
        )
        .toBeGreaterThan(0);
      // arch badge confirms it's an SDXL adapter
      await expect(
        page.getByRole("row").filter({ hasText: jobId }).getByText("sdxl", { exact: false }),
      ).toBeVisible();

      // 5) Generate one small image from THIS model
      await page.goto("/generate");
      await page.getByLabel("Model").selectOption(jobId);
      await page.getByLabel(/Prompts/).fill("a photo of sks subject");
      await page.getByLabel("Inference steps").fill("4");
      await page.getByLabel("Height").selectOption("256");
      await page.getByLabel("Width").selectOption("256");
      await page.getByRole("button", { name: "Generate" }).click();

      await expect(page.locator("img").first()).toBeVisible({ timeout: 6 * 60_000 });
    });
  }
});
