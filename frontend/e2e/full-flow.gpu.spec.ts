import { expect, test } from "@playwright/test";

import { pngFile, wipeServerState } from "./helpers";

/**
 * Real GPU happy-path: dataset → train (tiny) → model appears → generate → image.
 * Skipped unless E2E_GPU=1, since it loads the SD1.5 base model and runs CUDA.
 * Uses the backend default base model (cached CompVis/stable-diffusion-v1-4).
 */
test.describe("full flow (GPU)", () => {
  test.skip(!process.env.E2E_GPU, "set E2E_GPU=1 to run the real train→generate flow");
  test.setTimeout(10 * 60_000);

  // GPU tests share one backend data root with the deterministic suite; wipe the
  // jobs/datasets they create so the "empty state" tests still see an empty list.
  test.afterEach(async ({ request }) => {
    await wipeServerState(request);
  });

  test("train a tiny LoRA then generate from it", async ({ page }) => {
    page.on("dialog", (d) => d.accept());
    const name = `e2e_gpu_${Date.now()}`;

    // 1) Dataset with a few images
    await page.goto("/datasets");
    await page.getByPlaceholder("my_style_dataset").fill(name);
    await page.getByRole("button", { name: "Create" }).click();
    await expect(page.getByRole("heading", { name: /Upload to/ })).toBeVisible();
    await page
      .locator('input[type="file"]')
      .setInputFiles([pngFile("1.png"), pngFile("2.png"), pngFile("3.png")]);
    await expect(page.getByText(/Added 3 ·/)).toBeVisible();

    // 2) Train — fast preset, then trim steps for speed
    await page.goto("/train/new");
    await page.getByLabel("Preset").selectOption("fast");
    const dsSelect = page.getByLabel("Dataset");
    const dsValue = await dsSelect.locator("option", { hasText: name }).getAttribute("value");
    await dsSelect.selectOption(dsValue!);
    await page.getByLabel("Max train steps").fill("4");

    // Start. Another GPU test's inference may still own the single GPU → 409.
    // Retry the click until it navigates (the GPU frees within seconds).
    await expect(async () => {
      if (page.url().endsWith("/train/new")) {
        await page.getByRole("button", { name: "Start training" }).click();
      }
      await expect(page).toHaveURL(/\/train\/[a-f0-9]+$/, { timeout: 3000 });
    }).toPass({ timeout: 90_000 });

    // 3) Train Live → wait for completion. Capture this job's id.
    const jobId = page.url().split("/").pop()!;
    await expect(page.getByText("completed", { exact: false })).toBeVisible({
      timeout: 9 * 60_000,
    });

    // 4) THIS job's model shows up (poll by job id, not a generic "LORA" — other
    // tests may have left lora models). Models page only fetches on mount → reload.
    await expect
      .poll(
        async () => {
          await page.goto("/models");
          return page.getByRole("row").filter({ hasText: jobId }).count();
        },
        { timeout: 60_000, intervals: [2000] },
      )
      .toBeGreaterThan(0);

    // 5) Generate one image from THIS model (select explicitly, don't rely on auto)
    await page.goto("/generate");
    await page.getByLabel("Model").selectOption(jobId);
    await page.getByLabel(/Prompts/).fill("a photo of sks subject");
    await page.getByLabel("Inference steps").fill("4");
    await page.getByRole("button", { name: "Generate" }).click();

    // First image streams into the grid
    await expect(page.locator("img").first()).toBeVisible({ timeout: 5 * 60_000 });
  });
});
