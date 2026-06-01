import { expect, test } from "@playwright/test";

test.describe("dashboard", () => {
  test("GPU card renders live data from the backend", async ({ page }) => {
    await page.goto("/");

    // The GpuStatusCard polls /api/gpu. Either a real GPU name shows up, or
    // the "not available" fallback — both prove the proxy + query work.
    const gpuCard = page.locator("text=GPU").first();
    await expect(gpuCard).toBeVisible();

    const available = page.getByText("utilization");
    const unavailable = page.getByText("GPU not available");
    await expect(available.or(unavailable)).toBeVisible();
  });

  test("quick action links are present", async ({ page }) => {
    await page.goto("/");
    await expect(page.getByRole("link", { name: /Manage datasets/ })).toBeVisible();
    await expect(page.getByRole("link", { name: /Start new LoRA training/ })).toBeVisible();
    await expect(page.getByRole("link", { name: /View trained adapters/ })).toBeVisible();
  });
});
