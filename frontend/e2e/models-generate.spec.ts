import { expect, test } from "@playwright/test";

test.describe("models + generate (no trained adapters)", () => {
  test("models page shows empty state", async ({ page }) => {
    await page.goto("/models");
    await expect(page.getByText(/아직 학습된 어댑터가 없습니다/)).toBeVisible();
  });

  test("generate page warns when no models and shows safety note + lora scale", async ({
    page,
  }) => {
    await page.goto("/generate");
    await expect(page.getByText(/완성된 어댑터가 없습니다/)).toBeVisible();
    await expect(page.getByText(/타인 권리를\s*침해하는 용도/)).toBeVisible();

    // Core controls render
    await expect(page.getByLabel("LoRA scale")).toBeVisible();
    await expect(page.getByLabel(/Prompts/)).toBeVisible();

    // With no model selectable, Generate stays disabled
    await expect(page.getByRole("button", { name: "Generate" })).toBeDisabled();
  });
});
