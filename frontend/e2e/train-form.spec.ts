import { expect, test } from "@playwright/test";

test.describe("train form", () => {
  test("start disabled until a dataset is chosen", async ({ page }) => {
    await page.goto("/train/new");
    await expect(page.getByRole("button", { name: "Start training" })).toBeDisabled();
  });

  test("selecting SDXL warns about 8GB but keeps LyCORIS + TE available", async ({ page }) => {
    await page.goto("/train/new");

    const adapter = page.getByLabel("Adapter type");
    await page.getByLabel("Base architecture").selectOption("sdxl");

    // 8GB warning shows...
    await expect(page.getByText(/SDXL 학습은 RTX 4060 8GB/)).toBeVisible();
    // ...but SDXL now supports LyCORIS + TE LoRA, so the controls stay usable.
    await expect(adapter).toBeEnabled();
    await adapter.selectOption("lokr");
    await expect(adapter).toHaveValue("lokr");
    await expect(page.getByLabel("LoKr decompose factor")).toBeVisible();
    await expect(page.locator("#train_te")).toBeEnabled();
  });

  test("character preset fills rank/LR and enables TE LoRA", async ({ page }) => {
    await page.goto("/train/new");
    await page.getByLabel("Preset").selectOption("character");

    await expect(page.getByLabel("LoRA rank")).toHaveValue("32");
    await expect(page.getByLabel("Learning rate")).toHaveValue("0.00005");
    await expect(page.locator("#train_te")).toBeChecked();
  });

  test("LoKr adapter reveals decompose-factor field; preset sets factor 8", async ({ page }) => {
    await page.goto("/train/new");

    // Manually choosing LoKr (sd15 path) shows the factor field
    await page.getByLabel("Adapter type").selectOption("lokr");
    await expect(page.getByLabel("LoKr decompose factor")).toBeVisible();

    // character_lokr preset sets the factor to 8
    await page.getByLabel("Preset").selectOption("character_lokr");
    await expect(page.getByLabel("LoKr decompose factor")).toHaveValue("8");
  });

  test("style preset enables caption usage", async ({ page }) => {
    await page.goto("/train/new");
    await page.getByLabel("Preset").selectOption("style");
    await expect(page.locator("#use_captions")).toBeChecked();
    await expect(page.locator("#train_te")).not.toBeChecked();
  });
});
