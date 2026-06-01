import { expect, test } from "@playwright/test";

import { pngFile, txtFile } from "./helpers";

test.describe("datasets CRUD + caption upload", () => {
  test.beforeEach(async ({ page }) => {
    page.on("dialog", (d) => d.accept());
  });

  test("create, upload images + caption, counts update, delete", async ({ page }) => {
    const name = `e2e_ds_${Date.now()}`;
    await page.goto("/datasets");

    // Create
    await page.getByPlaceholder("my_style_dataset").fill(name);
    await page.getByRole("button", { name: "Create" }).click();
    const row = page.getByRole("row").filter({ hasText: name });
    await expect(row).toBeVisible();

    // Newly created dataset is auto-selected → upload section appears
    await expect(page.getByRole("heading", { name: /Upload to/ })).toBeVisible();

    // Upload 3 images + 1 caption via the hidden file input
    const input = page.locator('input[type="file"]');
    await input.setInputFiles([
      pngFile("a.png"),
      pngFile("b.png"),
      pngFile("c.png"),
      txtFile("a.txt", "a photo in sks style"),
    ]);

    // Upload result line confirms counts
    await expect(page.getByText(/Added 4 ·/)).toBeVisible();

    // Table reflects 3 images + 1 caption
    await expect(row.getByRole("cell").nth(2)).toHaveText("3"); // Images
    await expect(row.getByRole("cell").nth(3)).toHaveText("1"); // Captions

    // Delete
    await row.getByRole("button", { name: "Delete" }).click();
    await expect(page.getByRole("row").filter({ hasText: name })).toHaveCount(0);
  });

  test("create button disabled on empty name", async ({ page }) => {
    await page.goto("/datasets");
    await expect(page.getByRole("button", { name: "Create" })).toBeDisabled();
  });
});
