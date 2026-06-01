import { expect, test } from "@playwright/test";

test.describe("navigation", () => {
  test("sidebar routes to every page", async ({ page }) => {
    await page.goto("/");
    await expect(page.getByRole("heading", { name: "Dashboard" })).toBeVisible();

    // Brand + subtitle in the sidebar
    await expect(page.getByText("LoRA SD Studio")).toBeVisible();

    // Scope to the sidebar so dashboard quick-action links don't collide.
    const nav = page.locator("aside");

    await nav.getByRole("link", { name: "Datasets", exact: true }).click();
    await expect(page).toHaveURL(/\/datasets$/);
    await expect(page.getByRole("heading", { level: 1, name: "Datasets" })).toBeVisible();

    await nav.getByRole("link", { name: "Train", exact: true }).click();
    await expect(page).toHaveURL(/\/train\/new$/);
    await expect(page.getByRole("heading", { level: 1, name: "Start new training" })).toBeVisible();

    await nav.getByRole("link", { name: "Models", exact: true }).click();
    await expect(page).toHaveURL(/\/models$/);
    await expect(page.getByRole("heading", { level: 1, name: "Trained adapters" })).toBeVisible();

    await nav.getByRole("link", { name: "Generate", exact: true }).click();
    await expect(page).toHaveURL(/\/generate$/);
    await expect(page.getByRole("heading", { level: 1, name: "Generate" })).toBeVisible();
  });
});
