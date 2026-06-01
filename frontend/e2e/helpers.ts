import { expect, type APIRequestContext, type Page } from "@playwright/test";

/** A minimal valid 1x1 PNG (the upload endpoint only checks the suffix/size). */
const PNG_1x1_BASE64 =
  "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==";

export function pngFile(name: string) {
  return {
    name,
    mimeType: "image/png",
    buffer: Buffer.from(PNG_1x1_BASE64, "base64"),
  };
}

export function txtFile(name: string, text: string) {
  return { name, mimeType: "text/plain", buffer: Buffer.from(text, "utf-8") };
}

/** Create a dataset through the UI and return its name; leaves you on /datasets. */
export async function createDataset(page: Page, name: string) {
  await page.goto("/datasets");
  await page.getByPlaceholder("my_style_dataset").fill(name);
  await page.getByRole("button", { name: "Create" }).click();
  // The new dataset row appears in the table.
  await expect(page.getByRole("cell", { name, exact: true })).toBeVisible();
}

/** Delete every dataset row (cleanup). Handles the confirm() dialog. */
export async function deleteAllDatasets(page: Page) {
  page.on("dialog", (d) => d.accept());
  await page.goto("/datasets");
  while (await page.getByRole("button", { name: "Delete" }).count()) {
    await page.getByRole("button", { name: "Delete" }).first().click();
    await page.waitForTimeout(200);
  }
}

/**
 * Reset shared backend state via the API: delete all train jobs (each completed
 * job is a "model") and all datasets. GPU tests call this in afterEach so the
 * deterministic "empty state" tests still see an empty models/datasets list.
 * Best-effort — a still-running job 409s and is skipped.
 */
export async function wipeServerState(request: APIRequestContext) {
  const jobs = await (await request.get("/api/train")).json().catch(() => ({ jobs: [] }));
  for (const j of jobs.jobs ?? []) {
    await request.delete(`/api/train/${j.id}`).catch(() => {});
  }
  const inf = await (await request.get("/api/inference")).json().catch(() => ({ jobs: [] }));
  for (const j of inf.jobs ?? []) {
    await request.delete(`/api/inference/${j.id}`).catch(() => {});
  }
  const ds = await (await request.get("/api/datasets")).json().catch(() => ({ datasets: [] }));
  for (const d of ds.datasets ?? []) {
    await request.delete(`/api/datasets/${d.id}`).catch(() => {});
  }
}
