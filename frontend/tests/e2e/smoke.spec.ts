import { test, expect } from "@playwright/test";

test("home renders portal heading", async ({ page }) => {
  await page.goto("/");
  await expect(page).toHaveTitle(/.+/);
});

test("search page renders shortcuts", async ({ page }) => {
  await page.goto("/search");
  await expect(page.getByText("検索ん", { exact: false })).toBeVisible();
  await expect(page.getByText("規程を調べる")).toBeVisible();
  await expect(page.getByText("議事録を探す")).toBeVisible();
});

test("admin page renders db status section", async ({ page }) => {
  await page.goto("/admin");
  await expect(page.getByText("管理コンソール")).toBeVisible();
  await expect(page.getByText("DB 状態", { exact: false })).toBeVisible();
});
