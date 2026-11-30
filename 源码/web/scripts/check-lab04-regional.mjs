/** Regional release acceptance on a live website. No model training. */
import assert from "node:assert/strict";
import { readFile, writeFile, mkdir } from "node:fs/promises";
import { join } from "node:path";
import { tmpdir } from "node:os";
import ts from "typescript";
import { chromium } from "playwright";
import AxeBuilder from "@axe-core/playwright";
const base = process.env.LAB04_TEST_URL || "http://127.0.0.1:8765";
const output =
  process.env.LAB04_SCREENSHOTS || join(tmpdir(), "lab04-regional-web");
await mkdir(output, { recursive: true });
async function contract(file) {
  const source = await readFile(new URL(file, import.meta.url), "utf8");
  const { outputText } = ts.transpileModule(source, {
    compilerOptions: {
      module: ts.ModuleKind.ESNext,
      target: ts.ScriptTarget.ES2022,
    },
  });
  return import(
    "data:text/javascript;base64," + Buffer.from(outputText).toString("base64")
  );
}
const { validSnapshot } = await contract(
  "../src/lab-four/snapshot-contract.ts",
);
const { validEpisode } = await contract("../src/lab-four/presentation.ts");
const reference = process.env.LAB04_REGIONAL_REFERENCE
  ? JSON.parse(await readFile(process.env.LAB04_REGIONAL_REFERENCE, "utf8"))
  : null;
const browser = await chromium.launch({
  headless: true,
  executablePath: process.env.PLAYWRIGHT_EXECUTABLE_PATH || undefined,
});
const context = await browser.newContext({
  viewport: { width: 1366, height: 900 },
});
const page = await context.newPage();
page.setDefaultTimeout(30000);
const errors = [];
page.on("pageerror", (e) => errors.push(e.message));
try {
  const snapshot = await (
    await page.request.get(base + "/api/labs/lab04/snapshot")
  ).json();
  assert.equal(validSnapshot(snapshot), true, "real snapshot contract");
  assert.equal(snapshot.regional_extension.available, true);
  assert.equal(snapshot.verification.extension_tasks, 7200);
  for (const shot of [1, 5]) {
    const row = snapshot.comparisons.find(
      (r) => r.method === "regional" && r.shot === shot,
    );
    assert.equal(row.episodes, 600);
    assert.ok(
      Math.abs(row.accuracy - (shot === 1 ? 33467 : 37189) / 45000) < 1e-12,
    );
  }
  await page.goto(base + "/#/labs/lab04/inference");
  await page.locator(".lab4-setup").waitFor();
  assert.equal(
    await page
      .getByRole("combobox", { name: "分类方案", exact: true })
      .inputValue(),
    "regional",
  );
  assert.match(
    await page.locator(".lab4-benchmark-hint").innerText(),
    /82.64%/,
  );
  for (const shot of [1, 5]) {
    await page
      .locator(".lab4-shot-cards button")
      .nth(shot === 1 ? 0 : 1)
      .click();
    await page
      .getByRole("textbox", { name: "任务种子", exact: true })
      .fill("20261124");
    const pending = page.waitForResponse(
      (r) =>
        r.url().endsWith("/api/labs/lab04/run") &&
        r.request().method() === "POST",
      { timeout: 240000 },
    );
    await page
      .getByRole("button", { name: "运行分类任务", exact: true })
      .click();
    const response = await pending;
    assert.equal(response.status(), 200);
    const result = await response.json();
    assert.equal(validEpisode(result), true, "real regional episode contract");
    assert.equal(result.calibration, "regional");
    assert.equal(result.correct, shot === 1 ? 56 : 64);
    assert.equal(
      result.artifact_revision,
      snapshot.provenance.artifact_revision,
    );
    assert.equal(
      result.checkpoint_sha256,
      snapshot.regional_extension.checkpoint_sha256,
    );
    assert.equal(result.config.parameters, 2494208);
    assert.equal(result.config.external_pretraining, false);
    assert.equal(result.decision_rule, "balanced_capacity");
    assert.equal(result.prototype_role, "descriptive_class_centers");
    assert.equal(result.support.length, shot * 5);
    assert.equal(result.queries.length, 75);
    for (const c of result.classes)
      assert.equal(
        result.queries.filter((q) => q.predicted_id === c.id).length,
        15,
      );
    assert.ok(
      result.queries.some(
        (q) => q.probabilities.filter((p) => p > 0 && p < 1).length > 1,
      ),
    );
    if (reference) {
      const ref = reference[String(shot)];
      assert.deepEqual(
        result.support.map((q) => q.id),
        ref.support_ids,
      );
      assert.deepEqual(
        result.queries.map((q) => q.id),
        ref.query_ids,
      );
      assert.deepEqual(
        result.queries.map((q) =>
          result.classes.findIndex((c) => c.id === q.predicted_id),
        ),
        ref.predictions,
      );
    }
    await page.waitForFunction(
      () => !document.querySelector(".lab4-run").disabled,
    );
    assert.match(
      await page.locator(".lab4-result-heading").innerText(),
      /ResNet12＋局部匹配/,
    );
    assert.match(
      await page.locator(".lab4-metrics").innerText(),
      shot === 5 ? /85.3%/ : /74.7%/,
    );
    assert.match(
      await page.locator(".lab4-benchmark-hint").innerText(),
      shot === 5 ? /82.64%/ : /74.37%/,
    );
    await writeFile(
      join(output, "regional-" + shot + "shot.json"),
      JSON.stringify(result),
    );
    console.log(
      "PASS regional " +
        shot +
        "-shot: " +
        result.correct +
        "/75, live scores and released predictions agree",
    );
  }
  const downloadPending = page.waitForEvent("download");
  await page.getByRole("button", { name: "导出记录", exact: true }).click();
  const download = await downloadPending;
  const exported = JSON.parse(await readFile(await download.path(), "utf8"));
  assert.equal(exported.runs.at(-1).result.calibration, "regional");
  assert.equal(exported.runs.at(-1).result.correct, 64);
  for (const width of [320, 390, 1366]) {
    await page.setViewportSize({ width, height: 900 });
    await page.locator(".lab4-result-summary").scrollIntoViewIfNeeded();
    assert.equal(
      await page.evaluate(
        () => document.documentElement.scrollWidth <= innerWidth + 1,
      ),
      true,
    );
    const audit = await new AxeBuilder({ page })
      .include(".lab4-page")
      .analyze();
    assert.deepEqual(
      audit.violations.map((v) => v.id),
      [],
    );
    await page.screenshot({
      path: join(output, "regional-5shot-" + width + ".png"),
    });
  }
  await page.getByRole("link", { name: "对比与消融", exact: true }).click();
  await page.locator(".lab4-evaluation-facts").waitFor();
  assert.match(
    await page.locator(".lab4-evaluation-facts").innerText(),
    /82.64%/,
  );
  assert.match(
    await page.locator(".lab4-incremental-note").innerText(),
    /600个固定任务/,
  );
  assert.deepEqual(errors, []);
  console.log(
    "PASS regional defaults, benchmark distinction, export, responsive layout, accessibility, evaluation; screenshots: " +
      output,
  );
} finally {
  await browser.close();
}
