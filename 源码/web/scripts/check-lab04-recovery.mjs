/** UI recovery checks replay real recorded responses, without claiming new model evaluations. */
import assert from "node:assert/strict";
import { writeFile, mkdir } from "node:fs/promises";
import { fileURLToPath } from "node:url";
import { join } from "node:path";
import { chromium } from "playwright";
const base = process.env.LAB04_TEST_URL || "http://127.0.0.1:8765";
const output =
  process.env.LAB04_RECOVERY_OUTPUT ||
  fileURLToPath(
    new URL("../../.local/lab04-final-20261130/recovery/", import.meta.url),
  );
await mkdir(output, { recursive: true });
const browser = await chromium.launch({
  executablePath:
    process.env.CHROME_PATH ||
    "C:/Program Files/Google/Chrome/Application/chrome.exe",
  headless: true,
});
const context = await browser.newContext({
  viewport: { width: 1366, height: 900 },
});
const page = await context.newPage();
const errors = [];
page.on("pageerror", (e) => errors.push(e.message));
async function noClassificationResult(state) {
  assert.equal(
    await page.locator(".rp-results .rp-empty h2").innerText(),
    state,
  );
  assert.equal(
    await page.locator(".rp-metrics:visible, .rp-query:visible").count(),
    0,
  );
  assert.doesNotMatch(
    await page.locator(".rp-results:visible").innerText(),
    /\d+(?:\.\d+)?%/,
  );
}
try {
  const snapshot = await (
    await context.request.get(base + "/api/labs/lab04/product/catalog")
  ).json();
  const fresh = await context.request.post(
    base + "/api/labs/lab04/product/run",
    {
      data: { method: "regional", shots: 5, seed: 20261124 },
      timeout: 180000,
    },
  );
  assert.equal(fresh.status(), 200);
  const result = await fresh.json();
  assert.equal(result.revision, snapshot.revision);
  assert.equal(result.compute, "live");
  assert.ok(!("formal" in result));
  // Deliberately delay a genuine preview for one seed past another; never start a classifier.
  let releasePreview,
    sawPreview,
    predictions = 0;
  const hold = new Promise((r) => (releasePreview = r)),
    saw = new Promise((r) => (sawPreview = r));
  const pattern = "**/api/labs/lab04/product/preview";
  const a = await (
    await context.request.post(base + "/api/labs/lab04/product/preview", {
      data: { shots: 5, seed: 177 },
    })
  ).json();
  page.on("request", (r) => {
    if (r.url().endsWith("/product/run")) predictions++;
  });
  await page.route(pattern, async (route) => {
    const { seed } = route.request().postDataJSON();
    if (seed !== 177) return route.continue();
    sawPreview();
    await hold;
    try {
      await route.fulfill({ json: a });
    } catch {}
  });
  await page.goto(base + "/#/labs/lab04");
  await page.locator(".input-preview img").nth(4).waitFor();
  await page.locator("#rp-seed").fill("177");
  await saw;
  await page.locator("#rp-seed").fill("178");
  await page
    .locator(".input-preview p")
    .filter({ hasText: "任务 178" })
    .waitFor();
  releasePreview();
  await page.unroute(pattern, { behavior: "wait" });
  await noClassificationResult("尚未运行");
  assert.match(await page.locator(".input-preview").innerText(), /任务 178/);
  assert.equal(predictions, 0);
  await page.locator("#rp-seed").fill("bad");
  await page
    .locator(".input-preview p")
    .filter({ hasText: "有效任务编号" })
    .waitFor();
  assert.equal(await page.locator(".input-preview img").count(), 0);
  await page.route(pattern, (r) =>
    r.fulfill({ status: 503, json: { error: { message: "测试预览不可用" } } }),
  );
  await page.locator("#rp-seed").fill("20261124");
  await page.getByRole("button", { name: "重试预览" }).waitFor();
  await page.unroute(pattern);
  await page.getByRole("button", { name: "重试预览" }).click();
  await page.locator(".input-preview img").nth(4).waitFor();
  assert.equal(predictions, 0);
  await page.clock.install();
  const post = "**/api/labs/lab04/product/run",
    meta = "**/api/labs/lab04/product/catalog";
  let calls = 0,
    release,
    started;
  let startedSignal = new Promise((r) => (started = r));
  const gate = new Promise((r) => (release = r));
  await page.route(post, async (route) => {
    calls++;
    started();
    await gate;
    try {
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify(result),
      });
    } catch {}
  });
  await page.goto(base + "/#/labs/lab04");
  await page.locator("#rp-model").waitFor();
  await noClassificationResult("尚未运行");
  assert.equal(calls, 0, "opening the page must not start a task");
  await page
    .locator(".rp-nav")
    .getByRole("link", { name: "模型对比", exact: true })
    .click();
  assert.match(
    await page.locator(".rp-task-comparison").innerText(),
    /尚未运行分类任务/,
  );
  assert.equal(await page.locator(".rv-accuracy-svg").count(), 0);
  await page
    .locator(".rp-nav")
    .getByRole("link", { name: "图像分类", exact: true })
    .click();
  await page.getByRole("button", { name: "开始分类", exact: true }).click();
  await startedSignal;
  await noClassificationResult("正在识别图像");
  await page
    .locator(".rp-nav")
    .getByRole("link", { name: "模型对比", exact: true })
    .click();
  assert.match(
    await page.locator(".rp-task-comparison").innerText(),
    /正在生成本次对比/,
  );
  assert.equal(await page.locator(".rv-live-row").count(), 0);
  await page
    .locator(".rp-nav")
    .getByRole("link", { name: "图像分类", exact: true })
    .click();
  await page.clock.runFor(61000);
  assert.match(await page.getByRole("timer").innerText(), /已等待 6\d 秒/);
  assert.equal(await page.getByRole("timer").getAttribute("aria-live"), "off");
  assert.match(
    await page.locator(".rp-waiting").innerText(),
    /CPU任务可能需要较长时间/,
  );
  await noClassificationResult("正在识别图像");
  await page.getByRole("button", { name: "停止等待", exact: true }).click();
  assert.equal(await page.getByRole("timer").count(), 0);
  assert.equal(
    await page
      .getByRole("button", { name: "开始分类", exact: true })
      .isEnabled(),
    true,
  );
  assert.match(await page.locator(".rp-status").innerText(), /已停止等待/);
  await noClassificationResult("暂无分类结果");
  release();
  await page.unroute(post, { behavior: "wait" });
  assert.equal(
    await page.getByRole("heading", { name: "识别完成", exact: true }).count(),
    0,
    "late response cannot become result",
  );
  await noClassificationResult("暂无分类结果");
  calls = 0;
  await page.route(post, async (route) => {
    calls++;
    await route.fulfill({
      status: calls === 1 ? 200 : 503,
      contentType: "application/json",
      body: JSON.stringify(
        calls === 1
          ? result
          : {
              error: {
                code: "fixture_failure",
                message: "测试中的服务暂不可用",
              },
            },
      ),
    });
  });
  await page
    .getByRole("button", { name: "同任务对比已选4个方案", exact: true })
    .click();
  await page.getByRole("alert").waitFor();
  assert.equal(calls, 2, "stop after failed method");
  assert.equal(
    await page.getByRole("heading", { name: "识别完成", exact: true }).count(),
    1,
    "completed comparison survives later failure",
  );
  assert.equal(await page.getByRole("timer").count(), 0);
  assert.match(await page.locator(".rp-status").innerText(), /已完成1\/4/);
  await page
    .locator(".rp-nav")
    .getByRole("link", { name: "模型对比", exact: true })
    .click();
  assert.match(
    await page.locator(".rp-task-comparison").innerText(),
    /已完成1\/4/,
  );
  assert.equal(await page.locator(".rv-live-row").count(), 1);
  assert.equal(
    await page.locator(".rv-live-row strong").innerText(),
    (result.accuracy * 100).toFixed(2) + "%",
  );
  await page
    .locator(".rp-nav")
    .getByRole("link", { name: "图像分类", exact: true })
    .click();
  await page
    .getByRole("combobox", { name: "分类方案", exact: true })
    .selectOption("baseline");
  await page
    .getByRole("combobox", { name: "分类方案", exact: true })
    .selectOption("regional");
  assert.equal(
    await page.getByRole("heading", { name: "识别完成", exact: true }).count(),
    1,
    "switching restores verified result",
  );
  await page.unroute(post);
  // Failed metadata refresh retains evidence, but prevents starting a task against stale metadata.
  const invalid = structuredClone(snapshot);
  invalid.model.channels = null;
  await page.route(meta, (route) =>
    route.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify(invalid),
    }),
  );
  await page.getByRole("button", { name: "刷新模型信息", exact: true }).click();
  await page.getByRole("alert").waitFor();
  assert.equal(
    await page
      .getByRole("button", { name: "开始分类", exact: true })
      .isDisabled(),
    true,
  );
  assert.equal(
    await page.getByRole("heading", { name: "识别完成", exact: true }).count(),
    1,
  );
  await page.unroute(meta);
  await page.getByRole("button", { name: "重新连接", exact: true }).click();
  await page.waitForFunction(
    () => !document.querySelector(".rp-setup .rp-primary").disabled,
  );
  assert.equal(
    await page.getByRole("heading", { name: "识别完成", exact: true }).count(),
    1,
  );
  // A result can be revisited after a single-model run too.
  await page.route(post, (route) =>
    route.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify(result),
    }),
  );
  await page.getByRole("button", { name: "开始分类", exact: true }).click();
  await page.getByRole("heading", { name: "识别完成", exact: true }).waitFor();
  await page
    .getByRole("combobox", { name: "分类方案", exact: true })
    .selectOption("maml");
  await noClassificationResult("尚未运行");
  assert.equal(await page.locator(".rp-status").innerText(), "");
  await page
    .getByRole("combobox", { name: "分类方案", exact: true })
    .selectOption("regional");
  assert.equal(
    await page.getByRole("heading", { name: "识别完成", exact: true }).count(),
    1,
  );
  await page.unroute(post);
  await page
    .locator(".rp-nav")
    .getByRole("link", { name: "模型对比", exact: true })
    .click();
  assert.equal(
    await page.locator(".rv-live-row").count(),
    1,
    "single-model runs also appear on comparison page",
  );
  assert.equal(await page.locator(".td-heat").count(), 5);
  await page.getByRole("button", { name: "逐图对照", exact: true }).click();
  await page
    .getByRole("combobox", { name: "识别情况", exact: true })
    .selectOption("mixed");
  assert.equal(await page.locator(".td-image").count(), 0);
  assert.match(
    await page.locator(".td-empty").innerText(),
    /当前筛选下没有图片/,
  );
  await page
    .getByRole("combobox", { name: "识别情况", exact: true })
    .selectOption("none");
  assert.equal(
    await page.locator(".td-image").count(),
    result.total - result.correct,
  );
  await page.getByRole("button", { name: "准确率与耗时", exact: true }).click();
  assert.equal(await page.locator(".td-tradeoff-svg circle").count(), 1);
  assert.match(
    await page.locator(".rp-task-comparison").innerText(),
    /已完成1个方案/,
  );
  assert.equal(
    await page
      .getByRole("button", { name: "固定任务评测", exact: true })
      .count(),
    0,
  );
  await page
    .getByRole("button", { name: "上传图片实时推理", exact: true })
    .click();
  assert.equal(
    await page.locator(".upload-workbench:visible .rp-empty h2").innerText(),
    "尚未运行上传任务",
  );
  assert.equal(await page.locator(".rv-live-row:visible").count(), 0);
  await page
    .getByRole("button", { name: "内置图片实时推理", exact: true })
    .click();
  assert.equal(
    await page.locator(".rv-live-row strong").innerText(),
    (result.accuracy * 100).toFixed(2) + "%",
  );
  await page.locator(".rv-live-row").click();
  await page.getByRole("heading", { name: "识别完成", exact: true }).waitFor();
  await page.locator('.rp-shot-controls button[aria-pressed="true"]').click();
  assert.equal(
    await page.getByRole("heading", { name: "识别完成", exact: true }).count(),
    1,
    "unchanged shot keeps verified result",
  );
  // Changing the task clears its result; a failed request must not fall back to benchmark scores.
  await page
    .getByRole("textbox", { name: "任务编号", exact: true })
    .fill("20261125");
  await noClassificationResult("尚未运行");
  await page
    .locator(".rp-nav")
    .getByRole("link", { name: "模型对比", exact: true })
    .click();
  assert.match(
    await page.locator(".rp-task-comparison").innerText(),
    /尚未运行分类任务/,
  );
  assert.equal(await page.locator(".rv-live-row").count(), 0);
  await page
    .locator(".rp-nav")
    .getByRole("link", { name: "图像分类", exact: true })
    .click();
  await page.route(post, (route) =>
    route.fulfill({
      status: 503,
      contentType: "application/json",
      body: JSON.stringify({
        error: { code: "fixture_failure", message: "测试中的服务暂不可用" },
      }),
    }),
  );
  await page.getByRole("button", { name: "开始分类", exact: true }).click();
  await page.getByRole("alert").waitFor();
  await noClassificationResult("暂无分类结果");
  await page.unroute(post);
  await page
    .getByRole("textbox", { name: "任务编号", exact: true })
    .fill("20261124");
  await noClassificationResult("尚未运行");
  // Leaving during an in-flight classification cancels waiting and suppresses its late result.
  let releaseRun, runStarted;
  const runGate = new Promise((r) => (releaseRun = r)),
    runSeen = new Promise((r) => (runStarted = r));
  await page.route(post, async (route) => {
    runStarted();
    await runGate;
    try {
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify(result),
      });
    } catch {}
  });
  await page.getByRole("button", { name: "开始分类", exact: true }).click();
  await runSeen;
  await page
    .locator(".course-breadcrumb")
    .getByRole("link", { name: "选择实验", exact: true })
    .click();
  releaseRun();
  await page.unroute(post, { behavior: "wait" });
  await page.locator('.lab-entry[href="#/labs/lab04"]').click();
  await page.getByRole("button", { name: "开始分类", exact: true }).waitFor();
  assert.equal(
    await page
      .getByRole("button", { name: "开始分类", exact: true })
      .isEnabled(),
    true,
  );
  assert.equal(
    await page.getByRole("heading", { name: "识别完成", exact: true }).count(),
    0,
  );
  // Leave on the very first metadata load, then return and recover.
  let releaseMeta, metadataStarted;
  const metaGate = new Promise((r) => (releaseMeta = r)),
    metaSeen = new Promise((r) => (metadataStarted = r));
  await page.route(meta, async (route) => {
    metadataStarted();
    await metaGate;
    try {
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify(snapshot),
      });
    } catch {}
  });
  await page.reload({ waitUntil: "domcontentloaded" });
  await metaSeen;
  await page
    .locator(".course-breadcrumb")
    .getByRole("link", { name: "选择实验", exact: true })
    .click();
  releaseMeta();
  await page.unroute(meta, { behavior: "wait" });
  await page.locator('.lab-entry[href="#/labs/lab04"]').click();
  await page.locator("#rp-model").waitFor();
  assert.equal(
    await page
      .getByRole("button", { name: "开始分类", exact: true })
      .isEnabled(),
    true,
  );
  assert.deepEqual(errors, []);
  await writeFile(
    join(output, "acceptance.json"),
    JSON.stringify(
      {
        passed: true,
        scope:
          "UI state machine using a genuine response from the current deployment",
        pageErrors: errors,
      },
      null,
      2,
    ),
  );
  console.log(
    "PASS initial/loading states, no fallback scores, cancellation, late response isolation, partial results, snapshot refresh failure/recovery and model/tab switching",
  );
} finally {
  await browser.close();
}
