/** Real local upload acceptance; fixtures are generated in the browser, never mocked model responses. */
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import AxeBuilder from "@axe-core/playwright";
import { chromium } from "playwright";
const base = process.env.LAB04_TEST_URL || "http://127.0.0.1:8765";
const browser = await chromium.launch({
  headless: true,
  executablePath:
    process.env.CHROME_PATH ||
    "C:/Program Files/Google/Chrome/Application/chrome.exe",
});
const context = await browser.newContext({
  viewport: { width: 1366, height: 900 },
});
const page = await context.newPage();
page.setDefaultTimeout(15000);
const errors = [];
page.on("pageerror", (e) => errors.push(e.message));
const button = (name) => page.getByRole("button", { name, exact: true });
const route = (name) =>
  page.locator(".rp-nav").getByRole("link", { name, exact: true }).click();
const upload = page.locator(".upload-workbench:visible");
async function one(inspectPayload) {
  const req = page.waitForResponse(
    (r) =>
      r.url().endsWith("/product/upload") && r.request().method() === "POST",
    { timeout: 120000 },
  );
  await button("开始上传图片分类").click();
  const res = await req;
  assert.equal(res.status(), 200);
  if (inspectPayload) inspectPayload(res.request().postDataJSON());
  const data = await res.json();
  assert.equal(data.compute, "live");
  assert.ok(!("formal" in data));
  await upload.locator(".upload-results").waitFor();
  return data;
}
async function getExport(name) {
  const download = page.waitForEvent("download");
  await button(name).click();
  return JSON.parse(await readFile(await (await download).path(), "utf8"));
}
try {
  await page.goto(base + "/#/labs/lab04");
  await button("上传图片实时推理").click();
  assert.match(
    await upload.locator(".rp-empty").innerText(),
    /尚未运行上传任务/,
  );
  assert.equal(await upload.locator(".upload-score").count(), 0);
  assert.ok(await button("开始上传图片分类").isDisabled());
  assert.match(
    await upload.locator(".upload-readiness").innerText(),
    /还需 5 张/,
  );
  await route("模型对比");
  await upload.getByRole("link", { name: "前往图像分类" }).click();
  await upload.locator(".upload-input").waitFor();
  const pngs = await page.evaluate(() =>
    Array.from({ length: 27 }, (_, i) => {
      const c = document.createElement("canvas");
      c.width = c.height = 84;
      const ctx = c.getContext("2d");
      ctx.fillStyle = `hsl(${i * 47},65%,54%)`;
      ctx.fillRect(0, 0, 84, 84);
      ctx.fillStyle = "#e6e9cb";
      ctx.fillRect(i * 6, 12, 14 + i, 28);
      return c.toDataURL("image/png").split(",")[1];
    }),
  );
  const pic = (i) => ({
    name: `test-${i}.png`,
    mimeType: "image/png",
    buffer: Buffer.from(pngs[i], "base64"),
  });
  for (let i = 0; i < 5; i++) {
    await page.locator("#upload-class-" + i).fill(`测试类别${i + 1}`);
    await page
      .getByLabel(`类别${i + 1}参考图片`, { exact: true })
      .setInputFiles(pic(i));
    await upload.locator(".upload-thumbs img").nth(i).waitFor();
  }
  const files = page.getByLabel("待分类图片", { exact: true }),
    method = page.getByLabel("上传分类方案", { exact: true });
  await files.setInputFiles(pic(5));
  await upload.locator(".upload-queries article").first().waitFor();
  assert.ok(!(await upload.locator(".upload-balance input").isChecked()));
  // A shot change selects a prefix, not a destructive trim. Verify the actual HTTP bodies.
  const shot = upload.getByLabel("每类参考图片数量"),
    refs = (i) => upload.getByLabel(`类别${i + 1}参考图片`, { exact: true });
  const banks = Array.from({ length: 5 }, (_, i) => [
    i,
    ...Array.from({ length: 4 }, (_, j) => 7 + 4 * i + j),
  ]);
  await shot.selectOption("5");
  for (const [i, indices] of banks.entries()) {
    await refs(i).setInputFiles(indices.slice(1).map(pic));
    await upload
      .locator(".upload-classes section")
      .nth(i)
      .locator("img")
      .nth(4)
      .waitFor();
  }
  await shot.selectOption("1");
  assert.equal(await upload.locator(".upload-thumbs img").count(), 5);
  assert.match(
    await upload.locator(".upload-reserve").innerText(),
    /20 张保留/,
  );
  const checkSupport = (n) => (p) => {
    assert.equal(p.shots, n);
    assert.deepEqual(
      p.classes.map((c) => c.support.map((f) => f.name)),
      banks.map((b) => b.slice(0, n).map((i) => pic(i).name)),
    );
    assert.deepEqual(
      p.queries.map((q) => [q.name, q.target]),
      [[pic(5).name, null]],
    );
  };
  const endpoint = "**/api/labs/lab04/product/upload";
  await page.route(endpoint, (r) =>
    r.fulfill({
      status: 503,
      json: { error: { message: "测试首次推理失败" } },
    }),
  );
  await button("开始上传图片分类").click();
  await upload.getByRole("heading", { name: "暂无上传分类结果" }).waitFor();
  assert.equal(await upload.locator(".upload-score").count(), 0);
  assert.equal(await upload.locator(".upload-thumbs img").count(), 5);
  await page.unroute(endpoint);
  const short = await one(checkSupport(1));
  await files.setInputFiles(pic(7)); // duplicate only in the reserve, not an active reference
  await upload.getByRole("alert").waitFor();
  assert.match(await upload.getByRole("alert").innerText(), /重复/);
  assert.equal(await upload.locator(".upload-results").count(), 1);
  await shot.selectOption("5");
  assert.equal(await upload.locator(".upload-results").count(), 0);
  assert.equal(await upload.locator(".upload-thumbs img").count(), 25);
  const restored = await one(checkSupport(5));
  assert.notEqual(short.task_id, restored.task_id);
  await shot.selectOption("1");
  const unknown = await one(checkSupport(1));
  assert.equal(unknown.task_id, short.task_id);
  assert.equal(unknown.total, 1);
  assert.equal(unknown.labeled_total, 0);
  assert.equal(unknown.accuracy, null);
  assert.equal(unknown.decision_rule, "score_argmax");
  assert.equal(unknown.queries[0].probabilities.length, 5);
  assert.match(
    await upload.locator(".upload-score").innerText(),
    /未提供真实标签，不计算准确率/,
  );
  await route("模型对比");
  assert.equal(
    await upload.locator(".rp-model-table").first().locator("tbody tr").count(),
    1,
  );
  assert.equal(await upload.locator(".live-ablations").count(), 0);
  const unscored = await getExport("导出对比");
  assert.equal(unscored.task_id, unknown.task_id);
  assert.equal(unscored.runs[0].accuracy, null);
  await route("图像分类");
  await method.selectOption("baseline");
  await upload.getByRole("heading", { name: "所选方案尚未运行" }).waitFor();
  assert.equal(await upload.locator(".upload-results").count(), 0);
  await method.selectOption("regional");
  await upload.locator(".upload-results").waitFor();
  await files.setInputFiles(pic(0));
  await upload.getByRole("alert").waitFor();
  assert.match(await upload.getByRole("alert").innerText(), /重复/);
  assert.equal(await upload.locator(".upload-queries article").count(), 1);
  assert.equal(await upload.locator(".upload-results").count(), 1);
  await method.selectOption("full");
  const traced = await one();
  assert.equal(traced.calibration_trace.variance_gap_rms, null);
  assert.match(
    await upload.locator(".calibration-panel").innerText(),
    /单张不可估计/,
  );
  await upload.locator(".trace-details summary").focus();
  await page.keyboard.press("Enter");
  assert.equal(
    await upload.locator(".trace-details table tbody tr:visible").count(),
    5,
  );
  await page.route(endpoint, (r) =>
    r.fulfill({ status: 503, json: { error: { message: "测试服务失联" } } }),
  );
  await button("开始上传图片分类").click();
  await upload.getByText("测试服务失联").waitFor();
  assert.match(await upload.locator(".rp-status").innerText(), /上一次成功/);
  assert.equal(await upload.locator(".upload-results").count(), 1);
  await page.unroute(endpoint);
  await files.setInputFiles(pic(6));
  await upload.locator(".upload-queries article").nth(1).waitFor();
  assert.equal(await upload.locator(".upload-results").count(), 0);
  await method.selectOption("baseline");
  await page.getByLabel("图片1真实类别", { exact: true }).selectOption("1");
  const partial = await one();
  assert.equal(partial.total, 2);
  assert.equal(partial.labeled_total, 1);
  assert.equal(partial.accuracy, Number(partial.queries[0].correct));
  assert.match(
    await upload.locator(".upload-score").innerText(),
    /部分图片评分/,
  );
  await route("模型对比");
  const partialExport = await getExport("导出对比");
  assert.equal(partialExport.task_id, partial.task_id);
  assert.equal(await upload.locator(".live-ablations").count(), 0);
  assert.match(
    await upload.locator(".rp-model-table").first().innerText(),
    /1\/2/,
  );
  await route("图像分类");
  await page.getByLabel("图片2真实类别", { exact: true }).selectOption("2");
  assert.equal(await upload.locator(".upload-results").count(), 0);
  const picker = upload.locator(".rp-comparison-picker");
  await picker.locator("summary").click();
  await picker.getByRole("button", { name: "清空", exact: true }).click();
  await picker.getByRole("checkbox", { name: /Baseline/ }).check();
  await picker.getByRole("checkbox", { name: /完整特征校准/ }).check();
  await picker.locator("summary").click();
  const responses = [];
  page.on("response", (r) => {
    if (r.url().endsWith("/product/upload") && r.request().method() === "POST")
      responses.push(r);
  });
  await button("运行上传图片对比（2项）").click();
  await upload
    .getByText("2个方案已完成真实推理。", { exact: true })
    .waitFor({ timeout: 150000 });
  const both = await Promise.all(responses.map((r) => r.json()));
  assert.equal(both.length, 2);
  assert.ok(
    both.every(
      (r) =>
        r.compute === "live" &&
        r.labeled_total === 2 &&
        r.accuracy === r.correct / 2 &&
        r.task_id === partial.task_id,
    ),
  );
  const repeated = both.find((r) => r.method === "baseline");
  await method.selectOption("baseline");
  const selectedFile = await getExport("导出结果");
  assert.equal(selectedFile.task_id, repeated.task_id);
  assert.deepEqual(selectedFile.runs, [repeated]);
  assert.deepEqual(
    repeated.queries.map((q) => q.predicted_id),
    partial.queries.map((q) => q.predicted_id),
  );
  await route("模型对比");
  assert.equal(await upload.locator(".rv-live-row").count(), 2);
  assert.equal(
    await upload
      .locator(".live-ablations table")
      .first()
      .locator("tbody tr")
      .count(),
    11,
  );
  assert.match(
    await upload.locator(".td-class-table").innerText(),
    /无查询样本/,
  );
  const data = await getExport("导出对比");
  assert.equal(data.source, "upload");
  assert.equal(data.task_id, partial.task_id);
  assert.deepEqual(data.runs, both);
  assert.ok(!("seed" in data));
  const diagnostics = await getExport("导出逐图对比");
  assert.equal(diagnostics.task_id, partial.task_id);
  assert.ok(!("seed" in diagnostics));
  assert.equal(diagnostics.queries.length, 2);
  for (const w of [390, 320]) {
    await page.setViewportSize({ width: w, height: 900 });
    assert.ok(
      await page.evaluate(
        () => document.documentElement.scrollWidth <= innerWidth + 1,
      ),
      "horizontal overflow " + w,
    );
  }
  await upload.locator(".trace-details summary").click();
  assert.equal(
    await upload.locator(".trace-details table tbody tr:visible").count(),
    5,
  );
  const axe = await new AxeBuilder({ page }).include("#main-content").analyze();
  assert.deepEqual(
    axe.violations.map((v) => ({
      id: v.id,
      nodes: v.nodes.map((n) => n.target),
    })),
    [],
  );
  await page.setViewportSize({ width: 1366, height: 900 });
  await route("图像分类");
  // Removal in 1-shot promotes the next retained reference and keeps existing query labels.
  await upload
    .getByRole("button", { name: "移除参考图片 " + pic(0).name, exact: true })
    .click();
  assert.equal(
    await upload
      .locator(".upload-classes section")
      .first()
      .locator("img")
      .getAttribute("alt"),
    pic(7).name,
  );
  await shot.selectOption("5");
  assert.equal(await upload.locator(".upload-thumbs img").count(), 24);
  assert.ok(await button("开始上传图片分类").isDisabled());
  await shot.selectOption("1");
  assert.equal(
    await upload.getByLabel("图片2真实类别", { exact: true }).inputValue(),
    "2",
  );
  // A bad catalog must disable submission even when all images have already been supplied.
  await page.route("**/product/catalog", (r) =>
    r.fulfill({ json: { available: false } }),
  );
  await button("刷新模型信息").click();
  await page.getByRole("alert").waitFor();
  assert.ok(await button("开始上传图片分类").isDisabled());
  await page.unroute("**/product/catalog");
  await button("重新连接").click();
  await page.waitForFunction(
    () => !document.querySelector(".upload-input .rp-primary")?.disabled,
  );
  let release, seen;
  const hold = new Promise((r) => (release = r)),
    started = new Promise((r) => (seen = r));
  await page.route(endpoint, async (r) => {
    seen();
    await hold;
    try {
      await r.fulfill({ json: both.find((x) => x.method === "baseline") });
    } catch {}
  });
  await button("开始上传图片分类").click();
  await started;
  await page
    .locator(".course-breadcrumb")
    .getByRole("link", { name: "选择实验" })
    .click();
  release();
  await page.unroute(endpoint, { behavior: "wait" });
  await page.locator('.lab-entry[href="#/labs/lab04"]').click();
  await page.locator(".rp-input-tabs").waitFor();
  await button("上传图片实时推理").click();
  assert.equal(
    await upload.getByRole("button", { name: "停止等待" }).count(),
    0,
  );
  assert.doesNotMatch(await upload.innerText(), /正在运行 1\//);
  assert.deepEqual(errors, []);
  console.log(
    "PASS real uploads: 5→1→5 preserves 25 files and sends the correct active prefix, reserve deduplication, failure recovery, partial and unlabeled scoring, per-model and paired exports, narrow screens.",
  );
} finally {
  await browser.close();
}
