/** Product website acceptance. Uses frozen model weights; never trains. */
import assert from "node:assert/strict";
import { readFile, writeFile, mkdir } from "node:fs/promises";
import { fileURLToPath } from "node:url";
import { join } from "node:path";
import { chromium } from "playwright";
import AxeBuilder from "@axe-core/playwright";
import ts from "typescript";
const base = process.env.LAB04_TEST_URL || "http://127.0.0.1:8765";
const output =
  process.env.LAB04_SCREENSHOTS ||
  fileURLToPath(
    new URL("../../.local/lab04-final-20261130/browser", import.meta.url),
  );
await mkdir(output, { recursive: true });
const source = await readFile(
  new URL("../src/lab-four/product-contract.ts", import.meta.url),
  "utf8",
);
const code = ts.transpileModule(source, {
  compilerOptions: {
    module: ts.ModuleKind.ESNext,
    target: ts.ScriptTarget.ES2022,
  },
}).outputText;
const { validLiveCatalog, validProductResult, sameProductTask } =
  await import(
    "data:text/javascript;base64," + Buffer.from(code).toString("base64")
  );
let reference = null;
try {
  reference = JSON.parse(
    await readFile(
      new URL("../../.local/regional-cli-reference.json", import.meta.url),
      "utf8",
    ),
  );
} catch {}
const browser = await chromium.launch({
  executablePath:
    process.env.CHROME_PATH ||
    "C:/Program Files/Google/Chrome/Application/chrome.exe",
  headless: true,
});
const context = await browser.newContext({
  viewport: { width: 1366, height: 900 },
  reducedMotion: "reduce",
});
const page = await context.newPage();
const errors = [],
  requests = [];
page.on("pageerror", (e) => errors.push(e.message));
page.on("request", (r) => {
  if (r.url().includes("/api/labs/lab04/")) requests.push(r.url());
});
const forbidden =
  /统一256|本轮|历史|旧版|新版|固定任务评测|平均准确率|增强模型|扩展方案|待补|版本|要求与交付|报告与演示/;
async function clean() {
  assert.doesNotMatch(await page.locator("body").innerText(), forbidden);
  assert.equal(await page.locator("#main-content:visible").count(), 1);
  assert.deepEqual(await page.locator(".rp-nav:visible a").allTextContents(), [
    "图像分类",
    "模型说明",
    "模型对比",
  ]);
}
async function screenshot(name, width = 1366) {
  await page.setViewportSize({ width, height: 900 });
  await page.evaluate(() => scrollTo(0, 0));
  assert.equal(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= innerWidth + 1,
    ),
    true,
    name + " horizontal overflow",
  );
  const smallTargets = await page
    .locator(
      ".rp-score-toggle:visible, .rv-matrix button:visible, .rp-comparison-picker summary:visible",
    )
    .evaluateAll((nodes) =>
      nodes
        .map((node) => {
          const box = node.getBoundingClientRect();
          return {
            label: node.textContent,
            width: box.width,
            height: box.height,
          };
        })
        .filter((box) => box.width < 44 || box.height < 44),
    );
  assert.deepEqual(smallTargets, [], name + " touch targets");
  const audit = await new AxeBuilder({ page })
    .include("#main-content")
    .analyze();
  assert.deepEqual(
    audit.violations.map((v) => ({
      id: v.id,
      impact: v.impact,
      nodes: v.nodes.map((n) => n.target),
    })),
    [],
    name + " accessibility",
  );
  await page.screenshot({
    path: join(output, name + "-" + width + ".png"),
    fullPage: true,
  });
}
try {
  const response = await context.request.get(
    base + "/api/labs/lab04/product/catalog",
  );
  assert.equal(response.status(), 200);
  const snapshot = await response.json();
  assert.equal(validLiveCatalog(snapshot), true);
  assert.equal(snapshot.models.length, 13);
  await writeFile(
    join(output, "catalog.json"),
    JSON.stringify(snapshot, null, 2),
  );
  await page.goto(base + "/#/labs/lab04");
  await page.locator(".rp-setup:visible").waitFor();
  await page.locator(".input-preview img").nth(4).waitFor();
  assert.equal(
    await page
      .locator(".rp-shot-controls:visible button")
      .nth(1)
      .getAttribute("aria-pressed"),
    "true",
  );
  assert.equal(
    await page
      .getByRole("textbox", { name: "任务编号", exact: true })
      .inputValue(),
    "20261124",
  );
  assert.match(await page.locator(".rp-empty:visible").innerText(), /尚未运行/);
  assert.match(
    await page.locator(".rp-empty:visible").innerText(),
    /已训练模型进行推理/,
  );
  assert.doesNotMatch(
    await page.locator(".rp-results:visible").innerText(),
    /\d+(?:\.\d+)?%/,
  );
  assert.equal(
    await page.locator(".rp-metrics:visible, .rp-query:visible").count(),
    0,
  );
  assert.equal(requests.filter((u) => u.endsWith("/product/run")).length, 0);
  await page
    .locator(".rp-nav")
    .getByRole("link", { name: "模型对比", exact: true })
    .click();
  assert.equal(
    await page
      .getByRole("button", { name: "内置图片实时推理", exact: true })
      .getAttribute("aria-pressed"),
    "true",
  );
  assert.match(
    await page.locator(".rp-task-comparison").innerText(),
    /尚未运行分类任务/,
  );
  assert.doesNotMatch(
    await page.locator(".rp-task-comparison").innerText(),
    /\d+(?:\.\d+)?%/,
  );
  assert.equal(await page.locator(".rv-accuracy-svg").count(), 0);
  await page
    .locator(".rp-nav")
    .getByRole("link", { name: "图像分类", exact: true })
    .click();
  assert.equal(
    await page.getByRole("combobox", { name: "分类方案" }).inputValue(),
    "regional",
  );
  assert.equal(await page.locator("#rp-model option").count(), 13);
  assert.equal(await page.locator("#rp-model optgroup").count(), 4);
  await page.locator(".rp-setup .rp-comparison-picker summary").click();
  await page.getByRole("button", { name: "清空", exact: true }).click();
  assert.equal(
    await page
      .getByRole("button", { name: "同任务对比已选0个方案", exact: true })
      .isDisabled(),
    true,
  );
  await page.getByRole("button", { name: "选择主模型", exact: true }).click();
  assert.equal(
    await page.locator(".rp-setup .rp-comparison-picker input:checked").count(),
    snapshot.default_comparison.length,
  );
  await page.getByRole("button", { name: "全选", exact: true }).click();
  assert.equal(
    await page.locator(".rp-setup .rp-comparison-picker input:checked").count(),
    13,
  );
  await page.locator(".rp-setup .rp-comparison-picker summary").click();
  await clean();
  await screenshot("inference", 1366);
  await screenshot("inference", 390);
  await page.setViewportSize({ width: 1366, height: 900 });
  await page.getByRole("textbox", { name: "任务编号", exact: true }).fill("-1");
  await page.getByRole("button", { name: "开始分类", exact: true }).click();
  assert.match(await page.getByRole("alert").innerText(), /任务编号/);
  assert.equal(requests.filter((u) => u.endsWith("/product/run")).length, 0);
  await page
    .getByRole("textbox", { name: "任务编号", exact: true })
    .fill("20261124");
  for (const shot of [5, 1]) {
    console.log("Running all 13 schemes for " + shot + "-shot...");
    await page
      .locator(".rp-shot-controls:visible button")
      .nth(shot === 1 ? 0 : 1)
      .click();
    const comparisonResponses = [];
    const collect = (response) => {
      if (
        response.url().endsWith("/api/labs/lab04/product/run") &&
        response.request().method() === "POST"
      )
        comparisonResponses.push(response);
    };
    page.on("response", collect);
    await page
      .getByRole("button", { name: "同任务对比已选13个方案", exact: true })
      .click();
    await page
      .getByText("13个方案已在同一组图片上完成分类。", { exact: true })
      .waitFor({ timeout: 420000 });
    page.off("response", collect);
    const comparisonResults = await Promise.all(
      comparisonResponses.map(async (response) => {
        assert.equal(response.status(), 200, await response.text());
        const body = await response.json();
        console.log(
          "  " + body.method + ": " + body.correct + "/" + body.total,
        );
        return body;
      }),
    );
    assert.equal(comparisonResults.length, 13);
    assert.deepEqual(
      comparisonResults.map((r) => r.method),
      snapshot.models.map((m) => m.id),
    );
    const result = comparisonResults[0];
    for (const r of comparisonResults) {
      assert.equal(
        validProductResult(r, snapshot, shot, 20261124, r.method),
        true,
        r.method + " live contract",
      );
      assert.ok(
        !("formal" in r),
        "live prediction must not include benchmark metrics",
      );
      assert.equal(sameProductTask(result, r), true, "same exact images");
      await writeFile(
        join(output, r.method + "-" + shot + "shot.json"),
        JSON.stringify(r),
      );
    }
    for (const r of comparisonResults) {
      await page
        .getByRole("combobox", { name: "分类方案" })
        .selectOption(r.method);
      assert.equal(
        (
          await page.locator(".rp-result-header .rp-kicker").innerText()
        ).includes(r.model),
        true,
      );
      assert.match(
        await page.locator(".rp-metrics").innerText(),
        new RegExp((r.accuracy * 100).toFixed(2) + "%"),
      );
    }
    await page
      .getByRole("combobox", { name: "分类方案" })
      .selectOption("regional");
    // Check the actual displayed numbers, table and keyboard control, not merely the existence of the trace.
    const full=comparisonResults.find(r=>r.method==='full');const t=full.calibration_trace;assert.equal(t.query_count,75);assert.equal(t.support_count,shot*5);
    await page.locator('#rp-model').selectOption('full');const panel=page.locator('.calibration-panel:visible');
    await panel.waitFor();assert.deepEqual(await panel.locator('.trace-moments dd').allTextContents(),[t.mean_gap_l2.toFixed(4),t.variance_gap_rms.toFixed(6)]);
    const toggle=panel.locator('summary');await toggle.focus();await page.keyboard.press('Enter');
    for(const [i,c] of t.classes.entries()){const row=panel.locator('tbody tr').nth(i);assert.equal(await row.locator('th').innerText(),full.classes[i].name);assert.equal(await row.locator('meter').getAttribute('value'),String(c.update_shift_l2));}
    if(shot===5){for(const w of [1366,390,320]){await page.setViewportSize({width:w,height:900});assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1));const pane=panel.locator(".rp-table-scroll");assert.ok(await pane.evaluate(e=>e.scrollWidth<=e.clientWidth+1),"diagnostic columns must fit at "+w);await panel.screenshot({path:join(output,`calibration-panel-${w}.png`)});}await page.setViewportSize({width:1366,height:900});}
    await page.locator('#rp-model').selectOption('regional');assert.equal(await page.locator('.calibration-panel:visible').count(),0);
    const exportPending = page.waitForEvent("download");
    await page.getByRole("button", { name: "导出对比", exact: true }).click();
    const exported = await exportPending;
    assert.deepEqual(
      JSON.parse(await readFile(await exported.path(), "utf8")).runs,
      comparisonResults,
    );
    assert.equal(
      validProductResult(result, snapshot, shot, 20261124),
      true,
      "live result contract",
    );
    assert.equal(
      result.correct,
      shot === 5 ? 64 : 56,
      "original model task predictions",
    );
    if (reference) {
      const ref = reference[String(shot)];
      assert.deepEqual(
        result.support.map((s) => s.id),
        ref.support_ids,
      );
      assert.deepEqual(
        result.queries.map((s) => s.id),
        ref.query_ids,
      );
      assert.deepEqual(
        result.queries.map((q) =>
          result.classes.findIndex((c) => c.id === q.predicted_id),
        ),
        ref.predictions,
      );
    }
    await page
      .getByRole("heading", { name: "识别完成", exact: true })
      .waitFor();
    await writeFile(join(output, shot + "shot.json"), JSON.stringify(result));
    await clean();
    console.log(
      "PASS original regional " +
        shot +
        "-shot: " +
        result.correct +
        "/75; correct checkpoint, real scores and reference labels",
    );
    const matrix = Array.from({ length: 5 }, () => Array(5).fill(0));
    for (const q of result.queries)
      matrix[result.classes.findIndex((c) => c.id === q.target_id)][
        result.classes.findIndex((c) => c.id === q.predicted_id)
      ]++;
    assert.deepEqual(
      (await page.locator(".rv-matrix tbody td button").allTextContents()).map(
        Number,
      ),
      matrix.flat(),
    );
    assert.equal(await page.locator(".rv-class-row").count(), 5);
    const cell = matrix
      .flat()
      .findIndex((n, i) => n > 0 && Math.floor(i / 5) !== i % 5);
    if (cell >= 0) {
      await page.locator(".rv-matrix tbody td button").nth(cell).click();
      assert.equal(
        await page.locator(".rp-query:visible").count(),
        matrix.flat()[cell],
      );
      await page
        .getByRole("button", { name: "清除图表筛选", exact: true })
        .click();
    }
    await page.locator(".rv-class-row").first().click();
    assert.equal(await page.locator(".rp-query:visible").count(), 15);
    await page
      .getByRole("button", { name: "显示全部类别", exact: true })
      .click();
    assert.equal(await page.locator(".rv-live-row").count(), 13);
    await page.getByRole("button", { name: "推理耗时", exact: true }).click();
    assert.match(await page.locator(".rv-live-row").first().innerText(), / s/);
    await page.getByRole("button", { name: "准确率", exact: true }).click();
    await page
      .getByRole("combobox", { name: "方案A", exact: true })
      .selectOption("regional");
    await page
      .getByRole("combobox", { name: "方案B", exact: true })
      .selectOption("baseline");
    const baseline = comparisonResults.find((r) => r.method === "baseline");
    const disagreement = result.queries.filter(
      (q, i) => q.predicted_id !== baseline.queries[i].predicted_id,
    ).length;
    await page.locator(".rv-disagreement summary").click();
    assert.equal(
      await page.locator(".rv-disagreement-grid article").count(),
      disagreement,
    );
    await page.locator(".rv-disagreement summary").click();
    await screenshot("result-" + shot, 1366);
    await screenshot("result-" + shot, 390);
    await screenshot("result-" + shot, 320);
    await page.evaluate(() => {
      document.documentElement.style.fontSize = "200%";
    });
    try {
      await screenshot("result-" + shot + "-text-200", 680);
    } finally {
      await page.evaluate(() => {
        document.documentElement.style.fontSize = "";
      });
    }
    await page.setViewportSize({ width: 1366, height: 900 });
    await page
      .getByRole("button", { name: "显示全部75张图像", exact: true })
      .click();
    assert.equal(await page.locator(".rp-query:visible").count(), 75);
    await page
      .getByRole("button", { name: "类别分数", exact: true })
      .first()
      .click();
    assert.equal(await page.locator(".rp-scores:visible dd").count(), 5);
    await page.getByRole("checkbox", { name: /只看误判/ }).check();
    if (75 - result.correct > 15)
      await page
        .getByRole("button", {
          name: "显示全部" + (75 - result.correct) + "张图像",
          exact: true,
        })
        .click();
    assert.equal(
      await page.locator(".rp-query:visible").count(),
      75 - result.correct,
    );
    const downloadPending = page.waitForEvent("download");
    await page.getByRole("button", { name: "导出结果", exact: true }).click();
    const download = await downloadPending;
    assert.deepEqual(
      JSON.parse(await readFile(await download.path(), "utf8")),
      result,
    );
    for (const tab of ["模型说明", "模型对比", "图像分类"]) {
      await page.getByRole("link", { name: tab, exact: true }).click();
      await clean();
      if (tab !== "图像分类") {
        await page.setViewportSize({ width: 1366, height: 900 });
        if (tab === "模型说明")
          assert.match(
            await page.locator(".method-guide").innerText(),
            /CNN特征偏移/,
          );
        if (tab === "模型对比") {
          await page.setViewportSize({ width: 1366, height: 900 });
          assert.equal(
            await page
              .getByRole("button", { name: "内置图片实时推理", exact: true })
              .getAttribute("aria-pressed"),
            "true",
          );
          assert.equal(await page.locator(".rv-live-row").count(), 13);
          assert.match(
            await page.locator(".rp-task-comparison").innerText(),
            new RegExp("任务20261124 · " + shot + "-shot"),
          );
          const expectedPercentages = [...comparisonResults]
            .sort((a, b) => b.accuracy - a.accuracy)
            .map((r) => (r.accuracy * 100).toFixed(2) + "%");
          assert.deepEqual(
            await page.locator(".rv-live-row strong").allTextContents(),
            expectedPercentages,
          );
          assert.equal(await page.locator(".rv-accuracy-svg").count(), 0);
          await page.locator(".rp-task-data summary").click();
          assert.equal(
            await page.locator(".rp-task-table tbody tr").count(),
            13,
          );
          assert.match(
            await page.locator(".rp-task-table").innerText(),
            new RegExp(result.correct + "/75"),
          );
          const taskDownloadReady = page.waitForEvent("download");
          await page
            .getByRole("button", { name: "导出对比", exact: true })
            .click();
          const taskDownload = await taskDownloadReady;
          assert.deepEqual(
            JSON.parse(await readFile(await taskDownload.path(), "utf8")).runs,
            comparisonResults,
          );
          assert.equal(
            await page.locator(".td-heat").count(),
            comparisonResults.length * 5,
          );
          const expectedCells = comparisonResults.flatMap((r) =>
            r.classes.map((c) => {
              const qs = r.queries.filter((q) => q.target_id === c.id);
              return qs.filter((q) => q.correct).length + "/" + qs.length;
            }),
          );
          assert.deepEqual(
            await page.locator(".td-heat strong").allTextContents(),
            expectedCells,
          );
          const diagnosticDownloadReady = page.waitForEvent("download");
          await page
            .getByRole("button", { name: "导出逐图对比", exact: true })
            .click();
          const diagnosticDownload = await diagnosticDownloadReady;
          const diagnostic = JSON.parse(
            await readFile(await diagnosticDownload.path(), "utf8"),
          );
          assert.equal(diagnostic.queries.length, 75);
          const imageCounts = result.queries.map(
            (_, i) =>
              comparisonResults.filter((r) => r.queries[i].correct).length,
          );
          assert.deepEqual(
            diagnostic.queries.map((q) => q.correct),
            imageCounts,
          );
          await page.locator(".td-heat").first().click();
          assert.equal(await page.locator(".td-image").count(), 15);
          assert.equal(await page.locator(".td-image-detail li").count(), 13);
          await page
            .getByRole("button", { name: "清除图片筛选", exact: true })
            .click();
          assert.equal(await page.locator(".td-image").count(), 75);
          await page
            .getByRole("combobox", { name: "识别情况", exact: true })
            .selectOption("mixed");
          assert.equal(
            await page.locator(".td-image").count(),
            imageCounts.filter((n) => n > 0 && n < comparisonResults.length)
              .length,
          );
          await page
            .getByRole("combobox", { name: "识别情况", exact: true })
            .selectOption("none");
          assert.equal(
            await page.locator(".td-image").count(),
            imageCounts.filter((n) => n === 0).length,
          );
          await page
            .getByRole("button", { name: "清除图片筛选", exact: true })
            .click();
          await page.locator(".td-image").nth(7).click();
          assert.match(
            await page.locator(".td-image-detail").innerText(),
            /查询图像8/,
          );
          assert.equal(
            await page.locator(".td-image-detail .td-right").count(),
            imageCounts[7],
          );
          await screenshot("逐图对照-" + shot, 1366);
          await screenshot("逐图对照-" + shot, 390);
          await screenshot("逐图对照-" + shot, 320);
          await page
            .getByRole("button", { name: "准确率与耗时", exact: true })
            .click();
          assert.equal(
            await page.locator(".td-tradeoff-svg circle").count(),
            13,
          );
          await page.locator(".td-tradeoff-options button").nth(2).click();
          assert.equal(
            await page
              .locator('.td-tradeoff-options button[aria-pressed="true"]')
              .count(),
            1,
          );
          await screenshot("准确率耗时-" + shot, 1366);
          await screenshot("准确率耗时-" + shot, 390);
          await screenshot("准确率耗时-" + shot, 320);
          await page
            .getByRole("button", { name: "类别表现", exact: true })
            .click();
          await screenshot("本次对比-" + shot, 1366);
          await screenshot("本次对比-" + shot, 390);
          await screenshot("本次对比-" + shot, 320);
          await page.setViewportSize({ width: 1366, height: 900 });
          assert.equal(
            await page
              .getByRole("button", { name: "固定任务评测", exact: true })
              .count(),
            0,
          );
          const pairs = snapshot.analysis.contrasts;
          const real = new Map(comparisonResults.map((r) => [r.method, r]));
          const rows = page
            .locator(".live-ablations table")
            .first()
            .locator("tbody tr");
          assert.equal(await rows.count(), 11);
          for (const [i, c] of pairs.entries()) {
            const cells = rows.nth(i).locator("td"),
              a = real.get(c.method),
              b = real.get(c.reference_id);
            assert.equal(await cells.nth(0).innerText(), b.model);
            assert.equal(
              await cells.nth(1).innerText(),
              (100 * a.accuracy).toFixed(2) + "%",
            );
            assert.equal(
              (await cells.nth(2).innerText()).trim(),
              ((a.accuracy - b.accuracy) * 100).toFixed(2) + " 个百分点",
            );
          }
          await page
            .locator(".live-ablations .rv-module-details summary")
            .click();
          assert.equal(
            await page.locator(".rv-module-details tbody tr").count(),
            9,
          );
        }
        await screenshot(tab, 1366);
        await screenshot(tab, 390);
      }
    }
    await page
      .locator(".course-breadcrumb")
      .getByRole("link", { name: "实验四", exact: true })
      .click();
    assert.equal(
      await page
        .getByRole("heading", { name: "识别完成", exact: true })
        .count(),
      1,
    );
  }
  await page.getByRole("button", { name: "随机更换任务", exact: true }).click();
  assert.notEqual(
    await page
      .getByRole("textbox", { name: "任务编号", exact: true })
      .inputValue(),
    "20261124",
  );
  assert.equal(
    await page.getByRole("heading", { name: "识别完成", exact: true }).count(),
    0,
  );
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
  for (const retired of [
    "history",
    "ablations",
    "reliability",
    "deployment",
    "materials",
    "requirements",
  ]) {
    await page.goto(base + "/#/labs/lab04/" + retired);
    await page.locator(".rp-setup:visible").waitFor();
    await clean();
  }
  await page.goto(base + "/#/home");
  assert.match(
    await page.locator('.lab-entry[href="#/labs/lab04"]').innerText(),
    /小样本图像分类/,
  );
  assert.doesNotMatch(
    await page.locator('.lab-entry[href="#/labs/lab04"]').innerText(),
    forbidden,
  );
  assert.ok(
    requests.every((u) => /\/lab04\/product\/(catalog|preview|run|upload)$/.test(u)),
    "only product APIs used",
  );
  assert.deepEqual(errors, []);
  await writeFile(
    join(output, "acceptance.json"),
    JSON.stringify(
      {
        passed: true,
        model: snapshot.model.name,
        methods: snapshot.models.map((m) => m.id),
        requests,
        pageErrors: errors,
      },
      null,
      2,
    ),
  );
  console.log(
    "PASS product navigation, clean wording, task state, export, desktop/mobile and accessibility",
  );
} finally {
  await browser.close();
}
