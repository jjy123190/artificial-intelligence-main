import { useCallback, useEffect, useRef, useState } from "react";
import {
  ArrowClockwise,
  DownloadSimple,
  Play,
  Shuffle,
  CaretDown,
  CaretUp,
} from "@phosphor-icons/react";
import { request, downloadJson } from "../api";
import { labHref } from "../routes";
import {
  validProductResult,
  validLiveCatalog,
  sameProductTask,
  modelGroups,
} from "./product-contract";
import type {
  ProductResult,
  LiveCatalog,
  ProductMethod,
} from "./product-contract";
import { EpisodeVisuals, LiveComparisonVisuals } from "./ResultVisuals";
import { InputPreview } from "./InputPreview";
import { CalibrationPanel } from "./CalibrationPanel";
import { MethodGuide } from "./MethodGuide";
import { UploadWorkbench } from "./UploadWorkbench";
import { TaskComparison } from "./TaskComparison";
import { matchesQueryFilter } from "./result-analysis";
import type { QueryFilter } from "./result-analysis";
import "./workbench.css";
import "./product-workbench.css";

const formatPercent = (value: number) => `${(value * 100).toFixed(2)}%`;
const sections = [
  { id: "inference", label: "图像分类" },
  { id: "protocol", label: "模型说明" },
  { id: "evaluation", label: "模型对比" },
];
function WaitingTime({ startedAt }: { startedAt: number }) {
  const [seconds, setSeconds] = useState(0);
  useEffect(() => {
    const elapsed = () => Math.floor((performance.now() - startedAt) / 1000);
    setSeconds(elapsed());
    const timer = window.setInterval(() => setSeconds(elapsed()), 1000);
    return () => window.clearInterval(timer);
  }, [startedAt]);
  return (
    <div className="rp-waiting">
      <p className="rp-note" role="timer" aria-live="off">
        已等待 {seconds} 秒 · 含模型加载与请求等待
      </p>
      {seconds >= 60 && (
        <p className="rp-note">
          CPU任务可能需要较长时间，可继续等待或点击“停止等待”。
        </p>
      )}
    </div>
  );
}
export default function RegionalWorkbench({
  moduleId = "inference",
  active = true,
}: {
  moduleId?: string;
  active?: boolean;
  lab?: unknown;
}) {
  const [snapshot, setSnapshot] = useState<LiveCatalog | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [method, setMethod] = useState<ProductMethod>("regional");
  const [taskResults, setTaskResults] = useState<ProductResult[]>([]);
  const [runPlan, setRunPlan] = useState<ProductMethod[]>([]);
  const [inputSource, setInputSource] = useState<"builtin" | "upload">(
    "builtin",
  );
  const [uploadBusy, setUploadBusy] = useState(false);
  const [comparisonSelection, setComparisonSelection] = useState<
    ProductMethod[]
  >(["regional", "baseline", "maml", "full"]);
  const [progress, setProgress] = useState("");
  const [shots, setShots] = useState<1 | 5>(5);
  const [seed, setSeed] = useState("20261124");
  const [busy, setBusy] = useState(false);
  const [runStartedAt, setRunStartedAt] = useState<number | null>(null);
  const [result, setResult] = useState<ProductResult | null>(null);
  const [onlyErrors, setOnlyErrors] = useState(false);
  const [queryFilter, setQueryFilter] = useState<QueryFilter>(null);
  const [showAll, setShowAll] = useState(false);
  const [openScore, setOpenScore] = useState<string | null>(null);
  const loadingRequest = useRef<AbortController | null>(null);
  const runningRequest = useRef<AbortController | null>(null);
  const snapshotRef = useRef<LiveCatalog | null>(null);
  const busyRef = useRef(false);
  const deferred = useRef<(() => void) | null>(null);
  const runButton = useRef<HTMLButtonElement | null>(null);
  const [connectionReady, setConnectionReady] = useState(false);
  const section = sections.find((s) => s.id === moduleId) ?? sections[0];
  const load = useCallback(async () => {
    loadingRequest.current?.abort();
    const controller = new AbortController();
    loadingRequest.current = controller;
    setLoading(true);
    setConnectionReady(false);
    setError("");
    try {
      const data = await request<unknown>("/api/labs/lab04/product/catalog", {
        signal: controller.signal,
        timeoutMs: 30000,
      });
      if (!validLiveCatalog(data)) {
        if (
          data &&
          typeof data === "object" &&
          "available" in data &&
          data.available === true &&
          (!("models" in data) ||
            !("default_comparison" in data) ||
            !("analysis" in data))
        )
          throw new Error(
            "网站服务需要重新加载，请双击“打开网站.cmd”，再点击“重新连接”。",
          );
        throw new Error(
          "模型信息读取失败，请重新连接；若仍失败，请重新打开网站。",
        );
      }
      if (controller.signal.aborted || loadingRequest.current !== controller)
        return;
      if (snapshotRef.current?.revision !== data.revision) {
        setResult(null);
        setTaskResults([]);
        setRunPlan([]);
        setProgress("");
        setQueryFilter(null);
        setOnlyErrors(false);
        setShowAll(false);
        setOpenScore(null);
      }
      snapshotRef.current = data;
      setSnapshot(data);
      setConnectionReady(true);
    } catch (e) {
      if (!controller.signal.aborted)
        setError(e instanceof Error ? e.message : "模型暂不可用，请稍后重试。");
    } finally {
      if (loadingRequest.current === controller) {
        loadingRequest.current = null;
        setLoading(false);
      }
    }
  }, []);
  useEffect(() => {
    if (active && !snapshotRef.current) void load();
    return () => {
      loadingRequest.current?.abort();
      const wasRunning = !!runningRequest.current;
      deferred.current?.();
      deferred.current = null;
      runningRequest.current?.abort();
      runningRequest.current = null;
      loadingRequest.current = null;
      setLoading(false);
      if (wasRunning)
        setProgress(
          "已停止等待；已完成结果保留，服务器已开始的计算可能仍会结束。",
        );
      busyRef.current = false;
      setBusy(false);
    };
  }, [active, load]);
  const clearResult = () => {
    setResult(null);
    setTaskResults([]);
    setRunPlan([]);
    setProgress("");
    setError("");
    setOnlyErrors(false);
    setQueryFilter(null);
    setShowAll(false);
    setOpenScore(null);
  };
  const shuffle = () => {
    const words = crypto.getRandomValues(new Uint32Array(1));
    setSeed(String(words[0] & 0x7fffffff));
    clearResult();
  };
  const resetDisplay = () => {
    setOnlyErrors(false);
    setQueryFilter(null);
    setShowAll(false);
    setOpenScore(null);
  };
  const selectModel = (next: ProductMethod) => {
    setMethod(next);
    setResult(taskResults.find((r) => r.method === next) ?? null);
    setProgress("");
    setError("");
    resetDisplay();
  };
  const cancel = () => {
    deferred.current?.();
    deferred.current = null;
    runningRequest.current?.abort();
    runningRequest.current = null;
    busyRef.current = false;
    setBusy(false);
    setProgress("已停止等待；已完成结果保留，服务器已开始的计算可能仍会结束。");
    requestAnimationFrame(() => runButton.current?.focus());
  };
  const run = async (compare = false) => {
    if (!snapshot || !connectionReady || busyRef.current) return;
    const taskSeed = Number(seed);
    if (
      !/^\d+$/.test(seed) ||
      !Number.isSafeInteger(taskSeed) ||
      taskSeed < 0 ||
      taskSeed > 2147483647
    ) {
      setError("任务编号请输入0至2147483647之间的整数。");
      return;
    }
    const plan: ProductMethod[] = compare
      ? snapshot.models
          .filter((m) => comparisonSelection.includes(m.id))
          .map((m) => m.id)
      : [method];
    if (compare && plan.length < 2) {
      setError("请至少勾选两个方案进行对比。");
      return;
    }
    const controller = new AbortController();
    runningRequest.current = controller;
    busyRef.current = true;
    setRunStartedAt(performance.now());
    setBusy(true);
    deferred.current = taskResults.length
      ? () => {
          setResult(result);
          setMethod(method);
          setTaskResults(taskResults);
          setRunPlan(runPlan);
        }
      : null;
    clearResult();
    setRunPlan(plan);
    const completed: ProductResult[] = [];
    try {
      for (const id of plan) {
        if (controller.signal.aborted) break;
        setProgress(
          (compare ? completed.length + 1 + "/" + plan.length + " · " : "") +
            snapshot.models.find((m) => m.id === id)!.name +
            "正在分类…",
        );
        const data = await request<unknown>("/api/labs/lab04/product/run", {
          method: "POST",
          body: JSON.stringify({ method: id, shots, seed: taskSeed }),
          signal: controller.signal,
          timeoutMs: 180000,
        });
        if (controller.signal.aborted || runningRequest.current !== controller)
          return;
        if (!validProductResult(data, snapshot, shots, taskSeed, id))
          throw new Error("分类结果校验失败，请刷新模型信息后重试。");
        if (completed.length && !sameProductTask(completed[0], data))
          throw new Error(
            "模型使用的图片不一致，无法形成同任务对比，请重新运行。",
          );
        completed.push(data);
        deferred.current = null;
        setTaskResults([...completed]);
        if (!compare || data.method === method || completed.length === 1) {
          setResult(data);
          setMethod(data.method);
        }
      }
      if (!controller.signal.aborted)
        setProgress(
          compare
            ? plan.length + "个方案已在同一组图片上完成分类。"
            : "分类完成。",
        );
    } catch (e) {
      if (!controller.signal.aborted) {
        deferred.current?.();
        deferred.current = null;
        setError(e instanceof Error ? e.message : "分类未完成，请重试。");
        setProgress(
          completed.length
            ? "已完成" +
                completed.length +
                "/" +
                plan.length +
                "个方案，可查看已完成结果或重试。"
            : taskResults.length
              ? "本次运行未完成，仍显示上一次成功运行的结果。"
              : "本次分类未完成，可以重试。",
        );
      }
    } finally {
      if (runningRequest.current === controller) {
        runningRequest.current = null;
        busyRef.current = false;
        setBusy(false);
      }
    }
  };
  const selectedModel = snapshot?.models.find((m) => m.id === method);
  const names = new Map(result?.classes.map((c) => [c.id, c.name]) ?? []);
  const filtered =
    result?.queries.filter(
      (q) => (!onlyErrors || !q.correct) && matchesQueryFilter(q, queryFilter),
    ) ?? [];
  return (
    <main
      id={active ? "main-content" : undefined}
      tabIndex={-1}
      className="page-shell course-shell task-page lab4-page regional-product"
    >
      <nav className="course-breadcrumb" aria-label="当前位置">
        <a href="#/home">选择实验</a>
        <span>/</span>
        <a href={labHref("lab04")}>实验四</a>
        <span>/</span>
        <span>{section.label}</span>
      </nav>
      <header className="course-header lab4-heading">
        <div>
          <span className="lab4-section-kicker">人工智能 · 图像识别</span>
          <h1>小样本图像分类</h1>
          <p>每类只需少量示例，识别不同图像中的类别。</p>
        </div>
        <button
          type="button"
          className="icon-button rp-refresh"
          aria-label="刷新模型信息"
          disabled={loading || busy || uploadBusy}
          onClick={() => void load()}
        >
          <ArrowClockwise
            size={22}
            className={loading ? "rp-rotating" : undefined}
          />
        </button>
      </header>
      <div className="lab4-model-strip">
        <span className="lab4-model-status">
          {loading
            ? "连接模型中"
            : connectionReady
              ? "模型就绪"
              : snapshot
                ? "连接需恢复"
                : "模型未连接"}
        </span>
        <span>
          {inputSource === "upload"
            ? "自定义五类图片任务"
            : (selectedModel?.name ?? "ResNet12＋局部匹配")}
        </span>
        <span>
          {inputSource === "upload"
            ? "mini-ImageNet训练 · 上传图片"
            : "mini-ImageNet"}
        </span>
        <span>本地CPU推理</span>
      </div>
      <nav className="lab4-section-nav rp-nav" aria-label="实验四导航">
        {sections.map((s) => (
          <a
            key={s.id}
            href={labHref("lab04", s.id)}
            className={section.id === s.id ? "is-active" : ""}
            aria-current={section.id === s.id ? "page" : undefined}
          >
            {s.label}
          </a>
        ))}
      </nav>
      {error && (
        <div className="rp-error" role="alert">
          <p>{error}</p>
          <button
            type="button"
            className="rp-button"
            onClick={() => void load()}
            disabled={loading || busy || uploadBusy}
          >
            重新连接
          </button>
        </div>
      )}
      {!snapshot && loading && (
        <section
          className="rp-loading"
          role="status"
          aria-label="正在读取模型信息"
        >
          <div />
          <div />
          <div />
          <p>正在读取模型信息…</p>
        </section>
      )}
      {snapshot && section.id !== "protocol" && (
        <div
          className="rv-segment rp-input-tabs"
          role="group"
          aria-label="图片来源"
        >
          <button
            disabled={busy || uploadBusy}
            aria-pressed={inputSource === "builtin"}
            onClick={() => setInputSource("builtin")}
          >
            内置图片实时推理
          </button>
          <button
            disabled={busy || uploadBusy}
            aria-pressed={inputSource === "upload"}
            onClick={() => setInputSource("upload")}
          >
            上传图片实时推理
          </button>
        </div>
      )}
      {snapshot && (
        <div hidden={inputSource !== "upload" || section.id === "protocol"}>
          <UploadWorkbench
            snapshot={snapshot}
            view={section.id}
            labActive={active}
            ready={connectionReady && !loading}
            onBusy={setUploadBusy}
          />
        </div>
      )}
      {snapshot && section.id === "inference" && inputSource === "builtin" && (
        <div className="lab4-workbench rp-workbench">
          <aside className="lab4-setup rp-setup">
            <h2>设置分类任务</h2>
            <fieldset disabled={busy || !connectionReady || loading}>
              <legend>分类方案</legend>
              <label className="sr-only" htmlFor="rp-model">
                分类方案
              </label>
              <select
                id="rp-model"
                className="rp-model-select"
                value={method}
                onChange={(e) => selectModel(e.target.value as ProductMethod)}
              >
                {modelGroups.map((group) => (
                  <optgroup key={group} label={group}>
                    {snapshot.models
                      .filter((m) => m.group === group)
                      .map((m) => (
                        <option key={m.id} value={m.id}>
                          {m.name}
                          {m.id === snapshot.default_method ? "（默认）" : ""}
                        </option>
                      ))}
                  </optgroup>
                ))}
              </select>
              <p className="rp-note rp-option-count">
                {snapshot.models.length}个方案可选 · 256维ResNet12
              </p>
              <p className="rp-note rp-model-description">
                {selectedModel?.description}
              </p>
            </fieldset>
            <fieldset disabled={busy || !connectionReady || loading}>
              <legend>每类提供几张示例？</legend>
              <div className="rp-shot-controls">
                {([1, 5] as const).map((n) => (
                  <button
                    type="button"
                    aria-pressed={shots === n}
                    className={shots === n ? "selected" : ""}
                    key={n}
                    onClick={() => {
                      if (n !== shots) {
                        setShots(n);
                        clearResult();
                      }
                    }}
                  >
                    <strong>{n}</strong>
                    <span>张示例</span>
                    <small>{n}-shot</small>
                  </button>
                ))}
              </div>
              <p className="rp-note">
                识别5个类别，共75张待分类图像。相同任务编号可以再次查看同一组图片。
              </p>
              <label htmlFor="rp-seed">任务编号</label>
              <div className="rp-seed-row">
                <input
                  id="rp-seed"
                  value={seed}
                  inputMode="numeric"
                  maxLength={10}
                  onChange={(e) => {
                    setSeed(e.target.value);
                    clearResult();
                  }}
                />
                <button
                  type="button"
                  className="rp-button"
                  aria-label="随机更换任务"
                  onClick={shuffle}
                >
                  <Shuffle size={20} />
                </button>
              </div>
              <button
                type="button"
                className="rp-button rp-primary"
                ref={runButton}
                onClick={() => void run()}
              >
                <Play size={18} weight="fill" />
                开始分类
              </button>
              <details className="rp-comparison-picker">
                <summary>对比方案 · 已选{comparisonSelection.length}项</summary>
                <div className="rp-selection-actions">
                  <button
                    type="button"
                    onClick={() =>
                      setComparisonSelection(snapshot.models.map((m) => m.id))
                    }
                  >
                    全选
                  </button>
                  <button
                    type="button"
                    onClick={() =>
                      setComparisonSelection(snapshot.default_comparison)
                    }
                  >
                    选择主模型
                  </button>
                  <button
                    type="button"
                    onClick={() => setComparisonSelection([])}
                  >
                    清空
                  </button>
                </div>
                {modelGroups.map((group) => (
                  <div key={group} className="rp-choice-group">
                    <strong>{group}</strong>
                    {snapshot.models
                      .filter((m) => m.group === group)
                      .map((m) => (
                        <label key={m.id}>
                          <input
                            type="checkbox"
                            checked={comparisonSelection.includes(m.id)}
                            onChange={(e) =>
                              setComparisonSelection((old) =>
                                e.target.checked
                                  ? [...old, m.id]
                                  : old.filter((id) => id !== m.id),
                              )
                            }
                          />
                          <span>{m.name}</span>
                        </label>
                      ))}
                  </div>
                ))}
              </details>
              <button
                type="button"
                className="rp-button rp-compare-button"
                disabled={comparisonSelection.length < 2}
                onClick={() => void run(true)}
              >
                同任务对比已选{comparisonSelection.length}个方案
              </button>
            </fieldset>
            {busy && (
              <button
                type="button"
                className="rp-button rp-cancel"
                onClick={cancel}
              >
                停止等待
              </button>
            )}
            <p className="rp-note rp-runtime">{selectedModel?.runtime_note}</p>
            <p role="status" aria-live="polite" className="rp-status">
              {progress}
            </p>
            {busy && runStartedAt !== null && (
              <WaitingTime startedAt={runStartedAt} />
            )}
          </aside>
          <section className="rp-results" aria-busy={busy}>
            {runPlan.length > 1 && taskResults.length > 0 && (
              <section className="rp-comparison" aria-label="同任务模型对比">
                <div className="rp-result-header">
                  <h2>同任务模型对比</h2>
                  <button
                    type="button"
                    className="rp-button"
                    disabled={busy}
                    onClick={() =>
                      downloadJson(
                        { shots, seed: Number(seed), runs: taskResults },
                        "模型对比-" + seed + ".json",
                      )
                    }
                  >
                    <DownloadSimple size={18} />
                    导出对比
                  </button>
                </div>
                <p className="rp-note">
                  任务{seed} · {shots}-shot · 已完成{taskResults.length}/
                  {runPlan.length}个方案。
                  相同支持样本、相同75张查询图像，结果同步到“模型对比”。
                </p>
                <LiveComparisonVisuals
                  results={taskResults}
                  snapshot={snapshot}
                  selected={method}
                  busy={busy}
                  onSelect={selectModel}
                />
              </section>
            )}
            {!result ? (
              <div className="rp-empty">
                <span className="rp-kicker">{selectedModel?.name}</span>
                <h2>
                  {busy
                    ? "正在识别图像"
                    : progress
                      ? "暂无分类结果"
                      : "尚未运行"}
                </h2>
                <p>
                  {busy
                    ? "正在处理当前任务的75张图像，完成后显示预测类别、准确率与耗时。"
                    : "选择分类方案和示例数量，点击“开始分类”后查看本次结果。也可勾选多个方案进行同任务对比。"}
                </p>
                {!busy && active && connectionReady && (
                  <InputPreview
                    revision={snapshot.revision}
                    shots={shots}
                    seed={seed}
                  />
                )}
                {busy && (
                  <div className="rp-progress" aria-hidden="true">
                    <span />
                  </div>
                )}
                <p className="rp-note">
                  网站使用已训练模型进行推理。本次结果会同步到“模型对比”。
                </p>
              </div>
            ) : (
              <>
                <div className="rp-result-header">
                  <div>
                    <span className="rp-kicker">{result.model} · 分类结果</span>
                    <h2>识别完成</h2>
                    <p>
                      每类{result.shots}张示例 · 5个类别 · 任务{result.seed}
                    </p>
                  </div>
                  <button
                    type="button"
                    className="rp-button"
                    onClick={() =>
                      downloadJson(result, `图像分类-${result.seed}.json`)
                    }
                  >
                    <DownloadSimple size={18} />
                    导出结果
                  </button>
                </div>
                <div className="rp-metrics">
                  <div>
                    <strong>{formatPercent(result.accuracy)}</strong>
                    <span>
                      本次准确率 · {result.correct}/{result.total}正确
                    </span>
                  </div>
                  <div>
                    <strong>{(result.latency_ms / 1000).toFixed(2)} s</strong>
                    <span>本次图像编码与分类耗时</span>
                  </div>
                </div>
                <p className="rp-note">
                  {result.decision_rule === "balanced_capacity"
                    ? "模型联合分析整组图像，并按每类15张的任务设定分配类别。"
                    : result.transductive
                      ? result.balanced_queries
                        ? "方案联合使用无标签查询特征和类别均衡权重，逐张选取最高分类分数。"
                        : "方案使用无标签查询特征更新原型，不要求类别数量均衡。"
                      : "方案独立预测每张查询图像。"}
                  本次准确率由这75张图像的预测与真实类别核对计算。
                </p>
                <CalibrationPanel
                  trace={result.calibration_trace}
                  classes={result.classes}
                />
                <EpisodeVisuals
                  result={result}
                  filter={queryFilter}
                  onFilter={(filter) => {
                    setQueryFilter(filter);
                    setOnlyErrors(false);
                    setShowAll(false);
                    setOpenScore(null);
                  }}
                />
                <section className="rp-samples">
                  <h3>
                    支持样本<span>给模型看的示例</span>
                  </h3>
                  <div className="rp-support-grid">
                    {result.classes.map((c) => (
                      <div key={c.id}>
                        <h4>{c.name}</h4>
                        <div>
                          {result.support
                            .filter((s) => s.class_id === c.id)
                            .map((s) => (
                              <img
                                key={s.id}
                                src={s.image}
                                alt={`${c.name}的支持样本`}
                              />
                            ))}
                        </div>
                      </div>
                    ))}
                  </div>
                </section>
                <section className="rp-samples">
                  <div className="rp-result-header">
                    <h3>
                      查询图像<span>逐张查看预测结果</span>
                    </h3>
                    <label className="rp-error-filter">
                      <input
                        type="checkbox"
                        checked={onlyErrors}
                        onChange={(e) => {
                          setOnlyErrors(e.target.checked);
                          setShowAll(false);
                          setOpenScore(null);
                        }}
                      />
                      只看误判（{result.total - result.correct}）
                    </label>
                  </div>
                  {queryFilter && (
                    <div className="rv-filter-caption" role="status">
                      <p>
                        图表筛选：真实{names.get(queryFilter.target)}
                        {queryFilter.predicted
                          ? " → 预测" + names.get(queryFilter.predicted)
                          : ""}{" "}
                        · {filtered.length}张
                      </p>
                      <button
                        type="button"
                        className="rp-button"
                        onClick={() => {
                          setQueryFilter(null);
                          setShowAll(false);
                        }}
                      >
                        显示全部类别
                      </button>
                    </div>
                  )}
                  <div className="rp-query-grid">
                    {filtered.slice(0, showAll ? 75 : 15).map((q) => (
                      <article
                        className={
                          q.correct ? "rp-query" : "rp-query rp-incorrect"
                        }
                        key={q.id}
                      >
                        <img
                          src={q.image}
                          alt={`图像真实类别：${names.get(q.target_id)}`}
                          loading="lazy"
                        />
                        <span className="rp-query-state">
                          {q.correct ? "识别正确" : "识别有误"}
                        </span>
                        <h4>{names.get(q.predicted_id)}</h4>
                        <p>真实类别：{names.get(q.target_id)}</p>
                        <button
                          type="button"
                          className="rp-score-toggle"
                          aria-expanded={openScore === q.id}
                          onClick={() =>
                            setOpenScore(openScore === q.id ? null : q.id)
                          }
                        >
                          类别分数
                          {openScore === q.id ? (
                            <CaretUp size={13} />
                          ) : (
                            <CaretDown size={13} />
                          )}
                        </button>
                        {openScore === q.id && (
                          <dl className="rp-scores">
                            {result.classes.map((c, i) => (
                              <div key={c.id}>
                                <dt>{c.name}</dt>
                                <dd>
                                  <span
                                    className="rv-score-meter"
                                    aria-hidden="true"
                                  >
                                    <span
                                      style={{
                                        width: q.probabilities[i] * 100 + "%",
                                      }}
                                    />
                                  </span>
                                  {(q.probabilities[i] * 100).toFixed(1)}%
                                </dd>
                              </div>
                            ))}
                          </dl>
                        )}
                      </article>
                    ))}
                  </div>
                  {onlyErrors && filtered.length === 0 && (
                    <p className="rp-note">
                      {queryFilter
                        ? "当前筛选范围没有误判。"
                        : "本次分类没有误判。"}
                    </p>
                  )}
                  {filtered.length > 15 && (
                    <button
                      type="button"
                      className="rp-button"
                      onClick={() => setShowAll(!showAll)}
                    >
                      {showAll
                        ? "收起图像"
                        : `显示全部${filtered.length}张图像`}
                    </button>
                  )}
                  <p className="rp-note">
                    类别分数描述模型的相对判断，不是经过概率校准的正确率。
                    {result.decision_rule === "balanced_capacity" &&
                      "整组类别分配可能与单张最高分不同。"}
                  </p>
                </section>
              </>
            )}
          </section>
        </div>
      )}
      {snapshot && section.id === "protocol" && (
        <div className="rp-info">
          <MethodGuide snapshot={snapshot} />
          <section className="rp-section">
            <h2>分类方案与原理</h2>
            <div className="rp-model-descriptions">
              {snapshot.models.map((m) => (
                <article key={m.id}>
                  <h3>
                    {m.name}
                    {m.id === snapshot.default_method && (
                      <span className="rp-default-label">默认</span>
                    )}
                  </h3>
                  <p>{m.description}</p>
                  <p className="rp-note">{m.training_note} · 256维ResNet12</p>
                </article>
              ))}
            </div>
          </section>
          <section className="rp-section">
            <h2>局部匹配模型如何识别图像</h2>
            <p className="rp-lead">
              ResNet12提取图像的整体特征与局部区域信息，结合每类给定的示例，判断待分类图像属于哪一类。
            </p>
            <ol className="rp-method-steps">
              <li>
                <strong>读取示例</strong>
                <p>每个任务包含5个类别，每类提供1张或5张已知类别的图像。</p>
              </li>
              <li>
                <strong>提取图像特征</strong>
                <p>
                  处理原图、翻转和裁剪视图，结合图像整体信息与局部区域相似性。
                </p>
              </li>
              <li>
                <strong>匹配与分类</strong>
                <p>
                  利用示例类别和待分类图像的共同分布调整类别原型，输出每张图像的类别。
                </p>
              </li>
            </ol>
          </section>
          <section className="rp-section">
            <h2>模型与输入</h2>
            <dl className="rp-specs">
              <div>
                <dt>骨干网络</dt>
                <dd>ResNet12 · 256维全局特征</dd>
              </div>
              <div>
                <dt>图像输入</dt>
                <dd>84×84 RGB图像</dd>
              </div>
              <div>
                <dt>默认模型参数</dt>
                <dd>
                  {snapshot.model.parameters.toLocaleString()}
                  ，含骨干与空间特征头
                </dd>
              </div>
              <div>
                <dt>示例数量</dt>
                <dd>每类1张或5张，共5个类别</dd>
              </div>
              <div>
                <dt>运行环境</dt>
                <dd>Windows本地CPU</dd>
              </div>
              <div>
                <dt>数据来源</dt>
                <dd>mini-ImageNet基础类别，无外部预训练权重</dd>
              </div>
            </dl>
          </section>
          <section className="rp-section">
            <h2>使用方式</h2>
            <p>
              选择内置图片或上传图片，再选择方案并开始分类。多个方案使用同一组参考图片和待分类图片，真实结果同步到模型对比；消融参照也需要实际运行。上传任务的真实标签仅用于预测后评分。
            </p>
            <p>
              内置任务每类有15张待分类图片。默认局部匹配和多数校准方案会使用同一批无标签图片调整原型；Baseline和MAML不使用其他待分类图片。真实类别只在预测结束后用于评分。
            </p>
            <p className="rp-note">
              上传任务支持1至75张待分类图片，默认关闭查询均衡；只有明确知道每类图片数量相同时才启用均衡。预测限定于所提供的5个类别，跨领域效果需要实测。
            </p>
          </section>
        </div>
      )}
      {snapshot && section.id === "evaluation" && inputSource === "builtin" && (
        <div className="rp-info">
          <TaskComparison
            results={taskResults}
            snapshot={snapshot}
            selected={method}
            plannedCount={runPlan.length}
            busy={busy}
            progress={progress}
            onCancel={cancel}
            onSelect={(id) => {
              selectModel(id);
              window.location.hash = labHref("lab04", "inference").slice(1);
            }}
          />
          {busy && runStartedAt !== null && (
            <WaitingTime startedAt={runStartedAt} />
          )}
        </div>
      )}
    </main>
  );
}
