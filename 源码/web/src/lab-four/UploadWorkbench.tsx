import { useEffect, useRef, useState } from "react";
import { request, downloadJson } from "../api";
import type {
  ProductMethod,
  ProductResult,
  LiveCatalog,
} from "./product-contract";
import { validResultTrace } from "./product-contract";
import { CalibrationPanel } from "./CalibrationPanel";
import { TaskComparison } from "./TaskComparison";
import { EpisodeVisuals } from "./ResultVisuals";
import type { QueryFilter } from "./result-analysis";
import { labHref } from "../routes";
import "./upload-workbench.css";

type Picture = { name: string; image: string };
type Category = { name: string; support: Picture[] };
type QueryInput = Picture & { target: number | null };
export type UploadResult = Omit<
  ProductResult,
  "queries" | "correct" | "accuracy" | "seed" | "ways"
> & {
  source: "upload";
  task_id: string;
  labeled_total: number;
  correct: number | null;
  accuracy: number | null;
  decision_note: string;
  queries: (Omit<ProductResult["queries"][number], "target_id" | "correct"> & {
    name: string;
    target_id: string | null;
    correct: boolean | null;
  })[];
};
type UploadPayload = {
  method: ProductMethod;
  shots: 1 | 5;
  seed: number;
  classes: Category[];
  queries: QueryInput[];
  balanced: boolean;
};
const pct = (n: number) => (n * 100).toFixed(2) + "%";
async function imageFile(file: File): Promise<Picture> {
  if (
    !["image/png", "image/jpeg", "image/webp"].includes(file.type) ||
    file.size > 10 * 1024 * 1024
  )
    throw Error("请选择10MB以内的PNG、JPEG或WebP图片。");
  const bitmap = await createImageBitmap(file).catch(() => {
    throw Error("无法读取“" + file.name + "”，请选择有效的静态图片。");
  });
  try {
    if (bitmap.width * bitmap.height > 16000000)
      throw Error("单张图片请不超过1600万像素。");
    const canvas = document.createElement("canvas");
    canvas.width = 84;
    canvas.height = 84;
    const ctx = canvas.getContext("2d", { alpha: false });
    if (!ctx) throw Error("浏览器无法处理图片");
    ctx.drawImage(bitmap, 0, 0, 84, 84);
    return {
      name: file.name.slice(0, 180),
      image: canvas.toDataURL("image/png"),
    };
  } finally {
    bitmap.close();
  }
}
export function validUploadResult(
  value: unknown,
  snapshot: LiveCatalog,
  p: UploadPayload,
): value is UploadResult {
  if (!value || typeof value !== "object") return false;
  const v = value as UploadResult,
    m = snapshot.models.find((m) => m.id === p.method);
  if (
    !m ||
    "formal" in v ||
    "metrics" in v ||
    "distributions" in v ||
    v.source !== "upload" ||
    v.compute !== "live" ||
    v.method !== p.method ||
    v.model !== m.name ||
    v.revision !== snapshot.revision ||
    v.checkpoint_sha256 !== m.checkpoint_sha256 ||
    v.shots !== p.shots ||
    typeof v.task_id !== "string" ||
    !/^[a-f0-9]{64}$/.test(v.task_id) ||
    !Number.isFinite(v.latency_ms) ||
    v.latency_ms < 0 ||
    !Array.isArray(v.classes) ||
    v.classes.length !== 5 ||
    !Array.isArray(v.support) ||
    v.support.length !== 5 * p.shots ||
    !Array.isArray(v.queries) ||
    v.queries.length !== p.queries.length ||
    v.total !== p.queries.length
  )
    return false;
  if (
    !v.classes.every(
      (c, i) =>
        c && c.id === "class-" + i && c.name === p.classes[i].name.trim(),
    )
  )
    return false;
  const ids = v.classes.map((c) => c.id),
    samples = [...v.support, ...v.queries];
  if (
    samples.some(
      (s) => !s || typeof s.image !== "string" || typeof s.id !== "string",
    ) ||
    new Set(samples.map((s) => s.id)).size !== samples.length ||
    samples.some(
      (s) =>
        !s.image.startsWith("data:image/png;base64,") ||
        !/^[a-f0-9]{64}$/.test(s.id),
    )
  )
    return false;
  if (!v.support.every((s, i) => s.class_id === ids[Math.floor(i / p.shots)]))
    return false;
  const balanced = p.balanced && m.balanced_queries,
    rule =
      p.method === "regional" && p.balanced
        ? "balanced_capacity"
        : "score_argmax";
  if (
    v.balanced_queries !== balanced ||
    v.decision_rule !== rule ||
    !validResultTrace(v, p.method, p.shots, v.total, balanced) ||
    v.transductive !==
      (m.transductive && (p.method !== "no_update" || balanced))
  )
    return false;
  if (
    !v.queries.every((q, i) => {
      const target = p.queries[i].target;
      const expected = target === null ? null : ids[target];
      const ps = q.probabilities;
      return (
        q.name === p.queries[i].name &&
        q.target_id === expected &&
        q.correct ===
          (expected === null ? null : q.predicted_id === expected) &&
        ids.includes(q.predicted_id) &&
        Array.isArray(ps) &&
        ps.length === 5 &&
        ps.every((n) => Number.isFinite(n) && n >= 0 && n <= 1) &&
        Math.abs(ps.reduce((a, b) => a + b, 0) - 1) < 1e-5 &&
        Math.abs(q.confidence - ps[ids.indexOf(q.predicted_id)]) < 1e-7 &&
        (rule !== "score_argmax" || q.confidence === Math.max(...ps))
      );
    })
  )
    return false;
  const labeled = v.queries.filter((q) => q.target_id !== null),
    correct = labeled.filter((q) => q.correct).length;
  return (
    v.labeled_total === labeled.length &&
    v.correct === (labeled.length ? correct : null) &&
    (labeled.length
      ? typeof v.accuracy === "number" &&
        Math.abs(v.accuracy - correct / labeled.length) < 1e-9
      : v.accuracy === null) &&
    (rule !== "balanced_capacity" ||
      ids.every(
        (id) =>
          v.queries.filter((q) => q.predicted_id === id).length === v.total / 5,
      ))
  );
}
function scored(r: UploadResult): ProductResult | null {
  if (r.labeled_total !== r.total || r.correct === null || r.accuracy === null)
    return null;
  return {
    ...r,
    // Only the common plot adapters need a numeric seed; exports identify uploads by task_id.
    seed: 0,
    ways: 5,
    correct: r.correct,
    accuracy: r.accuracy,
    queries: r.queries as ProductResult["queries"],
  };
}
export function UploadWorkbench({
  snapshot,
  view,
  labActive,
  ready,
  onBusy,
}: {
  snapshot: LiveCatalog;
  view: string;
  labActive: boolean;
  ready: boolean;
  onBusy: (v: boolean) => void;
}) {
  const [referenceBank, setReferenceBank] = useState<Category[]>(
    Array.from({ length: 5 }, (_, i) => ({
      name: "类别" + (i + 1),
      support: [],
    })),
  );
  const [queries, setQueries] = useState<QueryInput[]>([]),
    [shots, setShots] = useState<1 | 5>(1),
    [balanced, setBalanced] = useState(false);
  // The prefix belongs to this task; changing shots never discards original uploads.
  const classes = referenceBank.map(({ name, support }) => ({
    name,
    support: support.slice(0, shots),
  }));
  const reserveCount = referenceBank.reduce(
    (n, c) => n + Math.max(0, c.support.length - shots),
    0,
  );
  const [method, setMethod] = useState<ProductMethod>("regional"),
    [selection, setSelection] = useState<ProductMethod[]>(
      snapshot.default_comparison,
    );
  const [results, setResults] = useState<UploadResult[]>([]),
    [plan, setPlan] = useState<ProductMethod[]>([]),
    [busy, setBusy] = useState(false),
    [reading, setReading] = useState(false),
    [error, setError] = useState(""),
    [progress, setProgress] = useState(""),
    [filter, setFilter] = useState<QueryFilter>(null),
    [errorsOnly, setErrorsOnly] = useState(false);
  const deferred = useRef<(() => void) | null>(null);
  const current = useRef<AbortController | null>(null);
  const runBusy = useRef(false);
  const fileRead = useRef<AbortController | null>(null);
  useEffect(() => {
    setResults([]);
    setPlan([]);
    setProgress("");
    setError("");
  }, [snapshot.revision]);
  useEffect(() => {
    if (!labActive) return;
    return () => {
      deferred.current?.();
      deferred.current = null;
      if (current.current) setProgress("已停止等待，保留已完成结果。");
      fileRead.current?.abort();
      fileRead.current = null;
      current.current?.abort();
      current.current = null;
      runBusy.current = false;
      setBusy(false);
      setReading(false);
      onBusy(false);
    };
  }, [labActive, snapshot.revision, onBusy]);
  const active =
      view === "evaluation"
        ? results[0]
        : results.find((r) => r.method === method),
    numeric = results.map(scored).filter((r): r is ProductResult => r !== null);
  const clear = () => {
    setResults([]);
    setPlan([]);
    setError("");
    setProgress("");
    setFilter(null);
    setErrorsOnly(false);
  };
  const loadImages = async (files: FileList | null, index: number | null) => {
    if (!files?.length || fileRead.current || runBusy.current || !labActive)
      return;
    const batch = Array.from(files),
      controller = new AbortController();
    fileRead.current = controller;
    setReading(true);
    onBusy(true);
    setError("");
    try {
      if (index === null && queries.length + files.length > 75)
        throw Error("最多上传75张待分类图片。");
      if (
        index !== null &&
        classes[index].support.length + files.length > shots
      )
        throw Error("每类需要" + shots + "张参考图片，请先移除多余图片。");
      const seen = new Set(
        [...referenceBank.flatMap((c) => c.support), ...queries].map(
          (p) => p.image,
        ),
      );
      const pictures: Picture[] = [];
      for (const file of batch) {
        const pic = await imageFile(file);
        if (controller.signal.aborted) return;
        if (seen.has(pic.image))
          throw Error(
            "图片重复：“" +
              pic.name +
              "”已在本次输入中。本批未添加，原输入和结果已保留。",
          );
        seen.add(pic.image);
        pictures.push(pic);
      }
      clear();
      if (index === null)
        setQueries((q) => [
          ...q,
          ...pictures.map((p) => ({ ...p, target: null })),
        ]);
      else
        setReferenceBank((c) =>
          c.map((v, i) =>
            i === index ? { ...v, support: [...v.support, ...pictures] } : v,
          ),
        );
    } catch (e) {
      if (!controller.signal.aborted)
        setError(e instanceof Error ? e.message : "图片读取失败");
    } finally {
      if (fileRead.current === controller) {
        fileRead.current = null;
        setReading(false);
        onBusy(false);
      }
    }
  };
  const cancel = () => {
    current.current?.abort();
    current.current = null;
    deferred.current?.();
    deferred.current = null;
    runBusy.current = false;
    setBusy(false);
    onBusy(false);
    setProgress("已停止等待，保留已完成结果；服务器已开始的计算可能仍会结束。");
  };
  const run = async (compare: boolean) => {
    if (runBusy.current || fileRead.current || !labActive || !ready) return;
    if (
      classes.some((c) => !c.name.trim() || c.support.length !== shots) ||
      new Set(classes.map((c) => c.name.trim())).size !== 5
    ) {
      setError(
        "请填写5个不同的类别名称，并为每类上传" + shots + "张参考图片。",
      );
      return;
    }
    if (!queries.length) {
      setError("请上传至少一张待分类图片。");
      return;
    }
    if (balanced && queries.length % 5) {
      setError("均衡模式要求待分类图片总数为5的倍数。");
      return;
    }
    const ids = compare
      ? snapshot.models.filter((m) => selection.includes(m.id)).map((m) => m.id)
      : [method];
    if (compare && ids.length < 2) {
      setError("请至少选择两个对比方案。");
      return;
    }
    const previous = () => {
      setResults(results);
      setPlan(plan);
      setMethod(method);
    };
    deferred.current = results.length ? previous : null;
    if (compare && !ids.includes(method)) setMethod(ids[0]);
    const controller = new AbortController();
    current.current = controller;
    runBusy.current = true;
    setBusy(true);
    onBusy(true);
    clear();
    setPlan(ids);
    const completed: UploadResult[] = [];
    try {
      for (const id of ids) {
        setProgress(
          "正在运行 " +
            (completed.length + 1) +
            "/" +
            ids.length +
            " · " +
            snapshot.models.find((m) => m.id === id)!.name,
        );
        const payload: UploadPayload = {
          method: id,
          shots,
          seed: 0,
          classes,
          queries,
          balanced,
        };
        const data = await request<unknown>("/api/labs/lab04/product/upload", {
          method: "POST",
          body: JSON.stringify(payload),
          signal: controller.signal,
          timeoutMs: 240000,
        });
        if (controller.signal.aborted || current.current !== controller) return;
        if (!validUploadResult(data, snapshot, payload))
          throw Error("上传任务返回的结果未通过核对，请重试。");
        if (completed.length && completed[0].task_id !== data.task_id)
          throw Error("对比图片发生变化，请重新运行。");
        completed.push(data);
        deferred.current = null;
        if (completed.length === 1 || data.method === method)
          setMethod(data.method);
        setResults([...completed]);
      }
      setProgress(ids.length + "个方案已完成真实推理。");
    } catch (e) {
      if (!controller.signal.aborted) {
        deferred.current?.();
        deferred.current = null;
        setError(e instanceof Error ? e.message : "分类未完成");
        setProgress(
          completed.length
            ? `本次对比未完成；已保留 ${completed.length}/${ids.length} 个方案的结果。`
            : results.length
              ? "本次运行未完成，上一次成功运行的结果仍保留在模型对比中。"
              : "本次分类未完成，可以重试。",
        );
      }
    } finally {
      if (current.current === controller) {
        current.current = null;
        runBusy.current = false;
        setBusy(false);
        onBusy(false);
      }
    }
  };
  const supportCount = classes.reduce((n, c) => n + c.support.length, 0),
    labeled = queries.filter((q) => q.target !== null).length;
  const namesReady =
    classes.every((c) => c.name.trim()) &&
    new Set(classes.map((c) => c.name.trim())).size === 5;
  const nextStep = !ready
    ? "请重新连接模型后运行。"
    : !namesReady
      ? "请填写五个不同的类别名称。"
      : supportCount !== shots * 5
        ? `还需 ${shots * 5 - supportCount} 张参考图，请补齐各类示例。`
        : !queries.length
          ? "请至少添加一张待分类图。"
          : balanced && queries.length % 5
            ? "启用均衡时，查询数必须是 5 的倍数。"
            : "输入已就绪，可以开始分类。";
  const canRun =
    ready &&
    namesReady &&
    supportCount === shots * 5 &&
    queries.length > 0 &&
    (!balanced || queries.length % 5 === 0);
  const rows =
    active?.queries.filter(
      (q) =>
        (!errorsOnly || q.correct === false) &&
        (!filter ||
          (q.target_id === filter.target &&
            (!filter.predicted || q.predicted_id === filter.predicted))),
    ) ?? [];
  const names = new Map(active?.classes.map((c) => [c.id, c.name]) ?? []);
  return (
    <div className="upload-workbench">
      {view !== "evaluation" && (
        <section className="rp-section upload-input">
          <h2>上传图片，建立自己的分类任务</h2>
          <p>
            先为5个类别提供参考图片，再上传1至75张待分类图片。模型只在这5类中选择；图片在浏览器缩放为84×84后发送到本机服务。
          </p>
          <fieldset disabled={busy || reading}>
            <legend>任务设置</legend>
            <div className="upload-controls">
              <label>
                每类参考图片
                <select
                  aria-label="每类参考图片数量"
                  value={shots}
                  onChange={(e) => {
                    const n = Number(e.target.value) as 1 | 5;
                    if (n !== shots) {
                      setShots(n);
                      clear();
                    }
                  }}
                >
                  <option value={1}>1张（1-shot）</option>
                  <option value={5}>5张（5-shot）</option>
                </select>
              </label>
              <label>
                分类方案
                <select
                  aria-label="上传分类方案"
                  value={method}
                  onChange={(e) => {
                    setMethod(e.target.value as ProductMethod);
                    setFilter(null);
                    setErrorsOnly(false);
                  }}
                >
                  {snapshot.models.map((m) => (
                    <option key={m.id} value={m.id}>
                      {m.name}
                    </option>
                  ))}
                </select>
              </label>
            </div>
            {reserveCount > 0 && (
              <p className="upload-reserve" role="status">
                本次每类只用第 1 张参考图。另有 {reserveCount} 张保留给
                5-shot，不会提交；移除当前图片后，下一张会补上。
              </p>
            )}
            <div className="upload-classes">
              {classes.map((c, i) => (
                <section key={i}>
                  <label htmlFor={"upload-class-" + i}>类别{i + 1}</label>
                  <input
                    id={"upload-class-" + i}
                    value={c.name}
                    maxLength={60}
                    onChange={(e) => {
                      setReferenceBank((cs) =>
                        cs.map((v, j) =>
                          i === j ? { ...v, name: e.target.value } : v,
                        ),
                      );
                      clear();
                    }}
                  />
                  <div className="upload-thumbs">
                    {c.support.map((p, j) => (
                      <div key={j}>
                        <img src={p.image} alt={p.name} />
                        <button
                          aria-label={"移除参考图片 " + p.name}
                          onClick={() => {
                            setReferenceBank((cs) =>
                              cs.map((v, k) =>
                                k === i
                                  ? {
                                      ...v,
                                      support: v.support.filter(
                                        (_, n) => n !== j,
                                      ),
                                    }
                                  : v,
                              ),
                            );
                            clear();
                          }}
                        >
                          ×
                        </button>
                      </div>
                    ))}
                  </div>
                  <label className="upload-file">
                    添加参考图片 {c.support.length}/{shots}
                    <input
                      aria-label={"类别" + (i + 1) + "参考图片"}
                      type="file"
                      accept="image/png,image/jpeg,image/webp"
                      multiple
                      onChange={(e) => {
                        void loadImages(e.target.files, i);
                        e.target.value = "";
                      }}
                    />
                  </label>
                </section>
              ))}
            </div>
            <div className="upload-query-head">
              <h3>待分类图片（{queries.length}/75）</h3>
              <label className="upload-file">
                添加待分类图片
                <input
                  aria-label="待分类图片"
                  type="file"
                  accept="image/png,image/jpeg,image/webp"
                  multiple
                  onChange={(e) => {
                    void loadImages(e.target.files, null);
                    e.target.value = "";
                  }}
                />
              </label>
              {queries.length > 0 && (
                <button
                  className="rp-button"
                  onClick={() => {
                    setQueries([]);
                    clear();
                  }}
                >
                  清空图片
                </button>
              )}
            </div>
            <p className="rp-note">
              真实类别可选，仅在预测完成后评分。未填写时显示预测类别与分数，不显示准确率；部分填写时只对已标注图片评分。
            </p>
            <div className="upload-queries">
              {queries.map((q, i) => (
                <article key={i}>
                  <img src={q.image} alt={q.name} />
                  <div>
                    <span title={q.name}>{q.name}</span>
                    <select
                      aria-label={"图片" + (i + 1) + "真实类别"}
                      value={q.target ?? ""}
                      onChange={(e) => {
                        setQueries((qs) =>
                          qs.map((v, j) =>
                            i === j
                              ? {
                                  ...v,
                                  target:
                                    e.target.value === ""
                                      ? null
                                      : Number(e.target.value),
                                }
                              : v,
                          ),
                        );
                        clear();
                      }}
                    >
                      <option value="">真实类别未知</option>
                      {classes.map((c, j) => (
                        <option key={j} value={j}>
                          {c.name}
                        </option>
                      ))}
                    </select>
                  </div>
                  <button
                    aria-label={"移除待分类图片 " + q.name}
                    onClick={() => {
                      setQueries((qs) => qs.filter((_, j) => j !== i));
                      clear();
                    }}
                  >
                    ×
                  </button>
                </article>
              ))}
            </div>
            <label className="upload-balance">
              <input
                type="checkbox"
                checked={balanced}
                onChange={(e) => {
                  setBalanced(e.target.checked);
                  clear();
                }}
              />
              已知每个类别的待分类图片数量相同，启用查询均衡
            </label>
            <p className="rp-note">
              普通上传默认关闭均衡，支持单张预测。均衡关闭时，“不使用查询均衡”与完整校准的设置相同。
            </p>
            <details className="rp-comparison-picker">
              <summary>对比方案 · 已选{selection.length}项</summary>
              <div className="rp-selection-actions">
                <button
                  onClick={() => setSelection(snapshot.models.map((m) => m.id))}
                >
                  全选
                </button>
                <button
                  onClick={() => setSelection(snapshot.default_comparison)}
                >
                  选择主模型
                </button>
                <button onClick={() => setSelection([])}>清空</button>
              </div>
              <div className="upload-methods">
                {snapshot.models.map((m) => (
                  <label key={m.id}>
                    <input
                      type="checkbox"
                      checked={selection.includes(m.id)}
                      onChange={(e) =>
                        setSelection((s) =>
                          e.target.checked
                            ? [...s, m.id]
                            : s.filter((id) => id !== m.id),
                        )
                      }
                    />
                    {m.name}
                  </label>
                ))}
              </div>
            </details>
            <div className="upload-readiness" role="status">
              <strong>{reading ? "正在读取图片…" : nextStep}</strong>
              <p>
                参考图 {supportCount}/{shots * 5} · 待分类 {queries.length}/75 ·
                已标注 {labeled}/{queries.length}
              </p>
            </div>
            <div className="rp-task-actions">
              <button
                disabled={!canRun}
                className="rp-button rp-primary"
                onClick={() => void run(false)}
              >
                开始上传图片分类
              </button>
              <button
                disabled={!canRun || selection.length < 2}
                className="rp-button"
                onClick={() => void run(true)}
              >
                运行上传图片对比（{selection.length}项）
              </button>
            </div>
          </fieldset>
        </section>
      )}
      {error && (
        <div className="rp-error" role="alert">
          {error}
        </div>
      )}
      {progress && (
        <p className="rp-status" role="status">
          {progress}
        </p>
      )}
      {busy && (
        <button className="rp-button" onClick={cancel}>
          停止等待
        </button>
      )}
      {!active && (
        <section className="rp-empty">
          <h2>
            {busy
              ? "正在处理上传图片"
              : results.length
                ? "所选方案尚未运行"
                : plan.length
                  ? "暂无上传分类结果"
                  : "尚未运行上传任务"}
          </h2>
          <p>
            {results.length && !busy
              ? "运行所选方案，或在模型对比中查看已完成的结果。"
              : plan.length && !busy
                ? "这次运行没有产生可展示的预测。原图片已保留，可返回任务设置重试。"
                : view === "evaluation" && !busy
                  ? "先在图像分类中上传参考图和待分类图，运行后即可在这里查看同一批图片的结果。"
                  : "完成后展示真实预测和各方案结果。CPU推理需要等待，请保持页面打开。"}
          </p>
          {view === "evaluation" && !busy && (
            <a className="rp-button" href={labHref("lab04", "inference")}>
              前往图像分类
            </a>
          )}
        </section>
      )}
      {active && view !== "evaluation" && (
        <section className="rp-section upload-results">
          <header className="rp-result-header">
            <div>
              <h2>上传图片分类结果</h2>
              <p>
                {active.model} · {active.total}张图片 ·{" "}
                {(active.latency_ms / 1000).toFixed(2)}秒
              </p>
            </div>
            <button
              className="rp-button"
              onClick={() =>
                downloadJson(
                  { source: "upload", task_id: active.task_id, runs: [active] },
                  "上传图片推理结果.json",
                )
              }
            >
              导出结果
            </button>
          </header>
          <div className="upload-score">
            <strong>
              {active.accuracy === null ? "预测完成" : pct(active.accuracy)}
            </strong>
            <span>
              {active.accuracy === null
                ? "未提供真实标签，不计算准确率"
                : active.correct +
                  "/" +
                  active.labeled_total +
                  "张已标注图片识别正确" +
                  (active.labeled_total < active.total
                    ? "（部分图片评分）"
                    : "")}
            </span>
          </div>
          <p className="rp-note">
            {active.decision_note}。类别分数未经概率校准。
          </p>
          <CalibrationPanel
            trace={active.calibration_trace}
            classes={active.classes}
          />
          {scored(active) && (
            <EpisodeVisuals
              result={scored(active)!}
              filter={filter}
              onFilter={setFilter}
            />
          )}
          <label>
            <input
              type="checkbox"
              checked={errorsOnly}
              onChange={(e) => setErrorsOnly(e.target.checked)}
            />
            仅看有标签的误判图片
          </label>
          {rows.length === 0 && (
            <p className="rp-note">
              没有符合当前筛选条件的已标注误判或查询图片。
            </p>
          )}
          <div className="upload-predictions">
            {rows.map((q) => (
              <article key={q.id}>
                <img src={q.image} alt={q.name} />
                <div>
                  <h3>{names.get(q.predicted_id)}</h3>
                  <p>{q.name}</p>
                  <p>
                    {q.target_id === null
                      ? "真实类别未提供"
                      : "真实类别：" +
                        names.get(q.target_id) +
                        " · " +
                        (q.correct ? "正确" : "误判")}
                  </p>
                  <details>
                    <summary>类别分数</summary>
                    {q.probabilities.map((n, i) => (
                      <div className="upload-prob" key={i}>
                        <span>{active.classes[i].name}</span>
                        <meter
                          aria-label={active.classes[i].name + "的类别分数"}
                          min={0}
                          max={1}
                          value={n}
                        />
                        <b>{pct(n)}</b>
                      </div>
                    ))}
                  </details>
                </div>
              </article>
            ))}
          </div>
        </section>
      )}
      {active &&
        view === "evaluation" &&
        (numeric.length === results.length ? (
          <TaskComparison
            results={numeric}
            snapshot={snapshot}
            selected={method}
            plannedCount={plan.length}
            busy={busy}
            progress={progress}
            onCancel={cancel}
            onSelect={(id) => {
              setMethod(id);
              window.location.hash = labHref("lab04", "inference").slice(1);
            }}
            upload={{
              taskId: active.task_id,
              exportResults: () =>
                downloadJson(
                  { source: "upload", task_id: active.task_id, runs: results },
                  "上传图片模型对比.json",
                ),
            }}
            balanced={balanced}
          />
        ) : (
          <section className="rp-section">
            <h2>上传任务实时对比</h2>
            <CalibrationPanel
              trace={
                results.find((r) => r.method === "full")?.calibration_trace
              }
              classes={active.classes}
            />
            <p>
              没有完整真实标签时，不进行整体准确率和消融增益比较。以下为各方案实际输出；部分标签的准确率仅针对已标注部分。
            </p>
            <div
              className="rp-table-scroll"
              tabIndex={0}
              role="region"
              aria-label="上传方案的评分与耗时"
            >
              <table className="rp-model-table">
                <thead>
                  <tr>
                    <th>方案</th>
                    <th>已标注图片准确率</th>
                    <th>标注数量</th>
                    <th>推理耗时</th>
                  </tr>
                </thead>
                <tbody>
                  {results.map((r) => (
                    <tr key={r.method}>
                      <th>{r.model}</th>
                      <td>
                        {r.accuracy === null ? "未提供标签" : pct(r.accuracy)}
                      </td>
                      <td>
                        {r.labeled_total}/{r.total}
                      </td>
                      <td>{(r.latency_ms / 1000).toFixed(2)}秒</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <div
              className="rp-table-scroll"
              tabIndex={0}
              role="region"
              aria-label="各上传图片的方案预测"
            >
              <table className="rp-model-table">
                <thead>
                  <tr>
                    <th>图片</th>
                    {results.map((r) => (
                      <th key={r.method}>{r.model}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {active.queries.map((q, i) => (
                    <tr key={q.id}>
                      <th>{q.name}</th>
                      {results.map((r) => (
                        <td key={r.method}>
                          {names.get(r.queries[i].predicted_id)}
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <button
              className="rp-button"
              onClick={() =>
                downloadJson(
                  { source: "upload", task_id: active.task_id, runs: results },
                  "上传图片模型对比.json",
                )
              }
            >
              导出对比
            </button>
          </section>
        ))}
    </div>
  );
}
