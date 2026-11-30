import { useEffect, useId, useMemo, useRef, useState } from "react";
import { downloadJson } from "../api";
import { shortModelName, taskDiagnostics } from "./result-analysis";
import type { ProductMethod, ProductResult } from "./product-contract";
import "./task-diagnostics.css";

type ImageScope = "all" | "mixed" | "none";
export function TaskDiagnostics({
  results,
  uploadTaskId,
}: {
  results: ProductResult[];
  uploadTaskId?: string;
}) {
  const data = useMemo(() => taskDiagnostics(results), [results]);
  const [mode, setMode] = useState<"class" | "images" | "tradeoff">("class");
  const [classId, setClassId] = useState<string | null>(null);
  const [scope, setScope] = useState<ImageScope>("all");
  const [queryId, setQueryId] = useState<string | null>(null);
  const [focusMethod, setFocusMethod] = useState<ProductMethod | null>(null);
  const titleId = useId();
  const [compact, setCompact] = useState(
    () => window.matchMedia("(max-width: 600px)").matches,
  );
  useEffect(() => {
    const media = window.matchMedia("(max-width: 600px)");
    const update = () => setCompact(media.matches);
    media.addEventListener("change", update);
    return () => media.removeEventListener("change", update);
  }, []);
  const detail = useRef<HTMLDivElement | null>(null);
  const task = results[0];
  const taskKey = task
    ? task.revision + ":" + (uploadTaskId ?? task.seed) + ":" + task.shots
    : "";
  useEffect(() => {
    setClassId(null);
    setScope("all");
    setQueryId(null);
    setFocusMethod(null);
  }, [taskKey]);
  if (!task) return null;
  const names = new Map(task.classes.map((c) => [c.id, c.name]));
  const name = (r: ProductResult) => shortModelName(r.method, r.model);
  const filtered = data.queries.filter(
    (q) =>
      (!classId || q.target_id === classId) &&
      (scope === "all" ||
        (scope === "mixed"
          ? q.correct > 0 && q.correct < q.total
          : q.correct === 0)),
  );
  const selected = filtered.find((q) => q.id === queryId) ?? filtered[0];
  const focus = results.find((r) => r.method === focusMethod) ?? task;
  const maxSeconds = Math.max(
    1,
    Math.ceil(Math.max(...results.map((r) => r.latency_ms / 1000)) * 1.12),
  );
  const left = compact ? 46 : 64,
    top = 22,
    width = compact ? 280 : 620,
    height = 260;
  const inspectClass = (id: string, method: ProductMethod) => {
    setClassId(id);
    setScope("all");
    setQueryId(null);
    setFocusMethod(method);
    setMode("images");
  };
  return (
    <section className="td-section" aria-label="本次结果深入分析">
      <header className="rv-heading">
        <div>
          <h3>从总分看到每张图片</h3>
          <p>使用本次任务的逐张预测，查看类别差异、共同错误与计算耗时。</p>
        </div>
        <button
          type="button"
          className="rp-button"
          onClick={() =>
            downloadJson(
              {
                ...(uploadTaskId
                  ? { source: "upload", task_id: uploadTaskId }
                  : { seed: task.seed }),
                shots: task.shots,
                methods: results.map((r) => ({ id: r.method, name: r.model })),
                classes: data.classes,
                queries: data.queries.map(({ image, ...q }) => q),
              },
              "逐图对比-" + (uploadTaskId?.slice(0, 12) ?? task.seed) + ".json",
            )
          }
        >
          导出逐图对比
        </button>
      </header>
      <div
        className="rv-segment td-tabs"
        role="group"
        aria-label="结果分析视图"
      >
        <button
          type="button"
          aria-pressed={mode === "class"}
          onClick={() => setMode("class")}
        >
          类别表现
        </button>
        <button
          type="button"
          aria-pressed={mode === "images"}
          onClick={() => setMode("images")}
        >
          逐图对照
        </button>
        <button
          type="button"
          aria-pressed={mode === "tradeoff"}
          onClick={() => setMode("tradeoff")}
        >
          准确率与耗时
        </button>
      </div>
      {mode === "class" && (
        <>
          <p className="rp-note">
            每格表示该真实类别中识别正确的张数／总数，颜色越深表示召回率越高。点击格子查看该类别的图片。
          </p>
          <div
            className="td-table-scroll"
            role="region"
            aria-label="各方案类别召回率"
            tabIndex={0}
          >
            <table className="td-class-table">
              <caption className="sr-only">本次任务各方案的类别表现</caption>
              <thead>
                <tr>
                  <th scope="col">方案</th>
                  {data.classes.map((c) => (
                    <th scope="col" key={c.id}>
                      {c.name}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {results.map((r) => (
                  <tr key={r.method}>
                    <th scope="row">{name(r)}</th>
                    {data.classes.map((c) => {
                      const v = c.results.find((x) => x.method === r.method)!;
                      if (v.accuracy === null)
                        return (
                          <td key={c.id}>
                            <span className="rp-note">无查询样本</span>
                          </td>
                        );
                      return (
                        <td key={c.id}>
                          <button
                            type="button"
                            className={
                              "td-heat " +
                              (v.accuracy >= 0.8
                                ? "td-heat-high"
                                : v.accuracy >= 0.5
                                  ? "td-heat-mid"
                                  : "td-heat-low")
                            }
                            onClick={() => inspectClass(c.id, r.method)}
                          >
                            <strong>
                              {v.correct}/{v.total}
                            </strong>
                            <small>
                              {v.total
                                ? (v.accuracy * 100).toFixed(1) + "%"
                                : "无查询"}
                            </small>
                            <span className="sr-only">
                              ，{name(r)}，{c.name}，查看图片
                            </span>
                          </button>
                        </td>
                      );
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}
      {mode === "images" && (
        <>
          <div className="td-controls">
            <label>
              真实类别
              <select
                value={classId ?? "all"}
                onChange={(e) => {
                  setClassId(e.target.value === "all" ? null : e.target.value);
                  setQueryId(null);
                }}
              >
                <option value="all">全部类别</option>
                {task.classes.map((c) => (
                  <option key={c.id} value={c.id}>
                    {c.name}
                  </option>
                ))}
              </select>
            </label>
            <label>
              识别情况
              <select
                value={scope}
                onChange={(e) => {
                  setScope(e.target.value as ImageScope);
                  setQueryId(null);
                }}
              >
                <option value="all">全部图片</option>
                <option value="mixed">部分方案识别正确</option>
                <option value="none">所有方案均误判</option>
              </select>
            </label>
            {(classId || scope !== "all") && (
              <button
                type="button"
                className="rp-button"
                onClick={() => {
                  setClassId(null);
                  setScope("all");
                  setQueryId(null);
                }}
              >
                清除图片筛选
              </button>
            )}
          </div>
          <p className="rp-note" role="status">
            共{filtered.length}张图片 ·
            每张图片显示“识别正确的方案数／已完成方案数”。点击查看各方案的具体预测。
          </p>
          <div className="td-image-layout">
            <div className="td-image-grid">
              {filtered.map((q) => (
                <button
                  key={q.id}
                  type="button"
                  className={
                    "td-image " +
                    (q.correct === q.total
                      ? "td-image-all"
                      : q.correct
                        ? "td-image-mixed"
                        : "td-image-none")
                  }
                  aria-pressed={selected?.id === q.id}
                  aria-label={
                    "查询图像" +
                    (q.index + 1) +
                    "，真实" +
                    names.get(q.target_id) +
                    "，" +
                    q.correct +
                    "/" +
                    q.total +
                    "正确，已完成方案"
                  }
                  onClick={() => {
                    setQueryId(q.id);
                    if (window.matchMedia("(max-width: 900px)").matches)
                      requestAnimationFrame(() =>
                        detail.current?.scrollIntoView({ block: "start" }),
                      );
                  }}
                >
                  <img src={q.image} alt="" loading="lazy" />
                  <span>
                    {q.correct}/{q.total}正确
                  </span>
                </button>
              ))}
            </div>
            {selected && (
              <div
                className="td-image-detail"
                ref={detail}
                tabIndex={0}
                role="region"
                aria-label="当前图片的各方案预测"
              >
                <img
                  src={selected.image}
                  alt={
                    "当前查询图像，真实类别：" + names.get(selected.target_id)
                  }
                />
                <h4>真实类别：{names.get(selected.target_id)}</h4>
                <p className="rp-note">
                  查询图像{selected.index + 1} · {selected.correct}/
                  {selected.total}个方案识别正确
                </p>
                <ul>
                  {selected.predictions.map((p) => (
                    <li
                      key={p.method}
                      className={
                        (p.correct ? "td-right" : "td-wrong") +
                        (p.method === focusMethod ? " td-focused" : "")
                      }
                    >
                      <span>{shortModelName(p.method, p.model)}</span>
                      <strong>
                        {p.correct ? "✓ " : "× "}
                        {names.get(p.predicted_id)}
                        <small>{p.correct ? "识别正确" : "识别有误"}</small>
                      </strong>
                    </li>
                  ))}
                </ul>
              </div>
            )}
          </div>
          {!filtered.length && (
            <p className="td-empty">
              当前筛选下没有图片。调整类别或识别情况即可查看其他结果。
            </p>
          )}
          {results.length === 1 && (
            <p className="rp-note">
              目前仅有一个方案完成；完成多个方案后，可以观察它们是否错在同一张图上。
            </p>
          )}
        </>
      )}
      {mode === "tradeoff" && (
        <>
          <p className="rp-note">
            每个点对应一个已完成方案：越靠上本次准确率越高，越靠左本次耗时越短。使用单次本机实测，不代表重复计时或跨设备性能。
          </p>
          <div
            className="td-tradeoff-chart"
            role="region"
            tabIndex={0}
            aria-label="准确率与耗时散点图"
          >
            <svg
              className="td-tradeoff-svg"
              viewBox={compact ? "0 0 352 340" : "0 0 720 340"}
              role="img"
              aria-labelledby={titleId}
            >
              <title id={titleId}>
                本次任务准确率与编码分类耗时散点图，详细数值见下方方案列表
              </title>
              {[0, 20, 40, 60, 80, 100].map((v) => (
                <g key={v}>
                  <line
                    x1={left}
                    y1={top + height * (1 - v / 100)}
                    x2={left + width}
                    y2={top + height * (1 - v / 100)}
                    stroke="#d8ccbb"
                    strokeDasharray="4 4"
                  />
                  <text
                    x={left - 10}
                    y={top + height * (1 - v / 100) + 4}
                    textAnchor="end"
                  >
                    {v}%
                  </text>
                </g>
              ))}
              {(compact ? [0, 0.5, 1] : [0, 0.25, 0.5, 0.75, 1]).map((v) => (
                <g key={v}>
                  <line
                    x1={left + width * v}
                    y1={top}
                    x2={left + width * v}
                    y2={top + height}
                    stroke="#e0d6c8"
                  />
                  <text
                    x={left + width * v}
                    y={top + height + 22}
                    textAnchor="middle"
                  >
                    {(maxSeconds * v).toFixed(1)}
                  </text>
                </g>
              ))}
              <text x={left + width / 2} y={329} textAnchor="middle">
                编码与分类耗时（秒）
              </text>
              {results.map((r, i) => (
                <g key={r.method}>
                  <circle
                    cx={left + (width * r.latency_ms) / 1000 / maxSeconds}
                    cy={top + height * (1 - r.accuracy)}
                    r={focus.method === r.method ? 10 : 7}
                    fill={focus.method === r.method ? "#8f3f1d" : "#64837d"}
                    stroke="#fffaf3"
                    strokeWidth="2"
                  >
                    <title>
                      {name(r)}：{(r.accuracy * 100).toFixed(2)}%，
                      {(r.latency_ms / 1000).toFixed(2)}秒
                    </title>
                  </circle>
                  {focus.method === r.method && (
                    <text
                      x={left + (width * r.latency_ms) / 1000 / maxSeconds}
                      y={top + height * (1 - r.accuracy) - 16}
                      textAnchor="middle"
                      fontWeight="700"
                    >
                      {i + 1}
                    </text>
                  )}
                </g>
              ))}
            </svg>
          </div>
          <div
            className="td-tradeoff-options"
            role="group"
            aria-label="高亮散点方案"
          >
            {results.map((r, i) => (
              <button
                type="button"
                key={r.method}
                aria-pressed={focus.method === r.method}
                onClick={() => setFocusMethod(r.method)}
              >
                <span>
                  {i + 1}. {name(r)}
                </span>
                <strong>
                  {(r.accuracy * 100).toFixed(2)}%
                  <small>{(r.latency_ms / 1000).toFixed(2)} s</small>
                </strong>
              </button>
            ))}
          </div>
          <p className="rp-note">
            高亮：{focus.model} · {focus.correct}/{focus.total}正确 ·{" "}
            {(focus.latency_ms / 1000).toFixed(2)}{" "}
            s。接近或重叠的点可通过方案列表分别查看。
          </p>
        </>
      )}
    </section>
  );
}
