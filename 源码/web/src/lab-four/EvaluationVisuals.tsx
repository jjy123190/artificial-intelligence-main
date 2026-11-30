import { useId, useState } from "react";
import { downloadJson } from "../api";
import { modelGroups } from "./product-contract";
import type {
  ProductContrast,
  ProductSnapshot,
  ModuleConfiguration,
} from "./product-contract";
import { shortModelName } from "./result-analysis";
import { TaskDistributionView } from "./TaskDistributionView";
import "./result-visuals.css";

const percent = (v: number) => (v * 100).toFixed(2) + "%";
const delta = (v: number) => (v > 0 ? "+" : "") + (v * 100).toFixed(2);
const moduleColumns: [keyof Omit<ModuleConfiguration, "method">, string][] = [
  ["alignment", "分布对齐"],
  ["mean", "均值校准"],
  ["variance", "方差校准"],
  ["update", "原型更新"],
  ["balance", "查询均衡"],
  ["flip", "双视图"],
  ["local", "局部匹配"],
];
function DownloadSvg({ id, name }: { id: string; name: string }) {
  return (
    <button
      className="rp-button rv-export"
      type="button"
      onClick={() => {
        const svg = document.getElementById(id);
        if (!svg) return;
        const clone = svg.cloneNode(true) as SVGElement;
        clone.setAttribute("xmlns", "http://www.w3.org/2000/svg");
        const blob = new Blob([new XMLSerializer().serializeToString(clone)], {
          type: "image/svg+xml;charset=utf-8",
        });
        const url = URL.createObjectURL(blob);
        const link = document.createElement("a");
        link.href = url;
        link.download = name + ".svg";
        link.click();
        setTimeout(() => URL.revokeObjectURL(url), 1000);
      }}
    >
      下载图表
    </button>
  );
}
function svgId(prefix: string, id: string) {
  return prefix + id.replace(/[^a-z0-9]/gi, "");
}

export function EvaluationVisuals({ snapshot }: { snapshot: ProductSnapshot }) {
  const [shot, setShot] = useState<"1" | "5">("5"),
    [group, setGroup] = useState("全部方案"),
    [sort, setSort] = useState(true);
  const [contrastGroup, setContrastGroup] =
    useState<ProductContrast["group"]>("校准消融");
  const [contrastId, setContrastId] = useState(
    snapshot.analysis.contrasts[0].id,
  );
  const base = useId(),
    accuracyId = svgId("accuracy-", base),
    effectId = svgId("effect-", base);
  const name = (id: string) =>
    id === "full"
      ? snapshot.analysis.reference.name
      : shortModelName(
          id,
          snapshot.models.find((m) => m.id === id)?.name ?? id,
        );
  const models = snapshot.models.filter(
    (m) => group === "全部方案" || m.group === group,
  );
  const rows = sort
    ? [...models].sort(
        (a, b) => b.metrics[shot].accuracy - a.metrics[shot].accuracy,
      )
    : models;
  const chartH = 80 + rows.length * 45,
    plotX = 250,
    plotW = 570;
  const contrasts = snapshot.analysis.contrasts.filter(
    (c) => c.group === contrastGroup,
  );
  const selected = contrasts.find((c) => c.id === contrastId) ?? contrasts[0],
    pair = selected.shots[shot];
  const extent =
    Math.max(
      0.002,
      ...contrasts.flatMap((c) => [
        Math.abs(c.shots[shot].ci95_low),
        Math.abs(c.shots[shot].ci95_high),
      ]),
    ) * 1.18;
  const ex = (v: number) => 250 + (v / extent + 1) * 285;
  const effectH = 82 + contrasts.length * 62;
  const crossZero = pair.ci95_low <= 0 && pair.ci95_high >= 0;
  const factorial = ["full", "full_flip", "full_local", "full_flip_local"];
  const mainStudy = [
    snapshot.models.find((m) => m.id === "baseline")!,
    snapshot.models.find((m) => m.id === "maml")!,
    {
      id: "full",
      name: snapshot.analysis.reference.name,
      metrics: snapshot.analysis.reference.metrics,
    },
  ];
  return (
    <div className="rv-evaluation">
      <section
        className="rv-section rv-course-comparison"
        aria-label="课程三方法对照"
      >
        <header className="rv-heading">
          <div>
            <span className="rv-eyebrow">Baseline · MAML · 完整特征校准</span>
            <h2>课程三方法对照</h2>
            <p>
              三者使用相同的256维ResNet12结构与固定测试任务。完整特征校准是下方消融的参照；82.64%的默认局部匹配具有独立训练和分类流程。
            </p>
          </div>
        </header>
        <div className="rv-main-study">
          {(["1", "5"] as const).map((s) => (
            <div key={s}>
              <h3>{s}-shot</h3>
              {mainStudy.map((m) => (
                <div className="rv-study-row" key={m.id}>
                  <span>{name(m.id)}</span>
                  <div className="rv-track">
                    <span
                      className="rv-fill"
                      style={{ width: m.metrics[s].accuracy * 100 + "%" }}
                    />
                  </div>
                  <strong>{percent(m.metrics[s].accuracy)}</strong>
                </div>
              ))}
            </div>
          ))}
        </div>
        <p className="rp-note">
          完整校准利用无标签查询与均衡先验，MAML具有额外元训练；属于方法系统比较，不能将总差值归因于单个模块。
        </p>
      </section>
      <section className="rv-section" aria-label="准确率可视化">
        <header className="rv-heading">
          <div>
            <span className="rv-eyebrow">600个固定任务 · mini-ImageNet</span>
            <h2>各方案的准确率与不确定性</h2>
            <p>
              横条从0开始，细线是任务均值的95%置信区间。可按分组筛选并切换示例数量。
            </p>
          </div>
          <DownloadSvg id={accuracyId} name={"方案准确率-" + shot + "shot"} />
        </header>
        <div className="rv-controls">
          <div className="rv-segment" role="group" aria-label="评测示例数量">
            {(["1", "5"] as const).map((s) => (
              <button
                type="button"
                key={s}
                aria-pressed={shot === s}
                onClick={() => setShot(s)}
              >
                {s}-shot
              </button>
            ))}
          </div>
          <label>
            方案分组
            <select value={group} onChange={(e) => setGroup(e.target.value)}>
              <option>全部方案</option>
              {modelGroups.map((g) => (
                <option key={g}>{g}</option>
              ))}
            </select>
          </label>
          <label className="rv-check">
            <input
              type="checkbox"
              checked={sort}
              onChange={(e) => setSort(e.target.checked)}
            />
            按准确率排序
          </label>
        </div>
        <div className="rv-mobile-accuracy" aria-label="准确率移动图表">
          {rows.map((m) => {
            const metric = m.metrics[shot];
            return (
              <div className="rv-mobile-bar" key={m.id}>
                <div>
                  <span>{name(m.id)}</span>
                  <strong>{percent(metric.accuracy)}</strong>
                </div>
                <div className="rv-track">
                  <span
                    className="rv-fill"
                    style={{
                      width: metric.accuracy * 100 + "%",
                      background: m.id === "regional" ? "#963f1e" : undefined,
                    }}
                  />
                </div>
                <small>
                  95%区间 {percent(metric.ci95_low)}–{percent(metric.ci95_high)}
                </small>
              </div>
            );
          })}
        </div>
        <div
          className="rv-chart-scroll rv-wide-accuracy"
          tabIndex={0}
          role="region"
          aria-label="准确率条形图"
        >
          <svg
            id={accuracyId}
            role="img"
            aria-labelledby={accuracyId + "-title"}
            viewBox={"0 0 940 " + chartH}
            className="rv-svg rv-accuracy-svg"
            style={{ background: "#fbf8f1" }}
          >
            <title id={accuracyId + "-title"}>
              {shot}-shot各方案准确率与95%置信区间
            </title>
            <desc>
              {rows
                .map(
                  (m) =>
                    name(m.id) +
                    "：" +
                    percent(m.metrics[shot].accuracy) +
                    "，区间" +
                    percent(m.metrics[shot].ci95_low) +
                    "至" +
                    percent(m.metrics[shot].ci95_high),
                )
                .join("；")}
            </desc>
            <g
              fontFamily="Segoe UI,Microsoft YaHei,sans-serif"
              fontSize="13"
              fill="#51483e"
            >
              {[0, 20, 40, 60, 80, 100].map((t) => (
                <g key={t}>
                  <line
                    x1={plotX + (plotW * t) / 100}
                    x2={plotX + (plotW * t) / 100}
                    y1="32"
                    y2={chartH - 35}
                    stroke="#ded4c6"
                    strokeDasharray={t ? "3 5" : undefined}
                  />
                  <text
                    x={plotX + (plotW * t) / 100}
                    y={chartH - 12}
                    textAnchor="middle"
                  >
                    {t}%
                  </text>
                </g>
              ))}
              <line
                x1={plotX + plotW * 0.2}
                x2={plotX + plotW * 0.2}
                y1="30"
                y2={chartH - 35}
                stroke="#8e8174"
                strokeDasharray="5 4"
              />
              <text
                x={plotX + plotW * 0.2}
                y="19"
                textAnchor="middle"
                fontSize="11"
              >
                随机猜测20%
              </text>
              {rows.map((m, i) => {
                const y = 54 + i * 45,
                  v = m.metrics[shot];
                return (
                  <g key={m.id}>
                    <title>
                      {name(m.id) +
                        " " +
                        percent(v.accuracy) +
                        " ± " +
                        (v.ci95 * 100).toFixed(2) +
                        "个百分点"}
                    </title>
                    <text
                      x="235"
                      y={y + 4}
                      textAnchor="end"
                      fontWeight={m.id === "regional" ? 700 : 400}
                    >
                      {name(m.id)}
                    </text>
                    <rect
                      x={plotX}
                      y={y - 11}
                      width={plotW * v.accuracy}
                      height="22"
                      rx="2"
                      fill={m.id === "regional" ? "#963f1e" : "#66847d"}
                    />
                    <line
                      x1={plotX + plotW * v.ci95_low}
                      x2={plotX + plotW * v.ci95_high}
                      y1={y}
                      y2={y}
                      stroke="#2d2823"
                      strokeWidth="2"
                    />
                    {[v.ci95_low, v.ci95_high].map((bound, k) => (
                      <line
                        key={k}
                        x1={plotX + plotW * bound}
                        x2={plotX + plotW * bound}
                        y1={y - 7}
                        y2={y + 7}
                        stroke="#2d2823"
                        strokeWidth="2"
                      />
                    ))}
                    <text x="855" y={y + 4} fontWeight="650">
                      {percent(v.accuracy)}
                    </text>
                  </g>
                );
              })}
            </g>
          </svg>
        </div>
        <p className="rp-note">
          {snapshot.comparison_note}{" "}
          置信区间重叠与否不能替代配对检验，模块差异请看下方消融图。
        </p>
      </section>
      <TaskDistributionView snapshot={snapshot} shot={shot} onShot={setShot} />
      <section className="rv-section rv-ablation" aria-label="消融与模块贡献">
        <header className="rv-heading">
          <div>
            <h2>模块改变后，准确率怎样变化</h2>
            <p>{snapshot.analysis.scope}</p>
          </div>
          <DownloadSvg
            id={effectId}
            name={"模块影响-" + contrastGroup + "-" + shot + "shot"}
          />
        </header>
        <div className="rv-reference">
          <strong>校准参照：{snapshot.analysis.reference.name}</strong>
          <span>
            {shot}-shot{" "}
            {percent(snapshot.analysis.reference.metrics[shot].accuracy)}
          </span>
          <p>
            原型更新、查询均衡等模块的差异以此为基准。网站默认仍为ResNet12＋局部匹配。
          </p>
        </div>
        <div
          className="rv-segment rv-group-tabs"
          role="group"
          aria-label="消融图分组"
        >
          {(
            ["校准消融", "多视图与匹配", "逐项增益", "元学习对照"] as const
          ).map((g) => (
            <button
              type="button"
              key={g}
              aria-pressed={contrastGroup === g}
              onClick={() => {
                setContrastGroup(g);
                setContrastId(
                  snapshot.analysis.contrasts.find((c) => c.group === g)!.id,
                );
              }}
            >
              {g}
            </button>
          ))}
        </div>
        <p className="rp-note">
          差值＝配置准确率－参照准确率，单位为百分点。负值在左、正值在右；误差线为同600任务的配对95%置信区间。各分组使用各自横轴范围。
        </p>
        <div className="rv-mobile-effects" aria-label="模块影响移动图表">
          {contrasts.map((c) => {
            const d = c.shots[shot],
              uncertain = d.ci95_low <= 0 && d.ci95_high >= 0;
            return (
              <div className="rv-mobile-effect" key={c.id}>
                <div>
                  <strong>{c.label}</strong>
                  <span>{delta(d.delta)}个百分点</span>
                </div>
                <small>参照：{name(c.reference_id)}</small>
                <div className="rv-mobile-axis">
                  <span className="rv-zero" />
                  <span
                    className="rv-interval"
                    style={{
                      left: (d.ci95_low / extent + 1) * 50 + "%",
                      width: ((d.ci95_high - d.ci95_low) / extent) * 50 + "%",
                      background: uncertain
                        ? "#746f65"
                        : d.delta < 0
                          ? "#a94c33"
                          : "#2f6d56",
                    }}
                  />
                  <span
                    className="rv-effect-dot"
                    style={{ left: (d.delta / extent + 1) * 50 + "%" }}
                  />
                </div>
                <small>
                  95%区间 {delta(d.ci95_low)}～{delta(d.ci95_high)} ·{" "}
                  {uncertain ? "包含0" : "不含0"}
                </small>
              </div>
            );
          })}
          <p className="rp-note">左侧为下降，右侧为上升，中线为0。</p>
        </div>
        <div
          className="rv-chart-scroll rv-wide-effects"
          tabIndex={0}
          role="region"
          aria-label="模块影响森林图"
        >
          <svg
            id={effectId}
            role="img"
            aria-labelledby={effectId + "-title"}
            viewBox={"0 0 940 " + effectH}
            className="rv-svg rv-effect-svg"
            style={{ background: "#fbf8f1" }}
          >
            <title id={effectId + "-title"}>
              {shot}-shot{contrastGroup}配对准确率变化
            </title>
            <desc>
              {contrasts
                .map(
                  (c) =>
                    c.label +
                    "相对" +
                    name(c.reference_id) +
                    "：" +
                    delta(c.shots[shot].delta) +
                    "个百分点",
                )
                .join("；")}
            </desc>
            <g
              fontFamily="Segoe UI,Microsoft YaHei,sans-serif"
              fontSize="13"
              fill="#51483e"
            >
              {[-1, -0.5, 0, 0.5, 1].map((t) => (
                <g key={t}>
                  <line
                    x1={ex(t * extent)}
                    x2={ex(t * extent)}
                    y1="18"
                    y2={effectH - 35}
                    stroke={t === 0 ? "#726153" : "#ded4c6"}
                    strokeDasharray={t === 0 ? undefined : "3 5"}
                  />
                  <text x={ex(t * extent)} y={effectH - 12} textAnchor="middle">
                    {(t * extent * 100).toFixed(extent < 0.01 ? 2 : 1)}
                  </text>
                </g>
              ))}
              {contrasts.map((c, i) => {
                const d = c.shots[shot],
                  y = 44 + i * 62,
                  uncertain = d.ci95_low <= 0 && d.ci95_high >= 0,
                  color = uncertain
                    ? "#746f65"
                    : d.delta > 0
                      ? "#2f6d56"
                      : "#a94c33";
                return (
                  <g key={c.id}>
                    <title>
                      {c.label +
                        "；参照" +
                        name(c.reference_id) +
                        "；差值" +
                        delta(d.delta) +
                        "，95%区间" +
                        delta(d.ci95_low) +
                        "至" +
                        delta(d.ci95_high)}
                    </title>
                    <text x="233" y={y} textAnchor="end">
                      {c.label}
                    </text>
                    <text
                      x="233"
                      y={y + 18}
                      textAnchor="end"
                      fontSize="10"
                      fill="#766b5f"
                    >
                      参照：{name(c.reference_id)}
                    </text>
                    <line
                      x1={ex(d.ci95_low)}
                      x2={ex(d.ci95_high)}
                      y1={y}
                      y2={y}
                      stroke={color}
                      strokeWidth="3"
                    />
                    {[d.ci95_low, d.ci95_high].map((n, k) => (
                      <line
                        key={k}
                        x1={ex(n)}
                        x2={ex(n)}
                        y1={y - 7}
                        y2={y + 7}
                        stroke={color}
                        strokeWidth="2"
                      />
                    ))}
                    <circle cx={ex(d.delta)} cy={y} r="5" fill={color} />
                    <text x="850" y={y + 4} fontWeight="650" fill={color}>
                      {delta(d.delta)}
                    </text>
                  </g>
                );
              })}
            </g>
          </svg>
        </div>
        <div className="rv-contrast-detail">
          <label>
            查看配对细节
            <select
              value={selected.id}
              onChange={(e) => setContrastId(e.target.value)}
            >
              {contrasts.map((c) => (
                <option key={c.id} value={c.id}>
                  {c.label}
                </option>
              ))}
            </select>
          </label>
          <p>
            <strong>{selected.label}</strong> 相对{name(selected.reference_id)}
            ：{delta(pair.delta)}个百分点。
            <span
              className={
                crossZero
                  ? "rv-neutral-text"
                  : pair.delta > 0
                    ? "rv-good-text"
                    : "rv-bad-text"
              }
            >
              {crossZero
                ? "区间包含0，尚不能确认稳定差异。"
                : pair.delta > 0
                  ? "配对区间全部高于0。"
                  : "配对区间全部低于0。"}
            </span>
          </p>
          <div
            className="rv-outcome"
            role="img"
            aria-label={
              "配置胜出" +
              pair.wins +
              "个任务，持平" +
              pair.ties +
              "个，参照胜出" +
              pair.losses +
              "个"
            }
          >
            {[
              ["rv-correct", pair.wins],
              ["rv-tie", pair.ties],
              ["rv-error", pair.losses],
            ].map(
              ([cls, n]) =>
                Number(n) > 0 && (
                  <span
                    key={String(cls)}
                    className={String(cls)}
                    style={{ width: (Number(n) / 600) * 100 + "%" }}
                  />
                ),
            )}
          </div>
          <div className="rv-legend">
            <span>
              <i className="rv-dot rv-correct" />
              配置胜出 {pair.wins}
            </span>
            <span>
              <i className="rv-dot rv-tie" />
              持平 {pair.ties}
            </span>
            <span>
              <i className="rv-dot rv-error" />
              参照胜出 {pair.losses}
            </span>
          </div>
        </div>
        <details className="rv-module-details">
          <summary>查看模块开关矩阵与准确率</summary>
          <div
            className="rv-matrix-scroll"
            tabIndex={0}
            role="region"
            aria-label="消融模块配置"
          >
            <table className="rv-module-table">
              <thead>
                <tr>
                  <th>配置</th>
                  {moduleColumns.map(([key, label]) => (
                    <th key={key}>{label}</th>
                  ))}
                  <th>{shot}-shot</th>
                </tr>
              </thead>
              <tbody>
                {snapshot.analysis.configurations.map((c) => (
                  <tr key={c.method}>
                    <th scope="row">{name(c.method)}</th>
                    {moduleColumns.map(([key]) => (
                      <td key={key}>
                        <span
                          aria-label={c[key] ? "启用" : "关闭"}
                          className={c[key] ? "rv-module-on" : "rv-module-off"}
                        >
                          {c[key] ? "●" : "—"}
                        </span>
                      </td>
                    ))}
                    <td>
                      {percent(
                        c.method === "full"
                          ? snapshot.analysis.reference.metrics[shot].accuracy
                          : snapshot.models.find((m) => m.id === c.method)!
                              .metrics[shot].accuracy,
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </details>
      </section>
      <section className="rv-section" aria-label="双视图和局部匹配组合">
        <header className="rv-heading">
          <div>
            <h2>双视图与局部匹配的四种组合</h2>
            <p>
              同一套特征校准权重上的2×2对照。单格显示准确率，以及相对单视图、不加局部匹配的变化。
            </p>
          </div>
          <button
            type="button"
            className="rp-button rv-export"
            onClick={() =>
              downloadJson(
                { shot, analysis: snapshot.analysis },
                "消融分析-" + shot + "shot.json",
              )
            }
          >
            导出分析数据
          </button>
        </header>
        <div
          className="rv-factor-scroll"
          tabIndex={0}
          role="region"
          aria-label="双视图局部匹配对照矩阵"
        >
          <table className="rv-factorial">
            <thead>
              <tr>
                <th>图像视图／匹配</th>
                <th>不加局部匹配</th>
                <th>加入局部匹配</th>
              </tr>
            </thead>
            <tbody>
              {[0, 1].map((flip) => (
                <tr key={flip}>
                  <th scope="row">{flip ? "双视图" : "单视图"}</th>
                  {[0, 1].map((local) => {
                    const id = factorial[flip + local * 2],
                      metric =
                        id === "full"
                          ? snapshot.analysis.reference.metrics[shot]
                          : snapshot.models.find((m) => m.id === id)!.metrics[
                              shot
                            ];
                    return (
                      <td key={local}>
                        <strong>{percent(metric.accuracy)}</strong>
                        <span>
                          {id === "full"
                            ? "参照"
                            : delta(
                                metric.accuracy -
                                  snapshot.analysis.reference.metrics[shot]
                                    .accuracy,
                              ) + "个百分点"}
                        </span>
                      </td>
                    );
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="rp-note">
          此矩阵的局部匹配属于特征校准配置，与82.64%的默认模型使用不同分类流程；不能将两者混作同一模块开关。
        </p>
      </section>
    </div>
  );
}
