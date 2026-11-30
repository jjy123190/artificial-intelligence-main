import { useState } from "react";
import { downloadJson } from "../api";
import { distributionSummary, shortModelName } from "./result-analysis";
import type { ProductMethod, ProductSnapshot } from "./product-contract";
import "./task-distribution.css";

const percent = (v: number) => (v * 100).toFixed(2) + "%";
export function TaskDistributionView({
  snapshot,
  shot,
  onShot,
}: {
  snapshot: ProductSnapshot;
  shot: "1" | "5";
  onShot: (shot: "1" | "5") => void;
}) {
  const [method, setMethod] = useState<ProductMethod | "full">("regional");
  const [selectedBin, setSelectedBin] = useState<number | null>(null);
  const choices = [...snapshot.models, snapshot.analysis.reference];
  const model = choices.find((m) => m.id === method)!;
  const distribution = snapshot.distributions[method][shot];
  const summary = distributionSummary(distribution.counts);
  const selected = selectedBin === null ? null : summary.bins[selectedBin];
  const maxCount = Math.max(1, ...summary.bins.map((b) => b.count));
  const range = (i: number) =>
    i === 9 ? "90–100%" : i * 10 + "–<" + (i + 1) * 10 + "%";
  return (
    <section className="rv-section bd-section" aria-label="固定任务准确率分布">
      <header className="rv-heading">
        <div>
          <h2>同一模型，不同任务的得分会怎样变化</h2>
          <p>
            下面统计600个固定任务的实际得分，展示任务间波动。单次分类的高分或低分，都不能直接替代整体均值。
          </p>
        </div>
        <button
          type="button"
          className="rp-button"
          onClick={() =>
            downloadJson(
              {
                method,
                model: model.name,
                shot: Number(shot),
                queries_per_task: 75,
                tasks: 600,
                metric: model.metrics[shot],
                correct_count_frequencies: distribution.counts,
                summary,
              },
              "任务分布-" + method + "-" + shot + "shot.json",
            )
          }
        >
          导出任务分布
        </button>
      </header>
      <div className="rv-controls bd-controls">
        <label>
          分布方案
          <select
            value={method}
            onChange={(e) => {
              setMethod(e.target.value as ProductMethod | "full");
              setSelectedBin(null);
            }}
          >
            {choices.map((m) => (
              <option key={m.id} value={m.id}>
                {shortModelName(m.id, m.name)}
              </option>
            ))}
          </select>
        </label>
        <label>
          分布示例数量
          <select
            value={shot}
            onChange={(e) => {
              onShot(e.target.value as "1" | "5");
              setSelectedBin(null);
            }}
          >
            <option value="1">每类1张（1-shot）</option>
            <option value="5">每类5张（5-shot）</option>
          </select>
        </label>
      </div>
      <dl className="bd-summary">
        <div>
          <dt>600任务平均准确率</dt>
          <dd>{percent(model.metrics[shot].accuracy)}</dd>
        </div>
        <div>
          <dt>任务中位数</dt>
          <dd>{percent(summary.median)}</dd>
        </div>
        <div>
          <dt>第5–95百分位</dt>
          <dd>
            {percent(summary.p05)}–{percent(summary.p95)}
          </dd>
        </div>
        <div>
          <dt>最低–最高任务得分</dt>
          <dd>
            {percent(summary.minimum)}–{percent(summary.maximum)}
          </dd>
        </div>
      </dl>
      <p className="rp-note">
        纵向列出任务准确率区间，横条长度表示任务数，所有区间共600个任务。点击区间查看占比；“&lt;”表示不含右端点，最后一组包含100%。
      </p>
      <div className="bd-histogram" role="group" aria-label="任务准确率直方图">
        {summary.bins.map((bin, i) => (
          <button
            type="button"
            key={i}
            className="bd-bin"
            aria-pressed={selectedBin === i}
            onClick={() => setSelectedBin(selectedBin === i ? null : i)}
          >
            <span>{range(i)}</span>
            <span className="bd-bar-track" aria-hidden="true">
              <span style={{ width: (bin.count / maxCount) * 100 + "%" }} />
            </span>
            <strong>{bin.count}个任务</strong>
          </button>
        ))}
      </div>
      {selected && (
        <p className="bd-bin-detail" role="status">
          {range(selectedBin!)}：{selected.count}/600个任务，占
          {((selected.count / 600) * 100).toFixed(2)}%。
        </p>
      )}
      <p className="rp-note">
        第5–95百分位描述这600个任务的得分分布，通过相邻顺序统计量线性插值得到；图中均值的95%置信区间描述均值估计的不确定性，两者含义不同。这些固定任务也不保证未来任务落在同一范围。
      </p>
    </section>
  );
}
