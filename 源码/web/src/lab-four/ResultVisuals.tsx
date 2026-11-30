import { useEffect, useMemo, useState } from "react";
import type {
  ProductMethod,
  ProductResult,
  LiveCatalog,
} from "./product-contract";
import {
  confusionCounts,
  pairedOutcome,
  shortModelName,
} from "./result-analysis";
import type { QueryFilter } from "./result-analysis";
import "./result-visuals.css";

const percent = (v: number) => (v * 100).toFixed(2) + "%";

export function EpisodeVisuals({
  result,
  filter,
  onFilter,
}: {
  result: ProductResult;
  filter: QueryFilter;
  onFilter: (filter: QueryFilter) => void;
}) {
  const matrix = useMemo(() => confusionCounts(result), [result]);
  const errors = result.total - result.correct;
  return (
    <section className="rv-section rv-episode" aria-label="分类结果可视化">
      <header className="rv-heading">
        <div>
          <h3>识别分布</h3>
          <p>
            查看哪些类别识别稳定，以及错误集中在哪里。点击类别或矩阵格筛选下方图像。
          </p>
        </div>
        {filter && (
          <button
            className="rp-button"
            type="button"
            onClick={() => onFilter(null)}
          >
            清除图表筛选
          </button>
        )}
      </header>
      <div
        className="rv-outcome"
        role="img"
        aria-label={
          result.correct +
          "张识别正确，" +
          errors +
          "张识别有误，共" +
          result.total +
          "张"
        }
      >
        <span
          className="rv-correct"
          style={{ width: result.accuracy * 100 + "%" }}
        />
        {errors > 0 && (
          <span
            className="rv-error"
            style={{ width: (errors / result.total) * 100 + "%" }}
          />
        )}
      </div>
      <div className="rv-legend">
        <span>
          <i className="rv-dot rv-correct" />
          识别正确 {result.correct}张
        </span>
        <span>
          <i className="rv-dot rv-error" />
          识别有误 {errors}张
        </span>
      </div>
      <div className="rv-episode-grid">
        <div>
          <h4>各类别召回率</h4>
          <p className="rp-note">
            每个真实类别的已标注图片中，识别正确的比例。
          </p>
          <div className="rv-class-bars">
            {result.classes.map((c, i) => {
              const total = matrix[i].reduce((a, b) => a + b, 0),
                correct = matrix[i][i];
              if (!total)
                return (
                  <div className="rv-class-row" key={c.id}>
                    <span>{c.name}</span>
                    <small>无查询样本</small>
                  </div>
                );
              return (
                <button
                  key={c.id}
                  type="button"
                  className="rv-class-row"
                  aria-pressed={filter?.target === c.id && !filter.predicted}
                  onClick={() =>
                    onFilter(
                      filter?.target === c.id && !filter.predicted
                        ? null
                        : { target: c.id },
                    )
                  }
                >
                  <span>{c.name}</span>
                  <span className="rv-track">
                    <span
                      className="rv-fill rv-correct"
                      style={{
                        width: (total ? correct / total : 0) * 100 + "%",
                      }}
                    />
                  </span>
                  <strong>
                    {correct}/{total}
                    <small>
                      {total
                        ? Math.round((correct / total) * 100) + "%"
                        : "无查询图片"}
                    </small>
                  </strong>
                </button>
              );
            })}
          </div>
        </div>
        <div className="rv-confusion">
          <h4>混淆矩阵</h4>
          <p className="rp-note">
            行是真实类别，列是预测类别；对角线表示识别正确。
          </p>
          <div
            className="rv-matrix-scroll"
            tabIndex={0}
            role="region"
            aria-label="可交互混淆矩阵"
          >
            <table className="rv-matrix">
              <caption className="sr-only">
                5类图像混淆矩阵，点击数字筛选对应图片
              </caption>
              <thead>
                <tr>
                  <th scope="col">真实／预测</th>
                  {result.classes.map((c) => (
                    <th key={c.id} scope="col">
                      {c.name}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {result.classes.map((target, i) => (
                  <tr key={target.id}>
                    <th scope="row">{target.name}</th>
                    {result.classes.map((prediction, j) => {
                      const count = matrix[i][j],
                        isSelected =
                          filter?.target === target.id &&
                          filter.predicted === prediction.id;
                      return (
                        <td key={prediction.id}>
                          <button
                            type="button"
                            disabled={!count}
                            className={
                              (i === j ? "rv-diagonal" : "rv-off-diagonal") +
                              (isSelected ? " is-selected" : "")
                            }
                            style={{
                              backgroundColor:
                                count >= 9
                                  ? i === j
                                    ? "#28573f"
                                    : "#8e3d2b"
                                  : count
                                    ? i === j
                                      ? "rgba(43,101,75," +
                                        (0.08 +
                                          (count /
                                            Math.max(1, ...matrix.flat())) *
                                            0.38) +
                                        ")"
                                      : "rgba(174,66,43," +
                                        (0.08 + (count / 15) * 0.38) +
                                        ")"
                                    : undefined,
                              color: count >= 9 ? "#fff" : "#332b24",
                            }}
                            aria-pressed={isSelected}
                            aria-label={
                              "真实" +
                              target.name +
                              "、预测" +
                              prediction.name +
                              "：" +
                              count +
                              "张"
                            }
                            onClick={() =>
                              onFilter(
                                isSelected
                                  ? null
                                  : {
                                      target: target.id,
                                      predicted: prediction.id,
                                    },
                              )
                            }
                          >
                            {count}
                          </button>
                        </td>
                      );
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </section>
  );
}

export function LiveComparisonVisuals({
  results,
  snapshot,
  selected,
  busy,
  onSelect,
}: {
  results: ProductResult[];
  snapshot: LiveCatalog;
  selected: ProductMethod;
  busy: boolean;
  onSelect: (id: ProductMethod) => void;
}) {
  const [axis, setAxis] = useState<"accuracy" | "latency">("accuracy");
  const [left, setLeft] = useState<ProductMethod>(
    results[0]?.method ?? "regional",
  );
  const [right, setRight] = useState<ProductMethod>(
    results[1]?.method ?? "baseline",
  );
  useEffect(() => {
    if (!results.some((r) => r.method === left))
      setLeft(results[0]?.method ?? "regional");
    if (!results.some((r) => r.method === right) || right === left)
      setRight(results.find((r) => r.method !== left)?.method ?? left);
  }, [results, left, right]);
  if (!results.length) return null;
  const a = results.find((r) => r.method === left) ?? results[0],
    b =
      results.find((r) => r.method === right && r.method !== a.method) ??
      results.find((r) => r.method !== a.method);
  const paired = b ? pairedOutcome(a, b) : null;
  const ordered = [...results].sort((x, y) =>
    axis === "accuracy" ? y.accuracy - x.accuracy : x.latency_ms - y.latency_ms,
  );
  const maxTime = Math.max(1, ...results.map((r) => r.latency_ms));
  const name = (r: ProductResult) => shortModelName(r.method, r.model);
  return (
    <section className="rv-live" aria-label="同任务对比可视化">
      <div className="rv-toolbar">
        <h3>同任务表现</h3>
        <div className="rv-segment" role="group" aria-label="对比图指标">
          <button
            type="button"
            aria-pressed={axis === "accuracy"}
            onClick={() => setAxis("accuracy")}
          >
            准确率
          </button>
          <button
            type="button"
            aria-pressed={axis === "latency"}
            onClick={() => setAxis("latency")}
          >
            推理耗时
          </button>
        </div>
      </div>
      <p className="rp-note">
        {axis === "accuracy"
          ? "按本次任务准确率排序，点击横条查看该方案。横轴为0–100%。"
          : "按本次编码与分类耗时排序，越短越快。各方案计算流程不同，耗时仅代表本次本机运行。"}
      </p>
      <div className="rv-live-bars">
        {ordered.map((r) => (
          <button
            type="button"
            className={
              "rv-live-row" + (selected === r.method ? " is-selected" : "")
            }
            key={r.method}
            disabled={busy}
            aria-pressed={selected === r.method}
            onClick={() => onSelect(r.method)}
          >
            <span>{name(r)}</span>
            <span className="rv-track">
              <span
                className="rv-fill"
                style={{
                  width:
                    (axis === "accuracy"
                      ? r.accuracy
                      : r.latency_ms / maxTime) *
                      100 +
                    "%",
                }}
              />
            </span>
            <strong>
              {axis === "accuracy"
                ? percent(r.accuracy)
                : (r.latency_ms / 1000).toFixed(2) + " s"}
            </strong>
          </button>
        ))}
      </div>
      {b && paired && (
        <div className="rv-paired-live">
          <div className="rv-toolbar">
            <h3>同一张图，谁识别对了</h3>
            <div className="rv-pair-select">
              <label>
                方案A
                <select
                  value={a.method}
                  onChange={(e) => setLeft(e.target.value as ProductMethod)}
                >
                  {results.map((r) => (
                    <option key={r.method} value={r.method}>
                      {name(r)}
                    </option>
                  ))}
                </select>
              </label>
              <label>
                方案B
                <select
                  value={b.method}
                  onChange={(e) => setRight(e.target.value as ProductMethod)}
                >
                  {results
                    .filter((r) => r.method !== a.method)
                    .map((r) => (
                      <option key={r.method} value={r.method}>
                        {name(r)}
                      </option>
                    ))}
                </select>
              </label>
            </div>
          </div>
          <div
            className="rv-outcome rv-pair-outcome"
            role="img"
            aria-label={
              "两者正确" +
              paired.both +
              "张，仅A正确" +
              paired.onlyA +
              "张，仅B正确" +
              paired.onlyB +
              "张，两者错误" +
              paired.neither +
              "张"
            }
          >
            {[
              ["rv-correct", paired.both],
              ["rv-a", paired.onlyA],
              ["rv-b", paired.onlyB],
              ["rv-error", paired.neither],
            ].map(
              ([cls, n]) =>
                Number(n) > 0 && (
                  <span
                    key={String(cls)}
                    className={String(cls)}
                    style={{ width: (Number(n) / a.total) * 100 + "%" }}
                  />
                ),
            )}
          </div>
          <div className="rv-legend">
            <span>
              <i className="rv-dot rv-correct" />
              两者正确 {paired.both}
            </span>
            <span>
              <i className="rv-dot rv-a" />
              仅A正确 {paired.onlyA}
            </span>
            <span>
              <i className="rv-dot rv-b" />
              仅B正确 {paired.onlyB}
            </span>
            <span>
              <i className="rv-dot rv-error" />
              两者错误 {paired.neither}
            </span>
          </div>
          <p className="rp-note">
            {paired.disagreements.length}
            张图片的预测类别不同。这里比较同一批输入图片的实际预测，单次结果不能代表整体泛化表现。
          </p>
          {!!paired.disagreements.length && (
            <details className="rv-disagreement">
              <summary>
                查看预测不一致的图片（{paired.disagreements.length}）
              </summary>
              <div className="rv-disagreement-grid">
                {paired.disagreements.map((d) => (
                  <article key={d.a.id}>
                    <img
                      src={d.a.image}
                      alt={
                        "真实类别：" +
                        a.classes.find((c) => c.id === d.a.target_id)?.name
                      }
                      loading="lazy"
                    />
                    <strong>
                      {a.classes.find((c) => c.id === d.a.target_id)?.name}
                    </strong>
                    <p className={d.a.correct ? "rv-good-text" : "rv-bad-text"}>
                      A：
                      {
                        a.classes.find((c) => c.id === d.a.predicted_id)?.name
                      } · {d.a.correct ? "正确" : "错误"}
                    </p>
                    <p className={d.b.correct ? "rv-good-text" : "rv-bad-text"}>
                      B：
                      {
                        b.classes.find((c) => c.id === d.b.predicted_id)?.name
                      } · {d.b.correct ? "正确" : "错误"}
                    </p>
                  </article>
                ))}
              </div>
            </details>
          )}
        </div>
      )}
      <span className="sr-only">可用方案总数{snapshot.models.length}</span>
    </section>
  );
}
