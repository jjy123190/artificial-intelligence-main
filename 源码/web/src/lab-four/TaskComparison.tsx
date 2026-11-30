import { DownloadSimple } from "@phosphor-icons/react";
import { downloadJson } from "../api";
import { labHref } from "../routes";
import { LiveComparisonVisuals } from "./ResultVisuals";
import { TaskDiagnostics } from "./TaskDiagnostics";
import type {
  ProductMethod,
  ProductResult,
  LiveCatalog,
} from "./product-contract";

import { CalibrationPanel } from "./CalibrationPanel";
import { LiveAblations } from "./LiveAblations";

export function TaskComparison({
  results,
  snapshot,
  selected,
  plannedCount,
  busy,
  progress,
  onCancel,
  onSelect,
  upload,
  balanced = true,
}: {
  upload?: { taskId: string; exportResults: () => void };
  balanced?: boolean;
  results: ProductResult[];
  snapshot: LiveCatalog;
  selected: ProductMethod;
  plannedCount: number;
  busy: boolean;
  progress: string;
  onCancel: () => void;
  onSelect: (method: ProductMethod) => void;
}) {
  const task = results[0];
  if (!task)
    return (
      <section
        className="rp-empty rp-task-comparison"
        aria-label="本次任务模型对比"
        aria-busy={busy}
      >
        <h2>
          {busy
            ? "正在生成本次对比"
            : plannedCount
              ? "暂无已完成结果"
              : "尚未运行分类任务"}
        </h2>
        <p>
          {busy
            ? "图像分类正在计算。每个方案完成后，其真实结果会自动显示在这里。"
            : "在图像分类中运行一个方案，或选择多个方案进行同任务对比。完成后这里会展示同一份结果。"}
        </p>
        {progress && (
          <p className="rp-note" role="status">
            {progress}
          </p>
        )}
        <div className="rp-task-actions">
          <a className="rp-button" href={labHref("lab04", "inference")}>
            前往图像分类
          </a>
          {busy && (
            <button type="button" className="rp-button" onClick={onCancel}>
              停止等待
            </button>
          )}
        </div>
      </section>
    );
  const complete = !busy && results.length === plannedCount;
  return (
    <section
      className="rp-task-comparison"
      aria-label="本次任务模型对比"
      aria-busy={busy}
    >
      <header className="rp-result-header">
        <div>
          <h2>本次任务模型对比</h2>
          <p>
            {upload ? "上传图片任务" : "任务" + task.seed} · {task.shots}-shot ·
            5个类别 · {task.total}张查询图像
          </p>
        </div>
        <button
          type="button"
          className="rp-button"
          disabled={busy}
          onClick={
            upload?.exportResults ??
            (() =>
              downloadJson(
                { shots: task.shots, seed: task.seed, runs: results },
                "模型对比-" + task.seed + ".json",
              ))
          }
        >
          <DownloadSimple size={18} />
          导出对比
        </button>
      </header>
      <p className="rp-note">
        来自图像分类的实际运行，与分类页使用同一份结果。
        {complete
          ? "已完成" + results.length + "个方案。"
          : "已完成" +
            results.length +
            "/" +
            plannedCount +
            "个方案，仅展示已完成项。"}
      </p>
      <p className="rp-note">
        更换输入图片会改变任务难度。本页展示已训练模型对这批图片的实际预测；运行分类不会重新训练主干。
      </p>
      {results.length === 1 && (
        <p className="rp-note">
          目前只有一个方案完成分类。回到图像分类，勾选多个方案并运行同任务对比后，可查看方案间的预测差异。
        </p>
      )}
      <div className="rp-task-actions">
        <button
          type="button"
          className="rp-button"
          disabled={busy}
          onClick={() =>
            onSelect(
              results.some((r) => r.method === selected)
                ? selected
                : task.method,
            )
          }
        >
          查看逐张预测
        </button>
        {busy && (
          <button type="button" className="rp-button" onClick={onCancel}>
            停止等待
          </button>
        )}
      </div>
      {(busy || !complete || /未完成|已停止等待/.test(progress)) &&
        progress && (
          <p className="rp-note" role="status">
            {progress}
          </p>
        )}
      <LiveComparisonVisuals
        results={results}
        snapshot={snapshot}
        selected={selected}
        busy={busy}
        onSelect={onSelect}
      />
      <TaskDiagnostics results={results} uploadTaskId={upload?.taskId} />
      <CalibrationPanel
        trace={results.find((r) => r.method === "full")?.calibration_trace}
        classes={task.classes}
      />
      <LiveAblations
        results={results}
        snapshot={snapshot}
        balanced={balanced}
      />
      <details className="rv-data-table rp-task-data">
        <summary>查看本次任务的完整数值表</summary>
        <div
          className="rp-table-scroll"
          tabIndex={0}
          role="region"
          aria-label="本次任务结果表"
        >
          <table className="rp-model-table rp-task-table">
            <thead>
              <tr>
                <th scope="col">方案</th>
                <th scope="col">识别正确</th>
                <th scope="col">本次准确率</th>
                <th scope="col">编码与分类耗时</th>
              </tr>
            </thead>
            <tbody>
              {results.map((r) => (
                <tr key={r.method}>
                  <th scope="row">{r.model}</th>
                  <td>
                    {r.correct}/{r.total}
                  </td>
                  <td>{(r.accuracy * 100).toFixed(2)}%</td>
                  <td>{(r.latency_ms / 1000).toFixed(2)} s</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </details>
    </section>
  );
}
