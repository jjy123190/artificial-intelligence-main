import type { ProductResult, LiveCatalog } from "./product-contract";
export function LiveAblations({
  results,
  snapshot,
  balanced = true,
}: {
  results: ProductResult[];
  snapshot: LiveCatalog;
  balanced?: boolean;
}) {
  const rows = snapshot.analysis.contrasts.map((c) => ({
    c,
    a: results.find((r) => r.method === c.method),
    b: results.find((r) => r.method === c.reference_id),
  }));
  return (
    <section
      className="rp-section live-ablations"
      aria-label="本次任务消融分析"
    >
      <h2>本次任务消融分析</h2>
      <p className="rp-note">
        每一行使用相同输入图片的真实预测。校准策略与完整特征校准比较，任务适应与MAML比较；单次任务差值不代表稳定的总体增益。
      </p>
      <p className="rp-note">
        有效配对{" "}
        {
          rows.filter(
            ({ c, a, b }) => a && b && (balanced || c.method !== "no_balance"),
          ).length
        }{" "}
        / {rows.length - (balanced ? 0 : 1)} ·
        只有比较项和参照都已运行，才计算百分点差值。
      </p>
      {!balanced && (
        <p className="rp-note">
          本次未启用查询均衡，“不使用查询均衡”与完整校准采用相同设置，不计为独立消融。
        </p>
      )}
      <div
        className="rp-table-scroll"
        tabIndex={0}
        role="region"
        aria-label="本次消融比较数据"
      >
        <table className="rp-model-table">
          <thead>
            <tr>
              <th>比较项</th>
              <th>参照</th>
              <th>本次准确率</th>
              <th>相对参照</th>
            </tr>
          </thead>
          <tbody>
            {rows.map(({ c, a, b }) => (
              <tr key={c.id}>
                <th>{c.label}</th>
                <td>
                  {b?.model ??
                    snapshot.models.find((m) => m.id === c.reference_id)
                      ?.name ??
                    c.reference_id}
                </td>
                <td>{a ? (a.accuracy * 100).toFixed(2) + "%" : "尚未运行"}</td>
                <td>
                  {!balanced && c.method === "no_balance" ? (
                    "本次设置相同"
                  ) : a && b ? (
                    <span className="live-delta">
                      <i
                        style={{
                          width:
                            Math.min(
                              100,
                              Math.abs(a.accuracy - b.accuracy) * 300,
                            ) + "%",
                          background:
                            a.accuracy >= b.accuracy ? "#167e73" : "#b55d47",
                        }}
                      />
                      {((a.accuracy - b.accuracy) * 100).toFixed(2)} 个百分点
                    </span>
                  ) : !a && !b ? (
                    "两项均未运行"
                  ) : !b ? (
                    "缺少参照结果"
                  ) : (
                    "缺少比较项结果"
                  )}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <details className="rv-module-details">
        <summary>查看校准模块配置</summary>
        <div
          className="rp-table-scroll"
          tabIndex={0}
          role="region"
          aria-label="校准模块开关表"
        >
          <table className="rp-model-table">
            <thead>
              <tr>
                <th>方案</th>
                {[
                  "对齐",
                  "均值",
                  "方差",
                  "原型更新",
                  "查询均衡",
                  "双视图",
                  "局部匹配",
                ].map((s) => (
                  <th key={s}>{s}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {snapshot.analysis.configurations.map((c) => (
                <tr key={c.method}>
                  <th>
                    {snapshot.models.find((m) => m.id === c.method)?.name}
                  </th>
                  {(
                    [
                      "alignment",
                      "mean",
                      "variance",
                      "update",
                      "balance",
                      "flip",
                      "local",
                    ] as const
                  ).map((k) => (
                    <td key={k}>
                      {c[k] && (k !== "balance" || balanced) ? "✓" : "—"}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </details>
    </section>
  );
}
