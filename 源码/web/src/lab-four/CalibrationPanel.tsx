import type { CalibrationTrace } from "./product-contract";

export function CalibrationPanel({
  trace,
  classes,
}: {
  trace?: CalibrationTrace;
  classes: { id: string; name: string }[];
}) {
  if (!trace) return null;
  return (
    <section
      className="rp-section calibration-panel"
      aria-label="本次特征校准诊断"
    >
      <header>
        <span className="rp-kicker">完整特征校准 · 256 维</span>
        <h2>本次特征校准诊断</h2>
      </header>
      <p>
        比较 {trace.support_count} 张有标签参考图与 {trace.query_count}{" "}
        张无标签查询图的特征。这里的距离不是准确率。
      </p>
      <dl className="trace-moments">
        <div>
          <dt>均值距离 · L2</dt>
          <dd>{trace.mean_gap_l2.toFixed(4)}</dd>
        </div>
        <div>
          <dt>逐维方差差异 · 均方根</dt>
          <dd>
            {trace.variance_gap_rms === null
              ? "单张不可估计"
              : trace.variance_gap_rms.toFixed(6)}
          </dd>
        </div>
      </dl>
      <details className="trace-details">
        <summary>查看 5 个类别的原型变化</summary>
        <p className="rp-note">
          均值位移：原始类中心到校准初值；更新位移：初值到 {trace.update_steps}{" "}
          次更新后的原型。两项均为单位向量的 L2
          距离（0–2）。方差比为校准后平均方差与共享方差的比值。
        </p>
        <div
          className="rp-table-scroll"
          role="region"
          aria-label="各类校准变化"
          tabIndex={0}
        >
          <table className="trace-table">
            <thead>
              <tr>
                <th scope="col">类别</th>
                <th scope="col">均值位移</th>
                <th scope="col">方差比</th>
                <th scope="col">更新位移</th>
              </tr>
            </thead>
            <tbody>
              {trace.classes.map((c, i) => (
                <tr key={classes[i].id}>
                  <th scope="row">{classes[i].name}</th>
                  <td>{c.mean_shift_l2.toFixed(3)}</td>
                  <td>{c.variance_scale_ratio.toFixed(3)} ×</td>
                  <td>
                    <span className="trace-shift">
                      <span>{c.update_shift_l2.toFixed(3)}</span>
                      <meter
                        min={0}
                        max={2}
                        value={c.update_shift_l2}
                        aria-label={classes[i].name + "的原型更新位移"}
                      />
                    </span>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </details>
      <p className="rp-note">
        这些量只描述当前图片，不代表训练域与测试域之间的漂移，也不能单独证明校准提高了准确率。
      </p>
    </section>
  );
}
