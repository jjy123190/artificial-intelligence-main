import { useEffect, useState } from "react";
import { request } from "../api";
import { validInputPreview } from "./product-contract";
import type { InputPreview as Preview } from "./product-contract";

export function InputPreview({
  revision,
  shots,
  seed,
}: {
  revision: string;
  shots: 1 | 5;
  seed: string;
}) {
  const number = Number(seed),
    valid =
      /^\d+$/.test(seed) &&
      Number.isSafeInteger(number) &&
      number <= 2147483647;
  const key = `${revision}/${shots}/${seed}`;
  const [info, setInfo] = useState<{
    key: string;
    data?: Preview;
    failed?: boolean;
  } | null>(null);
  const [retry, setRetry] = useState(0);
  useEffect(() => {
    if (!valid) return;
    const controller = new AbortController();
    const timer = window.setTimeout(async () => {
      try {
        const data = await request<unknown>("/api/labs/lab04/product/preview", {
          method: "POST",
          body: JSON.stringify({ shots, seed: number }),
          signal: controller.signal,
          timeoutMs: 15000,
        });
        if (!validInputPreview(data, revision, shots, number))
          throw Error("invalid preview");
        if (!controller.signal.aborted) setInfo({ key, data });
      } catch {
        if (!controller.signal.aborted) setInfo({ key, failed: true });
      }
    }, 220);
    return () => {
      window.clearTimeout(timer);
      controller.abort();
    };
  }, [valid, key, number, revision, shots, retry]);
  const current = info?.key === key ? info : null;
  return (
    <section className="input-preview" aria-label="输入预览">
      <h3>输入预览</h3>
      {current?.data ? (
        <>
          <p>
            任务 {number} · 每类 {shots} 张参考图，共{" "}
            {current.data.support_count} 张；另有 {current.data.query_count}{" "}
            张待分类。
          </p>
          <ul>
            {current.data.classes.map((c) => (
              <li key={c.id}>
                <img
                  width="84"
                  height="84"
                  src={c.image}
                  alt={c.name + "的参考图"}
                />
                <span>{c.name}</span>
              </li>
            ))}
          </ul>
          <small>每类展示一张参考图，非预测结果。</small>
        </>
      ) : (
        <p role="status">
          {!valid ? (
            "输入有效任务编号后可预览参考图。"
          ) : current?.failed ? (
            <>
              未能读取参考图。{" "}
              <button
                className="rp-button"
                onClick={() => {
                  setInfo(null);
                  setRetry((n) => n + 1);
                }}
              >
                重试预览
              </button>
            </>
          ) : (
            "正在读取参考图…"
          )}
        </p>
      )}
    </section>
  );
}
