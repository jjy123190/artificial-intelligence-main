import type { ProductQuery, ProductResult } from "./product-contract";

export type QueryFilter = { target: string; predicted?: string } | null;
export function confusionCounts(result: ProductResult): number[][] {
  const ids = result.classes.map((c) => c.id);
  const matrix = ids.map(() => ids.map(() => 0));
  for (const query of result.queries) {
    const row = ids.indexOf(query.target_id),
      column = ids.indexOf(query.predicted_id);
    if (row < 0 || column < 0)
      throw new Error("Unknown class in classification result");
    matrix[row][column] += 1;
  }
  return matrix;
}
export function matchesQueryFilter(
  query: ProductQuery,
  filter: QueryFilter,
): boolean {
  return (
    !filter ||
    (query.target_id === filter.target &&
      (!filter.predicted || query.predicted_id === filter.predicted))
  );
}
export function pairedOutcome(a: ProductResult, b: ProductResult) {
  if (
    a.seed !== b.seed ||
    a.shots !== b.shots ||
    a.revision !== b.revision ||
    a.queries.length !== b.queries.length ||
    a.queries.some(
      (q, i) =>
        q.id !== b.queries[i].id || q.target_id !== b.queries[i].target_id,
    )
  )
    throw new Error("Comparison tasks differ");
  let both = 0,
    onlyA = 0,
    onlyB = 0,
    neither = 0;
  const disagreements: { index: number; a: ProductQuery; b: ProductQuery }[] =
    [];
  a.queries.forEach((q, i) => {
    const other = b.queries[i];
    if (q.correct && other.correct) both++;
    else if (q.correct) onlyA++;
    else if (other.correct) onlyB++;
    else neither++;
    if (q.predicted_id !== other.predicted_id)
      disagreements.push({ index: i, a: q, b: other });
  });
  return { both, onlyA, onlyB, neither, disagreements };
}
export const shortModelName = (id: string, name: string) =>
  (
    ({
      regional: "ResNet12＋局部匹配",
      baseline: "Baseline",
      maml: "MAML",
      full: "完整特征校准（参照）",
      no_alignment: "去分布对齐",
      no_mean: "去均值校准",
      no_variance: "去方差校准",
      no_update: "去原型更新",
      no_balance: "去查询均衡",
      full_flip: "双视图校准",
      full_local: "校准＋局部匹配",
      full_flip_local: "双视图校准＋局部匹配",
      maml_no_adapt: "MAML不适应支持集",
    }) as Record<string, string>
  )[id] ?? name;

export function taskDiagnostics(results: ProductResult[]) {
  const task = results[0];
  if (!task) return { classes: [], queries: [] };
  const methods = new Set(results.map((r) => r.method));
  if (methods.size !== results.length)
    throw new Error("Duplicate comparison method");
  for (const other of results) {
    if (
      task.seed !== other.seed ||
      task.shots !== other.shots ||
      task.revision !== other.revision ||
      task.classes.length !== other.classes.length ||
      task.classes.some((c, i) => c.id !== other.classes[i]?.id) ||
      task.support.length !== other.support.length ||
      task.support.some(
        (s, i) =>
          s.id !== other.support[i]?.id ||
          s.class_id !== other.support[i]?.class_id,
      ) ||
      task.queries.length !== other.queries.length ||
      task.queries.some(
        (q, i) =>
          q.id !== other.queries[i]?.id ||
          q.target_id !== other.queries[i]?.target_id,
      )
    )
      throw new Error("Comparison tasks differ");
  }
  const classes = task.classes.map((c) => ({
    ...c,
    results: results.map((r) => {
      const queries = r.queries.filter((q) => q.target_id === c.id);
      const correct = queries.filter((q) => q.correct).length;
      return {
        method: r.method,
        correct,
        total: queries.length,
        accuracy: queries.length ? correct / queries.length : null,
      };
    }),
  }));
  const queries = task.queries.map((q, index) => ({
    id: q.id,
    image: q.image,
    target_id: q.target_id,
    index,
    correct: results.filter((r) => r.queries[index].correct).length,
    total: results.length,
    predictions: results.map((r) => ({
      method: r.method,
      model: r.model,
      predicted_id: r.queries[index].predicted_id,
      correct: r.queries[index].correct,
    })),
  }));
  return { classes, queries };
}

export function distributionSummary(counts: number[]) {
  if (
    counts.length !== 76 ||
    counts.some((n) => !Number.isInteger(n) || n < 0) ||
    counts.reduce((a, b) => a + b, 0) !== 600
  )
    throw new Error("Invalid task distribution");
  const samples = counts.flatMap((n, correct) =>
    Array<number>(n).fill(correct / 75),
  );
  const quantile = (p: number) => {
    const position = (samples.length - 1) * p;
    const lower = Math.floor(position),
      fraction = position - lower;
    return (
      samples[lower] +
      fraction *
        (samples[Math.min(lower + 1, samples.length - 1)] - samples[lower])
    );
  };
  const bins = Array.from({ length: 10 }, (_, i) => ({
    low: i * 10,
    high: (i + 1) * 10,
    count: 0,
  }));
  counts.forEach((n, correct) => {
    bins[Math.min(9, Math.floor((correct * 100) / 75 / 10))].count += n;
  });
  return {
    bins,
    minimum: samples[0],
    maximum: samples[samples.length - 1],
    p05: quantile(0.05),
    median: quantile(0.5),
    p95: quantile(0.95),
  };
}
