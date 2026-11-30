export const productMethodIds = [
  "regional",
  "full",
  "baseline",
  "maml",
  "no_alignment",
  "no_mean",
  "no_variance",
  "no_update",
  "no_balance",
  "full_flip",
  "full_local",
  "full_flip_local",
  "maml_no_adapt",
] as const;
export type ProductMethod = (typeof productMethodIds)[number];
const inductiveMethods: ProductMethod[] = ["baseline", "maml", "maml_no_adapt"];
export const modelGroups = [
  "主模型",
  "校准策略",
  "多视图与匹配",
  "元学习对照",
] as const;
export type ProductModel = ProductSnapshot["model"] & {
  id: ProductMethod;
  group: (typeof modelGroups)[number];
  metrics: Record<"1" | "5", ProductMetric>;
  description: string;
  training_note: string;
  runtime_note: string;
  transductive: boolean;
  balanced_queries: boolean;
  decision_rule: "balanced_capacity" | "score_argmax";
};
export type ProductMetric = {
  accuracy: number;
  ci95: number;
  ci95_low: number;
  ci95_high: number;
  episodes: number;
  queries: number;
  correct: number;
};
export type ContrastShot = {
  variant: ProductMetric;
  reference: ProductMetric;
  delta: number;
  ci95: number;
  ci95_low: number;
  ci95_high: number;
  wins: number;
  ties: number;
  losses: number;
};
export type ProductContrast = {
  id: string;
  method: ProductMethod;
  reference_id: ProductMethod | "full";
  group: "校准消融" | "多视图与匹配" | "逐项增益" | "元学习对照";
  label: string;
  shots: Record<"1" | "5", ContrastShot>;
};
export type ModuleConfiguration = {
  method: ProductMethod | "full";
  alignment: boolean;
  mean: boolean;
  variance: boolean;
  update: boolean;
  balance: boolean;
  flip: boolean;
  local: boolean;
};
export type ProductAnalysis = {
  reference: {
    id: "full";
    name: string;
    metrics: Record<"1" | "5", ProductMetric>;
  };
  contrasts: ProductContrast[];
  configurations: ModuleConfiguration[];
  scope: string;
};
export type TaskDistribution = {
  counts: number[];
  tasks: 600;
  queries_per_task: 75;
};
export type ProductSnapshot = {
  available: true;
  default_method: "regional";
  default_comparison: ProductMethod[];
  models: ProductModel[];
  comparison_note: string;
  analysis: ProductAnalysis;
  distributions: Record<
    ProductMethod | "full",
    Record<"1" | "5", TaskDistribution>
  >;
  revision: string;
  model: {
    name: string;
    architecture: string;
    embedding_dimensions: number;
    channels: number[];
    parameters: number;
    backbone_parameters: number;
    spatial_parameters: number;
    checkpoint_sha256: string;
    external_pretraining: boolean;
  };
  protocol: {
    dataset: string;
    train_classes: number;
    validation_classes: number;
    test_classes: number;
    image_size: number;
    ways: number;
    queries_per_class: number;
    tasks_per_shot: number;
    device: string;
  };
  metrics: Record<"1" | "5", ProductMetric>;
  usage: {
    query_balance: boolean;
    transductive: boolean;
    runtime_note: string;
  };
};
export type ProductSample = {
  id: string;
  class_id: string;
  image: string;
};
export type ProductQuery = {
  id: string;
  predicted_id: string;
  target_id: string;
  correct: boolean;
  confidence: number;
  probabilities: number[];
  image: string;
};
export type ProductResult = {
  calibration_trace?: CalibrationTrace;
  model: string;
  method: ProductMethod;
  compute: "live";
  revision: string;
  checkpoint_sha256: string;
  shots: 1 | 5;
  seed: number;
  ways: 5;
  correct: number;
  total: number;
  accuracy: number;
  latency_ms: number;
  classes: { id: string; name: string }[];
  support: ProductSample[];
  queries: ProductQuery[];
  decision_rule: "balanced_capacity" | "score_argmax";
  transductive: boolean;
  balanced_queries: boolean;
};
const record = (v: unknown): v is Record<string, unknown> =>
  !!v && typeof v === "object" && !Array.isArray(v);
const text = (v: unknown): v is string => typeof v === "string" && v.length > 0;
const finite = (v: unknown): v is number =>
  typeof v === "number" && Number.isFinite(v);
const score = (v: unknown): v is number => finite(v) && v >= 0 && v <= 1;
const integer = (v: unknown): v is number =>
  finite(v) && Number.isInteger(v) && v >= 0;
const hash = (v: unknown): v is string =>
  typeof v === "string" && /^[a-f0-9]{64}$/.test(v);
const close = (a: number, b: number) => Math.abs(a - b) < 1e-7;
const picture = (v: unknown): v is string =>
  typeof v === "string" && v.startsWith("data:image/jpeg;base64,");
export function validProductMetric(v: unknown): v is ProductMetric {
  if (!record(v)) return false;
  return (
    score(v.accuracy) &&
    score(v.ci95) &&
    score(v.ci95_low) &&
    score(v.ci95_high) &&
    v.episodes === 600 &&
    v.queries === 45000 &&
    integer(v.correct) &&
    v.correct <= v.queries &&
    close(v.accuracy, v.correct / v.queries) &&
    close(v.ci95_low, Math.max(0, v.accuracy - v.ci95)) &&
    close(v.ci95_high, Math.min(1, v.accuracy + v.ci95))
  );
}
export function validProductSnapshot(v: unknown): v is ProductSnapshot {
  if (
    !record(v) ||
    !record(v.model) ||
    !record(v.protocol) ||
    !record(v.metrics) ||
    !record(v.usage)
  )
    return false;
  const m = v.model,
    p = v.protocol;
  return (
    v.available === true &&
    v.default_method === "regional" &&
    Array.isArray(v.default_comparison) &&
    v.default_comparison.join(",") === "regional,baseline,maml,full" &&
    validProductModels(v.models, v) &&
    validProductAnalysis(v.analysis, v.models as ProductModel[]) &&
    validTaskDistributions(
      v.distributions,
      v.models as ProductModel[],
      v.analysis as ProductAnalysis,
    ) &&
    text(v.comparison_note) &&
    hash(v.revision) &&
    text(m.name) &&
    m.architecture === "ResNet12" &&
    hash(m.checkpoint_sha256) &&
    m.embedding_dimensions === 256 &&
    Array.isArray(m.channels) &&
    m.channels.join(",") === "32,64,128,256" &&
    integer(m.parameters) &&
    integer(m.backbone_parameters) &&
    integer(m.spatial_parameters) &&
    m.parameters === m.backbone_parameters + m.spatial_parameters &&
    m.external_pretraining === false &&
    p.dataset === "mini-ImageNet" &&
    p.train_classes === 64 &&
    p.validation_classes === 16 &&
    p.test_classes === 20 &&
    p.image_size === 84 &&
    p.ways === 5 &&
    p.queries_per_class === 15 &&
    p.tasks_per_shot === 600 &&
    p.device === "CPU" &&
    validProductMetric(v.metrics["1"]) &&
    validProductMetric(v.metrics["5"]) &&
    v.usage.transductive === true &&
    v.usage.query_balance === true &&
    text(v.usage.runtime_note)
  );
}
export function validTaskDistribution(
  value: unknown,
  metric: ProductMetric,
): value is TaskDistribution {
  if (
    !record(value) ||
    value.tasks !== 600 ||
    value.queries_per_task !== 75 ||
    !Array.isArray(value.counts) ||
    value.counts.length !== 76 ||
    !value.counts.every(integer)
  )
    return false;
  const counts = value.counts as number[];
  return (
    counts.reduce((a, b) => a + b, 0) === 600 &&
    counts.reduce((sum, n, correct) => sum + n * correct, 0) === metric.correct
  );
}
function validTaskDistributions(
  value: unknown,
  models: ProductModel[],
  _analysis: ProductAnalysis,
): boolean {
  if (
    !record(value) ||
    Object.keys(value).sort().join(",") !==
      [...productMethodIds].sort().join(",")
  )
    return false;
  return models.every((m) => {
    const rows = value[m.id];
    return (
      record(rows) &&
      (["1", "5"] as const).every((shot) =>
        validTaskDistribution(rows[shot], m.metrics[shot]),
      )
    );
  });
}
function validModelSpec(m: unknown): m is LiveModel {
  return (
    record(m) &&
    text(m.name) &&
    modelGroups.includes(m.group as ProductModel["group"]) &&
    text(m.description) &&
    text(m.training_note) &&
    text(m.runtime_note) &&
    m.architecture === "ResNet12" &&
    m.embedding_dimensions === 256 &&
    Array.isArray(m.channels) &&
    m.channels.join(",") === "32,64,128,256" &&
    integer(m.parameters) &&
    integer(m.backbone_parameters) &&
    integer(m.spatial_parameters) &&
    m.parameters === m.backbone_parameters + m.spatial_parameters &&
    hash(m.checkpoint_sha256) &&
    m.external_pretraining === false &&
    m.transductive === !inductiveMethods.includes(m.id as ProductMethod) &&
    m.balanced_queries ===
      (!inductiveMethods.includes(m.id as ProductMethod) &&
        m.id !== "no_balance") &&
    m.decision_rule ===
      (m.id === "regional" ? "balanced_capacity" : "score_argmax")
  );
}
function validProductModels(
  value: unknown,
  snapshot: Record<string, unknown>,
): value is ProductModel[] {
  if (!Array.isArray(value) || value.length !== productMethodIds.length)
    return false;
  if (
    value.map((m) => (record(m) ? m.id : null)).join(",") !==
    productMethodIds.join(",")
  )
    return false;
  if (
    !value.every(
      (m) =>
        validModelSpec(m) &&
        "metrics" in m &&
        record(m.metrics) &&
        validProductMetric(m.metrics["1"]) &&
        validProductMetric(m.metrics["5"]),
    )
  )
    return false;
  const top = snapshot.model as Record<string, unknown>;
  const metrics = snapshot.metrics as Record<string, ProductMetric>;
  if (!validProductMetric(metrics["1"]) || !validProductMetric(metrics["5"]))
    return false;
  const first = value[0] as ProductModel;
  return (
    first.name === top.name &&
    first.parameters === top.parameters &&
    first.backbone_parameters === top.backbone_parameters &&
    first.spatial_parameters === top.spatial_parameters &&
    first.checkpoint_sha256 === top.checkpoint_sha256 &&
    (["1", "5"] as const).every((shot) =>
      Object.keys(first.metrics[shot]).every(
        (key) =>
          first.metrics[shot][key as keyof ProductMetric] ===
          metrics[shot][key as keyof ProductMetric],
      ),
    )
  );
}
const pairs = [
  ["no_alignment", "full", "校准消融"],
  ["no_mean", "full", "校准消融"],
  ["no_variance", "full", "校准消融"],
  ["no_update", "full", "校准消融"],
  ["no_balance", "full", "校准消融"],
  ["full_flip", "full", "多视图与匹配"],
  ["full_local", "full", "多视图与匹配"],
  ["full_flip_local", "full", "多视图与匹配"],
  ["full_flip_local", "full_flip", "逐项增益"],
  ["full_flip_local", "full_local", "逐项增益"],
  ["maml_no_adapt", "maml", "元学习对照"],
];
function validConfigurations(value: unknown): value is ModuleConfiguration[] {
  const configs = [
    "full",
    "no_alignment",
    "no_mean",
    "no_variance",
    "no_update",
    "no_balance",
    "full_flip",
    "full_local",
    "full_flip_local",
  ];
  if (!Array.isArray(value) || value.length !== configs.length) return false;
  return value.every(
    (c, i) =>
      record(c) &&
      c.method === configs[i] &&
      c.alignment === (c.method !== "no_alignment") &&
      c.mean === (c.method !== "no_mean") &&
      c.variance === (c.method !== "no_variance") &&
      c.update === (c.method !== "no_update") &&
      c.balance === (c.method !== "no_balance") &&
      c.flip ===
        ["full_flip", "full_flip_local"].includes(c.method as string) &&
      c.local ===
        ["full_local", "full_flip_local"].includes(c.method as string),
  );
}
export function validProductAnalysis(
  v: unknown,
  models: ProductModel[],
): v is ProductAnalysis {
  if (
    !record(v) ||
    !record(v.reference) ||
    v.reference.id !== "full" ||
    !text(v.reference.name) ||
    !record(v.reference.metrics) ||
    !validProductMetric(v.reference.metrics["1"]) ||
    !validProductMetric(v.reference.metrics["5"]) ||
    !text(v.scope) ||
    !Array.isArray(v.contrasts) ||
    !Array.isArray(v.configurations)
  )
    return false;
  if (v.contrasts.length !== pairs.length) return false;
  const reference = v.reference.metrics as Record<"1" | "5", ProductMetric>;
  for (const [i, row] of v.contrasts.entries()) {
    const [method, ref, group] = pairs[i];
    if (
      !record(row) ||
      row.id !== method + "_vs_" + ref ||
      row.method !== method ||
      row.reference_id !== ref ||
      row.group !== group ||
      !text(row.label) ||
      !record(row.shots)
    )
      return false;
    for (const shot of ["1", "5"] as const) {
      const d = row.shots[shot],
        variant = models.find((m) => m.id === method)?.metrics[shot];
      const expectedRef =
        ref === "full"
          ? reference[shot]
          : models.find((m) => m.id === ref)?.metrics[shot];
      if (
        !variant ||
        !expectedRef ||
        !record(d) ||
        !validProductMetric(d.variant) ||
        !validProductMetric(d.reference) ||
        !finite(d.delta) ||
        !score(d.ci95) ||
        !finite(d.ci95_low) ||
        !finite(d.ci95_high) ||
        !close(d.delta, variant.accuracy - expectedRef.accuracy) ||
        !close(d.ci95_low, d.delta - d.ci95) ||
        !close(d.ci95_high, d.delta + d.ci95) ||
        !integer(d.wins) ||
        !integer(d.ties) ||
        !integer(d.losses) ||
        d.wins + d.ties + d.losses !== 600
      )
        return false;
      for (const key of Object.keys(variant) as (keyof ProductMetric)[]) {
        if (
          !close(d.variant[key], variant[key]) ||
          !close(d.reference[key], expectedRef[key])
        )
          return false;
      }
    }
  }
  return validConfigurations(v.configurations);
}
export function sameProductTask(a: ProductResult, b: ProductResult): boolean {
  return (
    hash(a.revision) &&
    hash(b.revision) &&
    a.revision === b.revision &&
    a.shots === b.shots &&
    a.seed === b.seed &&
    a.classes.every((c, i) => c.id === b.classes[i]?.id) &&
    a.classes.length === b.classes.length &&
    a.support.length === b.support.length &&
    a.support.every(
      (s, i) =>
        s.id === b.support[i]?.id && s.class_id === b.support[i]?.class_id,
    ) &&
    a.queries.length === b.queries.length &&
    a.queries.every(
      (q, i) =>
        q.id === b.queries[i]?.id && q.target_id === b.queries[i]?.target_id,
    )
  );
}
export function validProductResult(
  v: unknown,
  snapshot: ProductSnapshot | LiveCatalog,
  shots: 1 | 5,
  seed: number,
  method: ProductMethod = "regional",
): v is ProductResult {
  const selected = snapshot.models.find((m) => m.id === method);
  if (!selected) return false;
  if (
    !record(v) ||
    !Array.isArray(v.classes) ||
    !Array.isArray(v.support) ||
    !Array.isArray(v.queries)
  )
    return false;
  if (
    (!("metrics" in snapshot) &&
      ("formal" in v || "metrics" in v || "distributions" in v)) ||
    v.method !== method ||
    v.compute !== "live" ||
    v.model !== selected.name ||
    v.revision !== snapshot.revision ||
    v.checkpoint_sha256 !== selected.checkpoint_sha256 ||
    v.shots !== shots ||
    v.seed !== seed ||
    v.ways !== 5 ||
    !validResultTrace(
      v,
      method,
      shots,
      75,
      selected.balanced_queries,
      !("metrics" in snapshot),
    ) ||
    v.total !== 75 ||
    !integer(v.correct) ||
    v.correct > 75 ||
    !score(v.accuracy) ||
    !close(v.accuracy, v.correct / 75) ||
    !finite(v.latency_ms) ||
    v.latency_ms < 0 ||
    v.decision_rule !== selected.decision_rule ||
    v.transductive !== selected.transductive ||
    v.balanced_queries !== selected.balanced_queries
  )
    return false;
  const classes = v.classes;
  if (
    classes.length !== 5 ||
    !classes.every((c) => record(c) && text(c.id) && text(c.name))
  )
    return false;
  const ids = classes.map((c) => (c as Record<string, unknown>).id as string);
  if (
    new Set(ids).size !== 5 ||
    v.support.length !== shots * 5 ||
    v.queries.length !== 75
  )
    return false;
  const support = v.support,
    queries = v.queries;
  if (
    !support.every(
      (s) =>
        record(s) &&
        text(s.id) &&
        typeof s.class_id === "string" &&
        ids.includes(s.class_id) &&
        picture(s.image),
    )
  )
    return false;
  if (
    !queries.every((q) => {
      if (
        !record(q) ||
        !text(q.id) ||
        !picture(q.image) ||
        typeof q.predicted_id !== "string" ||
        typeof q.target_id !== "string" ||
        !ids.includes(q.predicted_id) ||
        !ids.includes(q.target_id) ||
        typeof q.correct !== "boolean" ||
        q.correct !== (q.predicted_id === q.target_id) ||
        !score(q.confidence) ||
        !Array.isArray(q.probabilities)
      )
        return false;
      const probabilities = q.probabilities;
      return (
        probabilities.length === 5 &&
        probabilities.every(score) &&
        Math.abs(probabilities.reduce((a, b) => a + b, 0) - 1) <= 1e-5 &&
        close(q.confidence, probabilities[ids.indexOf(q.predicted_id)]) &&
        (selected.decision_rule !== "score_argmax" ||
          q.confidence === Math.max(...probabilities))
      );
    })
  )
    return false;
  const samples = [...support, ...queries] as Record<string, unknown>[];
  if (new Set(samples.map((s) => s.id)).size !== samples.length) return false;
  return (
    queries.filter((q) => (q as Record<string, unknown>).correct).length ===
      v.correct &&
    ids.every(
      (id) =>
        support.filter((s) => (s as Record<string, unknown>).class_id === id)
          .length === shots &&
        queries.filter((q) => (q as Record<string, unknown>).target_id === id)
          .length === 15 &&
        (selected.decision_rule !== "balanced_capacity" ||
          queries.filter(
            (q) => (q as Record<string, unknown>).predicted_id === id,
          ).length === 15),
    )
  );
}

// A live deployment describes how to run the models; it cannot supply a score.
export type LiveModel = Omit<ProductModel, "metrics">;
export type LiveCatalog = Pick<
  ProductSnapshot,
  "available" | "revision" | "model" | "default_method" | "default_comparison"
> & {
  models: LiveModel[];
  protocol: Omit<ProductSnapshot["protocol"], "tasks_per_shot">;
  analysis: {
    contrasts: Omit<ProductContrast, "shots">[];
    configurations: ModuleConfiguration[];
  };
};
export function validLiveCatalog(v: unknown): v is LiveCatalog {
  if (
    !record(v) ||
    v.available !== true ||
    !hash(v.revision) ||
    v.default_method !== "regional" ||
    !Object.keys(v).every((k) =>
      [
        "available",
        "revision",
        "model",
        "models",
        "default_method",
        "default_comparison",
        "analysis",
        "protocol",
      ].includes(k),
    ) ||
    !record(v.model) ||
    !record(v.protocol) ||
    !record(v.analysis) ||
    !Array.isArray(v.default_comparison) ||
    v.default_comparison.join() !== "regional,baseline,maml,full" ||
    !Array.isArray(v.models) ||
    v.models.length !== productMethodIds.length ||
    !v.models.every(
      (m, i) =>
        validModelSpec(m) &&
        m.id === productMethodIds[i] &&
        m.group === modelGroups[i < 4 ? 0 : i < 9 ? 1 : i < 12 ? 2 : 3] &&
        m.parameters ===
          (i === 0
            ? 2494208
            : m.id === "maml" || m.id === "maml_no_adapt"
              ? 2002885
              : 2018048) &&
        !("metrics" in m) &&
        !("accuracy" in m),
    )
  )
    return false;
  const p = v.protocol,
    a = v.analysis,
    top = v.model,
    first = v.models[0];
  return (
    Object.keys(top).length === 9 &&
    [
      "name",
      "architecture",
      "embedding_dimensions",
      "parameters",
      "backbone_parameters",
      "spatial_parameters",
      "checkpoint_sha256",
      "external_pretraining",
    ].every((k) => top[k] === first[k]) &&
    Array.isArray(top.channels) &&
    top.channels.join() === "32,64,128,256" &&
    p.dataset === "mini-ImageNet" &&
    p.train_classes === 64 &&
    p.validation_classes === 16 &&
    p.test_classes === 20 &&
    p.image_size === 84 &&
    p.ways === 5 &&
    p.queries_per_class === 15 &&
    p.device === "CPU" &&
    !("tasks_per_shot" in p) &&
    !("reference" in a) &&
    validConfigurations(a.configurations) &&
    Array.isArray(a.contrasts) &&
    a.contrasts.length === pairs.length &&
    a.contrasts.every(
      (r, i) =>
        record(r) &&
        r.method === pairs[i][0] &&
        r.reference_id === pairs[i][1] &&
        r.group === pairs[i][2] &&
        r.id === r.method + "_vs_" + r.reference_id &&
        text(r.label) &&
        !("shots" in r),
    )
  );
}
export type CalibrationTrace = {
  dimensions: 256;
  support_count: number;
  query_count: number;
  mean_gap_l2: number;
  variance_gap_rms: number | null;
  update_steps: 8;
  balanced: boolean;
  classes: {
    class_index: number;
    shots: number;
    mean_shift_l2: number;
    variance_scale_ratio: number;
    update_shift_l2: number;
  }[];
};
export function validResultTrace(
  v: object,
  method: ProductMethod,
  shots: number,
  total: number,
  balanced: boolean,
  required = true,
): boolean {
  if (!("calibration_trace" in v)) return method !== "full" || !required;
  const t = v.calibration_trace,
    positive = (n: unknown): n is number => finite(n) && n >= 0,
    distance = (n: unknown) => positive(n) && n <= 2.00001;
  return (
    method === "full" &&
    record(t) &&
    t.dimensions === 256 &&
    t.support_count === 5 * shots &&
    t.query_count === total &&
    t.balanced === balanced &&
    t.update_steps === 8 &&
    distance(t.mean_gap_l2) &&
    (total === 1
      ? t.variance_gap_rms === null
      : positive(t.variance_gap_rms)) &&
    Array.isArray(t.classes) &&
    t.classes.length === 5 &&
    t.classes.every(
      (c, i) =>
        record(c) &&
        c.class_index === i &&
        c.shots === shots &&
        distance(c.mean_shift_l2) &&
        distance(c.update_shift_l2) &&
        positive(c.variance_scale_ratio) &&
        c.variance_scale_ratio > 0,
    )
  );
}
export type InputPreview = {
  revision: string;
  shots: 1 | 5;
  seed: number;
  support_count: number;
  query_count: number;
  classes: { id: string; name: string; sample_id: string; image: string }[];
};
export function validInputPreview(
  v: unknown,
  revision: string,
  shots: 1 | 5,
  seed: number,
): v is InputPreview {
  if (
    !record(v) ||
    Object.keys(v).length !== 6 ||
    v.revision !== revision ||
    v.shots !== shots ||
    v.seed !== seed ||
    v.support_count !== 5 * shots ||
    v.query_count !== 75 ||
    !Array.isArray(v.classes) ||
    v.classes.length !== 5
  )
    return false;
  const c = v.classes;
  return (
    c.every(
      (x) =>
        record(x) &&
        Object.keys(x).length === 4 &&
        text(x.id) &&
        text(x.name) &&
        text(x.sample_id) &&
        picture(x.image),
    ) &&
    new Set(c.map((x) => x.id)).size === 5 &&
    new Set(c.map((x) => x.sample_id)).size === 5
  );
}
