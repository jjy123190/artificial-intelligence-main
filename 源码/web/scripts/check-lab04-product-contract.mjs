import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import ts from "typescript";
const source = await readFile(
  new URL("../src/lab-four/product-contract.ts", import.meta.url),
  "utf8",
);
const code = ts.transpileModule(source, {
  compilerOptions: {
    module: ts.ModuleKind.ESNext,
    target: ts.ScriptTarget.ES2022,
  },
}).outputText;
const {
  validProductSnapshot,validLiveCatalog,validInputPreview,validResultTrace,
  validProductResult,
  sameProductTask,
  productMethodIds,
} = await import(
  "data:text/javascript;base64," + Buffer.from(code).toString("base64")
);
const metric = (correct, ci95) => ({
  accuracy: correct / 45000,
  ci95,
  ci95_low: correct / 45000 - ci95,
  ci95_high: correct / 45000 + ci95,
  correct,
  queries: 45000,
  episodes: 600,
});
const snapshot = {
  available: true,
  revision: "a".repeat(64),
  model: {
    name: "ResNet12＋局部匹配",
    architecture: "ResNet12",
    embedding_dimensions: 256,
    channels: [32, 64, 128, 256],
    parameters: 2494208,
    backbone_parameters: 2018048,
    spatial_parameters: 476160,
    checkpoint_sha256: "b".repeat(64),
    external_pretraining: false,
  },
  protocol: {
    dataset: "mini-ImageNet",
    train_classes: 64,
    validation_classes: 16,
    test_classes: 20,
    image_size: 84,
    ways: 5,
    queries_per_class: 15,
    tasks_per_shot: 600,
    device: "CPU",
  },
  metrics: { 1: metric(33467, 0.0122475), 5: metric(37189, 0.0062846) },
  usage: { query_balance: true, transductive: true, runtime_note: "CPU分类" },
};
snapshot.default_method = "regional";
snapshot.default_comparison = ["regional", "baseline", "maml", "full"];
snapshot.comparison_note = "相同任务，训练和推理条件分别说明。";
snapshot.models = productMethodIds.map((id, i) => ({
  ...snapshot.model,
  id,
  group: "主模型",
  name: i ? id : snapshot.model.name,
  metrics: i
    ? {
        1: metric(i === 1 ? 25362 : 22436, 0.01),
        5: metric(i === 1 ? 32929 : 28289, 0.01),
      }
    : snapshot.metrics,
  checkpoint_sha256: (i === 0 ? "b" : i.toString(16)).repeat(64),
  description: "模型说明",
  training_note: "训练条件",
  runtime_note: "CPU分类",
  transductive: !["baseline", "maml", "maml_no_adapt"].includes(id),
  balanced_queries: ![
    "baseline",
    "maml",
    "maml_no_adapt",
    "no_balance",
  ].includes(id),
  decision_rule: i === 0 ? "balanced_capacity" : "score_argmax",
}));
const analysisPairs = [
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
const fullMetrics = { 1: metric(30462, 0.01), 5: metric(35016, 0.01) };
snapshot.models.find(m => m.id === "full").metrics = fullMetrics;
snapshot.analysis = {
  reference: {
    id: "full",
    name: "完整特征校准（单视图）",
    metrics: fullMetrics,
  },
  scope: "校准消融以完整校准为参照，元学习对照以MAML为参照。",
  contrasts: analysisPairs.map(([method, ref, group]) => ({
    id: method + "_vs_" + ref,
    method,
    reference_id: ref,
    group,
    label: method,
    shots: Object.fromEntries(
      ["1", "5"].map((shot) => {
        const variant = snapshot.models.find((m) => m.id === method).metrics[
            shot
          ],
          reference =
            ref === "full"
              ? fullMetrics[shot]
              : snapshot.models.find((m) => m.id === ref).metrics[shot];
        const delta = variant.accuracy - reference.accuracy,
          ci95 = 0.01;
        return [
          shot,
          {
            variant,
            reference,
            delta,
            ci95,
            ci95_low: delta - ci95,
            ci95_high: delta + ci95,
            wins: 100,
            ties: 200,
            losses: 300,
          },
        ];
      }),
    ),
  })),
  configurations: [
    "full",
    "no_alignment",
    "no_mean",
    "no_variance",
    "no_update",
    "no_balance",
    "full_flip",
    "full_local",
    "full_flip_local",
  ].map((method) => ({
    method,
    alignment: method !== "no_alignment",
    mean: method !== "no_mean",
    variance: method !== "no_variance",
    update: method !== "no_update",
    balance: method !== "no_balance",
    flip: ["full_flip", "full_flip_local"].includes(method),
    local: ["full_local", "full_flip_local"].includes(method),
  })),
};
const testDistribution = (metric) => {
  const counts = Array(76).fill(0);
  const low = Math.floor(metric.correct / 600),
    higher = metric.correct % 600;
  counts[low] = 600 - higher;
  if (higher) counts[low + 1] = higher;
  return { counts, tasks: 600, queries_per_task: 75 };
};
snapshot.distributions = Object.fromEntries(
  [...snapshot.models, snapshot.analysis.reference].map((m) => [
    m.id,
    Object.fromEntries(
      ["1", "5"].map((shot) => [shot, testDistribution(m.metrics[shot])]),
    ),
  ]),
);
assert.equal(validProductSnapshot(snapshot), true);
for (const change of [
  (v) => delete v.distributions,
  (v) => v.distributions.regional["5"].counts.pop(),
  (v) => v.distributions.regional["5"].counts[0]++,
  (v) => {
    v.distributions.regional["5"].counts[0]++;
    v.distributions.regional["5"].counts[75]--;
  },
  (v) => (v.distributions.full["1"].tasks = 599),
  (v) => (v.distributions.baseline["1"].counts[0] = 0.5),
  (v) => (v.analysis.contrasts[0].reference_id = "regional"),
  (v) => (v.analysis.contrasts[0].shots["5"].delta *= -1),
  (v) => (v.analysis.contrasts[0].shots["5"].wins += 1),
  (v) => (v.analysis.configurations[1].alignment = true),
  (v) => (v.model.channels = null),
  (v) => (v.models = v.models.slice(0, 1)),
  (v) => (v.models[1].id = "regional"),
  (v) => (v.models[1].metrics["5"].accuracy = 0.99),
  (v) => (v.metrics["5"].accuracy = 0.99),
  (v) => (v.metrics["5"].episodes = 1),
  (v) => (v.model.checkpoint_sha256 = ""),
  (v) => (v.model.parameters = 100),
]) {
  const v = structuredClone(snapshot);
  change(v);
  assert.equal(validProductSnapshot(v), false);
}
for (const shots of [1, 5]) {
  const classes = Array.from({ length: 5 }, (_, i) => ({
    id: "c" + i,
    name: "class" + i,
  }));
  const image = "data:image/jpeg;base64,fixture";
  const support = Array.from({ length: 5 * shots }, (_, i) => ({
    id: "s" + i,
    class_id: "c" + Math.floor(i / shots),
    image,
  }));
  const queries = Array.from({ length: 75 }, (_, i) => {
    const target = Math.floor(i / 15),
      predicted = i % 15 === 0 ? (target + 1) % 5 : target;
    const probabilities = [0.05, 0.05, 0.05, 0.05, 0.05];
    probabilities[target] = 0.8;
    return {
      id: "q" + i,
      image,
      target_id: "c" + target,
      predicted_id: "c" + predicted,
      correct: target === predicted,
      confidence: probabilities[predicted],
      probabilities,
    };
  });
  const result = {
    model: snapshot.model.name,
    method: "regional",
    compute: "live",
    revision: snapshot.revision,
    checkpoint_sha256: snapshot.model.checkpoint_sha256,
    shots,
    seed: 20261124,
    ways: 5,
    correct: 70,
    total: 75,
    accuracy: 70 / 75,
    latency_ms: 1000,
    formal: snapshot.metrics[String(shots)],
    classes,
    support,
    queries,
    decision_rule: "balanced_capacity",
    transductive: true,
    balanced_queries: true,
  };
  assert.equal(
    validProductResult(result, snapshot, shots, 20261124),
    true,
    "balanced prediction must preserve actual soft scores",
  );
  for (const method of productMethodIds.filter((id) => id !== "regional")) {
    const m = snapshot.models.find((m) => m.id === method);
    const other = structuredClone(result);
    Object.assign(other, {
      method,
      model: m.name,
      checkpoint_sha256: m.checkpoint_sha256,
      formal: m.metrics[String(shots)],
      decision_rule: "score_argmax",
      transductive: m.transductive,
      balanced_queries: m.balanced_queries,
      correct: 15,
      accuracy: 0.2,
    });
    other.queries = other.queries.map((q) => ({
      ...q,
      predicted_id: "c2",
      correct: q.target_id === "c2",
      probabilities: [0.05, 0.05, 0.8, 0.05, 0.05],
      confidence: 0.8,
    }));
    assert.equal(
      validProductResult(other, snapshot, shots, 20261124, method),
      true,
      "independent model can predict unequal class counts",
    );
    assert.equal(sameProductTask(result, other), true);
    other.queries[0].id = "different-image";
    assert.equal(sameProductTask(result, other), false);
    other.queries[0].predicted_id = "c1";
    other.queries[0].correct = false;
    other.queries[0].confidence = 0.05;
    assert.equal(
      validProductResult(other, snapshot, shots, 20261124, method),
      false,
      "independent output must follow its own argmax",
    );
  }
  const float32Result = structuredClone(result);
  float32Result.queries[0].probabilities[0] += 3e-7;
  assert.equal(
    validProductResult(float32Result, snapshot, shots, 20261124),
    true,
  );
  float32Result.queries[0].probabilities[0] += 0.01;
  assert.equal(
    validProductResult(float32Result, snapshot, shots, 20261124),
    false,
  );
  for (const change of [
    (v) => (v.method = "full"),
    (v) => (v.seed = 0),
    (v) => (v.shots = 2),
    (v) => (v.checkpoint_sha256 = "c".repeat(64)),
    (v) => (v.accuracy = 0.8264),
    (v) => (v.correct = 75),
    (v) => (v.queries[0].id = v.support[0].id),
    (v) => (v.queries[0].correct = true),
    (v) => (v.queries[0].confidence = 0.8),
    (v) => (v.queries[0].probabilities[0] = NaN),
    (v) => (v.classes[0].id = v.classes[1].id),
  ]) {
    const v = structuredClone(result);
    change(v);
    assert.equal(validProductResult(v, snapshot, shots, 20261124), false);
  }
}
console.log(
  "PASS product metrics, model identity, task labels and genuine balanced scores",
);

// Live metadata has no result to display. Keep archived validator tests independent.
const cat=structuredClone(snapshot);
for(const k of ['metrics','usage','comparison_note','distributions'])delete cat[k];
delete cat.protocol.tasks_per_shot;delete cat.analysis.reference;delete cat.analysis.scope;
for(const r of cat.analysis.contrasts)delete r.shots;
for(const [i,m] of cat.models.entries()){delete m.metrics;m.group=i<4?'主模型':i<9?'校准策略':i<12?'多视图与匹配':'元学习对照';m.parameters=i===0?2494208:['maml','maml_no_adapt'].includes(m.id)?2002885:2018048;m.spatial_parameters=i===0?476160:0;m.backbone_parameters=m.parameters-m.spatial_parameters;}
assert.equal(validLiveCatalog(cat),true);assert.equal(validLiveCatalog(snapshot),false);
for(const mutate of [v=>v.models.pop(),v=>v.metrics={},v=>v.models[0].accuracy=.1,v=>v.analysis.contrasts[0].shots={},v=>v.analysis.contrasts[1].reference_id='regional',v=>v.analysis.configurations[2].mean=true,v=>v.model.channels=[64],v=>v.models[0].group='校准策略',v=>v.models[1].checkpoint_sha256='bad',v=>v.protocol.device='CUDA']){const v=structuredClone(cat);mutate(v);assert.equal(validLiveCatalog(v),false);}
const preview={revision:cat.revision,shots:1,seed:1,support_count:5,query_count:75,classes:Array.from({length:5},(_,i)=>({name:'类'+i,id:''+i,sample_id:'s'+i,image:'data:image/jpeg;base64,aA=='}))};
assert.ok(validInputPreview(preview,cat.revision,1,1));for(const change of [v=>v.seed++,v=>v.classes[1].id=v.classes[0].id,v=>v.shots=5,v=>v.accuracy=0,v=>v.classes[0].target='c',v=>v.queries=[]]){const x=structuredClone(preview);change(x);assert.ok(!validInputPreview(x,cat.revision,1,1));}
const t={dimensions:256,support_count:5,query_count:1,mean_gap_l2:0,variance_gap_rms:null,update_steps:8,balanced:false,classes:Array.from({length:5},(_,i)=>({class_index:i,shots:1,mean_shift_l2:.2,variance_scale_ratio:1,update_shift_l2:.3}))};
const check=(v)=>validResultTrace({calibration_trace:v},'full',1,1,false);assert.ok(check(t));assert.ok(!validResultTrace({},'full',1,1,false));assert.ok(!validResultTrace({calibration_trace:t},'regional',1,1,false));
for(const change of [v=>v.classes.pop(),v=>v.classes[0].variance_scale_ratio=0,v=>v.mean_gap_l2=Infinity,v=>v.classes[3].update_shift_l2=NaN,v=>v.variance_gap_rms=0,v=>v.classes[0].class_index=1,v=>v.balanced=true]){const x=structuredClone(t);change(x);assert.ok(!check(x));}
console.log('PASS inference-only catalog, input-only previews and calibrated tensor trace boundaries');
