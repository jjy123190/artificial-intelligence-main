import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import ts from "typescript";
const source = await readFile(
  new URL("../src/lab-four/result-analysis.ts", import.meta.url),
  "utf8",
);
const code = ts.transpileModule(source, {
  compilerOptions: {
    module: ts.ModuleKind.ESNext,
    target: ts.ScriptTarget.ES2022,
  },
}).outputText;
const {
  confusionCounts,
  pairedOutcome,
  matchesQueryFilter,
  taskDiagnostics,
  distributionSummary,
} = await import(
  "data:text/javascript;base64," + Buffer.from(code).toString("base64")
);
const a = {
  seed: 1,
  shots: 5,
  revision: "a",
  method: "baseline",
  model: "Baseline",
  support: [
    { id: "support-1", class_id: "cat" },
    { id: "support-2", class_id: "dog" },
  ],
  classes: [{ id: "cat" }, { id: "dog" }],
  queries: [
    { id: "1", target_id: "cat", predicted_id: "cat", correct: true },
    { id: "2", target_id: "cat", predicted_id: "dog", correct: false },
    { id: "3", target_id: "dog", predicted_id: "dog", correct: true },
    { id: "4", target_id: "dog", predicted_id: "cat", correct: false },
  ],
};
const b = structuredClone(a);
b.method = "maml";
b.model = "MAML";
b.queries[0].predicted_id = "dog";
b.queries[0].correct = false;
b.queries[1].predicted_id = "cat";
b.queries[1].correct = true;
assert.deepEqual(confusionCounts(a), [
  [1, 1],
  [1, 1],
]);
const p = pairedOutcome(a, b);
assert.deepEqual([p.both, p.onlyA, p.onlyB, p.neither], [1, 1, 1, 1]);
assert.equal(p.disagreements.length, 2);
assert.equal(
  matchesQueryFilter(a.queries[1], { target: "cat", predicted: "dog" }),
  true,
);
assert.equal(
  matchesQueryFilter(a.queries[0], { target: "cat", predicted: "dog" }),
  false,
);
assert.equal(matchesQueryFilter(a.queries[1], null), true);
const diagnostics = taskDiagnostics([a, b]);
assert.deepEqual(
  diagnostics.classes.map((c) => c.results.map((r) => [r.correct, r.total])),
  [
    [
      [1, 2],
      [1, 2],
    ],
    [
      [1, 2],
      [1, 2],
    ],
  ],
);
assert.deepEqual(
  diagnostics.queries.map((q) => q.correct),
  [1, 1, 2, 0],
);
assert.equal(diagnostics.queries[0].predictions[1].predicted_id, "dog");
assert.deepEqual(taskDiagnostics([]), { classes: [], queries: [] });
assert.deepEqual(
  taskDiagnostics([a]).queries.map((q) => q.correct),
  [1, 0, 1, 0],
);
assert.throws(() => taskDiagnostics([a, a]), /Duplicate/);
const differentSupport = structuredClone(b);
differentSupport.support[0].id = "different-support";
assert.throws(() => taskDiagnostics([a, differentSupport]), /tasks differ/);
const differentClass = structuredClone(b);
differentClass.classes.reverse();
assert.throws(() => taskDiagnostics([a, differentClass]), /tasks differ/);
b.queries[0].id = "another-image";
assert.throws(() => taskDiagnostics([a, b]), /tasks differ/);
assert.throws(() => pairedOutcome(a, b), /tasks differ/);
console.log(
  "PASS confusion counts, class diagnostics, per-image model outcomes, query filters, pairing and task identity",
);

const counts = Array(76).fill(0);
counts[0] = 30;
counts[60] = 540;
counts[75] = 30;
const distribution = distributionSummary(counts);
assert.equal(
  distribution.bins.reduce((sum, b) => sum + b.count, 0),
  600,
);
assert.equal(distribution.bins[0].count, 30);
assert.equal(distribution.bins[8].count, 540);
assert.equal(distribution.bins[9].count, 30);
assert.equal(distribution.minimum, 0);
assert.equal(distribution.maximum, 1);
assert.equal(distribution.median, 0.8);
assert.ok(Math.abs(distribution.p05 - 0.76) < 1e-12);
assert.ok(Math.abs(distribution.p95 - 0.81) < 1e-12);
const perfect = Array(76).fill(0);
perfect[75] = 600;
assert.equal(distributionSummary(perfect).bins[9].count, 600);
assert.equal(distributionSummary(perfect).median, 1);
assert.throws(() => distributionSummary(counts.slice(1)), /Invalid/);
const invalidCounts = [...counts];
invalidCounts[0] = 29;
assert.throws(() => distributionSummary(invalidCounts), /Invalid/);
console.log(
  "PASS empirical task histogram endpoints, counts, linear quantiles and corrupt inputs",
);
