// Exercise the shipped worker code and snippet substitutions without a browser.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const root = path.join(__dirname, "../book");
const read = (file) => fs.readFileSync(path.join(root, file), "utf8");
const payload = (file) => {
  const source = read(file);
  return JSON.parse(
    source.slice(source.indexOf(" = ") + 3, source.lastIndexOf(";")),
  );
};
vm.runInThisContext(read("theme/lab-engine.js"));
vm.runInThisContext(guideEngine[0]);
wasm_bindgen.initSync({ module: Buffer.from(guideEngine[1], "base64") });
vm.runInThisContext(read("theme/lab.js"));

function compare(a, b, label) {
  if (Array.isArray(a)) {
    assert.equal(a.length, b.length, label);
    a.forEach((v, i) => compare(v, b[i], label));
  } else if (a === null || b === null) assert.equal(a, b, label);
  else
    assert(
      Math.abs(a - b) <= 1e-6 + 1e-5 * Math.abs(b),
      label + " " + a + " vs " + b,
    );
}
const programs = [];
let chapters = 0,
  examples = 0,
  checked = 0;
for (const name of fs
  .readdirSync(path.join(root, "data"))
  .filter((f) => /^[a-z0-9_]+\.js$/.test(f))) {
  const { labs, recipes, inputs, series } = payload("data/" + name);
  if (!labs) continue;
  chapters++;
  const alternate = new Map();
  for (const base of recipes) {
    const spec = labs[base.label];
    if (!spec) continue;
    examples++;
    for (const dataset of [base.data, ...base.choices]) {
      let row = base,
        values = series[dataset];
      if (dataset !== base.data) {
        if (!alternate.has(dataset))
          alternate.set(
            dataset,
            payload("data/" + name.slice(0, -3) + "-" + dataset + ".js"),
          );
        const source = alternate.get(dataset);
        row = source.recipes.find((r) => r.label === base.label);
        values = source.values;
      }
      const input = inputs[dataset],
        fields = labFields(spec, input, row);
      const state = Object.fromEntries(fields.map((f) => [f.key, f.default]));
      const label = spec.key + " " + dataset;
      assert.equal(labInvalid(spec.key, state, values), undefined, label);
      const req = labRequest(spec, input, row, fields, state);
      assert.equal(req.code.length, 4);
      if (process.argv[2]) programs.push([spec.key, dataset, req.code]);
      for (const code of req.code) assert(!/\$\w|undefined|use gannet::(?:\w+::)*\*;/.test(code), label);
      const result = JSON.parse(
        wasm_bindgen.run(req.key, req.dataset, req.args),
      );
      const rendered = labFinish(spec, row, values, state, result);
      assert(!rendered.error, label + " " + rendered.error);
      if (row.clusters)
        compare(rendered.clusters.labels, row.clusters.labels, label);
      if (row.score != null) compare(rendered.score, row.score, label);
      // The lab charts the highest harmonic. The static example shows the first.
      if (
        row.out &&
        row.label !== "Fourier terms" &&
        row.label !== "Change points"
      )
        compare(rendered.out, row.out, label);
      if (row.label === "Change points")
        compare(rendered.changes, row.out, label);
      if (rendered.lower) {
        assert.equal(rendered.lower.length, rendered.out.length);
        assert(
          rendered.lower.every((a, i) => a <= rendered.upper[i]),
          label,
        );
      }
      if (dataset === base.data) {
        for (const f of fields.filter((f) => !f.fixed)) {
          for (const opt of f.options.filter((v) => v !== f.default)) {
            const params = { ...state, [f.key]: opt };
            if (labInvalid(req.key, params, values)) continue;
            const alt = labRequest(spec, input, row, fields, params);
            alt.code.forEach((c, i) => {
              assert(!/\$\w|undefined|use gannet::(?:\w+::)*\*;/.test(c), label);
              if (!f.visible)
                assert.notEqual(c, req.code[i], label + " " + f.key);
            });
          }
        }
      }
      checked++;
    }
  }
}
const y = Array(144).fill(1);
for (const [key, p, why] of [
  ["stl/MSTL trend", { short: 12, long: 12 }, /distinct/],
  ["stl/Trend", { season: 5 }, /odd/],
  ["seasonal_decompose/Seasonal", { period: 365 }, /cycles/],
  ["holt_winters/Seasonal", { period: 12, mode: "Multiplicative" }, /positive/],
  ["descriptive/Rolling var", { window: 2, ddof: 2 }, /divisor/],
  ["spectral/Welch", { overlap: 64, segment: 64 }, /advance/],
  [
    "cross_validation/Sliding window split",
    { initial: 120, steps: 24, gap: 2 },
    /fold/,
  ],
  ["clustering/kmeans", { size: 48, count: 4 }, /clusters/],
  ["regression/Fourier terms", { period: 4, harmonics: 3 }, /harmonics/],
  [
    "arima/Seasonal ARIMA",
    { orderd: 1, orderD: 2, period: 96, orderp: 0, orderq: 1 },
    /Differencing/,
  ],
])
  assert.match(labInvalid(key, p, [0, ...y.slice(1)]), why);
assert.equal(chapters, 21);
assert.equal(examples, 131);
console.log(
  "Verified",
  checked,
  "dataset selections across",
  examples,
  "interactive examples in",
  chapters,
  "chapters.",
);

if (process.argv[2]) fs.writeFileSync(process.argv[2], JSON.stringify(programs));
