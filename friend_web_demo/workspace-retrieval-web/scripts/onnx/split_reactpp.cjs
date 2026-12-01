/**
 * Splits the single REACT++ ONNX export into two models:
 *
 *   react_pp_yolo12n_det.onnx : image -> boxes + the 8 tensors the relation head needs
 *                               (incl. `pairs`, the [P,2] list of all ordered object pairs)
 *   react_pp_yolo12n_rel.onnx : those tensors, with `pairs` now a free input -> rels
 *
 * Feeding the relation model a SUBSET of pairs runs the relation head only on
 * those pairs, which makes pair-level selective recomputation actually cheaper.
 *
 * Usage: node scripts/onnx/split_reactpp.cjs
 */
const fs = require('fs');
const path = require('path');
const ort = require('onnxruntime-web');
const { onnx } = require(path.resolve('node_modules/onnxruntime-web/lib/onnxjs/ort-schema/protobuf/onnx.js'));

const SRC = 'public/models/react_pp_yolo12n.onnx';
const OUT_DET = 'public/models/react_pp_yolo12n_det.onnx';
const OUT_REL = 'public/models/react_pp_yolo12n_rel.onnx';
const PAIRS = '/roi_heads/relation/Transpose_output_0';

// friendly names for the boundary tensors
const RENAME = {
  [PAIRS]: 'pairs',
  '/Sub_3_output_0': 'keep_remap',
  '/Gather_8_output_0': 'gather8',
  '/GreaterOrEqual_output_0': 'keep_mask',
  '/roi_heads/relation/predictor/scene_cross_attn/Reshape_1_output_0': 'scene_k',
  '/roi_heads/relation/predictor/scene_cross_attn/Reshape_2_output_0': 'scene_v',
  '/roi_heads/relation/predictor/Add_6_output_0': 'obj_feat_a',
  '/roi_heads/relation/predictor/Add_7_output_0': 'obj_feat_b',
};

const ORT_TO_ONNX = { float32: 1, uint8: 2, int8: 3, int32: 6, int64: 7, bool: 9, float16: 10 };

function load() {
  return onnx.ModelProto.decode(fs.readFileSync(SRC));
}

function partition(g) {
  const consumers = new Map();
  g.node.forEach((n, i) => n.input.forEach((x) => { if (!consumers.has(x)) consumers.set(x, []); consumers.get(x).push(i); }));
  const rel = new Set();
  const stack = [...(consumers.get(PAIRS) || [])];
  while (stack.length) {
    const i = stack.pop();
    if (rel.has(i)) continue;
    rel.add(i);
    for (const o of g.node[i].output) for (const c of consumers.get(o) || []) stack.push(c);
  }
  const detOut = new Set(g.node.filter((_, i) => !rel.has(i)).flatMap((n) => n.output));
  const cut = [];
  for (const i of rel) for (const x of g.node[i].input) if (detOut.has(x) && !cut.includes(x)) cut.push(x);
  return { rel, cut };
}

const vi = (name, elemType, rank) =>
  onnx.ValueInfoProto.create({
    name,
    type: { tensorType: { elemType, shape: { dim: Array.from({ length: rank }, (_, k) => ({ dimParam: `${name}_d${k}` })) } } },
  });

/** Real desk photo as a [1,3,640,640] letterboxed tensor (nearest-neighbour is fine for type probing). */
function sampleTensor() {
  const { PNG } = require('pngjs');
  const png = PNG.sync.read(fs.readFileSync('public/samples/desk/desk_1.png'));
  const r = Math.min(640 / png.width, 640 / png.height);
  const nw = Math.round(png.width * r);
  const nh = Math.round(png.height * r);
  const px = Math.floor((640 - nw) / 2);
  const py = Math.floor((640 - nh) / 2);
  const t = new Float32Array(3 * 640 * 640).fill(114 / 255);
  const P = 640 * 640;
  for (let y = 0; y < nh; y++)
    for (let x = 0; x < nw; x++) {
      const sx = Math.min(png.width - 1, Math.floor(x / r));
      const sy = Math.min(png.height - 1, Math.floor(y / r));
      const i = (sy * png.width + sx) * 4;
      const p = (y + py) * 640 + (x + px);
      t[p] = png.data[i] / 255;
      t[P + p] = png.data[i + 1] / 255;
      t[2 * P + p] = png.data[i + 2] / 255;
    }
  return new ort.Tensor('float32', t, [1, 3, 640, 640]);
}

async function probeTypes(cut) {
  // Expose the cut tensors as outputs of the full model (types unknown yet: let ORT infer), run once.
  const m = load();
  for (const x of cut) m.graph.output.push(onnx.ValueInfoProto.create({ name: x }));
  const buf = onnx.ModelProto.encode(m).finish();
  const s = await ort.InferenceSession.create(buf, { executionProviders: ['wasm'] });
  const out = await s.run({ input: sampleTensor() });
  const types = {};
  for (const x of cut) types[x] = { elemType: ORT_TO_ONNX[out[x].type], rank: out[x].dims.length, dims: out[x].dims };
  return types;
}

async function main() {
  ort.env.wasm.numThreads = 1;
  const base = load();
  const { rel, cut } = partition(base.graph);
  console.log(`cut tensors: ${cut.length}, relation nodes: ${rel.size}`);
  const types = await probeTypes(cut);
  for (const x of cut) console.log(`  ${RENAME[x] || x}: elem=${types[x].elemType} dims=[${types[x].dims}]`);

  // ---------------- detector model ----------------
  const det = load();
  const g = det.graph;
  const keepNodes = g.node.filter((_, i) => !rel.has(i));
  g.node = keepNodes;
  // rename boundary tensors to friendly names inside detector
  const renameIn = (n) => {
    n.input = n.input.map((x) => RENAME[x] || x);
    n.output = n.output.map((x) => RENAME[x] || x);
  };
  g.node.forEach(renameIn);
  const boxesOut = g.output.find((o) => o.name === 'boxes');
  g.output = [boxesOut, ...cut.map((x) => vi(RENAME[x], types[x].elemType, types[x].rank))];
  pruneInitializers(g);
  fs.writeFileSync(OUT_DET, onnx.ModelProto.encode(det).finish());

  // ---------------- relation model ----------------
  const relm = load();
  const rg = relm.graph;
  rg.node = rg.node.filter((_, i) => rel.has(i));
  rg.node.forEach(renameIn);
  rg.input = cut.map((x) => vi(RENAME[x], types[x].elemType, types[x].rank));
  rg.output = rg.output.filter((o) => o.name === 'rels');
  rg.valueInfo = [];
  pruneInitializers(rg);
  fs.writeFileSync(OUT_REL, onnx.ModelProto.encode(relm).finish());

  const kb = (f) => (fs.statSync(f).size / 1e6).toFixed(2) + ' MB';
  console.log(`wrote ${OUT_DET} (${kb(OUT_DET)}), ${OUT_REL} (${kb(OUT_REL)})`);
}

function pruneInitializers(g) {
  const used = new Set(g.node.flatMap((n) => n.input));
  for (const n of g.node) for (const a of n.attribute) if (a.g) a.g.node.forEach((sn) => sn.input.forEach((x) => used.add(x)));
  g.initializer = g.initializer.filter((t) => used.has(t.name));
  const inputNames = new Set(g.input.map((i) => i.name));
  g.input = g.input.filter((i) => used.has(i.name) || !g.initializer.length || inputNames.has(i.name));
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});
