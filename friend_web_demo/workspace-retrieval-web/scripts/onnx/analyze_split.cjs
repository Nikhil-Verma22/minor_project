/**
 * Partitions the REACT++ graph at the pair-index tensor.
 *  relation part = every node downstream of the pair tensor
 *  detector part = everything else
 * Prints the tensors that cross the cut (= inputs the relation model will need).
 */
const fs = require('fs');
const path = require('path');
const { onnx } = require(path.resolve('node_modules/onnxruntime-web/lib/onnxjs/ort-schema/protobuf/onnx.js'));

const PAIRS = '/roi_heads/relation/Transpose_output_0';
const model = onnx.ModelProto.decode(fs.readFileSync('public/models/react_pp_yolo12n.onnx'));
const g = model.graph;
const init = new Set(g.initializer.map((t) => t.name));

const consumers = new Map();
g.node.forEach((n, i) => n.input.forEach((x) => { if (!consumers.has(x)) consumers.set(x, []); consumers.get(x).push(i); }));

// descendants of PAIRS
const rel = new Set();
const stack = [...(consumers.get(PAIRS) || [])];
while (stack.length) {
  const i = stack.pop();
  if (rel.has(i)) continue;
  rel.add(i);
  for (const o of g.node[i].output) for (const c of consumers.get(o) || []) stack.push(c);
}
const det = g.node.map((_, i) => i).filter((i) => !rel.has(i));
const producedByDet = new Set(det.flatMap((i) => g.node[i].output));
const cut = new Set();
for (const i of rel) for (const x of g.node[i].input) if (producedByDet.has(x)) cut.add(x);
if ([...cut].length === 0) throw new Error('no cut');

const outsInRel = g.output.map((o) => `${o.name}: ${[...rel].some((i) => g.node[i].output.includes(o.name)) ? 'relation part' : 'detector part'}`);
console.log(`relation-part nodes: ${rel.size}, detector-part nodes: ${det.length}`);
console.log('graph outputs:', outsInRel.join(' | '));
console.log('relation ops:', Object.entries([...rel].reduce((h, i) => ((h[g.node[i].opType] = (h[g.node[i].opType] || 0) + 1), h), {})).map(([k, v]) => `${k}:${v}`).join(' '));
console.log(`\ncut tensors (${cut.size}):`);
for (const x of cut) {
  const p = g.node.find((n) => n.output.includes(x));
  console.log(`  ${x}   <- ${p.opType} ${p.name}`);
}
fs.writeFileSync('docs/results/onnx_cut_tensors.json', JSON.stringify([...cut], null, 2));
