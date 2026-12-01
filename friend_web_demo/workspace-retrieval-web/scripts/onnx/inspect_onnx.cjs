/**
 * Dumps the structure of the REACT++ ONNX graph so the detector / relation-head
 * boundary can be located. Usage: node scripts/onnx/inspect_onnx.cjs [model.onnx]
 * Writes docs/results/onnx_graph_dump.txt (one line per node, in topological order).
 */
const fs = require('fs');
const path = require('path');
const { onnx } = require(path.resolve('node_modules/onnxruntime-web/lib/onnxjs/ort-schema/protobuf/onnx.js'));

const modelPath = process.argv[2] || 'public/models/react_pp_yolo12n.onnx';
const model = onnx.ModelProto.decode(fs.readFileSync(modelPath));
const g = model.graph;

const shapeOf = (vi) => {
  const t = vi.type && vi.type.tensorType;
  if (!t || !t.shape) return '?';
  return '[' + t.shape.dim.map((d) => (d.dimParam ? d.dimParam : String(d.dimValue))).join(',') + ']';
};

const init = new Set(g.initializer.map((t) => t.name));
const lines = [];
lines.push(`ir=${model.irVersion} opset=${model.opsetImport.map((o) => `${o.domain || 'ai.onnx'}:${o.version}`).join(',')} producer=${model.producerName} ${model.producerVersion}`);
lines.push(`inputs: ${g.input.filter((i) => !init.has(i.name)).map((i) => `${i.name}${shapeOf(i)}`).join(', ')}`);
lines.push(`outputs: ${g.output.map((o) => `${o.name}${shapeOf(o)}`).join(', ')}`);
lines.push(`nodes=${g.node.length} initializers=${g.initializer.length} metadata=${model.metadataProps.map((m) => m.key).join(',')}`);

const hist = {};
for (const n of g.node) hist[n.opType] = (hist[n.opType] || 0) + 1;
lines.push('ops: ' + Object.entries(hist).sort((a, b) => b[1] - a[1]).map(([k, v]) => `${k}:${v}`).join(' '));
lines.push('');

g.node.forEach((n, i) => {
  const ins = n.input.map((x) => (init.has(x) ? `#${x}` : x)).join(', ');
  const sub = n.attribute.some((a) => a.g || (a.graphs && a.graphs.length)) ? ' [SUBGRAPH]' : '';
  lines.push(`${String(i).padStart(4)} ${n.opType.padEnd(18)} ${n.name}  (${ins}) -> (${n.output.join(', ')})${sub}`);
});

fs.mkdirSync('docs/results', { recursive: true });
fs.writeFileSync('docs/results/onnx_graph_dump.txt', lines.join('\n'));
console.log(lines.slice(0, 6).join('\n'));
