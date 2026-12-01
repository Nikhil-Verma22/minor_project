/**
 * Builds docs/report/figures/churn_chart.svg from docs/results/memory_benchmark_R5.json.
 * Per frame: update mode strip, and edge churn (relations added+removed vs previous frame)
 * for the baseline and for the selective memory.
 * Usage: npx tsx scripts/make_report_chart.ts
 */
import fs from 'fs';
import path from 'path';

const r = JSON.parse(fs.readFileSync(path.resolve('docs/results/memory_benchmark_R5.json'), 'utf8'));
const base: any[] = r.perFrame.baseline;
const mem: any[] = r.perFrame.memory;
const n = base.length;

const W = 700;
const H = 222;
const L = 34;
const R = 10;
const T = 46;
const B = 34;
const plotW = W - L - R;
const plotH = H - T - B;
const maxY = Math.max(...base.map((f) => f.churnEdges), ...mem.map((f) => f.churnEdges), 1);
const yMax = Math.ceil(maxY / 5) * 5;
const slot = plotW / n;
const bw = Math.max(2, slot * 0.36);
const y = (v: number) => T + plotH - (v / yMax) * plotH;

const MODE_COL: Record<string, string> = { full: '#4f7fb8', selective: '#c99a2e', reuse: '#4f9a68' };
const parts: string[] = [];
parts.push(`<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${W} ${H}" font-family="Segoe UI, Arial, sans-serif">`);
parts.push(`<rect width="${W}" height="${H}" fill="#ffffff"/>`);

// Mode strip
parts.push(`<text x="${L - 4}" y="${T - 14}" font-size="9" text-anchor="end" fill="#555">mode</text>`);
mem.forEach((f, i) => {
  parts.push(`<rect x="${(L + i * slot + 0.6).toFixed(1)}" y="${T - 22}" width="${(slot - 1.2).toFixed(1)}" height="9" rx="1.5" fill="${MODE_COL[f.mode]}"/>`);
});

// Grid
for (let v = 0; v <= yMax; v += 5) {
  parts.push(`<line x1="${L}" x2="${W - R}" y1="${y(v).toFixed(1)}" y2="${y(v).toFixed(1)}" stroke="#e5e5e5" stroke-width="0.8"/>`);
  parts.push(`<text x="${L - 5}" y="${(y(v) + 3).toFixed(1)}" font-size="9" text-anchor="end" fill="#666">${v}</text>`);
}

// Event shading
base.forEach((f, i) => {
  if (f.isEvent && i > 0) {
    parts.push(`<rect x="${(L + i * slot).toFixed(1)}" y="${T}" width="${slot.toFixed(1)}" height="${plotH}" fill="#f3efe4"/>`);
  }
});

// Bars
base.forEach((f, i) => {
  const x0 = L + i * slot + slot / 2 - bw - 0.5;
  parts.push(`<rect x="${x0.toFixed(1)}" y="${y(f.churnEdges).toFixed(1)}" width="${bw.toFixed(1)}" height="${(T + plotH - y(f.churnEdges)).toFixed(1)}" fill="#9aa3ad"/>`);
  const m = mem[i];
  const x1 = L + i * slot + slot / 2 + 0.5;
  parts.push(`<rect x="${x1.toFixed(1)}" y="${y(m.churnEdges).toFixed(1)}" width="${bw.toFixed(1)}" height="${(T + plotH - y(m.churnEdges)).toFixed(1)}" fill="#2f8a57"/>`);
});
parts.push(`<line x1="${L}" x2="${W - R}" y1="${T + plotH}" y2="${T + plotH}" stroke="#333" stroke-width="0.8"/>`);

// X labels: state ids at event frames
base.forEach((f, i) => {
  if (f.isEvent) {
    parts.push(`<text x="${(L + i * slot + slot / 2).toFixed(1)}" y="${T + plotH + 12}" font-size="9" text-anchor="middle" fill="#333">${f.state}</text>`);
  }
});
parts.push(`<text x="${L + plotW / 2}" y="${H - 6}" font-size="9" text-anchor="middle" fill="#555">frame (35 observations; shaded = first photo after a real physical change; others = re-captures of the unchanged desk)</text>`);
parts.push(`<text transform="translate(10 ${T + plotH / 2}) rotate(-90)" font-size="9" text-anchor="middle" fill="#555">edge churn</text>`);

// Legend
const lg = [
  ['#9aa3ad', 'Baseline: full SGG every photo'],
  ['#2f8a57', 'Selective memory'],
  [MODE_COL.full, 'full'],
  [MODE_COL.selective, 'selective'],
  [MODE_COL.reuse, 'reuse (model skipped)'],
];
let lx = L + 30;
lg.forEach(([c, t]) => {
  parts.push(`<rect x="${lx}" y="6" width="9" height="9" rx="1.5" fill="${c}"/>`);
  parts.push(`<text x="${lx + 13}" y="14" font-size="9.5" fill="#333">${t}</text>`);
  lx += 18 + t.length * 5.1;
});
parts.push('</svg>');

fs.mkdirSync(path.resolve('docs/report/figures'), { recursive: true });
fs.writeFileSync(path.resolve('docs/report/figures/churn_chart.svg'), parts.join('\n'));
console.log('wrote docs/report/figures/churn_chart.svg');
