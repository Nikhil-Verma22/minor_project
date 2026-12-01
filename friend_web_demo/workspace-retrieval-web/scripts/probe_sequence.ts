/**
 * Quick probe: what does REACT++ actually output on the desk sequence?
 * Usage: npx tsx scripts/probe_sequence.ts
 */
import path from 'path';
import { loadImage, simulateRecapture } from './lib/nodeImage';
import { NodeReactpp } from './lib/nodeSgg';
import { DESK_SEQUENCE } from './sequence';

async function main() {
  const sgg = new NodeReactpp();
  await sgg.init();
  for (const step of DESK_SEQUENCE) {
    const img = loadImage(path.resolve('docs/demo_assets', step.file));
    for (const variant of ['orig', 'recap'] as const) {
      const input = variant === 'orig' ? img : simulateRecapture(img, 7);
      const res = await sgg.infer(input);
      const objs = res.objects.map((o) => `${o.modelLabel}:${o.confidence.toFixed(2)}`).join(', ');
      const label = (id: string) => res.objects.find((o) => o.detectionId === id)?.modelLabel ?? id;
      const rels = res.relationships
        .filter((r) => r.canonicalPredicate)
        .map((r) => `${label(r.subjectDetectionId)}-${r.canonicalPredicate}->${label(r.objectDetectionId)}(${r.confidence.toFixed(2)})`);
      console.log(`\n[${step.id} ${variant}] ${res.timings.inferenceMs}ms  ${res.objects.length} objs, ${res.relationships.length} rels (${rels.length} canonical)`);
      console.log('  objects:', objs);
      console.log('  canonical:', rels.join(' | '));
    }
  }
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});
