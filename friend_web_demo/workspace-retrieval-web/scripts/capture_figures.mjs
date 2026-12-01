/**
 * Captures report figures from the running dev server with a real Chrome:
 * fresh profile -> Play desk demo -> open frame 13 -> 2x screenshots.
 * Usage: (dev server running) node scripts/capture_figures.mjs
 */
import puppeteer from 'puppeteer-core';
import fs from 'fs';
import os from 'os';
import path from 'path';

const CHROME = 'C:/Program Files/Google/Chrome/Application/chrome.exe';
const URL = process.env.APP_URL || 'http://localhost:5173';
const OUT = path.resolve('docs/report/figures');
fs.mkdirSync(OUT, { recursive: true });

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

const browser = await puppeteer.launch({
  executablePath: CHROME,
  headless: 'new',
  userDataDir: fs.mkdtempSync(path.join(os.tmpdir(), 'wr-fig-')),
  args: ['--enable-unsafe-webgpu', '--ignore-gpu-blocklist', '--no-first-run'],
  defaultViewport: { width: 1440, height: 900, deviceScaleFactor: 2 },
});
const page = await browser.newPage();
page.on('dialog', (d) => d.accept());
await page.goto(URL, { waitUntil: 'networkidle2' });

// wait for detector
await page.waitForFunction(() => /Detector ready/.test(document.body.innerText), { timeout: 120000 });
const provider = await page.evaluate(() => (document.body.innerText.match(/REACT\+\+ on (\w+)/) || [])[1] || 'unknown');
console.log('detector ready on', provider);

// play demo
await page.evaluate(() => [...document.querySelectorAll('button')].find((b) => /Play desk demo/.test(b.textContent)).click());
await page.waitForFunction(
  async () => {
    const db = await new Promise((res) => {
      const r = indexedDB.open('workspace_retrieval_db');
      r.onsuccess = () => res(r.result);
    });
    if (!db.objectStoreNames.contains('memoryLedger')) return false;
    const n = await new Promise((res) => {
      const q = db.transaction('memoryLedger').objectStore('memoryLedger').count();
      q.onsuccess = () => res(q.result);
    });
    return n >= 21;
  },
  { timeout: 600000, polling: 2000 }
);
await sleep(1500);
console.log('demo finished');

// layout: hide chat, open Memory tab, select frame 13
await page.evaluate(() => {
  document.querySelector('[aria-label="Toggle Chat assistant"]').click();
  document.getElementById('inspector-tab-memory').click();
});
await sleep(400);
await page.evaluate(() => {
  const cell = [...document.querySelectorAll('.mem-strip-cell')].find((c) => c.textContent.startsWith('F13'));
  cell.click();
});
await sleep(800);
await page.evaluate(() => document.querySelector('.mem-strip-cell.is-active')?.scrollIntoView({ inline: 'center', block: 'nearest' }));
await sleep(300);

await page.screenshot({ path: path.join(OUT, 'ui_full_window_2x.png') });
const viewer = await page.$('.viewer');
const side = await page.$('.side');
if (viewer) await viewer.screenshot({ path: path.join(OUT, 'ui_viewer_frame13.png') });
if (side) await side.screenshot({ path: path.join(OUT, 'ui_memory_panel.png') });
// combined crop: viewer + side
const box = await page.evaluate(() => {
  const a = document.querySelector('.viewer').getBoundingClientRect();
  const b = document.querySelector('.side').getBoundingClientRect();
  return { x: a.left, y: Math.min(a.top, b.top), width: b.right - a.left, height: Math.max(a.bottom, b.bottom) - Math.min(a.top, b.top) };
});
await page.screenshot({ path: path.join(OUT, 'ui_selective_frame13_2x.png'), clip: box });
// Relations and Objects tabs on the same frame (memory tags: mem / new / held / updated)
for (const [tab, file] of [['inspector-tab-relations', 'ui_relations_tab.png'], ['inspector-tab-objects', 'ui_objects_tab.png']]) {
  await page.evaluate((id) => document.getElementById(id).click(), tab);
  await sleep(500);
  const el = await page.$('.inspector');
  if (el) await el.screenshot({ path: path.join(OUT, file) });
}
// Baseline view of the same frame for comparison is not possible without re-running; capture the decision strip instead
await page.evaluate(() => document.getElementById('inspector-tab-memory').click());
await sleep(400);
const strip = await page.$('.mem-strip');
if (strip) await strip.screenshot({ path: path.join(OUT, 'ui_decision_strip.png') });
const tl = await page.$('.mem-timeline');
if (tl) await tl.screenshot({ path: path.join(OUT, 'ui_relation_timeline.png') });
const card = await page.evaluate(() => document.querySelector('.mem-card')?.innerText || '');
console.log('decision card:\n' + card);
fs.writeFileSync(path.join(OUT, 'capture_info.json'), JSON.stringify({ provider, card, capturedAt: new Date().toISOString() }, null, 2));
await browser.close();
