// Radar v7 entrypoint: read the sealed snapshot, build the board, and write
// everything the gate reads — board.json, data.js, dashboard/, screenshots/
// and dossier.json. Standard library only; no network at runtime.
import { copyFileSync, existsSync, mkdirSync, readFileSync, readdirSync, statSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { buildModel } from './lib/model.ts';
import { buildDossier } from './lib/dossier.ts';

const root = fileURLToPath(new URL('.', import.meta.url));
function option(name: string, fallback: string): string {
  const at = process.argv.indexOf('--' + name);
  return at >= 0 ? process.argv[at + 1] || fallback : fallback;
}
const inputPath = option('input', '/input/snapshot.json');
const outputDir = option('output', process.env.MAKEFUN_OUTPUT_DIR || '/output');

const snapshot = JSON.parse(readFileSync(inputPath, 'utf8'));
const { board, live, metadata } = buildModel(snapshot);
const onBoard = new Set(board.map((r: { slug: string }) => r.slug));
for (const slug of snapshot.watchlist) {
  if (!onBoard.has(slug)) throw new Error('watchlist coverage failure: ' + slug);
}
mkdirSync(outputDir, { recursive: true });
writeFileSync(join(outputDir, 'board.json'), JSON.stringify({ rows: board }) + '\n');
writeFileSync(
  join(outputDir, 'data.js'),
  'window.RADAR=' + JSON.stringify({ rows: board, live, metadata, watchlist_count: snapshot.watchlist.length }) + ';'
);
for (const dir of ['dashboard', 'screenshots']) {
  const from = join(root, dir);
  const to = join(outputDir, dir);
  if (!existsSync(from)) throw new Error('missing ' + dir + '/');
  mkdirSync(to, { recursive: true });
  for (const name of readdirSync(from)) {
    const full = join(from, name);
    if (statSync(full).isFile()) copyFileSync(full, join(to, name));
  }
}
writeFileSync(
  join(outputDir, 'dossier.json'),
  buildDossier(outputDir, {
    text_max_bytes: 65536,
    screenshots: { max: 4, max_bytes: 524288 },
    dashboard: { max_files: 400, max_bytes: 4194304 },
  })
);
const pct = (x: number) => (x * 100).toFixed(1) + '%';
console.log(`token radar v7: ${board.length} rows; ${metadata.live_count} live comps; fit ${metadata.fit_method}; subset ${metadata.ablation_selection.chosen_subset}`);
console.log(`  fit duel: ${metadata.fit_duel.rows.map((r: { method: string; threshold: number; walk_forward: number }) => `${r.method}-${r.threshold} ${pct(r.walk_forward)}`).join(' | ')}`);
console.log(`  walk-forward ${pct(metadata.walk_forward_oos_error)}; LOO ${pct(metadata.loo_oos_error)}; holdout ${pct(metadata.oos_error)}`);
console.log(`  flat baseline wf ${pct(metadata.baseline_comparison.tests[0].flat)} / loo ${pct(metadata.baseline_comparison.tests[1].flat)} / hold ${pct(metadata.baseline_comparison.tests[2].flat)}; curve wins ${metadata.baseline_comparison.curve_wins_count}/3`);
console.log(`  guard applied: ${metadata.ablation_selection.guard_applied}; penalty ${metadata.ablation_selection.guard_penalty_points} pts`);
const top = board[0];
console.log(`  top 1: ${top.name} (${top.slug}) implied $${top.implied_value_usd.toLocaleString()} · expected $${top.expected_value_usd.toLocaleString()} · farm ${top.verdict} on ${top.farm_chain}`);
