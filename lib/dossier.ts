// Self-contained dossier builder for the radar entry.
// Produces the makefun/dossier/v1 document the gate recomputes from
// /output: the dashboard source as text (capped at 64 KiB) plus the
// screenshots as base64 images. Standard library only.
//
// The bytes match what the kit's vendor buildDossier writes whenever the
// dashboard source fits the cap whole and carries no backtick runs: same
// "## Dashboard" head, same per-file sections, same canonical JSON key
// order (cover, images, schema, text; images sorted by name). When the
// source would not fit, this builder throws instead of silently cutting —
// a run that cannot produce the gate's dossier must fail loudly.
import { readFileSync, readdirSync, statSync } from 'node:fs';
import { extname, join, relative } from 'node:path';
import { createHash } from 'node:crypto';

type Caps = {
  text_max_bytes: number;
  screenshots: { max: number; max_bytes: number };
  dashboard: { max_files: number; max_bytes: number };
};

function walkFiles(dir: string): string[] {
  const found: string[] = [];
  const visit = (d: string) => {
    for (const name of readdirSync(d).sort()) {
      const full = join(d, name);
      if (statSync(full).isDirectory()) visit(full);
      else if (statSync(full).isFile()) found.push(full);
    }
  };
  visit(dir);
  return found;
}

function fileSection(file: string, root: string): string {
  const name = relative(root, file).replaceAll('\\', '/');
  const source = readFileSync(file, 'utf8');
  const bytes = statSync(file).size;
  const lines = source === '' ? 0 : source.split('\n').length - (source.endsWith('\n') ? 1 : 0);
  const lang = extname(file).slice(1) === 'mjs' ? 'js' : extname(file).slice(1) || 'text';
  return `### ${name}\n\n${bytes} bytes, ${lines} line${lines === 1 ? '' : 's'}\n\n\`\`\`${lang}\n${source}${source.endsWith('\n') ? '' : '\n'}\`\`\`\n`;
}

function shotMime(file: string): string {
  const suffix = extname(file).toLowerCase();
  if (suffix === '.jpg' || suffix === '.jpeg') return 'image/jpeg';
  if (suffix === '.webp') return 'image/webp';
  return 'image/png';
}

export function buildDossier(output: string, caps: Caps): string {
  const dashDir = join(output, 'dashboard');
  const dashFiles = walkFiles(dashDir).sort((a, b) => (a < b ? -1 : a > b ? 1 : 0));
  const kept: string[] = [];
  let dashBytes = 0;
  for (const file of dashFiles) {
    const size = statSync(file).size;
    if (kept.length >= caps.dashboard.max_files || dashBytes + size > caps.dashboard.max_bytes) continue;
    kept.push(file);
    dashBytes += size;
  }
  const listing = kept.map((f) => `- ${relative(dashDir, f).replaceAll('\\', '/')} (${statSync(f).size} bytes)`).join('\n');
  let text = `## Dashboard\n\nFiles: ${kept.length} (${dashBytes} bytes)\n${listing ? `${listing}\n` : ''}\n## Source\n\n`;
  text += kept.map((f) => fileSection(f, dashDir)).join('\n');
  if (Buffer.byteLength(text, 'utf8') > caps.text_max_bytes) {
    throw new Error(`dossier text is ${Buffer.byteLength(text, 'utf8')} bytes, over the ${caps.text_max_bytes} cap: trim the dashboard source`);
  }
  if (/`{3,}/.test(text.replace(/```[a-z]*\n/g, '').replace(/```\n/g, ''))) {
    throw new Error('dossier text carries a backtick run inside a source file: the vendor fence would differ');
  }

  const images: { base64: string; media_type: string; name: string; sha256: string }[] = [];
  for (const file of walkFiles(join(output, 'screenshots'))) {
    if (images.length >= caps.screenshots.max) break;
    const bytes = readFileSync(file);
    if (bytes.length > caps.screenshots.max_bytes) continue;
    images.push({
      base64: bytes.toString('base64'),
      media_type: shotMime(file),
      name: relative(join(output, 'screenshots'), file).replaceAll('\\', '/'),
      sha256: createHash('sha256').update(bytes).digest('hex'),
    });
  }
  if (!images.length) throw new Error('dossier needs at least one screenshot');
  return JSON.stringify({ cover: 0, images, schema: 'makefun/dossier/v1', text });
}
