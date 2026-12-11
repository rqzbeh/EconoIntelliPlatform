// Fail closed if a nominally successful test selection lacks any release case.
// A skipped, xfailed, or errored case never provides coverage.
import assert from 'node:assert/strict';
import { mkdtempSync, readFileSync, rmSync, existsSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { tmpdir } from 'node:os';
import { fileURLToPath } from 'node:url';
import { spawnSync } from 'node:child_process';

const scope = process.argv[2];
const config = {
  models: {
    mark: 'release_model', success: 'MODELS_RELEASE',
    modules: ['release_cross_section.py', 'release_time_series.py', 'release_r_special.py', 'release_pmg.py'],
  },
  diagnostics: { mark: 'release_diagnostic', success: 'DIAGNOSTICS', modules: ['release_diagnostics.py'] },
  hosted: { mark: 'release_hosted', success: 'HOSTED_REFERENCE', modules: ['release_hosted.py'] },
};
assert.ok(Object.hasOwn(config, scope), 'Choose one of models, diagnostics, hosted');
const here = dirname(fileURLToPath(import.meta.url));
const root = resolve(here, '..', '..');
const reference = readFileSync(join(root, '.scratch/econointelliplatform/spec-verification.md'), 'utf8');
function required(scope) {
  const pattern = {
    models: /^\| (V\d{2}) \|/gm,
    diagnostics: /^\| ((?:D-\d{2}[ab]?)|(?:G-(?:INT|COIN|SEL|VOL|PAN|POST|CNV))) \|/gm,
    hosted: /^\| (H-\d{2}) \|/gm,
  }[scope];
  const ids = [...new Set([...reference.matchAll(pattern)].map(row => row[1]))];
  if (scope === 'models') return ids.flatMap(id => [`${id}-positive`, `${id}-adverse`]);
  if (scope === 'diagnostics') {
    // Include all named decision rows, not just the stable diagnostic registry.
    const decisions = [...reference.matchAll(/^\| (G-[A-Z][A-Z-]+) \|/gm)].map(row => row[1]);
    return [...new Set([...ids, ...decisions])];
  }
  return ids;
}
function coverage(xml, needed) {
  const cases = [...xml.matchAll(/<testcase\b([^>]*?)(?:\/>|>([\s\S]*?)<\/testcase>)/g)];
  const passed = new Set();
  for (const [, attributes, body] of cases) {
    const name = /\bname="([^"]+)"/.exec(attributes)?.[1];
    if (!name || /<(?:skipped|failure|error)\b/.test(body ?? '')) continue;
    for (const id of needed) if (name.endsWith(`[${id}]`)) passed.add(id);
  }
  return needed.filter(id => !passed.has(id));
}
const requested = required(scope);
assert.ok(requested.length >= { models: 64, diagnostics: 23, hosted: 12 }[scope], 'Spec coverage unexpectedly shrank');
const control = ['V01-positive', 'V01-adverse'];
assert.deepEqual(coverage('<testcase name="fit[V01-positive]"/><testcase name="reject[V01-adverse]"><skipped/></testcase>', control), ['V01-adverse']);
assert.deepEqual(coverage('<testcase name="fit[V01-positive]"><system-out>ok</system-out></testcase><testcase name="reject[V01-adverse]"/>', control), []);
const fallback = join(root, '.local', 'econo-probe', process.platform === 'win32' ? 'Scripts/python.exe' : 'bin/python');
const python = process.env.ECONO_PYTHON || (existsSync(fallback) ? fallback : 'python');
const temp = mkdtempSync(join(tmpdir(), 'econo-verification-'));
try {
  const xmlPath = join(temp, 'reports.xml');
  const modules = config[scope].modules.map(filename => join(here, filename));
  const ran = spawnSync(python, ['-m', 'pytest', '-q', '-m', config[scope].mark, '--junitxml', xmlPath, ...modules], {
    cwd: join(root, 'econointelli'), stdio: 'inherit', env: { ...process.env, PYTHONHASHSEED: '0' },
  });
  assert.ifError(ran.error);
  assert.ok(existsSync(xmlPath), 'No executed testcase report generated');
  const missing = coverage(readFileSync(xmlPath, 'utf8'), requested);
  assert.equal(missing.length, 0, `Missing passing ${scope} release cases: ${missing.join(', ')}`);
  assert.equal(ran.status, 0, 'Acceptance test process did not succeed');
  console.log(`ECONO_${config[scope].success}_VERIFIED`);
} finally {
  // The target is this check's newly created, resolved temporary directory.
  assert.ok(temp.startsWith(join(tmpdir(), 'econo-verification-')));
  rmSync(temp, { recursive: true, force: true });
}
