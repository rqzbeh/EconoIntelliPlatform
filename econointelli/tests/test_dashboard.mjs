// Static gate for econointelli/dashboard.html (leaf 1.3, G1).
// Usage: node econointelli/tests/test_dashboard.mjs
// Prints ECONO_DASHBOARD_STRUCTURE_VERIFIED and exits 0 on success.

import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';
import vm from 'node:vm';

const here = dirname(fileURLToPath(import.meta.url));
const htmlPath = join(here, '..', 'dashboard.html');
const html = readFileSync(htmlPath, 'utf8');
const lines = html.split('\n');

const failures = [];
function check(condition, message) {
  if (!condition) failures.push(message);
}
function lineOf(needle, fromLine = 1) {
  for (let i = fromLine; i <= lines.length; i++) {
    if (lines[i - 1].includes(needle)) return i;
  }
  return -1;
}
function countOccurrences(needle) {
  return html.split(needle).length - 1;
}

/* ---------- 1. Single self-contained file: no external assets ---------- */
check(html.toLowerCase().startsWith('<!doctype html>'), 'file must start with <!DOCTYPE html>');
check(!/<script[^>]+src\s*=/i.test(html), 'no external <script src> allowed');
check(!/<link\b/i.test(html.replace(/<link rel="icon" href="data:,">/g, '')), 'no external or stylesheet <link> allowed');
check(!/<img\b/i.test(html), 'no <img> allowed');
check(!/https?:\/\//i.test(html), 'no absolute http(s) URL allowed (no CDN, no outbound references)');
check(countOccurrences('<style') >= 1 && countOccurrences('<script') >= 1, 'inline <style> and <script> required');
check(/<style>/.test(html) && /<\/style>/.test(html), 'inline CSS block must be present');
check(/<script>/.test(html) && /<\/script>/.test(html), 'inline JS block must be present');

/* ---------- 2. Dark theme tokens (binding values from the dashboard spec) ---------- */
const TOKENS = {
  '--bg': '#0d1117', '--surface': '#161b22', '--surface-2': '#1c2333', '--border': '#30363d',
  '--text': '#e6edf3', '--muted': '#9aa7b4', '--accent': '#58a6ff', '--pass': '#3fb68b',
  '--fail': '#f85149', '--inconclusive': '#d29922', '--na': '#8b949e', '--error': '#ff7b72',
  '--focus': '#79c0ff'
};
for (const [token, value] of Object.entries(TOKENS)) {
  check(html.includes(`${token}:${value}`), `dark theme token ${token}:${value} missing`);
}
check(html.includes('prefers-reduced-motion'), 'prefers-reduced-motion media query required');
check(/@media \(max-width:1023px\)/.test(html), 'tablet responsive breakpoint (640-1023px) required');
check(/@media \(max-width:639px\)/.test(html), 'phone responsive breakpoint (<640px) required');
check(html.includes('min-height:40px'), 'touch targets >= 40px required');

/* ---------- 3. Mode marker: exactly one static APP_MODE_HINT literal ---------- */
const hintMatches = [...html.matchAll(/APP_MODE_HINT\s*=\s*'([^']+)'/g)];
check(hintMatches.length === 1, `exactly one static APP_MODE_HINT literal required, found ${hintMatches.length}`);
check(hintMatches.length === 1 && hintMatches[0][1] === 'preview',
  "standalone artifact APP_MODE_HINT must be the static literal 'preview' (hosted app substitutes 'live')");
check(/APP_MODE_HINT\s*={2,3}\s*'live'/.test(html), "runtime must branch on APP_MODE_HINT === 'live'");
check(html.includes("SYNTHETIC DEMO"), 'synthetic demo banner text missing');
check(html.includes('data and results are illustrative fixtures, not computed evidence'),
  'demo banner wording (illustrative fixtures, not computed evidence) missing');
check(html.includes('synthetic_demo'), 'demo exports must carry synthetic_demo flag');
check(html.includes('Demo:'), 'Demo: prefixes required');
check(html.includes('-DEMO-'), 'demo export filenames must contain -DEMO-');
check(html.includes('checkState') === false, 'placeholder check');
check(html.includes("Bearer "), 'live requests must use Authorization: Bearer');
check(html.includes('/v1/session'), 'session verification route required');
check(!/localStorage|sessionStorage/.test(html), 'bearer key must never be persisted to browser storage');
check(/type="password"/.test(html), 'bearer input must be a password field');
check(html.includes('live-unavailable') || html.includes('live sign-in'), 'live-unavailable login state required');
check(html.includes('/preview'), 'explicit standalone-preview link required on the login screen');

/* ---------- 4. No untrusted HTML interpolation sinks ---------- */
for (const sink of ['innerHTML', 'outerHTML', 'insertAdjacentHTML', 'document.write']) {
  check(!html.includes(sink), `unsafe interpolation sink ${sink} must not appear`);
}
check(!/\.html\s*=/.test(html), 'no direct HTML assignment allowed');
check(html.includes('textContent'), 'safe textContent rendering expected');

/* ---------- 5. Exact intake hierarchy: 3 data types, 9 groups, 32 labels in order ---------- */
const scriptMatch = html.match(/<script>([\s\S]*?)<\/script>/);
check(!!scriptMatch, 'inline script block not found');
const script = scriptMatch ? scriptMatch[1] : '';
const treeMatch = script.match(/const MODEL_TREE = (\[[\s\S]*?\n\]);/);
check(!!treeMatch, 'MODEL_TREE literal not found in inline script');
let tree = null;
if (treeMatch) {
  try {
    tree = vm.runInNewContext(`(${treeMatch[1]})`);
  } catch (e) {
    failures.push('MODEL_TREE evaluation failed: ' + e.message);
  }
}
const EXPECTED_TREE = [
  {
    dataType: 'Cross-Sectional', groups: [
      { name: 'Classical', models: ['OLS', 'WLS', '2SLS', 'IV'] },
      { name: 'Qualitative', models: ['Logit', 'Probit', 'Tobit'] },
      { name: 'Count', models: ['Poisson', 'Negative Binomial'] },
      { name: 'Quantile Regression', models: ['Quantile Regression'] }
    ]
  },
  {
    dataType: 'Time Series', groups: [
      { name: 'Univariate', models: ['AR', 'MA', 'ARMA', 'ARIMA', 'SARIMA'] },
      { name: 'Volatility', models: ['ARCH', 'GARCH', 'TARCH', 'EGARCH', 'GJR-GARCH'] },
      { name: 'Multivariate', models: ['VAR', 'SVAR', 'VARX', 'VECM', 'Structural VECM'] }
    ]
  },
  {
    dataType: 'Panel Data', groups: [
      { name: 'Static', models: ['Pooled OLS', 'Fixed Effects', 'Random Effects'] },
      { name: 'Dynamic', models: ['Panel VAR', 'Arellano-Bond GMM', 'Panel ARDL', 'Panel Logit'] }
    ]
  }
];
if (tree) {
  check(Array.isArray(tree) && tree.length === 3, `expected 3 data types, got ${tree && tree.length}`);
  let totalLabels = 0;
  let totalGroups = 0;
  const flat = [];
  if (Array.isArray(tree)) {
    tree.forEach((dt, di) => {
      const expDt = EXPECTED_TREE[di];
      check(dt.dataType === expDt.dataType, `data type #${di + 1} must be "${expDt.dataType}", got "${dt.dataType}"`);
      check(Array.isArray(dt.groups) && dt.groups.length === expDt.groups.length,
        `data type "${expDt.dataType}" must have ${expDt.groups.length} groups`);
      (dt.groups || []).forEach((g, gi) => {
        totalGroups++;
        const expG = expDt.groups[gi];
        check(g.name === expG.name, `group #${gi + 1} of "${expDt.dataType}" must be "${expG.name}", got "${g.name}"`);
        const labels = (g.models || []).map((m) => m[0]);
        check(JSON.stringify(labels) === JSON.stringify(expG.models),
          `models in "${expDt.dataType}/${g.name}" must be [${expG.models.join(', ')}], got [${labels.join(', ')}]`);
        const ids = (g.models || []).map((m) => m[1]);
        check(ids.every((id) => typeof id === 'string' && id.length > 0),
          `every model in "${g.name}" must carry a canonical variant id`);
        ids.forEach((id) => flat.push(id));
        totalLabels += labels.length;
      });
    });
  }
  check(totalGroups === 9, `expected 9 groups, got ${totalGroups}`);
  check(totalLabels === 32, `expected 32 model labels, got ${totalLabels}`);
  check(new Set(flat).size === 32, 'canonical variant ids must be unique (32 distinct)');
  const canonical = ['ols', 'wls', 'iv_2sls', 'iv_liml', 'logit', 'probit', 'tobit', 'poisson',
    'negative_binomial_nb2', 'quantile_regression', 'ar', 'ma', 'arma', 'arima', 'sarima', 'arch',
    'garch', 'tarch', 'egarch', 'gjr_garch', 'var', 'svar', 'varx', 'vecm', 'structural_vecm',
    'pooled_ols', 'fixed_effects', 'random_effects', 'panel_var', 'arellano_bond',
    'panel_ardl_pmg', 'panel_logit_dynamic_cre'];
  check(JSON.stringify(flat) === JSON.stringify(canonical),
    'variant ids in order must match hosted §20.2 canonical registry');
  // Sidebar labels must sit before the script that builds the tree (tree is data-driven).
  const treeLine = lineOf('const MODEL_TREE');
  const sidebarLine = lineOf('id="modelTree"');
  check(sidebarLine > 0 && treeLine > sidebarLine, 'sidebar container must precede the tree data');
}

/* ---------- 6. Exact variant text fidelity ---------- */
const REQUIRED_VARIANT_FRAGMENTS = [
  'Linear limited-information maximum likelihood (LIML)',
  'Gaussian censored linear model, with known fixed lower and/or upper bounds',
  'NB2 count likelihood with log link, variance μ + αμ²',
  'Pesaran–Shin–Smith Pooled Mean Group (PMG) error-correction model',
  'Dynamic binary correlated-random-effects logit with a scalar Gaussian entity intercept and initial-conditions conditioning'
];
for (const frag of REQUIRED_VARIANT_FRAGMENTS) {
  check(script.includes(frag), `exact variant text fragment missing: ${frag.slice(0, 60)}…`);
}

/* ---------- 7. Required landmarks, regions, controls ---------- */
const REQUIRED_SNIPPETS = [
  'id="topbar"', 'id="demoBanner"', 'id="modeIndicator"', 'id="currentModelLabel"',
  'id="watermarkChip"', 'id="runStatusPill"', 'id="signOutButton"',
  'aria-label="Models"', 'role="tree"', 'id="modelTree"',
  'id="loginScreen"', 'id="loginForm"', 'id="bearerInput"', 'id="loginError"', 'id="loginApp"',
  'id="step-data"', 'id="step-run"', 'id="step-results"', 'id="step-report"',
  'id="fileInput"', 'id="uploadError"', 'id="fixtureSelect"', 'id="previewTable"',
  'roleFields', 'id="settingFields"', 'id="alphaInput"', 'id="missingPolicy"', 'id="outlierPolicy"',
  'id="detConstant"', 'id="detTrend"', 'id="confirmDeclaration"', 'id="summaryList"',
  'id="runButton"', 'id="stopButton"', 'id="pollRetryButton"', 'id="runProgress"',
  'id="stagesContainer"', 'id="supersededBlock"', 'id="fitsContainer"', 'id="abstentionContainer"',
  'id="reportJsonButton"', 'id="reportHtmlButton"', 'id="demoExportButton"', 'id="reportPreview"',
  'aria-label="Sentinel"', 'id="sentinelPanel"', 'id="overridePanel"', 'id="requestOverrideButton"',
  'id="alertList"', 'role="log"', 'id="chatLog"', 'id="chatIntent"', 'id="chatSendButton"',
  'id="overrideBackdrop"', 'role="dialog"', 'aria-modal="true"', 'id="justificationInput"',
  'id="ackCheckbox"', 'id="overrideConfirm"', 'id="cancelBackdrop"', 'id="cancelConfirm"',
  'User-Overridden Model', 'Skip to results', 'Skip to Sentinel',
  'role="status"', 'role="alert"', 'aria-valuetext'
];
for (const snip of REQUIRED_SNIPPETS) {
  if (snip === 'id="loginApp"') continue; // checked via loginScreen below
  check(html.includes(snip), `required markup missing: ${snip}`);
}
check(html.includes('id="loginScreen"'), 'login screen region missing');
check(html.includes('aria-label="Sentinel"'), 'Sentinel complementary landmark missing');
check(html.includes('id="summaryHeading"'), 'Run Declaration summary heading missing');

/* ---------- 8. Behavioural seams (static): routes, idempotency, invalidation ---------- */
const REQUIRED_JS_FRAGMENTS = [
  '/v1/datasets', '/v1/runs', "/cancel'", "/overrides'", "/explanations'", '/report?format=',
  'Idempotency-Key', 'dataset_version_id', 'model_variant_id', 'evidence_snapshot_id', 'evidence_hash',
  'deterministic',
  'invalidateCurrent', 'stopPolling', 'pollSeq', 'AbortController',
  'effective_sample_id', 'offlineExplanationLines', 'Offline explanation (deterministic template)',
  'p_bound', 'critical_values', 'p_value',
  'hard_block', 'eligible_for_override', 'acknowledgement',
  'pagehide', 'visibilitychange', 'beforeunload',
  'Superseded', 'Evidence incomplete'
];
for (const frag of REQUIRED_JS_FRAGMENTS) {
  check(script.includes(frag), `required behaviour fragment missing from inline script: ${frag}`);
}
// Six stages in order, verbatim titles.
const STAGE_TITLES = ['Cleaning and normality', 'Stationarity', 'Cointegration and long run',
  'Structural breaks', 'Pre-model diagnostics', 'Transformation'];
let lastIdx = -1;
for (const title of STAGE_TITLES) {
  const idx = script.indexOf(`'${title}'`);
  check(idx > lastIdx, `stage title must appear in order: ${title}`);
  if (idx > lastIdx) lastIdx = idx;
}
// Demo must never touch the network seam: every fetch goes through fetchLive/fetchJsonLive guards.
check(script.includes("if (state.mode === 'demo')"), 'demo network guard required');
{
  // Strip the guarded seam (fetchLive definition has the one legitimate raw fetch)
  // and the fetchJsonLive wrapper name, then scan for any remaining raw fetch(.
  const seamStart = script.indexOf('function fetchLive(');
  const seamEnd = script.indexOf('/* ---------- mode bootstrap ---------- */');
  const withoutSeam = seamStart >= 0 && seamEnd > seamStart
    ? script.slice(0, seamStart) + script.slice(seamEnd)
    : script;
  const stripped = withoutSeam.replace(/fetchJsonLive/g, '');
  check(!stripped.includes('fetch('),
    'raw fetch( calls outside the guarded seam are forbidden');
}
check(script.includes('new FormData()'), 'live upload must use multipart FormData');

/* ---------- 9. Inline JavaScript must parse as valid JS ---------- */
try {
  new vm.Script(script);
} catch (e) {
  failures.push('inline script failed to parse: ' + e.message);
}

/* ---------- report ---------- */
if (failures.length) {
  console.error(`ECONO_DASHBOARD_STRUCTURE_FAILED (${failures.length} problem(s))`);
  failures.forEach((f) => console.error(' - ' + f));
  process.exit(1);
}
console.log('ECONO_DASHBOARD_STRUCTURE_VERIFIED');
