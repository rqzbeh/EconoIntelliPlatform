# EconoIntelliPlatform — Dashboard specification (leaf 1.3)

Version: 1. Upstream contract: [PLAN.md](../../.unlazy/econointelliplatform-spec/PLAN.md) (shared interface vocabulary, run-bound IDs, snake_case JSON, hosted state publication). This file is the normative dashboard/UI half of tree 1.3. It does not redefine statistical semantics: model variants come from [decision 04](issues/04-model-variants.md), input/sample identity from [decision 03](issues/03-analysis-run-input.md), ordered diagnostics and evidence/inference semantics from [decision 05](issues/05-pipeline-evidence.md), the exact sidebar labels/order from the [requirements intake](intake.md), and shared gate M1 in [leaf-1.3 gate](../../.unlazy/econointelliplatform-spec/gates/leaf-1.3.md). Open HITL inputs 07 (hosted), 08 (override), and 09 (explanation) are used as inputs only; nothing here claims researcher sign-off on them.

Shared HTTP seam (live mode only, defined by the plan; this file consumes it, it does not extend it silently):

```
POST /v1/datasets
POST /v1/runs
GET  /v1/runs/{run_id}
POST /v1/runs/{run_id}/cancel
POST /v1/runs/{run_id}/overrides
POST /v1/runs/{run_id}/explanations
GET  /v1/runs/{run_id}/report
```

The supplementary route and projection decisions are in §9, reconciled with the [hosted interface](spec-hosted.md). The UI never invents state-transition or JSON semantics; it renders the published hosted projection.

## 1. One file, two unambiguous modes

### 1.1 Artifact

One self-contained HTML file: inline CSS and inline JS only, no build step, no external fonts/scripts/images. Dark theme (see §7). The same file must work as an immediate standalone preview (opened from disk, `file://` or a static host) and, served same-origin by the hosted app, as the authenticated live dashboard. No framework, no bundler, no CDN. If the file is later served from a separate path, mode is still decided by the runtime rule in §1.2, never by URL guessing alone.

### 1.2 Mode detection (normative)

- The standalone artifact carries `APP_MODE_HINT=preview`; the hosted module emits the same artifact with that fixed marker set to `live`. A live page asks for its reference bearer key in a password field, verifies the principal with `GET /v1/session`, and keeps a successful key only in page memory. It never writes the key into URLs, files, browser storage, fixtures, logs, or exported reports.
- On load the page determines mode as follows, in this priority order:
  1. If `APP_MODE_HINT === 'live'` **and** a same-origin session probe succeeds (§9, R1), mode is `live`.
  2. If the hint is `live` but no authenticated probe has succeeded, mode is `live-unavailable`: retain the login screen, clear a rejected credential on 401/403, and offer an explicit retry on network errors. Never fall back to synthetic data silently (§1.3).
  3. Otherwise (preview hint, or no hint), mode is `demo`.
- Mode changes require a full page reload. There is no in-page toggle that converts a live run into a demo run or vice versa. Navigating between modes is a fresh document load.

### 1.3 Demo vs live separation (normative)

Demo mode is a **local synthetic demonstration only**:

- A persistent, non-dismissible banner (not closable, not collapsible) across the full width of the viewport: `SYNTHETIC DEMO — data and results are illustrative fixtures, not computed evidence`. It is present in every demo state, including error and empty states.
- Every demo result, table, chart, export, and chat message carries the literal prefix `Demo:` (or `DEMO — synthetic`) adjacent to its heading. Demo exports are `.json`/`.txt` files named `*-DEMO-*` and include `"synthetic_demo": true` at the top level of any JSON payload.
- Demo mode performs **no network calls** to analysis endpoints. It must work with the network disabled. Any attempt to call a live endpoint from demo mode is a defect, not a fallback.
- `live-unavailable` (§1.2) shows a reference bearer login form, and an explicit, separately labeled link to the standalone preview artifact. It never auto-loads fixtures. Signing out clears the credential and run data, then reloads the document.
- Live mode must be visually and textually incapable of being mistaken for demo: no `Demo:` prefixes, no synthetic banner, data shown is the tenant's uploaded data, and run identifiers rendered to the user are the real `run_id`s returned by the server.

Acceptance: opening the file from disk with networking off shows the synthetic banner and a fully navigable demo; opening it served-live without a session shows only the sign-in screen (plus the explicit opt-in demo link), never fixtures presented as results.

## 2. Layout and model tree

### 2.1 Layout regions

Desktop-first, responsive (§7):

- **Top bar:** product name, mode indicator (§1.3), current data type + model label, run status pill, account/session identity (live only), Sign out (live only).
- **Sidebar (left):** model tree (§2.2).
- **Main column:** workspace steps — Data & roles (§3), Run (§4), Results (§5), Report/Export (§5.4). A vertical stepper or stacked sections; exactly one primary workspace visible per step on narrow screens.
- **Sentinel rail (right, collapsible):** Sentinel Decision, alerts, and chat/explanation panel (§6). On narrow screens it becomes a bottom sheet / tab (§7).

Regions are labelled landmarks (`banner`, `navigation`, `main`, `complementary`) with visible headings.

### 2.2 Model tree — exact, by reference to intake

The sidebar reproduces the intake navigation baseline **exactly**: same data-type groups, same group order, same within-group model order, same labels. No model is added, removed, renamed, merged, or reordered in the dashboard. Source of truth: [intake.md § Navigation baseline](intake.md). The binding copy is:

| Data type | Group | Models, in order |
|---|---|---|
| Cross-Sectional | Classical | OLS, WLS, 2SLS, IV |
| Cross-Sectional | Qualitative | Logit, Probit, Tobit |
| Cross-Sectional | Count | Poisson, Negative Binomial |
| Cross-Sectional | Quantile Regression | Quantile Regression |
| Time Series | Univariate | AR, MA, ARMA, ARIMA, SARIMA |
| Time Series | Volatility | ARCH, GARCH, TARCH, EGARCH, GJR-GARCH |
| Time Series | Multivariate | VAR, SVAR, VARX, VECM, Structural VECM |
| Panel Data | Static | Pooled OLS, Fixed Effects, Random Effects |
| Panel Data | Dynamic | Panel VAR, Arellano-Bond GMM, Panel ARDL, Panel Logit |

(32 labels.) Rules:

- Data-type groups are headings, not selectable models. Groups are expandable/collapsible; the active data type auto-expands and its groups default expanded.
- Selecting a model label selects that **catalog label**. The precise required Model Variant behind the label is defined by [decision 04](issues/04-model-variants.md) and is displayed, read-only, in the Run Declaration summary (§3.4) — e.g. `IV — Linear limited-information maximum likelihood (LIML)`, `Panel Logit — Dynamic binary correlated-random-effects logit…`, `Panel ARDL — Pesaran–Shin–Smith PMG…`. The dashboard never implies a different estimator than the variant text (e.g. it must not show `IV` as generic IV/GMM, `Tobit` without its censoring rule, `Panel Logit` as pooled logit). If decision 04's variant text changes, the dashboard copy changes with it — one source of truth.
- Sidebar labels do not imply every parameterization is supported (intake caveat). Parameterization fields (orders, links, quantiles, bounds, restrictions) are collected in §3.3 per the selected variant, not in the sidebar.
- Selection alone never starts a run and never implies admissibility. Admissibility is a server determination shown in §4/§5.

## 3. Data, upload, and confirmed roles

Follows [decision 03](issues/03-analysis-run-input.md). The browser collects and displays; the server validates. The dashboard must not silently repair, infer, or aggregate.

### 3.1 Upload (live: `POST /v1/datasets`; demo: local parse of the same file for preview)

- Accept: UTF-8 CSV with header, unique nonblank names. Blank cell = missing. Extra missing-value codes, nondefault decimal/date formats: explicit confirmation control, off by default, labelled with the exact code/format the researcher typed. Identifiers such as `001` are preserved as text; the preview column type is shown and never guessed into a number on display.
- After upload, show a parse preview: row count, column names, inferred display types (labelled "display only — not a declaration"), missing counts per column, and any malformed/ambiguous-input errors verbatim from the server (live) or the local parser (demo). Malformed headings/duplicates block proceeding; the error is shown inline next to the upload control and in the status region (§7.4), not only in a toast.
- In demo mode the same CSV is parsed locally for preview and role mapping practice; the banner and `Demo:` labels apply, and no dataset is registered anywhere.

### 3.2 Role mapping and calendar (the confirmed Run Declaration inputs)

The researcher explicitly maps every required role; nothing is auto-assigned. Suggestions, if shown at all, are visually marked `suggested — confirm` and are never submitted as declarations. Roles shown depend on data type and selected model, per decisions 03/04, including at minimum:

- Outcome/dependent variable; for IV-class models: endogenous regressors, included exogenous regressors, excluded instruments (three distinct lists — never one merged "regressors" list); Tobit: declared censoring bounds and convention; Poisson/NB: offset/exposure if any; Quantile Regression: quantile in (0,1).
- Time Series: unique period key + declared frequency. Panel: entity key + period key. Duplicate/invalid keys are **rejected** (server error rendered verbatim; demo parser mirrors the rule) — never silently aggregated or deduplicated. Missing periods and unbalanced panels are revealed in the preview (gap list), not filled.
- Deterministic terms (intercept/trend/effects) per the declared specification; significance level with 5% shown as default, editable only to levels the method supports (unsupported level = inline validation error, not coercion).

### 3.3 Model-specific settings

Collected per selected variant (decision 04): e.g. ARIMA/SARIMA orders and seasonal period, SVAR/Structural VECM restrictions and normalization, VECM lagged-differences/deterministic placement, Panel VAR/Arellano-Bond lag windows and instrument roles, PMG lag orders, dynamic Panel Logit initial condition and entity-mean covariates. Fields are required where decision 04 requires a declaration; the form must make a missing declaration a visible blocking error, never a silent default. (Which exact fields are required is decision 04's content; the dashboard's contract is: display the requirement, collect it as an explicit researcher entry, echo it back in §3.4.)

### 3.4 Confirmation summary (Run Declaration preview)

Before any run can start, a read-only summary shows, exactly as it will be submitted: data type, model label + variant text (§2.2), dataset identity (live: `dataset_id` + a human-readable name/version; demo: file name + "local only"), every role mapping, calendar/frequency, deterministic terms, significance level, cleaning/missingness policy, and every model-specific setting. It also states the sample-identity rule in plain language: "Each diagnostic and fit records its own Effective Sample; equal row counts do not mean the same sample." An explicit `Confirm declaration` checkbox/affirmation is required; the Run button (§4) is disabled until it is checked. Any edit to any field invalidates the confirmation and clears downstream results (§4.3).

Cleaning defaults per decision 03: report missingness and flag outliers **without altering them**. Any exclusion (including complete-case), imputation, or winsorization requires an explicit opt-in control naming the approved policy, and its row effects are echoed in the summary and later in results. The dashboard never applies its own cleaning to submitted data.

## 4. Run execution, polling, cancellation

### 4.1 Starting a run

Live: `POST /v1/runs` with the confirmed Run Declaration and immutable `dataset_version_id`. Send an `Idempotency-Key` for every live mutating POST; reuse the key only when retrying the identical confirmed operation. Demo: the run button starts the local synthetic fixture sequence (§1.3); it creates no `run_id` and is labelled as a demo run everywhere.

### 4.2 Polling (live) — cancellable, backoff, leak-free

- Poll `GET /v1/runs/{run_id}` on an interval (starting ~1s, exponential backoff capped ~10s, jitter allowed). Polling is **always cancellable by URL/session teardown**: the poll timer is cleared on page hide/unload, on mode-relevant navigation, on manual Stop (§4.4), and on terminal state. No poll continues after the user leaves the run view or signs out.
- Poll responses are rendered into a single run-status model owned by the page (§4.5). A late response arriving after cancellation/teardown is discarded by run identity + a monotonically increasing local sequence number: it must not resurrect a superseded status, a prior run's results, or partial evidence from another `run_id`. (This is the browser-side counterpart of the no-stale-leak rule in §5.2.)
- Network failure during polling: show "connection lost — retrying" with attempt count and a manual Retry; never mark the run failed locally, and never present the last-known state as current without its "last updated HH:MM:SS" timestamp.
- Terminal states from the server (whatever vocabulary leaf 1.1/1.2 publishes) end polling. The dashboard distinguishes **job lifecycle** (queued/running/cancelling/terminal) from **methodological disposition** (Sentinel Decision, §6.1) in separate UI elements; one never overwrites the other.

### 4.3 Invalidation — no stale results (normative)

Any change to dataset, roles, settings, or model selection after results exist:

1. Immediately clears or quarantines every displayed result, diagnostic table, fit summary, chart, explanation, and export affordance from the previous declaration/run. Quarantined history, if shown, is behind an explicit `Previous declaration (superseded)` disclosure with its old `run_id` and timestamp, visually muted, and never mixed into current-evidence tables (see §5.2).
2. Disables Export and Override until a new current result exists.
3. Requires re-confirmation (§3.4) before a new run can start.

A result is only ever displayed bound to the triple `(run_id, diagnostic_iteration, effective_sample_id)` published by the server. If a poll payload lacks the triple for a result being shown, the dashboard withholds that result and shows "evidence incomplete — refresh" rather than guessing. Equal observation counts never license reusing an old result (decision 03/05).

### 4.4 Cancellation

A prominent `Stop run` button is visible for the whole active run (keyboard reachable, §7). Activating it: asks for confirmation if the run has already produced partial evidence (`POST /v1/runs/{run_id}/cancel`); on confirm, polling switches to observing the cancelling→terminal transition; whatever the server publishes as produced-before-cancel is shown **labelled with its actual lifecycle state** (e.g. "partial — run cancelled by researcher"), never silently upgraded to complete. If cancel is rejected by the server (already terminal), the server's terminal state wins and polling stops. Demo Stop merely halts the fixture clock and labels the partial demo output as stopped-synthetic.

### 4.5 Client run-state model (display only)

The page keeps one state object: `{ mode, datasetId, declarationDraft, confirmedDeclaration, runId, lifecycleState, iteration, evidenceByScope, sentinelDecision, overrideState, watermark }`. It is a projection of server payloads. It is never sent back as authority, never used to compute a statistic, a finding, or a Sentinel disposition, and is discarded entirely on mode change, sign-out, or declaration edit (§4.3). On reload in live mode the dashboard requires authentication again. After authentication it starts in a no-run state with a tenant-scoped reopen menu (§9); there is no resume-by-ID deep link in v1.

## 5. Results: six stages, inference types, states

Renders only what the hosted pipeline publishes ([decision 05](issues/05-pipeline-evidence.md)). The dashboard invents no test, threshold, or verdict.

### 5.1 Ordered six-stage report

Every iteration reports all six stages in order, each present even when empty/not applicable:

| # | Stage | Dashboard rendering per decision 05 |
|---|---|---|
| 1 | Cleaning and normality | Missing counts, IQR/Z flags (descriptive, labelled as screens, with quantile convention and sample SD `ddof=1` echoed), Jarque–Bera where eligible and inferentially valid; reason shown when a screen is not applied. Never implies deletion/imputation happened. |
| 2 | Stationarity | ADF, PP, KPSS records with deterministic specification, effective window, lag/bandwidth rule, sample and fit identity. Tentative I(0)/I(1)/Unclassified shown exactly as published, with the significance level and conventions. Level- vs trend-stationary never merged. |
| 3 | Cointegration and long run | Johansen trace and max-eigenvalue by rank null: statistic + critical value, system deterministic case, `k_ar_diff`/`p` reconciliation echoed. No rank shown where decision 05 forbids it (e.g. none recorded at unknown I(d) levels). |
| 4 | Structural breaks | Zivot–Andrews, Bai–Perron (dates, count selection, inference), Chow (pre-specified date only). A discovered date is never presented as a Chow fixed date. Provisional/stale warnings from the server are rendered verbatim. |
| 5 | Pre-model diagnostics | VIF (design, constant convention), Breusch–Godfrey, White (auxiliary rank), ARCH-LM (on genuinely ordered eligible residuals, lag rule + df), Hausman where applicable (compatibility stated; invalid → limitation text, no directional choice). Each record names its input scope (raw / transformed / design / auxiliary fit / final fit). |
| 6 | Transformation | Pass-through / proposed / applied, with operation, authorization reference, stage, parameters (incl. detrend terms, window), input/output samples and row effects, parent iteration. Log-domain, gap/entity-boundary and sample-loss warnings rendered verbatim. One automatic Stage-6 transition maximum shown as a fact of the run; a further proposal is shown as proposal/abstention requiring a new declaration — the dashboard never chains a second automatic transformation visually. |

Each stage header shows: stage name, iteration number, Effective Sample identity (`effective_sample_id` short form + `n`), and a stage-level summary **only if the server publishes one**.

### 5.2 Evidence record display — three independent axes, inference as tagged values

Every diagnostic record is rendered with all of decision 05's axes, never collapsed into one badge:

- **Applicability:** `applicable` / `not_applicable`
- **Execution:** `not_run` / `completed` / `error`
- **Finding:** `pass` / `fail` / `inconclusive` / `null` (null whenever not applicable, not run, or error — displayed as `—` with the reason, never as pass/fail)

…plus scope, Effective Sample/fit reference, inference kind, and the precise reason string when not run/error. Rules:

- A non-rejection is never rendered as "proof of the null" or as Pass unless the server's finding is `pass` for the named criterion. Critically, for KPSS (stationarity null) the rendered interpretation follows the server's declared null direction; the dashboard does not flip reject/non-reject meaning itself.
- `Execution Error` is visually distinct from `Fail` (icon + text + colour; colour never the only channel, §7.4). A singular/non-estimable preliminary fit renders its dependents as **not run with reason**, never as failed tests.
- A computed-but-invalid reference distribution renders **without** a p-value and with the server's invalidity note; it cannot be styled as evidence.
- Superseded evidence (earlier iteration, changed sample/fit) remains inspectable under a `Superseded` disclosure, badged with its iteration/sample, and is excluded from current-stage summaries and from any "current evidence" table (§4.3). Currency is metadata the dashboard honours, not a judgment it makes: it shows what the payload marks current.
- Inference payloads render by kind as defined by §15 of the hosted interface; the dashboard never fabricates or converts a value:
  - `p_value` (method-qualified; method + level shown; never a bare number without its method);
  - `p_bound` (e.g. KPSS `p ≤ 0.01`, `p ≥ 0.10` — bounds rendered as bounds, endpoints never dropped);
  - `critical_values` (statistic vs critical value, no p-value slot at all — Johansen shape);
  - `none` (no inferential quantity — VIF shape; statistic/descriptive value only, no p-value column).
  An unsupported significance level is shown as the server's blocking reason, never coerced to another α. The 5% default is labelled as default-where-supported.

### 5.3 Fit and abstention display

Candidate/final fit panels show: exact Model Variant text (decision 04), fit identity, Effective Sample, convergence/identification status as published, and comparison tables (AIC/BIC/HQ) **only** among candidates the server marks comparable (same Effective Sample). Incomparable candidates are listed without a ranking and with the reason. When the server abstains (no eligible candidate), the dashboard shows an explicit abstention panel ("No eligible candidate — no fit endorsed") with the server's reasons; it never implies the least-bad candidate was endorsed. Failed convergence = no valid fit panel, shown as such.

### 5.4 Report and export, watermark (normative)

- Report: `GET /v1/runs/{run_id}/report` (live). The report view is generated content; the dashboard renders it inside a frame/region that always carries current watermark state (below).
- Exports offered by the dashboard are exactly the server-published artifacts for the current run (report download; any dataset/evidence exports the server publishes — see R4). The dashboard does not synthesize a results export locally in live mode, and in demo mode exports only synthetic fixtures (§1.3).
- **Watermark:** if the current final fit is user-overridden (or an exported artifact is derived from that overridden fit), the dashboard displays the exact glossary term `User-Overridden Model` as a visible watermark: diagonal or repeated translucent overlay text across every result and report/export preview surface of that run, plus a persistent chip in the top bar, plus the same text burned into every exported artifact the dashboard produces (filename suffix `-USER-OVERRIDDEN`, header line in text exports, and a required server field in JSON — R4, §9). Revocation removes the disputed fit from the current view; it does not unmark that fit in history or previously issued reports. Clearing browser state never strips the mark from a live artifact. An un-overridden run must never display it.

## 6. Sentinel rail: decision, alerts, chat

### 6.1 Sentinel Decision panel

Shows the published `SentinelDecision` (disposition, reasons citing evidence records by their IDs/stages, abstention or hard-block status) verbatim in structure. Distinguishes, in separate labelled rows: (a) methodological disposition (this panel); (b) job lifecycle (§4.2); (c) override state (§6.3). Hard blocks (mathematical prerequisites, non-estimability, failed fit) are rendered as blocks with the server's reason — there is no override affordance on a hard block (§6.3).

### 6.2 Alerts and chat (evidence-only explanation)

- Alerts: every alert is a projection of a published decision/evidence record; it cites the record(s) it rests on (stage, test, sample, iteration). Alerts never introduce a fact absent from the evidence payload.
- Chat/explanation: the panel posts to `POST /v1/runs/{run_id}/explanations` (live) and renders the returned explanation. Per the plan, explanation is a projection of approved evidence, not a workflow authority: the dashboard renders locally produced explanation text **with** its citation list. It sends a closed intent enum tied to the current snapshot, not free text. The response is a typed plan over published evidence (§17 of the [hosted interface](spec-hosted.md)); a malformed response, mismatched snapshot, or unknown citation triggers the deterministic fallback. Unvalidated vendor text never appears. The decision panel (§6.1) is unchanged by chat. The AI/explanation service cannot set, clear, or alter a decision, an override, or a watermark through anything the dashboard does.
- **Fallback (mandatory):** if the explanation call fails, times out, or returns no usable text, the chat panel immediately switches to a deterministic template rendering built solely from the already-displayed evidence records (stage, test, axes, inference kind/value as published) — no network, no invented prose beyond fixed template sentences naming the records. It is labelled `Offline explanation (deterministic template)`. The same template is what demo mode uses (with `Demo:` prefixes). An external AI outage therefore degrades presentation only; decisions and evidence on screen are untouched (intake acceptance scenario).
- Chat input is limited to the current run (a per-run thread shown with its `run_id`); switching runs/declarations clears the thread (§4.3 — explanations are evidence-bound and must not leak across declarations). Column names in chat are shown only if the server's explanation payload includes them; row identifiers are never sent by the dashboard (decision 03).

### 6.3 Expert Override flow

Available **only** when the server publishes an overridable disposition with an estimable, identified fit path. The affordance, its eligibility text, and its hard-block exclusions come from the server payload (leaf 1.1 owns the rules; this file owns the interaction):

1. `Request override` opens a confirmation dialog (modal, focus-trapped, §7.4) restating: the original Sentinel disposition verbatim, the evidence citations behind it, and the exact Model Variant that would be fitted.
2. Required inputs before confirm enables: free-text justification (non-empty, min-length enforced client-side as a guard only — server is authority) and an acknowledgement checkbox whose label names what override does **not** do (does not waive prerequisites, does not turn a failed fit into a result, keeps the original warning visible). If the payload requires robustness checks, the dialog lists them and their published outcome state (`pending/applied/unavailable-with-reason`); an unavailable robustness check is shown with its reason and does not silently pass.
3. Confirm calls `POST /v1/runs/{run_id}/overrides`. On successful submission the dashboard keeps the original warning mounted and shows the pending override plus its robustness progress; it does not display a new endorsed result or set a watermark based on its own request. When the server publishes an active override and disputed fit, show the override record, actor, timestamps, justification, robustness outcomes, and watermark (§5.4). A rejected or cancelled robustness job retains the warning and does not publish a disputed fit. On server rejection, the server's reason is shown in the dialog and no local state changes.
4. There is no "remove override" control in v1 unless the server publishes one; revocation/retry semantics belong to leaf 1.1's contract (input 08). The dashboard renders whatever it publishes and invents nothing.

## 7. Presentation: theme, responsive, accessibility

### 7.1 Dark theme (normative tokens)

Single dark theme, no light-mode toggle in v1. Tokens (CSS custom properties, values binding for v1):

```
--bg:#0d1117; --surface:#161b22; --surface-2:#1c2333; --border:#30363d;
--text:#e6edf3; --muted:#9aa7b4; --accent:#58a6ff; --pass:#3fb68b;
--fail:#f85149; --inconclusive:#d29922; --na:#8b949e; --error:#ff7b72;
--focus:#79c0ff;
```

Body text contrast ≥ 4.5:1 against its surface; large text/UI components ≥ 3:1. Status colours always paired with text labels and icons (§7.3) — colour is never the sole carrier of meaning (applicability/execution/finding, watermark, mode). The synthetic-demo banner uses a high-contrast striped/amber treatment distinct from all status colours so it cannot be confused with a warning state.

### 7.2 Responsive rules

- ≥1024px: three columns (sidebar 260–300px, main fluid, Sentinel rail 320–380px).
- 640–1023px: sidebar collapses to a top horizontal scroll strip grouped by data type (same exact order/labels, keyboard navigable); Sentinel rail becomes a toggleable panel below/over main; tables scroll within their region with sticky headers.
- <640px: single column; stepper for Data → Run → Results → Report; stage tables become stacked record cards preserving every axis field and inference value (no field dropped for space); top bar wraps; watermark overlay persists.
- No horizontal page scroll at any width ≥320px. Touch targets ≥40px.

### 7.3 Icons and text

Each evidence state has a distinct text label always rendered (never icon-only): `Pass`, `Fail`, `Inconclusive`, `Not applicable`, `Not run — <reason>`, `Execution error`. Watermark text is the literal `User-Overridden Model`.

### 7.4 Accessibility (normative, WCAG 2.2 AA target)

- Landmarks and headings: `banner` (top bar), `navigation aria-label="Models"`, `main`, `complementary aria-label="Sentinel"`; workspace steps are `section` with `aria-labelledby`.
- Focus: visible focus ring (`--focus`, 2px + offset) on every interactive element; logical DOM order = visual order; skip link `Skip to results` / `Skip to Sentinel`.
- Sidebar tree: WAI-ARIA tree pattern baseline — `role=tree/treeitem`, arrow-key navigation between items, Enter/Space select, `aria-expanded` on data-type groups, `aria-selected` on the chosen model, roving tabindex. Selecting a model moves focus to the Run Declaration summary heading (not silently).
- Live regions: run lifecycle changes announced via `role=status` (polite) with stage + state text; terminal/abstention/hard-block via `role=alert` only for the terminal announcement (no alert spam per poll); polling progress uses `aria-valuetext` ("Stage 3 of 6, Cointegration") on a progressbar, not percentage-only (percentages derived from stages are decorative and `aria-hidden`).
- Dialogs (override §6.3, cancel §4.4): `role=dialog aria-modal=true`, focus trap, Esc closes (without confirming), focus returns to the invoking control.
- Forms: every input labelled (`label for`), errors linked via `aria-describedby`, required fields `aria-required`; role-mapping lists are real `select`/list controls, not free text where a closed set applies (roles, data type, frequency).
- Chat: log region `role=log aria-labelledby` (newest last), input labelled, deterministic-fallback notice announced politely when it engages.
- Motion: `@media (prefers-reduced-motion: reduce)` disables transitions/animations including any watermark shimmer (watermark is static by default).
- Keyboard-only path exists for every action: upload (file input + text alternative for demo fixture choice), confirm, run, stop, poll-retry, override open/confirm/cancel, export, chat send. No hover-only affordances.

## 8. UI states catalogue

Every surface above must implement these states; none may render a neighbouring state's content:

| Surface | empty | loading | error | inconclusive/other |
|---|---|---|---|---|
| Upload/preview | no file chosen: prompt + (demo) built-in fixture picker | parsing… (file name + size) | malformed CSV/server rejection verbatim, inline | n/a — parse errors block, gaps/imbalance listed as warnings |
| Roles/settings | declaration incomplete: Run disabled, missing items listed | n/a (local form) | field errors inline + summary list | unsupported α / missing required declaration = blocking error, not warning |
| Run | no run: "No run yet for this declaration" | lifecycle pill + progressbar + stage text; last-updated stamp | connection-lost retrying state (§4.2); server rejection verbatim | cancelled-by-researcher partial state labelled as such |
| Six-stage results | pre-run empty state naming the declaration it awaits | per-stage skeleton rows labelled by stage (completed stages stay visible as they arrive) | per-record Execution Error rows (§5.2); run-level failure panel | Inconclusive / Not applicable / Not run rows as §5.2; abstention panel §5.3 |
| Sentinel/chat | "No decision yet" until server publishes one | explanation pending spinner with cancel | explanation failure → deterministic template (§6.2), panel labelled | hard block / abstention are terminal-disposition displays, not errors |
| Override | not offered (ineligible/absent) — control absent, not disabled-greyed with tooltip-only explanation | submitting… | server rejection reason in-dialog | robustness unavailable-with-reason shown as published |

## 9. Routes: shared seam and proposed additions

Shared (plan-defined, consumed as-is): `POST /v1/datasets`, `POST /v1/runs`, `GET /v1/runs/{run_id}` (poll + current evidence), `POST /v1/runs/{run_id}/cancel`, `POST /v1/runs/{run_id}/overrides`, `POST /v1/runs/{run_id}/explanations`, `GET /v1/runs/{run_id}/report`.

Reconciled live interface additions:

- **R1** `GET /v1/session` verifies the in-memory bearer and returns authenticated identity and quotas. Unauthorized live mode shows the login form, never a fixture.
- **R2** `GET /v1/runs` supports tenant-scoped reopen/history. Opening a stored run resets the active view and rebinds all results before display.
- **R3** The preview rides in the `POST /v1/datasets` response. The run request binds `dataset_version_id`, not the mutable logical dataset ID.
- **R4** Use `GET /v1/runs/{run_id}/report?format=json|html` with the server's `watermark` and override lineage. Download the server artifact through authenticated fetch. Published disputed-fit artifacts always carry `User-Overridden Model`, including when the page is not the consumer. Do not synthesize a fit export client-side.

No other routes are required by this dashboard. In particular the dashboard needs no route to list models (catalog is static per §2.2), no websocket (polling baseline per plan), and no route that returns another tenant's or run's evidence (IDs are tenant-scoped and run-bound; the dashboard never constructs a URL from a previous run's ID after invalidation).

## 10. Non-goals and boundaries

- No statistical computation in the browser beyond local demo fixtures and the local CSV parse for preview. No test statistic, p-value, rank, or decision is ever computed client-side in live mode.
- No model catalog editing, no custom estimator definition, no renaming of variants in the UI.
- No cross-run comparison view in v1 (superseded history is inspectable, not comparable-ranked).
- Explanation/chat never mutates workflow state (§6.2). The dashboard is a consumer of a published contract; reconciling leaf 1.1/1.2 field names at integration may rename display bindings but must not change the rules above (mode separation, invalidation, axes/inference rendering, watermark, fallback).

## 11. Verification (product gates)

This checklist is for the build phase. The specification leaf gate reviews whether this contract describes coherent, testable behavior; it does not certify a built preview. Before a dashboard release claim, the integrating lead must inspect the built preview against this checklist and record observations (browser tests and manual keyboard/assistive-technology evidence as applicable):

1. **Mode separation:** file opened from disk, network off → synthetic banner in all states, `Demo:` prefixes, no network calls in devtools. Served live without session → sign-in screen only, no fixtures. Served live with session → no demo artefacts anywhere.
2. **Exact tree:** sidebar groups/order/labels match §2.2 cell-for-cell (32 labels), including `Negative Binomial`, `Structural VECM`, `Arellano-Bond GMM`, `Panel Logit`.
3. **Variant fidelity:** selecting IV, Tobit, Panel ARDL, Panel Logit shows decision-04 variant text verbatim in the summary; no generic-estimator wording.
4. **Stale-leak drills:** (a) complete a run, change one role → all results/exports cleared or quarantined-superseded, confirmation required again; (b) start run A, cancel, (mock) deliver a late A poll → screen does not resurrect A after a new declaration; (c) two equal-`n` different samples → no cross-sample IC ranking rendered.
5. **States:** each §8 row exercised; Execution Error ≠ Fail visually and in AT; KPSS bound and Johansen critical-value-only and VIF none render with correct inference shapes and no fabricated p-values; superseded iteration inspectable but excluded from current tables.
6. **Polling/cancel:** kill network mid-run → retrying state with timestamp, no false failure; Stop → server-state-driven partial labelling; leaving the page → no further requests (network log).
7. **Override/watermark:** eligible override with justification + acknowledgement → original warning retained, override record shown, `User-Overridden Model` watermark on results, report preview, and downloaded export; hard-blocked run shows no override control; rejection path leaves state unchanged.
8. **Chat fallback:** explanation endpoint forced to fail/time out → deterministic template engages, labelled, decision panel unchanged; demo chat carries `Demo:` prefixes.
9. **Responsive/keyboard/AT:** 320px and 1024px+ layouts without page horizontal scroll; full keyboard-only path (tree arrows, skip links, dialogs, Esc); screen-reader pass over stage axes, bounds, and watermark (text, not colour-only); reduced-motion honoured.
