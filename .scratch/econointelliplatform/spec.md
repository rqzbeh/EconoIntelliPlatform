# EconoIntelliPlatform: first-release specification

Baseline: 1.0.0

Status: baselined under the researcher's explicit AFK delegation. This authorizes implementation against this contract, not release or public deployment. Delegated decisions are not individual human approvals. The specification linkage check was run directly; its exact new Unlazy command approval was not granted, so the machine certification entry remains pending.

## Release definition

Deliver a hosted-capable research application and a runnable local reference deployment, with standalone HTML preview. Genuine fitting coverage extends to every approved variant, and the diagnostic catalog must execute wherever its declared applicability and data prerequisites are met. Dataset-specific inability to fit a model is a truthfully reported outcome; missing method coverage is a release blocker. The approved evidence is finite-sample and conditional on modeling assumptions. Do not claim a globally optimal model, error-free consultation, public deployment, or reference parity without separate evidence. Keep the existing conceptual simulator separate.

## Normative modules and requirements

| ID | Required behavior | Normative source and release observation |
|---|---|---|
| S1 | Exact data-type and model hierarchy; accessible dark standalone HTML; authenticated upload, six-stage results, model comparison, cancellation, Sentinel alerts/chat, and exports | [Dashboard contract](spec-dashboard.md); standalone browser interactions and uploaded-data live browser scenarios |
| S2 | Declared data and roles; calendar-safe effective samples; ordered diagnostics with scoped evidence; eligible transformations and reanalysis | [Input and sample](issues/03-analysis-run-input.md) and [diagnostic iteration](issues/05-pipeline-evidence.md); deterministic sample and stage replay checks |
| S3 | Genuine estimation of all approved variants and genuine applicable diagnostics; pin validated runtime and evidence-producing adapters | [Model catalog](issues/04-model-variants.md) and [release verification](spec-verification.md); independently verified numerical, applicability and failure fixtures |
| S4 | Deterministic guardrails, comparable candidate selection, abstention, and method-appropriate post-fit evaluation | [Sentinel contract](spec-sentinel.md); decision table coverage, adversarial and fit integration cases |
| S5 | Audited eligible Expert Override, hard prerequisites, applicable robustness, and persistent watermark | [Sentinel contract](spec-sentinel.md), [hosted interface](spec-hosted.md), and [dashboard contract](spec-dashboard.md); eligible/denied/expired override and export cases |
| S6 | Tenant-scoped authenticated storage and jobs; quotas, cancellation, retention/deletion, reproducibility, and a local/reference deployment | [Hosted interface](spec-hosted.md) and [release verification](spec-verification.md); authenticated cross-tenant refusal, terminal-write races, audit and lifecycle checks |
| S7 | Evidence-only explanation with deterministic fallback and no decision authority | [Sentinel contract](spec-sentinel.md) and [hosted interface](spec-hosted.md); constrained projection and fallback tests with hostile or unavailable AI output |
| S8 | Versioned contractual trace, text system logic map, exact release acceptance gates and lead verification | [System logic map](system-logic-map.md) and [release verification](spec-verification.md); signed-by-delegation baseline and separately observed implementation gates |

## Delegated decision trace

| Original Wayfinder question | Normative owner of the delegated decision |
|---|---|
| [Lock Sentinel decision rules and model selection](issues/06-sentinel-rules.md) | [Sentinel contract](spec-sentinel.md) |
| [Choose hosted tenancy, jobs, and data lifecycle](issues/07-hosted-execution.md) | [Hosted interface](spec-hosted.md) |
| [Define Expert Override eligibility, audit, and reporting](issues/08-expert-override.md) | [Sentinel contract](spec-sentinel.md), with transport in the hosted interface |
| [Define the Evidence-only Sentinel explanation seam](issues/09-explanation-seam.md) | [Sentinel contract](spec-sentinel.md), with transport in the hosted interface |
| [Specify the dark dashboard and standalone preview flows](issues/10-dashboard-contract.md) | [Dashboard contract](spec-dashboard.md) |
| [Define scientific and hosted release verification](issues/11-release-validation.md) | [Release verification](spec-verification.md) |
| [Approve the build specification and system logic map](issues/12-spec-handoff.md) | This spec and the linked logic map; lead verifies and baselines under delegated authority |

## Cross-module invariants

- **Same evidence, same decision.** The Sentinel consumes only current scoped evidence and declared settings. An engine error, missing diagnostic, inapplicable diagnostic, and valid inconclusive evidence remain distinguishable. Use machine-readable reason IDs alongside explanatory text. Job state describes execution; it cannot endorse a model.
- **Provenance is not just row count.** Effective Sample includes the ordered observation identities, applicable calendar and representation, parent sample/iteration, and policy or test settings that explain exclusions. Every fit and diagnostic points to its actual sample. Compare likelihood-based scores only under common data support, representation, likelihood convention, and parameter-count convention.
- **Normalize at the statistical seam.** Public JSON contains finite statistics or a typed unavailable result, not `NaN`, `Infinity`, or serialized engine objects. An inferential value identifies its construction; no p-value is invented for rank critical values, VIF, or other descriptive metrics. Technical errors use bounded diagnostics and retain the actual failure class without exposing raw rows or paths.
- **Projections do not authorize actions.** Presentation and explanation may omit sensitive fields but cannot revise a decision. Any state-changing request is checked against tenant-scoped canonical state and its current revision. Preserve a safe separate synthetic preview; labels and fixture records cannot pass as live validated results.

## Build and evidence

The module at the statistical seam returns normalized evidence, never runtime-specific fit objects. Python and R adapters are considered only for matching variants. Statistical decisions remain independent of hosting and AI vendor availability. EViews and Stata can support matched independent references, not unlicensed hosted dependencies. Build phase will be partitioned by testable modules and release coverage, with an explicit suite for each coverage family; numerical parity and tenant behavior are demonstrated by running those suites, not by this specification alone.
