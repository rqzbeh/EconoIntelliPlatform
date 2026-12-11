# EconoIntelliPlatform: From econometric requirements to a buildable specification

Labels: `wayfinder:map`

## Destination

Approve an implementation-ready specification for the hosted first release: a runnable, single-file dark dashboard; a Python statistical backend with full validated model and diagnostic coverage; the deterministic Sentinel and Expert Override; and a text system logic map. The specification must map each requirement to an independently verifiable release gate.

## Notes

- **AFK delegation:** The researcher explicitly authorized the lead to choose the remaining recommended options and build automatically. This map preserves earlier confirmed decisions. After the diagnostics decision, leave remaining HITL tickets open as historical questions; their delegated answers are indexed in the [versioned build specification](spec.md), following the [AFK handoff](afk-handoff.md). Implementation has begun against that baseline without claiming human approval of individual remaining decisions or a release.
- This is the canonical local Markdown map. The [requirements intake](intake.md) preserves the exact requested catalog and motivating scenarios without treating them as approved statistical policy. Open decisions live in `issues/`; take the lowest-numbered open, unblocked, unclaimed child. Decisions are recorded on their tickets, with a pointer here. Build starts **after** the delegated specification is baselined and checked, not during charting.
- The first release is hosted and includes authentication, tenant isolation, quotas, cancellation, retention/deletion, and audit history. All requested model variants and applicable diagnostics need genuine validated computation. An unsupported launch requirement blocks release; a dataset-specific non-estimability result is not missing implementation.
- The Sentinel owns decisions. Pass, Fail, and Inconclusive describe statistical evidence; Not Applicable, Not Run, and Execution Error do not. AI receives approved structured evidence only, not rows or raw filenames, and cannot change decisions. Deterministic explanations must work without the AI.
- Expert Override can acknowledge a methodologically disputed but estimable and identified model. Require a recorded justification, applicable robustness checks, and a visible `User-Overridden Model` watermark on the final result and all exports. No override may bypass mathematical prerequisites or failed estimation. A Wayfinder decision ticket is a planning artifact; an Expert Override is an in-product action record.
- Preserve the [conceptual VAR-X teaching simulator](../../var_x_conceptual_econometric_simulator.html#L1416-L1446) separately. Codebase Memory Verify tier, project `C-Users-Rqzbeh-Documents-reza`, fast generation `2026-12-10T22:51:51Z`: all 21 function hits, both directions around `stepSimulation`, and best-effort coverage checked for the HTML and workspace scope. Source corroborates preset shock propagation and a heuristic residual, not an estimator. A haiku-level source scout independently corroborated this. Build a separate dashboard and evidence pipeline.
- Continue with Wayfinder; consult `domain-modeling` and `grilling` for human decisions, `codebase-design` for module seams, and `unlazy` for verification. The opus-level driver owns decisions, independent econometric review, integration, and final verification. Use explicit `omniroute/haiku-level` for subagents. Use [the charting contract](../../.unlazy/econointelliplatform-wayfinding/PLAN.md) to trace requirements; those gates certify charting only, not a finished spec or product.
- The current directory is not a Git repository. Use the configured [local Markdown tracker](../../docs/agents/issue-tracker.md) and local research notes; do not initialize Git or push branches in this workspace without a repo/remote decision.

## Decisions so far

- [Verify estimator coverage and library gaps](issues/01-estimator-coverage.md): upstream coverage mapped for all 32 labels; several families need explicit variant choices or vetted alternatives, including candidate R adapters and EViews comparisons.

- [Verify diagnostic interfaces and inference limits](issues/02-diagnostic-reference.md): documented 23 diagnostic and decision inputs, separating p-value types, fit dependencies, volatility asymmetry, and candidates for unverified Python methods.

- [Define analysis inputs and sample identity](issues/03-analysis-run-input.md): confirmed CSV parsing, explicit research design and cleaning policies, calendar-safe transformations, and exact provenance for every effective sample.

- [Lock the full release model catalog and estimator variants](issues/04-model-variants.md): confirmed all 32 launch variants, including genuine PMG, dynamic Panel Logit, and deterministic data-driven volatility recommendations.

- [Define ordered diagnostics, evidence semantics, and transformations](issues/05-pipeline-evidence.md): confirmed scoped diagnostic evidence, conservative integration and rank interpretation, and authorized transformations with reanalysis.

<!-- Append one linked gist per resolved child. -->

## Not yet specified

- After role, calendar, and estimator variants are locked, decide which concrete reference datasets and independent implementations can support each golden fixture; the gaps depend on the exact parameterizations selected.
- After tenant/job/data lifecycle and actual package/method workload are clear, refine provider sizing, cost limits, storage lifecycle estimates, and performance budgets on representative workloads.
- After decision and presentation contracts settle, inspect concrete UI states for unresolved interaction details, especially resolving conflicting tests and reviewing an override before the run or report continues.

## Out of scope

- Billing, enterprise SSO, and cross-region deployment for the first release.
- Replacing or extending the classroom simulator as part of this release.
- Autonomous AI model selection, transmitting raw research data to an AI provider, and claims that finite-sample tests guarantee a globally optimal or error-free model.
