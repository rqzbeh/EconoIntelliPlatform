# Lock Sentinel decision rules and model selection

Labels: `wayfinder:grilling`
Type: grilling
Status: open
Blocked by: 04, 05
Prerequisites: [Lock the full release model catalog and estimator variants](04-model-variants.md); [Define ordered diagnostics, evidence semantics, and transformations](05-pipeline-evidence.md).
Parent: [EconoIntelliPlatform: From econometric requirements to a buildable specification](../map.md)

## Question

What deterministic, evidence-linked decision table governs guardrails, model selection, and post-fit validation? Cover eligible levels OLS vs spurious regression; VIF, breaks, I(1) and admissible Johansen ranks; volatility/leverage, panel FE/RE and admissible Arellano–Bond with instrument/AR(2) checks; AIC/BIC/HQ and valid whiteness on comparable candidates; robust covariance vs refitting; CUSUM; optimizer failure; abstention when no candidate qualifies. Define precedence, rule IDs, tie and conflict handling, null interpretation, and versioned rationale. Validate behavior using counterexamples rather than equating a non-rejection with proof or using HAC as a cure for misspecification.
