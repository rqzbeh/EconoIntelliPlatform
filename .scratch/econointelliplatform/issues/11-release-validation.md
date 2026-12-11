# Define scientific and hosted release verification

Labels: `wayfinder:grilling`
Type: grilling
Status: open
Blocked by: 04, 05, 06, 07, 08, 09, 10
Prerequisites: [Lock the full release model catalog and estimator variants](04-model-variants.md); [Define ordered diagnostics, evidence semantics, and transformations](05-pipeline-evidence.md); [Lock Sentinel decision rules and model selection](06-sentinel-rules.md); [Choose hosted tenancy, jobs, and data lifecycle](07-hosted-execution.md); [Define Expert Override eligibility, audit, and reporting](08-expert-override.md); [Define the Evidence-only Sentinel explanation seam](09-explanation-seam.md); [Specify the dark dashboard and standalone preview flows](10-dashboard-contract.md).
Parent: [EconoIntelliPlatform: From econometric requirements to a buildable specification](../map.md)

## Question

Which model/diagnostic cells need reference fixtures, independent numerical oracles and tolerances, simulation checks, edge cases, version pins, and qualified human review? Define release-stopping coverage gaps, deterministic replay, security and failure-mode checks, and the end-to-end uploaded-data acceptance scenarios. Distinguish evidence that verifies numerical agreement from evidence that validates applicability and interpretation. Cross-software comparisons (Python, R, or EViews) must align sample, estimator variant, deterministic terms, parameter conventions, and covariance before testing parity. An adapter cannot serve as its own independent oracle. Decide ownership of scientific-review gates before the build starts.
