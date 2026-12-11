# Choose hosted tenancy, jobs, and data lifecycle

Labels: `wayfinder:grilling`
Type: grilling
Status: open
Parent: [EconoIntelliPlatform: From econometric requirements to a buildable specification](../map.md)

## Question

Which Python HTTP adapter, worker, storage, and identity modules fit the hosted requirements and keep statistical computation independent of hosting? Decide tenant ownership, actor roles and authorization, upload lifecycle, cancellation and terminal job states, quotas and resource caps, idempotency, audit and reproducibility fields, deletion/retention, failure recovery, and a documented reference deployment. Start from FastAPI + isolated workers as a candidate, not an assumption. If vetted R implementations close estimator or diagnostic gaps, decide how to pin their runtimes and preserve worker isolation, cancellation, and replay across adapters. EViews is a candidate reference; hosted use additionally requires verifying the license and automation constraints. Require tests that prove dataset, job, report, and artifact isolation across tenants.
