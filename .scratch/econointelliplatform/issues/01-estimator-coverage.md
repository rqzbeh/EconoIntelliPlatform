# Verify estimator coverage and library gaps

Labels: `wayfinder:research`
Type: research
Status: resolved
Parent: [EconoIntelliPlatform: From econometric requirements to a buildable specification](../map.md)

## Question

Which estimators in the requested cross-sectional, univariate/volatility/multivariate time-series, and static/dynamic panel catalog have a genuine Python implementation under the exact model name, which require explicit specification choices or a different vetted implementation, and which remain unproven? Use official docs or upstream source at identified versions. Flag especially censored Tobit, TARCH vs GJR-GARCH, Structural VECM, Panel VAR, Arellano–Bond (not generic IV-GMM), Panel ARDL, and static vs dynamic Panel Logit. Map every requested model, name the callable when verified, and distinguish implemented, conditional mapping, and gap; this is capability evidence, not the final dependency or release decision.

## Answer

[Estimator capability evidence](../research/estimators.md) maps all requested labels to an upstream callable, a conditional parameterization, or an explicit gap. The review found no verified direct Python fit for Structural VECM, Tobit, Panel VAR, or Panel ARDL in the searched stack; Panel Logit depends on the chosen variant. Tagged `pydynpd` documents difference/system GMM rather than generic IV-GMM. Vetted R packages and EViews are candidate adapters or references, not adopted dependencies or proofs of numerical parity. The driver independently checked those distinctions and re-ran the coverage oracle.
