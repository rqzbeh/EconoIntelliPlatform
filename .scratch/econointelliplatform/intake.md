# EconoIntelliPlatform requirements intake

This records the requested labels and motivating scenarios for Wayfinder; it is not the approved statistical or implementation specification. Follow the [Wayfinder map](map.md) to settle interpretation and acceptance criteria.

## Navigation baseline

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

Sidebar labels do not imply that every parameterization in a model family is supported. Preserve menu placement at intake while deciding the exact estimator, including whether the Panel Logit label refers to dynamics or grouped static effects.

## Sequential diagnostic baseline

| Order | Stage | Requested coverage |
|---|---|---|
| 1 | Cleaning and normality | Missingness, IQR and Z-score screens, Jarque–Bera |
| 2 | Stationarity | ADF, PP, KPSS, evidence for integration order |
| 3 | Cointegration and long run | Johansen trace and maximum eigenvalue |
| 4 | Structural breaks | Zivot–Andrews, Bai–Perron, Chow |
| 5 | Pre-model diagnostics | Breusch–Godfrey, White, ARCH-LM, VIF, applicable panel Hausman |
| 6 | Transformation | First differences, logs, or detrending, subject to eligibility and provenance |

## Sentinel scenarios to specify and test

- Levels OLS with a credible spurious-regression risk must not silently proceed as an endorsed fit. Differentiate hard-blocked mathematical prerequisites from eligible disputed choices. Avoid suggesting VECM for an inappropriate single-series or unidentified system.
- VIF above 10 prompts review of redundant variables, Ridge, or PCA when the research objective permits; diagnosing collinearity does not authorize an automatic change to the estimand. Structural breaks prompt review of dummies or regime models, not blanket changes for all tests.
- Distinguish cointegrated I(1) systems (candidate VECM), admissible I(1) systems with evidence for rank zero (candidate differenced VAR), and conflicting or insufficient evidence (abstention).
- ARCH-LM evidence motivates a volatility specification. Leverage needs separate evidence before proposing EGARCH/TARCH. Failed GARCH convergence yields no valid fit; specify supported optimizer or simpler mean-specification recovery, not an assumed optimizer-switch API.
- A valid Hausman rejection may favor FE over RE; a lagged outcome raises dynamic-panel questions rather than making Arellano–Bond automatically admissible.
- Compare lag candidates on comparable samples and likelihoods, report AIC/BIC/HQ, and prefer low BIC only among admissible candidates with appropriate residual whiteness evidence; report when none qualifies.
- Remaining heteroskedasticity can justify method-appropriate robust covariance, such as HC or HAC, but does not cure identification failure or model instability. A valid CUSUM signal flags instability and invites review of recursive estimation or other appropriate stability analysis.
- Explanations cite evidence and distinguish inconclusive evidence, inapplicability, and execution failure. Example acceptance case: the explanation reports exactly the approved Johansen rank and significance level, and the same decision survives an external AI outage or inaccurate narrative.
- An eligible Expert Override retains the original warning, records the justification, executes applicable robustness checks, and propagates the watermark into the report and exports. Invalid, unidentified, or failed fits stay blocked.
