# Verify diagnostic interfaces and inference limits

Labels: `wayfinder:research`
Type: research
Status: resolved
Parent: [EconoIntelliPlatform: From econometric requirements to a buildable specification](../map.md)

## Question

Which official package interfaces or original reference methods support the requested diagnostics, and what outputs, assumptions, and gaps must be reflected in the spec? Cover missing/outlier screens, JB, ADF/PP/KPSS, Johansen trace/max-eigen, Zivot–Andrews/Bai–Perron/Chow, BG/White/ARCH-LM/VIF/Hausman, Ljung–Box, leverage, CUSUM, HAC/HC, lag criteria, and convergence metadata. Prioritize cases that cannot truthfully provide an exact p-value, multivariate vs univariate whiteness, preliminary fit dependencies, and non-interchangeable tests. Separate verified support from candidates and unresolved validation.

## Answer

[Diagnostic inference reference](../research/diagnostics.md) maps all 23 named inputs and distinguishes valid evidence from inapplicability and unverified methods. Statsmodels Johansen emits critical values, not p-values; KPSS reports bounded/interpolated p-values. Break dating, break-count selection, and break inference are distinct. Engle–Ng sign/size bias tests volatility asymmetry, not OLS design leverage. R and EViews offer reference candidates; matching exact methods and validating numerical parity remain release decisions. The driver independently checked high-risk claims and reran the coverage oracle.
