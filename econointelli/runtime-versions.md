# Reference runtime versions

The implementation and release checks target CPython 3.12. The current development workspace probe used CPython 3.12.14 and R 4.6.2. The system Python on this workstation is newer and was not used for statistical tests.

## Python

The [direct dependency list](requirements.in) pins the runtime and test dependencies exercised in the workspace. The isolated Windows probe passed `python -m pip check`, and the numerical, HTTP, and authentication libraries installed from binary wheels. This records availability, not reference parity. A cross-platform or production build needs a fully resolved lock with hashes for its own platform.

## R

The office/runtime tooling does not supply R. The workspace probe installed the official R 4.6.2 Windows runtime under the workspace's private local environment. The installer matched the archived [CRAN checksum](https://cran.r-project.org/bin/windows/base/old/4.6.2/md5sum.R-4.6.2.txt) and had a valid Authenticode signature. The local package probe resolved these versions:

| Package | Observed version | Purpose under evaluation |
|---|---|---|
| AER | 1.2-17 | Censored-normal Tobit |
| vars | 1.6-1 | Structural VECM |
| urca | 1.3-4 | Cointegration and unit-root references |
| panelvar | 0.5.6 | Genuine dynamic panel VAR by difference GMM |
| lme4 | 2.1-0 | Scalar random-intercept quadrature for the declared dynamic logit |
| strucchange | 1.6-0 | Break dating and matched test references (not interchangeable) |
| rugarch | 1.5-6 | Volatility diagnostic references |
| lmtest | 0.9-40 | Regression diagnostic references |
| sandwich | 3.1-3 | Covariance references |
| plm | 2.6-7 | Linear and dynamic panel references |
| quantreg | 6.1 | Linear quantile reference |
| jsonlite | 2.0.0 | Typed data serialization across the process seam |

Do not treat a moving CRAN repository as a lock. Before making a release reproducibility claim, archive exact approved binaries or a resolvable snapshot and verify adapter compatibility. EViews and Stata are not local runtime dependencies. Compare to them only when their estimator conventions and lawful access are established.
