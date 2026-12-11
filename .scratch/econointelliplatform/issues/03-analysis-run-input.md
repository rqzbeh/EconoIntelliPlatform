# Define analysis inputs and sample identity

Labels: `wayfinder:grilling`
Type: grilling
Status: resolved
Parent: [EconoIntelliPlatform: From econometric requirements to a buildable specification](../map.md)

## Question

What must a researcher declare before an Analysis Run: CSV/encoding and role mapping, dependent/endogenous/exogenous/instrument variables, entity and time keys, duplicates, frequency and gaps, deterministic terms, missingness and winsorization policy, significance and reproducible sample identity? Decide how upload validation and row exclusions are recorded. Stress-test irregular time series, duplicate entity-period keys, weak instruments, censored outcomes and panel gaps; a browser cannot reasonably infer all research design choices from column names.

## Answer

- **Input:** v1 accepts UTF-8 CSV with a header and unique, nonblank names. Show a parse preview and reject malformed or ambiguous input. Blank cells are missing; extra missing-value codes and nondefault decimal or date formats require explicit confirmation. Preserve identifiers such as `001` without guessing numeric type.
- **Run declaration:** confirm the data type, chosen model, model-specific column roles, and applicable settings, including deterministic terms. Suggestions are not declarations. Distinguish endogenous regressors, included exogenous regressors, and excluded instruments for IV; require a declared censoring rule for Tobit. A declared instrument does not establish instrument strength. Display 5% as the default significance level subject to test-specific supported levels.
- **Calendar:** time-series observations require a valid unique period key and declared frequency; panel observations require a valid unique entity–period key. Reject invalid or duplicate keys rather than silently aggregating. Reveal missing periods and unbalanced panels. Use methods only on structures they support; never build a lag or difference across a missing period or across entities, including gaps caused by exclusions.
- **Preparation:** default to reporting missing values and flagging outliers without altering them. Any exclusion (including an explicitly selected complete-case policy), imputation, winsorization, or other transformation requires an approved method-compatible policy and recorded effects. Complete-case selection does not imply unbiasedness. The model and diagnostic decisions will define admissible policies and method-specific defaults.
- **Sample identity:** keep immutable identities for the uploaded input, confirmed run settings, and each ordered effective sample, including transformations and exclusions by reason. Every diagnostic and fit identifies its actual sample. Compare lag candidates on a common eligible sample; equal observation counts are insufficient, and information criteria must not be compared across different samples. Restrict row-level lineage to authorized users within the retention policy; do not send row identifiers to the AI.

**Acceptance scenarios:** two rows for the same firm and quarter produce a key error; with March absent, February and April are not adjacent monthly observations; `001` remains distinct from `1`; zeros do not become censored observations without the declared rule; two equal-size candidate samples with different rows cannot be ranked by comparing their information criteria.
