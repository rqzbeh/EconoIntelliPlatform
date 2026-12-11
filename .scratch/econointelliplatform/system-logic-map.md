# EconoIntelliPlatform system logic map

Part of the [delegated 1.0.0 build baseline](spec.md). The map describes required behavior, not an observed successful deployment.

```text
Standalone dark dashboard
├─ Local preview → clearly labeled synthetic scenarios → no live results
└─ Live mode → authenticated, tenant-scoped upload and Run Declaration
   └─ Validate upload, parse, roles, keys, calendar, settings and quotas
      ├─ Invalid declaration → typed refusal, no fit
      └─ Accepted → immutable dataset version + queued run + Audit event
         └─ Worker resolves confirmed inputs, constructs Effective Sample
            ├─ 1. Cleaning and normality
            ├─ 2. Stationarity → tentative I(d) or unclassified
            ├─ 3. Cointegration → separate eligible trace and max-eigen results
            ├─ 4. Structural breaks → invalidate affected earlier interpretation
            ├─ 5. Eligible design and auxiliary-fit diagnostics
            └─ 6. Transformation
               ├─ Approved and eligible → bounded ordered child iteration
               ├─ Unresolved change → proposal, no silent mutation
               └─ Pass-through → current evidence stays bound to its inputs
                         ↓
              Deterministic Sentinel Decision
              ├─ Hard block → report reason; no Expert Override
              ├─ Eligible warning / abstention → no endorsed fit
              │  └─ authorized Expert Override + rationale + Audit
              │     └─ recheck hard prerequisites before any fit
              └─ Eligible candidate(s) → comparable fit search and validation
                         ↓
              Verified numerical fit and model-specific post-fit checks
              ├─ Fail / not estimable → report, never a successful substitute
              ├─ Warning → retain scoped limitations and applicable robustness
              └─ Report and exports → watermark all overridden results
                         ↓
              Explanation projection (approved structured evidence only)
              ├─ Always available: deterministic template
              └─ Optional AI rendering, validated; fallback on any failure
                         ↓
              UI diagnostics, compare/alerts, and tenant-scoped result views
```

A logged cancellation fences stale worker writes; deletion and retention apply to datasets and their derived artifacts without allowing cross-tenant access or silent replay from missing inputs. Job completion and a favorable methodological disposition are separate. See the [ordered diagnostic decision](issues/05-pipeline-evidence.md) and [input and sample decision](issues/03-analysis-run-input.md) for what permits transitions between diagnostic stages.
