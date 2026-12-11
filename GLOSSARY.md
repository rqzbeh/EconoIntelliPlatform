# EconoIntelliPlatform

Language for a researcher and the Sentinel to describe econometric evidence, decisions, and exceptions consistently.

## Language

**Analysis Run**:
A research attempt that evaluates declared data, variable roles, modeling assumptions, and an intended model.

**Run Declaration**:
The researcher-confirmed data structure, intended model, variable roles, and applicable analysis settings for an **Analysis Run**.
_Avoid_: Inferred research design

**Model Variant**:
The precise mathematical model and estimation convention behind a catalog label, including the assumptions that distinguish it from other models with similar names.
_Avoid_: Catalog label as an estimator definition

**Effective Sample**:
The ordered observations actually used by a particular diagnostic or fit, after any approved exclusions and transformations. Equal observation counts do not imply the same **Effective Sample**.
_Avoid_: Sample size as sample identity

**Diagnostic Iteration**:
An ordered assessment of one declared representation within an **Analysis Run**. Evidence from an earlier iteration may describe a different **Effective Sample** or model representation and need not apply to the current iteration.

**Diagnostic Evidence**:
A test result or measured criterion with a stated null or decision threshold, relevant assumptions, and a finding of Pass, Fail, or Inconclusive. Applicability and execution states are not **Diagnostic Evidence**.
_Avoid_: Pass as proof of the null; Execution Error as a failed statistical test

**Sentinel Decision**:
A methodological disposition on an **Analysis Run**, with reasons grounded in **Diagnostic Evidence** and model prerequisites.
_Avoid_: AI verdict, guaranteed optimal model

**Expert Override**:
A researcher's documented choice to proceed against an eligible **Sentinel Decision** for an estimable, identified model. It does not waive mathematical prerequisites or turn failed estimation into a result.
_Avoid_: Decision ticket (a planning artifact), force success

**User-Overridden Model**:
A fitted model reported after an **Expert Override**, distinguished from a Sentinel-endorsed result irrespective of its robustness checks.
