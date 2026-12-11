"""Deterministic Sentinel: methodological dispositions over normalized evidence.

Pure module: no imports from storage, statistical engines, or the host; no
network by default and no clock/randomness in any rule outcome (AUTH-06).
Consumes only normalized evidence records supplied by the pipeline (PLAN
seam); never raw data, rows, or another tenant/run's evidence.

Public seams
------------
decide(context) -> dict
    context keys (all documented; missing/invalid keys resolve to safe
    defaults that abstain/hard-block rather than endorse):

    - declaration (dict): run_id, iteration_id, mode
      ('declared_model' | 'model_search'), declared_candidate_fit_id,
      declared_variant_id, roles, alpha (default 0.05),
      ic_tie_epsilon (default 1e-9, must be > 0),
      requires_order ('none' | 'i0' | 'i1' | None; None = unspecified),
      requires_rank (bool | None; None = unspecified),
      structural_objective (bool, default False).
    - evidence (list[dict]): normalized diagnostic records with fields
      diagnostic_id, run_id, iteration_id, effective_sample_id, fit_id,
      stage, test_id, applicability, execution, finding, currency,
      null_hypothesis, settings, inference, computed_at.
    - candidates (list[dict]): candidate_fit_id, model_variant_id,
      converged, estimable, identified, common_sample,
      effective_sample_id, bic/aic/hqic/parameter_count (search ranking),
      plus family-fit flags consumed by P3/P4/P6 gates:
      domain_violation, instrument_count_exceeds_groups (HB-06),
      gmm_instruments_declared, gmm_two_step_uncorrected,
      gmm_weak_instruments, weak_instruments, volatility_infeasible,
      has_lagged_dependent.
    - integration (dict | None): {classification, order, sensitivity_reversed,
      provisional_break}.
    - cointegration (dict | None): {k, trace_rank, maxeig_rank,
      deterministics_mapped, k_ar_diff, p}.
    - evidence_snapshot_id (str), rules_version (default
      'sentinel-rules/1.0').

    Returns a JSON-safe SentinelDecision dict; the decision is immutable —
    overrides are separate projections (spec-hosted 15.3 reconciliation).

request_override(decision, request, principal) -> dict
    Creates a pending override record. request keys: justification_text
    (hosted wire name: justification), acknowledgement_code,
    override_class, actor_id. principal keys: actor_id, role, tenant_id.
    Validation order (hosted 16.1): HARD_BLOCK -> NOT_ELIGIBLE ->
    justification/acknowledgement -> authority -> stale binding.

promote_override(override, decision, outcomes) -> dict
    Promotes a pending override to active only when every check in the
    decision's robustness_required list completes (execution 'completed').
    Returns the updated override record (a copy; inputs are not mutated).

explain(decision, snapshot, intent='decision', provider=None) -> dict
    Deterministic template always available. An injected provider callable
    may propose a strict closed plan (explanation-plan/1.0: schema,
    template_id, phrasing_choices, caveat_order, fact_refs, disposition_echo,
    rank_echo, model_echo, watermark_echo; no free-text field exists); any
    schema, citation, numeric, echo, lexicon, or authority failure rejects
    the whole plan and falls back to the template for the same decision.
    No network by default: provider=None never calls anything. The provider
    receives only the allowlisted projection built here (§10.2): decision
    projection + consumed-evidence fields (test/stage/scope/finding/null/
    inference/nobs/sample pseudonym) + integration/rank echoes; never raw
    rows, column names, actor ids, or justification text. `snapshot` is a
    dict with decision/evidence/candidates/integration/cointegration used
    only for citation closure and exact echo validation.

Rules version: sentinel-rules/1.0 (spec-sentinel.md).
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
from decimal import Decimal, InvalidOperation
from typing import Any, Callable

RULES_VERSION = "sentinel-rules/1.0"
PLAN_SCHEMA = "explanation-plan/1.0"
WATERMARK_TEXT = "User-Overridden Model"
DEFAULT_ALPHA = 0.05
DEFAULT_IC_TIE_EPSILON = 1e-9

# Section 9.2 override classes; values are the classes themselves.
OVR_CLASSES = {f"OVR-{i:02d}" for i in range(1, 11)}

# Required robustness completions per class (spec 9.3).
ROBUSTNESS_BY_CLASS = {
    "OVR-01": ["differenced_representation_sensitivity_fit"],
    "OVR-02": ["cointegrated_system_fit", "residual_cointegration_evidence"],
    "OVR-03": ["drop_merge_sensitivity_refits"],
    "OVR-04": ["alternative_panel_fit_same_sample"],
    "OVR-05": ["alternative_dynamics_fit_with_whiteness"],
    "OVR-06": ["recursive_subsample_paths"],
    "OVR-07": ["alternative_estimator_auxiliary"],
    "OVR-08": ["dynamic_panel_auxiliary_attempt"],
    "OVR-09": ["restricted_gmm_auxiliary"],
    "OVR-10": ["decisive_alternative_analysis"],
}

ACK_BY_CLASS = {
    "OVR-01": "acknowledge_spurious_levels_risk",
    "OVR-02": "acknowledge_cointegrated_levels_ols",
    "OVR-03": "acknowledge_collinearity_review",
    "OVR-04": "acknowledge_panel_choice_disputed",
    "OVR-05": "acknowledge_dynamics_whiteness_failed",
    "OVR-06": "acknowledge_stability_flagged",
    "OVR-07": "acknowledge_weak_instruments",
    "OVR-08": "acknowledge_static_with_lagged_outcome",
    "OVR-09": "acknowledge_gmm_specification_rejected",
    "OVR-10": "acknowledge_statistical_ambiguity",
}

# Closed enum of rendered block kinds (hosted 17.1).
_BLOCK_KINDS = (
    "disposition", "diagnostic", "integration_class", "fit_summary",
    "watermark_note", "robustness_note", "abstention_reason",
)
_INTENTS = ("decision", "diagnostics", "model_choice", "robustness", "override")

# Lexicon guard (VAL-05): words that must never appear in a rendered claim.
_FORBIDDEN_LEXICON = (
    "proves", "guaranteed", "guarantee", "optimal", "error-free",
    "error free", "cures", "cure", "fixes the misspecification",
    "proof of",
)


def _text(v: Any) -> str:
    return v if isinstance(v, str) else ""


def _num(v: Any):
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v) if math.isfinite(float(v)) else None
    return None


def _truthy(v: Any) -> bool:
    return bool(v)


def _canon_hash(payload: Any) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"),
                     ensure_ascii=False, default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _bic_band(bic: Any, eps: float) -> int | None:
    """SEL-05 fixed rounding bucket: floor(BIC/eps + 0.5) via Decimal."""
    try:
        d = Decimal(str(bic))
        e = Decimal(str(eps))
        if e <= 0:
            return None
        return int((d / e + Decimal("0.5")).to_integral_value(rounding="ROUND_FLOOR"))
    except (InvalidOperation, ValueError, OverflowError):
        return None


_FIT_SCOPES = ("candidate_fit", "final_fit")


def _evidence_gate(rec: dict, run_id: str, iteration_id: str,
                   declared_sample: str | None,
                   fit_ids: set | None = None) -> list[str]:
    """E-rule codes a record fails (empty when fully eligible).

    Scope match (E-02) is rule-specific and checked at consumption time via
    _scoped(); currency/sample/fit binding (E-01), binding (E-10), invalid
    reference entry (E-03), and fabricated inference (E-09) are checked here.
    Candidate/final-fit scoped evidence must name a fit in the current
    candidate set: evidence bound to another fit is never current for the
    candidate being judged (E-01/E-02).
    """
    codes: list[str] = []
    if rec.get("run_id") != run_id or rec.get("iteration_id") != iteration_id:
        codes.append("E-10")
    if rec.get("currency") != "current":
        codes.append("E-01")
    sample = rec.get("effective_sample_id")
    if declared_sample is not None and sample != declared_sample:
        codes.append("E-01")
    if not isinstance(sample, str) or not sample:
        codes.append("E-01")
    if rec.get("scope") in _FIT_SCOPES:
        fid = rec.get("fit_id")
        if fid is None or (fit_ids is not None and fid not in fit_ids):
            codes.append("E-01")
    # E-03 invalid reference -> finding must already be inconclusive and its
    # p-value suppressed; a determinate finding carrying an invalid-reference
    # flag is ineligible.
    if rec.get("invalid_reference") and rec.get("finding") in ("pass", "fail"):
        codes.append("E-03")
    # E-09 fabricated precision: KPSS carries a bound, never an exact p-value;
    # Johansen carries critical values, never a p-value. An exact p_value
    # payload on either test is fabricated inference.
    inference = rec.get("inference") if isinstance(rec.get("inference"), dict) else {}
    if inference.get("kind") == "p_value" and rec.get("test_id") in (
            "kpss", "johansen_trace", "johansen_max_eigenvalue"):
        codes.append("E-09")
    # BRK-02: a Chow test consuming a data-discovered break date as if
    # fixed-known is ineligible evidence.
    settings = rec.get("settings") if isinstance(rec.get("settings"), dict) else {}
    if rec.get("test_id") == "chow" and settings.get("date_source") in (
            "bai_perron", "zivot_andrews", "discovered", "estimated"):
        codes.append("E-03")
    return codes


def _scoped(records: list[dict], test_ids: set[str], scope: str | None,
            fit_id: str | None = "__any__") -> dict | None:
    """First record matching test_id/scope(/fit binding), else None."""
    for r in records:
        if r.get("test_id") not in test_ids:
            continue
        if scope is not None and r.get("scope") != scope:
            continue
        if fit_id != "__any__" and r.get("fit_id") != fit_id:
            continue
        return r
    return None


def _finding_of(records: list[dict], test_ids: set[str], scope: str | None,
                fit_id: str | None = "__any__") -> str:
    """Factual finding ('pass'/'fail') or '' when absent/ineligible here."""
    rec = _scoped(records, test_ids, scope, fit_id)
    if rec is None:
        return ""
    if rec.get("execution") != "completed":
        return ""
    if rec.get("finding") in ("pass", "fail"):
        return rec["finding"]
    return ""


def _critical(records: list[dict], test_ids: set[str], scope: str | None,
              fit_id: str | None = "__any__") -> tuple[str, str] | None:
    """(code, detail) for missing/errored decision-critical evidence."""
    rec = _scoped(records, test_ids, scope, fit_id)
    if rec is None:
        return None
    if rec.get("execution") == "error":
        return (f"evidence_error:{rec.get('test_id')}", "error")
    if rec.get("execution") == "not_run":
        return (f"evidence_not_run:{rec.get('test_id')}", "not_run")
    return None


def _candidate_sample(cands: list[dict]) -> str | None:
    for c in cands:
        s = c.get("effective_sample_id")
        if isinstance(s, str) and s:
            return s
    return None


def _empty_candidate_eval(cid: Any, eligibility: str,
                          reasons: list[str], rules: list[str]) -> dict:
    return {"candidate_fit_id": cid, "eligibility": eligibility,
            "reason_codes": list(reasons), "rule_ids": list(rules),
            "rank": None}


def decide(context: dict) -> dict:
    """Pure SentinelDecision from normalized context (see module docstring)."""
    ctx = copy.deepcopy(context) if isinstance(context, dict) else {}
    decl = ctx.get("declaration") or {}
    if not isinstance(decl, dict):
        decl = {}
    run_id = _text(decl.get("run_id")) or "unknown_run"
    iteration_id = _text(decl.get("iteration_id")) or "unknown_iteration"
    mode = decl.get("mode") if decl.get("mode") in ("declared_model", "model_search") else "declared_model"
    declared_fit_id = decl.get("declared_candidate_fit_id")
    alpha = _num(decl.get("alpha"))
    alpha = alpha if alpha is not None and 0 < alpha < 1 else DEFAULT_ALPHA
    eps = _num(decl.get("ic_tie_epsilon"))
    eps = eps if eps is not None and eps > 0 else DEFAULT_IC_TIE_EPSILON
    requires_order = decl.get("requires_order")
    requires_rank = decl.get("requires_rank")
    if requires_order not in ("none", "i0", "i1", None):
        requires_order = None

    raw_evidence = ctx.get("evidence") if isinstance(ctx.get("evidence"), list) else []
    evidence: list[dict] = [e for e in raw_evidence if isinstance(e, dict)]
    raw_cands = ctx.get("candidates") if isinstance(ctx.get("candidates"), list) else []
    candidates: list[dict] = [c for c in raw_cands if isinstance(c, dict)]
    snapshot_id = _text(ctx.get("evidence_snapshot_id")) or "evs_unknown"
    rules_version = _text(ctx.get("rules_version")) or RULES_VERSION

    declared_sample = None
    if mode == "declared_model" and declared_fit_id is not None:
        for c in candidates:
            if c.get("candidate_fit_id") == declared_fit_id:
                s = c.get("effective_sample_id")
                declared_sample = s if isinstance(s, str) and s else None
                break
    if declared_sample is None:
        declared_sample = _candidate_sample(candidates)

    fit_ids = {c.get("candidate_fit_id") for c in candidates
               if c.get("candidate_fit_id") is not None}

    eligible: list[dict] = []
    rejected: list[dict] = []
    for rec in evidence:
        codes = _evidence_gate(rec, run_id, iteration_id, declared_sample, fit_ids)
        if codes:
            rejected.append({"evidence_id": rec.get("diagnostic_id"),
                             "codes": codes})
        else:
            eligible.append(rec)

    by_id = {c.get("candidate_fit_id"): c for c in candidates
             if c.get("candidate_fit_id") is not None}
    declared = by_id.get(declared_fit_id) if declared_fit_id is not None else None

    # Rule buffers; rule_ids_fired is assembled in precedence order.
    rules: list[str] = []
    reasons: list[str] = []
    disposition = None
    recommended: str | None = None
    override_class: str | None = None
    selected: Any = None
    robustness_required: list[str] = []
    candidate_evaluations: list[dict] = []
    hard_block = True  # set False only for a non-hard outcome

    def set_outcome(disp: str, rec: str | None, ovr: str | None,
                    sel: Any = None, block: bool = False) -> None:
        nonlocal disposition, recommended, override_class, selected, hard_block
        disposition = disp
        recommended = rec
        override_class = ovr
        selected = sel
        hard_block = block

    # ---------- P0: declaration validity ----------
    search_undeclared = (mode == "model_search" and not candidates)
    if search_undeclared:
        rules.append("SEL-06")
        reasons.append("search_set_undeclared")
        candidate_evaluations = [_empty_candidate_eval(
            c.get("candidate_fit_id"), "ineligible_evidence",
            ["search_set_undeclared"], ["SEL-06"]) for c in candidates]

    # ---------- P1: mathematical estimability / hard blocks (HB-01..06) ----------
    p1_fired = False
    if not search_undeclared:
        if mode == "declared_model":
            if declared is None:
                rules.append("HB-01")
                candidate_evaluations = [_empty_candidate_eval(
                    c.get("candidate_fit_id"), "ineligible_hard",
                    ["declared_candidate_missing"], ["HB-01"])
                    for c in candidates]
                p1_fired = True
            elif not _truthy(declared.get("estimable")) or not _truthy(declared.get("identified")):
                rules.append("HB-01")
                reasons.append("nonestimable_design")
                candidate_evaluations = [_empty_candidate_eval(
                    c.get("candidate_fit_id"),
                    "ineligible_hard" if c is declared else "ineligible_evidence",
                    ["nonestimable_design"] if c is declared else ["declared_fit_blocked"],
                    ["HB-01"] if c is declared else []) for c in candidates]
                p1_fired = True
            elif not _truthy(declared.get("converged")) or declared.get("nonfinite_estimates"):
                rules.append("HB-02")
                reasons.append("estimation_failure")
                candidate_evaluations = [_empty_candidate_eval(
                    c.get("candidate_fit_id"),
                    "ineligible_hard" if c is declared else "ineligible_evidence",
                    ["estimation_failure"] if c is declared else ["declared_fit_blocked"],
                    ["HB-02"] if c is declared else []) for c in candidates]
                p1_fired = True
            elif _truthy(declared.get("domain_violation")):
                rules.append("HB-04")
                reasons.append("domain_impossibility")
                candidate_evaluations = [_empty_candidate_eval(
                    c.get("candidate_fit_id"),
                    "ineligible_hard" if c is declared else "ineligible_evidence",
                    ["domain_impossibility"] if c is declared else ["declared_fit_blocked"],
                    ["HB-04"] if c is declared else []) for c in candidates]
                p1_fired = True
            elif _truthy(declared.get("instrument_count_exceeds_groups")):
                rules.append("GMM-02")
                reasons.append("gmm_instrument_count_exceeds_groups")
                candidate_evaluations = [_empty_candidate_eval(
                    c.get("candidate_fit_id"),
                    "ineligible_hard" if c is declared else "ineligible_evidence",
                    ["gmm_instrument_count_exceeds_groups"] if c is declared
                    else ["declared_fit_blocked"],
                    ["GMM-02"] if c is declared else []) for c in candidates]
                p1_fired = True
        else:  # model_search: P1 eliminates candidates, never the whole run
            candidate_evaluations = [_empty_candidate_eval(
                c.get("candidate_fit_id"), "eligible", [], [])
                for c in candidates]

    # ---------- P2..P7 ----------
    if search_undeclared:
        set_outcome("abstain", "resolve_evidence", None)
    elif p1_fired:
        set_outcome("hard_blocked_nonestimable", "new_run_declaration", None,
                    block=True)
    else:
        (disposition, recommended, override_class, selected, hard_block,
         robustness_required) = _finish(
            ctx, eligible, declared, mode, alpha, eps, requires_order,
            requires_rank, rules, reasons, candidate_evaluations)
    if override_class in OVR_CLASSES:
        # §2.2/§9.3: the decision always publishes its robustness checklist.
        robustness_required = list(ROBUSTNESS_BY_CLASS.get(override_class, []))

    consumed = [r.get("diagnostic_id") for r in eligible
                if r.get("diagnostic_id") is not None]
    consumed_records = [copy.deepcopy(r) for r in eligible
                        if r.get("diagnostic_id") is not None]
    # Canonical evidence hash (Blocker 5): over the actual canonical
    # evidence records, so explain() recomputation validates the stamp.
    snapshot_hash_v = _canon_hash({
        "snapshot": snapshot_id,
        "evidence": [{
            "diagnostic_id": e.get("diagnostic_id"),
            "test_id": e.get("test_id"), "stage": e.get("stage"),
            "scope": e.get("scope"), "applicability": e.get("applicability"),
            "execution": e.get("execution"), "finding": e.get("finding"),
            "effective_sample_id": e.get("effective_sample_id"),
            "fit_id": e.get("fit_id"), "nobs": e.get("nobs"),
            "statistic": e.get("statistic"),
            "inference": _typed_inference(e.get("inference")),
            "significance_level": _record_alpha(e),
        } for e in consumed_records],
    })
    # Trusted-context stamps (Blocker 2): tenant/requester/sample/declared
    # identity comes ONLY from the top-level trusted ctx/declaration the
    # pipeline/host supplies, never from evidence or candidate payloads.
    trusted_tenant = _text(ctx.get("tenant_id")) or _text(decl.get("tenant_id")) or None
    trusted_requester = (_text(ctx.get("run_requester_id"))
                         or _text(decl.get("run_requester_id"))
                         or _text(ctx.get("requester_id"))
                         or _text(decl.get("created_by"))) or None
    trusted_sample = declared_sample if isinstance(declared_sample, str) and declared_sample else None
    if trusted_sample is None and selected is not None:
        sel_cand = next((c for c in candidates
                         if c.get("candidate_fit_id") == selected), None)
        if sel_cand is not None:
            ss = sel_cand.get("effective_sample_id")
            trusted_sample = ss if isinstance(ss, str) and ss else None
    return {
        "decision_id": _decision_id(run_id, iteration_id, snapshot_id, rules_version),
        "run_id": run_id,
        "iteration_id": iteration_id,
        "tenant_id": trusted_tenant,
        "run_requester_id": trusted_requester,
        "declared_candidate_fit_id": declared_fit_id,
        "effective_sample_id": trusted_sample,
        "selected_effective_sample_id": trusted_sample,
        "rules_version": rules_version,
        "mode": mode,
        "run_disposition": disposition or "abstain",
        "selected_candidate_id": selected,
        "candidate_evaluations": candidate_evaluations,
        "rule_ids_fired": rules,
        "evidence_refs": consumed,
        "rejected_evidence": rejected,
        "evidence_snapshot_id": snapshot_id,
        "snapshot_hash": snapshot_hash_v,
        "evidence_hash": snapshot_hash_v,
        "recommended_action": recommended,
        "override_class": override_class,
        "robustness_required": robustness_required,
        "hard_block": hard_block,
        "eligible_for_override": bool(
            (disposition or "") == "rejected_recommendation"
            and override_class in OVR_CLASSES and not hard_block),
        "reason_codes": reasons,
        "watermark": WATERMARK_TEXT if (disposition or "") == "overridden_disputed" else None,
        "decided_at": None,  # recorded by host; never a rule input (AUTH-06)
    }


def _decision_id(run_id: str, iteration_id: str, snapshot_id: str,
                 rules_version: str) -> str:
    return "sen_" + _canon_hash([run_id, iteration_id, snapshot_id,
                                  rules_version])[:16]


def _snapshot_hash(consumed: list, snapshot_id: str) -> str:
    return _canon_hash({"snapshot": snapshot_id, "refs": consumed})


def _ineligible_reasons(ctx: dict, declared: dict | None) -> list[str]:
    """Deduped evidence_ineligible:<E-code> reasons for raw ctx evidence."""
    decl = ctx.get("declaration") if isinstance(ctx.get("declaration"), dict) else {}
    run_id = _text(decl.get("run_id")) or "unknown_run"
    iteration_id = _text(decl.get("iteration_id")) or "unknown_iteration"
    cands = ctx.get("candidates") if isinstance(ctx.get("candidates"), list) else []
    sample = None
    if isinstance(declared, dict):
        s = declared.get("effective_sample_id")
        sample = s if isinstance(s, str) and s else None
    if sample is None:
        sample = _candidate_sample([c for c in cands if isinstance(c, dict)])
    raw = ctx.get("evidence") if isinstance(ctx.get("evidence"), list) else []
    out: list[str] = []
    for rec in raw:
        if not isinstance(rec, dict):
            continue
        for code in _evidence_gate(rec, run_id, iteration_id, sample):
            reason = f"evidence_ineligible:{code}"
            if reason not in out:
                out.append(reason)
    return out or ["evidence_missing"]


def _eval_for(candidate_evaluations: list[dict], cid: Any) -> dict | None:
    for ev in candidate_evaluations:
        if ev.get("candidate_fit_id") == cid:
            return ev
    return None


def _mark(ev: dict | None, eligibility: str, reason: str, rule: str) -> None:
    if ev is None:
        return
    ev["eligibility"] = eligibility
    if reason and reason not in ev["reason_codes"]:
        ev["reason_codes"].append(reason)
    if rule and rule not in ev["rule_ids"]:
        ev["rule_ids"].append(rule)


def _int_or_none(v: Any) -> int | None:
    if isinstance(v, bool):
        return None
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


_ASYMMETRIC_VOLS = ("tarch", "gjr_garch", "egarch_asymmetric")
_SYMMETRIC_VOLS = ("arch", "garch", "egarch_symmetric")


def _variant_of(cand: dict) -> str:
    return _text(cand.get("model_variant_id"))


def _is_volatility(cand: dict) -> bool:
    return _variant_of(cand) in _SYMMETRIC_VOLS + _ASYMMETRIC_VOLS


def _is_asymmetric_vol(cand: dict) -> bool:
    return _variant_of(cand) in _ASYMMETRIC_VOLS


def _post_finding(eligible: list[dict], cand: dict, test_ids: set[str],
                  scope: str = "final_fit") -> str:
    """Factual ('pass'/'fail') finding for a candidate at final/candidate scope."""
    return _finding_of(eligible, test_ids, scope, cand.get("candidate_fit_id"))


def _post_critical(eligible: list[dict], cand: dict, test_ids: set[str],
                   scope: str = "final_fit") -> tuple[str, str] | None:
    return _critical(eligible, test_ids, scope, cand.get("candidate_fit_id"))


def _declared_terminal(mode: str, requires_order, requires_rank,
                       *, ambiguity: str | None = None,
                       rank_required_mathematically: bool) -> str:
    """Declared-mode split for order/rank ambiguity (INT-04/05/06, COIN-04/05/06).

    Returns 'abstain' (NO: order/rank mathematically required), 'ovr10'
    (computable/identified fit not premised on the disputed basis), or
    'search' (model_search -> abstain)."""
    if mode != "declared_model":
        return "search"
    if rank_required_mathematically:
        return "abstain"
    if requires_order in ("i0", "i1") or requires_rank:
        return "abstain"
    return "ovr10"


def _finish(ctx, eligible, declared, mode, alpha, eps, requires_order,
            requires_rank, rules, reasons, candidate_evaluations):
    """P2..P7 evaluation. Returns (disposition, recommended_action,
    override_class, selected_candidate_id, hard_block, robustness_required).
    Mutates rules/reasons/candidate_evaluations in place."""
    decl = ctx.get("declaration") if isinstance(ctx.get("declaration"), dict) else {}
    cands = [c for c in (ctx.get("candidates") or []) if isinstance(c, dict)]
    by_id = {c.get("candidate_fit_id"): c for c in cands
             if c.get("candidate_fit_id") is not None}
    declared_id = declared.get("candidate_fit_id") if isinstance(declared, dict) else None
    declared_variant = _variant_of(declared) if isinstance(declared, dict) else ""
    integration = ctx.get("integration") if isinstance(ctx.get("integration"), dict) else None
    cointegration = ctx.get("cointegration") if isinstance(ctx.get("cointegration"), dict) else None
    search_set_declared = _truthy(decl.get("search_set_declared")) or bool(cands)
    structural_objective = _truthy(decl.get("structural_objective"))
    # Blocker 4: the CommonSample is EXPLICITLY declared (ctx/declaration
    # common_sample_id) or UNIQUELY shared by every gated candidate. Never
    # "first candidate wins". Declared common_sample_id stamps on candidates
    # are honoured only when unanimous.
    explicit_common = (_text(ctx.get("common_sample_id"))
                       or _text(decl.get("common_sample_id")) or None)
    unanimous_declared = None
    declared_cs_values = set()
    for c in cands:
        cs = c.get("common_sample_id")
        if isinstance(cs, str) and cs:
            declared_cs_values.add(cs)
    if len(declared_cs_values) == 1:
        unanimous_declared = next(iter(declared_cs_values))
    shared_samples = set()
    for c in cands:
        es = c.get("effective_sample_id")
        if isinstance(es, str) and es and _truthy(c.get("common_sample")):
            shared_samples.add(es)
    unique_shared = next(iter(shared_samples)) if len(shared_samples) == 1 else None
    if explicit_common is not None:
        common_sample_id = explicit_common
    elif unanimous_declared is not None:
        common_sample_id = unanimous_declared
    elif unique_shared is not None:
        common_sample_id = unique_shared
    else:
        common_sample_id = None
    rank_required_mathematically = declared_variant in (
        "vecm", "structural_vecm", "svar") or bool(requires_rank)
    order_required_mathematically = (
        declared_variant in ("vecm", "structural_vecm") or requires_order in ("i0", "i1"))

    # Ordered-data premise (Blocker 1): time-series/panel declarations are
    # ordered; cross_section is not. When data_type is absent, orderedness is
    # inferred only from explicit ordered signals (integration record,
    # raw_series/transformed_series stage-1 evidence, period/entity roles);
    # absence of every signal keeps the legacy cross-section path eligible.
    decl_data_type = _text(decl.get("data_type")).lower()
    if decl_data_type in ("time_series", "timeseries", "panel"):
        ordered_data = True
    elif decl_data_type == "cross_section":
        ordered_data = False
    else:
        roles = decl.get("roles") if isinstance(decl.get("roles"), dict) else {}
        ordered_data = (
            integration is not None
            or _truthy(integration.get("ordered")) if isinstance(integration, dict) else False
            or any(isinstance(r, dict) and r.get("scope") in (
                "raw_series", "transformed_series") for r in eligible)
            or any(k in roles for k in ("time_key", "entity_key", "period")))

    def add_rule(r: str) -> None:
        if r not in rules:
            rules.append(r)

    def add_reason(r_: str) -> None:
        if r_ and r_ not in reasons:
            reasons.append(r_)

    def out(disp, rec, ovr, sel=None, block=False, robust=None):
        return (disp, rec, ovr, sel, block,
                list(robust) if robust else list(
                    ROBUSTNESS_BY_CLASS.get(ovr, [])) if ovr else [])

    # ---------------- P2: decision-critical evidence integrity ----------------
    # Final/candidate-fit scoped error/not_run on the declared fit is critical
    # (E-05). Preliminary-scope errors can only hard-block via HB-01 at P1.
    if mode == "declared_model" and declared is not None:
        for tid in ("white", "breusch_godfrey", "cusum_ols", "ljung_box",
                    "arch_lm"):
            crit = _post_critical(eligible, declared, {tid})
            if crit is not None:
                add_rule("E-05")
                add_reason(crit[0])
                _mark(_eval_for(candidate_evaluations, declared_id),
                      "ineligible_evidence", crit[0], "E-05")
                return out("abstain", "resolve_evidence", None)

    if not eligible and mode == "declared_model":
        # No current evidence at all: nothing can be endorsed.
        for r_ in _ineligible_reasons(ctx, declared):
            add_reason(r_)
        add_rule("E-01")
        return out("abstain", "resolve_evidence", None)
    if not eligible and mode == "model_search" and not search_set_declared:
        add_rule("SEL-06")
        add_reason("search_set_undeclared")
        return out("abstain", "resolve_evidence", None)

    # ---------------- P3: INT / COIN ----------------
    # Integration classification is consumed as determined upstream (05);
    # the Sentinel never re-derives it. Sensitivity reversal / break
    # provisional downgrades are recorded flags on the integration record.
    classification = None
    sensitivity_reversed = False
    provisional_break = False
    if isinstance(integration, dict):
        classification = integration.get("classification")
        sensitivity_reversed = _truthy(integration.get("sensitivity_reversed"))
        provisional_break = _truthy(integration.get("provisional_break"))
    if classification not in ("i0", "i1", "mixed", "unclassified"):
        classification = "unclassified" if integration is not None else None

    def p3_outcome(rule: str, reason: str, declared_rec: str | None,
                   declared_ovr: str | None, *, abstain_reason: str | None = None,
                   rank_required: bool = False,
                   order_required: bool = False) -> tuple | None:
        """INT/COIN declared/search split helper. Returns outcome tuple."""
        add_rule(rule)
        add_reason(reason)
        if mode == "model_search":
            return out("abstain", declared_rec or "resolve_evidence", None)
        ev = _eval_for(candidate_evaluations, declared_id)
        if rank_required or order_required or rank_required_mathematically:
            _mark(ev, "ineligible_evidence", reason, rule)
            return out("abstain", declared_rec or "new_run_declaration", None)
        if requires_order in ("i0", "i1") or requires_rank:
            _mark(ev, "ineligible_evidence", reason, rule)
            return out("abstain", declared_rec or "new_run_declaration", None)
        _mark(ev, "ineligible_gate_failed", reason, rule)
        return out("rejected_recommendation", declared_rec, declared_ovr)

    # INT-06: credible relevant break => dependent conclusions provisional.
    if provisional_break and classification is not None and classification != "unclassified":
        r_ = p3_outcome("INT-06", "integration_provisional_break",
                        "resolve_evidence", "OVR-10",
                        order_required=order_required_mathematically,
                        rank_required=rank_required_mathematically)
        if r_ is not None:
            return r_

    # COIN-06: integration unknown/unclassified/mixed with rank evidence
    # present => rank evidence ineligible for recommendation. Checked before
    # INT-05 so the precise rank reason wins when ranks were supplied.
    _coin_ranks_present = (
        isinstance(cointegration, dict)
        and (_int_or_none(cointegration.get("trace_rank")) is not None
             or _int_or_none(cointegration.get("maxeig_rank")) is not None))
    if _coin_ranks_present and classification in ("unclassified", "mixed"):
        return p3_outcome("COIN-06", "rank_without_integration",
                          "new_run_declaration", "OVR-10",
                          rank_required=rank_required_mathematically,
                          order_required=order_required_mathematically) or out(
                              "abstain", "resolve_evidence", None)

    # Blocker 1: ordered data with NO integration classification at all.
    # Cross-sectional levels fits remain eligible without I(d) evidence;
    # ordered levels fits cannot be endorsed (nor disputed via override)
    # when the integration order is simply unknown/missing.
    if classification is None and ordered_data:
        levels_variants_b1 = ("ols", "wls", "fixed_effects", "random_effects",
                              "pooled_ols")
        if mode == "declared_model" and declared_variant in levels_variants_b1:
            add_rule("INT-05")
            add_reason("integration_missing")
            _mark(_eval_for(candidate_evaluations, declared_id),
                  "ineligible_evidence", "integration_missing", "INT-05")
            return out("abstain", "resolve_evidence", None)
        if mode == "model_search" and any(
                _variant_of(c) in levels_variants_b1 for c in cands):
            add_rule("INT-05")
            add_reason("integration_missing")
            return out("abstain", "resolve_evidence", None)

    # INT-05: unclassified / conflicting / sensitivity-reversed classification.
    # On ordered data an unclassified order is a mathematical-basis failure
    # (NO override); the OVR-10 branch below is reached only off ordered data.
    if classification == "unclassified" or sensitivity_reversed:
        rule = "INT-05" if not sensitivity_reversed else "INT-05"
        split = _declared_terminal(
            mode, requires_order, requires_rank,
            ambiguity="integration_unclassified",
            rank_required_mathematically=(
                rank_required_mathematically or order_required_mathematically))
        if mode == "model_search":
            add_rule(rule)
            add_reason("integration_unclassified")
            return out("abstain", "resolve_evidence", None)
        ev = _eval_for(candidate_evaluations, declared_id)
        if split == "abstain" or ordered_data:
            add_rule(rule)
            add_reason("integration_unclassified")
            _mark(ev, "ineligible_evidence", "integration_unclassified", rule)
            return out("abstain", "new_run_declaration", None)
        add_rule(rule)
        add_reason("integration_unclassified")
        _mark(ev, "ineligible_gate_failed", "integration_unclassified", rule)
        return out("rejected_recommendation", "new_run_declaration", "OVR-10")

    # INT-04: mixed orders where a single order class is mathematically required.
    if classification == "mixed" and order_required_mathematically:
        add_rule("INT-04")
        add_reason("integration_mixed_unresolved")
        ev = _eval_for(candidate_evaluations, declared_id)
        _mark(ev, "ineligible_evidence", "integration_mixed_unresolved", "INT-04")
        return out("abstain", "new_run_declaration", None)
    if classification == "mixed" and mode == "model_search":
        add_rule("INT-04")
        add_reason("integration_mixed_unresolved")
        return out("abstain", "resolve_evidence", None)
    if classification == "mixed" and mode == "declared_model" and declared is not None:
        # Computable/identified levels fit not mathematically premised on a
        # single order class: ambiguity is overridable (INT-04 declared branch).
        add_rule("INT-04")
        add_reason("integration_mixed_unresolved")
        _mark(_eval_for(candidate_evaluations, declared_id),
              "ineligible_gate_failed", "integration_mixed_unresolved", "INT-04")
        return out("rejected_recommendation", "new_run_declaration", "OVR-10")

    # Levels-fit premise: declared/search candidates in levels OLS family.
    levels_variants = ("ols", "wls", "fixed_effects", "random_effects",
                       "pooled_ols")
    declared_is_levels = declared_variant in levels_variants
    judgement_candidates = [declared] if mode == "declared_model" and declared else \
        [c for c in cands if _variant_of(c) in levels_variants]
    has_levels_judgement = bool(judgement_candidates)

    # COIN validity preamble inputs.
    k = _int_or_none(cointegration.get("k")) if isinstance(cointegration, dict) else None
    trace_rank = _int_or_none(cointegration.get("trace_rank")) if isinstance(cointegration, dict) else None
    maxeig_rank = _int_or_none(cointegration.get("maxeig_rank")) if isinstance(cointegration, dict) else None
    deterministics_mapped = _truthy(cointegration.get("deterministics_mapped")) if isinstance(cointegration, dict) else False
    k_ar_diff = _int_or_none(cointegration.get("k_ar_diff")) if isinstance(cointegration, dict) else None
    p_levels = _int_or_none(cointegration.get("p")) if isinstance(cointegration, dict) else None
    cointegration_supplied = isinstance(cointegration, dict)
    kar_diff_ok = (k_ar_diff is None or p_levels is None or k_ar_diff == p_levels - 1)
    ranks_agree = trace_rank is not None and maxeig_rank is not None and trace_rank == maxeig_rank
    admitted_rank = trace_rank if (ranks_agree and classification == "i1"
                                   and not sensitivity_reversed
                                   and not provisional_break
                                   and deterministics_mapped and kar_diff_ok) else None

    # COIN-06: integration unknown => rank evidence ineligible.
    if cointegration_supplied and classification in ("unclassified", "mixed") and (
            trace_rank is not None or maxeig_rank is not None):
        return p3_outcome("COIN-06", "rank_without_integration",
                          "new_run_declaration", "OVR-10") or out(
                              "abstain", "resolve_evidence", None)

    # COIN-05: trace != max-eigen (or sensitivity reversal) => rank conflict.
    # Declared non-rank-requiring fit: OVR-10 (AE-20). Rank-requiring declared
    # variant / search: abstain, NO override.
    if classification == "i1" and cointegration_supplied and (
            (trace_rank is not None and maxeig_rank is not None and trace_rank != maxeig_rank)
            or sensitivity_reversed):
        if mode == "model_search":
            add_rule("COIN-05")
            add_reason("rank_conflict")
            return out("abstain", "resolve_evidence", None)
        ev = _eval_for(candidate_evaluations, declared_id)
        if rank_required_mathematically or requires_rank:
            add_rule("COIN-05")
            add_reason("rank_conflict")
            _mark(ev, "ineligible_evidence", "rank_conflict", "COIN-05")
            return out("abstain", "new_run_declaration", None)
        add_rule("COIN-05")
        add_reason("rank_conflict")
        _mark(ev, "ineligible_gate_failed", "rank_conflict", "COIN-05")
        return out("rejected_recommendation", "resolve_evidence", "OVR-10")

    # Blocker 1 (applicable systems): I(1) with an applicable cointegration
    # question but no rank evidence at all cannot endorse and cannot be
    # disputed past absent evidence. Checked before COIN-01 so the precise
    # rank_missing reason wins. Single-series (applicable False) stays INT-03.
    if (classification == "i1" and cointegration_supplied
            and trace_rank is None and maxeig_rank is None
            and not (cointegration.get("applicable") is False)):
        if _truthy(cointegration.get("applicable")) or k is not None:
            add_rule("COIN-03")
            add_reason("rank_missing")
            _mark(_eval_for(candidate_evaluations, declared_id),
                  "ineligible_evidence", "rank_missing", "COIN-03")
            return out("abstain", "resolve_evidence", None)

    # COIN-01: deterministics unmapped / k_ar_diff mismatch / exogenous-in-endogenous.
    exogenous_as_endogenous = _truthy(cointegration.get("strictly_exogenous_as_endogenous")) if isinstance(cointegration, dict) else False
    if classification == "i1" and cointegration_supplied and not (
            cointegration.get("applicable") is False) and (
            not deterministics_mapped or not kar_diff_ok or exogenous_as_endogenous):
        # Evidence ineligible for recommendation; decision-critical rank => abstain.
        # Non-rank-requiring declared fits fall to OVR-10 (declared branch).
        if mode == "model_search":
            add_rule("COIN-01")
            add_reason("rank_deterministics_unmapped")
            return out("abstain", "resolve_evidence", None)
        ev = _eval_for(candidate_evaluations, declared_id)
        if rank_required_mathematically or requires_rank:
            add_rule("COIN-01")
            add_reason("rank_deterministics_unmapped")
            _mark(ev, "ineligible_evidence", "rank_deterministics_unmapped", "COIN-01")
            return out("abstain", "new_run_declaration", None)
        add_rule("COIN-01")
        add_reason("rank_deterministics_unmapped")
        _mark(ev, "ineligible_gate_failed", "rank_deterministics_unmapped", "COIN-01")
        return out("rejected_recommendation", "resolve_evidence", "OVR-10")

    # INT-02/03 + COIN-02/03/04: admitted rank (or rank zero) vs levels declaration.
    if classification == "i1" and declared_is_levels and mode == "declared_model":
        if admitted_rank is not None and k is not None:
            if admitted_rank == 0:
                add_rule("COIN-03")
                add_rule("INT-03")
                add_reason("spurious_levels_risk")
                _mark(_eval_for(candidate_evaluations, declared_id),
                      "ineligible_gate_failed", "spurious_levels_risk", "INT-03")
                return out("rejected_recommendation",
                           "fit_differenced_representation", "OVR-01")
            if 1 <= admitted_rank < k:
                add_rule("COIN-02")
                add_rule("INT-02")
                add_reason("cointegrated_levels_ols")
                _mark(_eval_for(candidate_evaluations, declared_id),
                      "ineligible_gate_failed", "cointegrated_levels_ols", "INT-02")
                return out("rejected_recommendation",
                           "fit_cointegrated_system", "OVR-02")
            if admitted_rank == k:
                # COIN-04 full-rank conflict with all-I(1).
                ev = _eval_for(candidate_evaluations, declared_id)
                if rank_required_mathematically or requires_rank:
                    add_rule("COIN-04")
                    add_reason("rank_full_conflicts_all_i1")
                    _mark(ev, "ineligible_evidence",
                          "rank_full_conflicts_all_i1", "COIN-04")
                    return out("abstain", "new_run_declaration", None)
                add_rule("COIN-04")
                add_reason("rank_full_conflicts_all_i1")
                _mark(ev, "ineligible_gate_failed",
                      "rank_full_conflicts_all_i1", "COIN-04")
                return out("rejected_recommendation", "resolve_evidence", "OVR-10")
        elif cointegration_supplied and trace_rank is None and maxeig_rank is None:
            # I(1) levels with no rank evidence at all. Single-series /
            # explicitly-not-applicable systems are INT-03 (OVR-01); an
            # applicable system with missing rank evidence cannot endorse
            # (Blocker 1: abstain, reason rank_missing, NO override).
            if cointegration.get("applicable") is False:
                add_rule("INT-03")
                add_reason("spurious_levels_risk")
                _mark(_eval_for(candidate_evaluations, declared_id),
                      "ineligible_gate_failed", "spurious_levels_risk", "INT-03")
                return out("rejected_recommendation",
                           "fit_differenced_representation", "OVR-01")
            if cointegration.get("applicable") is True or k is not None:
                add_rule("COIN-03")
                add_reason("rank_missing")
                _mark(_eval_for(candidate_evaluations, declared_id),
                      "ineligible_evidence", "rank_missing", "COIN-03")
                return out("abstain", "resolve_evidence", None)
            add_rule("COIN-03")
            add_reason("rank_missing")
            _mark(_eval_for(candidate_evaluations, declared_id),
                  "ineligible_evidence", "rank_missing", "COIN-03")
            return out("abstain", "resolve_evidence", None)

    # COIN-04 for rank-requiring declared variants (VECM/SVEC at full rank or
    # rank zero) is a substitution/hard-adjacent abstention (HB-05 family):
    # the required interior rank cannot be established. Never an override.
    if mode == "declared_model" and declared_variant in ("vecm", "structural_vecm") and admitted_rank is not None and k is not None:
        if admitted_rank == 0 or admitted_rank == k:
            add_rule("COIN-03" if admitted_rank == 0 else "COIN-04")
            reason = "rank_zero_vecm_ineligible" if admitted_rank == 0 else "rank_full_conflicts_all_i1"
            add_reason(reason)
            _mark(_eval_for(candidate_evaluations, declared_id),
                  "ineligible_evidence", reason, "HB-05")
            return out("abstain", "new_run_declaration", None)

    # ---------------- P4: family gates ----------------
    # VOL: leverage before asymmetry (VOL-03/VOL-04) — ARCH-LM alone never
    # satisfies the leverage gate; wrong-fit/symmetric-EGARCH leverage evidence
    # is ineligible for the gate.
    def leverage_ok(symmetric_fit_id: str | None) -> bool:
        rec = _scoped(eligible, {"engle_ng", "engle_ng_signbias", "leverage"},
                      "candidate_fit", fit_id=symmetric_fit_id) if symmetric_fit_id else None
        if rec is None:
            rec = _scoped(eligible, {"engle_ng", "engle_ng_signbias", "leverage"},
                          "auxiliary_fit")
        if rec is None:
            return False
        if rec.get("execution") != "completed" or rec.get("finding") != "pass":
            return False
        settings = rec.get("settings") if isinstance(rec.get("settings"), dict) else {}
        if settings.get("symmetric_egarch_only"):
            return False
        return True

    # PAN-04: static estimator declared with lagged dependent variable.
    has_lagged_dep = _truthy(decl.get("has_lagged_dependent")) or _truthy(
        (declared or {}).get("has_lagged_dependent")) if isinstance(declared, dict) else _truthy(decl.get("has_lagged_dependent"))
    static_variants = ("fixed_effects", "random_effects", "pooled_ols")
    if mode == "declared_model" and declared_variant in static_variants and has_lagged_dep:
        add_rule("PAN-04")
        add_reason("static_with_lagged_outcome")
        _mark(_eval_for(candidate_evaluations, declared_id),
              "ineligible_gate_failed", "static_with_lagged_outcome", "PAN-04")
        return out("rejected_recommendation", "declare_dynamic_panel", "OVR-08")

    # PAN-01/02/03: Hausman. A valid rejection against the declared choice
    # disputes it (OVR-04). Invalid Hausman (inconclusive / invalid_reference /
    # robust-or-adjusted covariances) never directions a choice in search;
    # in declared mode the declared choice may proceed disputed (OVR-04).
    hausman_rec = _scoped(eligible, {"hausman"}, "auxiliary_fit")
    hausman_valid = False
    hausman_finding = ""
    hausman_invalid = False
    if hausman_rec is not None:
        settings_h = hausman_rec.get("settings") if isinstance(hausman_rec.get("settings"), dict) else {}
        robust_cov = settings_h.get("covariance") in (
            "robust", "adjusted", "hac") or _truthy(settings_h.get("robust_covariance"))
        if hausman_rec.get("execution") == "completed" and hausman_rec.get("finding") in ("pass", "fail") and not robust_cov and not hausman_rec.get("invalid_reference"):
            hausman_valid = True
            hausman_finding = hausman_rec["finding"]
        elif hausman_rec.get("finding") == "inconclusive" or hausman_rec.get("invalid_reference") or robust_cov:
            hausman_invalid = True

    declared_is_re = declared_variant == "random_effects"
    declared_is_fe = declared_variant == "fixed_effects"
    if hausman_valid and hausman_finding == "fail":
        # Rejection of RE-exogeneity null: RE ineligible (PAN-01).
        if declared_is_re:
            add_rule("PAN-01")
            add_reason("hausman_rejects_random_effects")
            _mark(_eval_for(candidate_evaluations, declared_id),
                  "ineligible_gate_failed", "hausman_rejects_random_effects", "PAN-01")
            return out("rejected_recommendation", "fit_fixed_effects", "OVR-04")
        if mode == "model_search":
            for ev in candidate_evaluations:
                cand = by_id.get(ev.get("candidate_fit_id"))
                if cand is not None and _variant_of(cand) == "random_effects":
                    _mark(ev, "ineligible_gate_failed",
                          "hausman_rejects_random_effects", "PAN-01")
            add_rule("PAN-01")
    elif hausman_valid and hausman_finding == "pass":
        add_rule("PAN-02")  # non-rejection recorded; never proof of exogeneity
    elif hausman_invalid:
        add_rule("PAN-03")
        if mode == "declared_model" and (declared_is_fe or declared_is_re):
            add_reason("hausman_invalid")
            _mark(_eval_for(candidate_evaluations, declared_id),
                  "ineligible_gate_failed", "hausman_invalid", "PAN-03")
            return out("rejected_recommendation", "declare_panel_choice", "OVR-04")
        if mode == "model_search":
            # Search abstains on FE/RE selection unless another candidate wins
            # without Hausman; handled at SEL by eliminating FE/RE.
            for ev in candidate_evaluations:
                cand = by_id.get(ev.get("candidate_fit_id"))
                if cand is not None and _variant_of(cand) in ("fixed_effects", "random_effects"):
                    _mark(ev, "ineligible_evidence", "hausman_invalid", "PAN-03")
            add_reason("hausman_invalid")

    # GMM-01..06 (declared Arellano-Bond/Panel-VAR; HB-06 for GMM-02 upstream).
    gmm_variants = ("arellano_bond", "panel_var")
    gmm_failures = []  # (rule, reason, override_class)
    if declared_variant in gmm_variants and mode == "declared_model" and isinstance(declared, dict):
        if not _truthy(declared.get("gmm_instruments_declared")):
            add_rule("GMM-01")
            add_reason("gmm_instruments_undeclared")
            _mark(_eval_for(candidate_evaluations, declared_id),
                  "ineligible_evidence", "gmm_instruments_undeclared", "GMM-01")
            return out("abstain", "new_run_declaration", None)
        ar1 = _post_finding(eligible, declared, {"gmm_ar1"}, scope="candidate_fit")
        ar2 = _post_finding(eligible, declared, {"gmm_ar2"}, scope="candidate_fit")
        overd = _post_finding(eligible, declared,
                              {"sargan", "hansen_j", "gmm_overid"}, scope="candidate_fit")
        weak = _post_finding(eligible, declared, {"weak_instruments"}, scope="candidate_fit")
        if ar2 == "fail":
            gmm_failures.append(("GMM-03", "gmm_ar2_reject", "OVR-09"))
        if ar1 == "pass":  # expected differenced-error AR(1) pattern absent
            gmm_failures.append(("GMM-03", "gmm_ar1_absent", "OVR-09"))
        if overd == "fail":
            gmm_failures.append(("GMM-04", "gmm_overid_reject", "OVR-09"))
        if weak == "fail" and _truthy(declared.get("gmm_weak_instruments")):
            gmm_failures.append(("GMM-06", "gmm_weak_instruments", "OVR-07"))
        elif weak == "fail":
            gmm_failures.append(("GMM-06", "gmm_weak_instruments", "OVR-07"))
        if _truthy(declared.get("gmm_two_step_uncorrected")):
            gmm_failures.append(("GMM-05", "gmm_inference_invalid", "OVR-09"))
        if gmm_failures:
            rule0, reason0, ovr0 = gmm_failures[0]
            add_rule(rule0)
            add_reason(reason0)
            _mark(_eval_for(candidate_evaluations, declared_id),
                  "ineligible_gate_failed", reason0, rule0)
            return out("rejected_recommendation", "respecify_gmm_declaration", ovr0)

    # VOL gates for declared volatility variants.
    if mode == "declared_model" and _is_volatility(declared or {}):
        if _is_asymmetric_vol(declared):
            sym_id = declared.get("symmetric_preliminary_fit_id")
            if not leverage_ok(sym_id if isinstance(sym_id, str) else None):
                add_rule("VOL-04")
                add_reason("leverage_unproven")
                _mark(_eval_for(candidate_evaluations, declared_id),
                      "ineligible_gate_failed", "leverage_unproven", "VOL-04")
                return out("abstain", "resolve_evidence", None)
            add_rule("VOL-03")
        if _truthy((declared or {}).get("volatility_infeasible")):
            add_rule("VOL-05")
            add_reason("volatility_infeasible")
            _mark(_eval_for(candidate_evaluations, declared_id),
                  "ineligible_gate_failed", "volatility_infeasible", "VOL-05")
            return out("abstain", "resolve_evidence", None)

    # XSEC-01 weakness / XSEC-02 domain flags already handled at P1 for HB-04;
    # weak instruments with order/rank satisfied disputes (OVR-07).
    if mode == "declared_model" and declared is not None and _truthy(declared.get("weak_instruments")) and not _truthy(declared.get("underidentified")):
        add_rule("XSEC-01")
        add_reason("weak_instruments")
        _mark(_eval_for(candidate_evaluations, declared_id),
              "ineligible_gate_failed", "weak_instruments", "XSEC-01")
        return out("rejected_recommendation", "strengthen_instruments", "OVR-07")

    # ---------------- P5/P6: selection + post-fit ----------------
    if mode == "declared_model":
        # P6 post-fit validation of the declared fit (final_fit scope).
        if not _truthy(declared.get("common_sample")) and declared.get("common_sample") is not None:
            # Declared fits outside search may stand alone; common-sample is a
            # SEL-01 ranking requirement, not a declared-mode gate.
            pass
        bg = _post_finding(eligible, declared, {"breusch_godfrey"})
        white = _post_finding(eligible, declared, {"white"})
        lb = _post_finding(eligible, declared, {"ljung_box", "multivariate_whiteness"})
        cusum = _post_finding(eligible, declared, {"cusum_ols", "cusum_recursive"})
        vif_rec = _scoped(eligible, {"variance_inflation"}, "design",
                          fit_id=declared_id)
        vif_value = None
        vif_infinite = False
        if vif_rec is not None and vif_rec.get("execution") == "completed":
            s = vif_rec.get("settings") if isinstance(vif_rec.get("settings"), dict) else {}
            vif_value = _num(s.get("max_vif"))
            if vif_value is None:
                vif_value = _num(vif_rec.get("statistic"))
            vif_infinite = _truthy(s.get("exact_collinearity")) or vif_rec.get("reason") == "exact_collinearity"
        if vif_infinite:
            add_rule("XSEC-03")
            add_reason("infinite_vif_rank_deficient")
            _mark(_eval_for(candidate_evaluations, declared_id),
                  "ineligible_hard", "infinite_vif_rank_deficient", "HB-01")
            return out("hard_blocked_nonestimable", "new_run_declaration", None, block=True)
        # POST-03 dominates POST-02 (W-10): whiteness/BG failure => reject.
        if bg == "fail" or lb == "fail":
            add_rule("POST-03")
            add_reason("dynamics_whiteness_failed")
            _mark(_eval_for(candidate_evaluations, declared_id),
                  "ineligible_gate_failed", "dynamics_whiteness_failed", "POST-03")
            return out("rejected_recommendation", "respecify_dynamics", "OVR-05")
        if cusum == "fail":
            add_rule("POST-06")
            add_reason("stability_flagged")
            _mark(_eval_for(candidate_evaluations, declared_id),
                  "ineligible_gate_failed", "stability_flagged", "POST-06")
            return out("rejected_recommendation", "stability_review", "OVR-06")
        if vif_value is not None and vif_value > 10 and structural_objective:
            add_rule("POST-05")
            add_reason("collinearity_review")
            _mark(_eval_for(candidate_evaluations, declared_id),
                  "ineligible_gate_failed", "collinearity_review", "POST-05")
            return out("rejected_recommendation", "review_collinearity", "OVR-03")
        warnings_: list[str] = []
        if white == "fail":
            add_rule("POST-02")
            warnings_.append("heteroskedasticity_robust_covariance")
        if vif_value is not None and 5 < vif_value <= 10:
            add_rule("POST-05")
            warnings_.append("vif_advisory")
        if vif_value is not None and vif_value > 10 and not structural_objective:
            add_rule("POST-05")
            warnings_.append("vif_review")
        # Advisory raw-series findings never block (P7).
        for ev in candidate_evaluations:
            if ev.get("candidate_fit_id") == declared_id:
                ev["eligibility"] = "eligible"
                ev["reason_codes"] = []
                ev["rank"] = 1
            elif ev.get("eligibility") == "eligible":
                pass
        for w_ in warnings_:
            add_reason(w_)
        if white == "fail":
            return out("endorsed_with_robust_covariance", None, None, declared_id)
        if warnings_:
            return out("endorsed_with_warnings", None, None, declared_id)
        return out("endorsed", None, None, declared_id)

    # model_search: eliminate ineligible, rank the rest on the common sample.
    if not search_set_declared:
        add_rule("SEL-06")
        add_reason("search_set_undeclared")
        for ev in candidate_evaluations:
            ev["eligibility"] = "ineligible_evidence"
            if "search_set_undeclared" not in ev["reason_codes"]:
                ev["reason_codes"].append("search_set_undeclared")
        return out("abstain", "resolve_evidence", None)

    # Seed evaluations for search candidates not yet gated.
    arch_rec = _scoped(eligible, {"arch_lm"}, "auxiliary_fit")
    arch_rejects = arch_rec is not None and arch_rec.get("execution") == "completed" and arch_rec.get("finding") == "fail"

    candidate_id_counts: dict[Any, int] = {}
    for cand in cands:
        cand_id = cand.get("candidate_fit_id")
        if cand_id is not None:
            try:
                candidate_id_counts[cand_id] = candidate_id_counts.get(cand_id, 0) + 1
            except TypeError:
                pass

    survivors: list[dict] = []
    for cand in cands:
        cid = cand.get("candidate_fit_id")
        ev = _eval_for(candidate_evaluations, cid)
        if ev is None:
            continue
        if candidate_id_counts.get(cid, 0) != 1:
            for dup_ev in candidate_evaluations:
                if dup_ev.get("candidate_fit_id") == cid:
                    _mark(dup_ev, "ineligible_evidence",
                          "duplicate_candidate_id", "SEL-06")
            continue
        if ev["eligibility"] in ("ineligible_hard", "ineligible_evidence",
                                 "ineligible_gate_failed"):
            continue
        # P1 eliminations in search.
        if not _truthy(cand.get("estimable")) or not _truthy(cand.get("identified")):
            _mark(ev, "ineligible_hard", "nonestimable_design", "HB-01")
            continue
        if not _truthy(cand.get("converged")) or cand.get("nonfinite_estimates"):
            _mark(ev, "ineligible_hard", "estimation_failure", "HB-02")
            continue
        if _truthy(cand.get("domain_violation")):
            _mark(ev, "ineligible_hard", "domain_impossibility", "HB-04")
            continue
        if _truthy(cand.get("instrument_count_exceeds_groups")):
            _mark(ev, "ineligible_hard", "gmm_instrument_count_exceeds_groups", "GMM-02")
            continue
        # SEL-01 common sample: search ranking requires the candidate to be
        # fit on the CommonSample; equal nobs on different rows never qualifies.
        cand_sample = cand.get("effective_sample_id")
        cand_common = cand.get("common_sample_id") or (
            cand_sample if _truthy(cand.get("common_sample")) else None)
        if not _truthy(cand.get("common_sample")) or cand_common != common_sample_id:
            _mark(ev, "ineligible_evidence", "noncommon_sample", "SEL-01")
            continue
        # SEL-03 whiteness admissibility (candidate scope; standardized for vol).
        wtest = {"ljung_box", "multivariate_whiteness"} if not _is_volatility(cand) else {"ljung_box"}
        wscope = "candidate_fit"
        wfind = _finding_of(eligible, wtest, wscope, cid)
        if _is_volatility(cand):
            wfind = _finding_of(eligible, {"ljung_box"}, "candidate_fit", cid)
        if wfind == "fail" or wfind == "":
            # Missing whiteness evidence cannot rank (fail closed, E-03/SEL-03).
            if wfind == "fail":
                _mark(ev, "ineligible_gate_failed", "whiteness_failed", "SEL-03")
            else:
                _mark(ev, "ineligible_evidence", "whiteness_missing", "SEL-03")
            continue
        # VOL-04 leverage gate precedes asymmetry ranking (fails closed).
        if _is_asymmetric_vol(cand):
            if not leverage_ok(None):
                _mark(ev, "ineligible_gate_failed", "leverage_unproven", "VOL-04")
                continue
            add_rule("VOL-03")
        if _truthy(cand.get("volatility_infeasible")):
            _mark(ev, "ineligible_gate_failed", "volatility_infeasible", "VOL-05")
            continue
        if arch_rejects and _is_volatility(cand) and not _truthy(cand.get("converged")):
            _mark(ev, "ineligible_gate_failed", "volatility_not_converged", "VOL-02")
            continue
        # POST-04 feasibility analogue already covered by converged/estimable.
        survivors.append(cand)

    if not survivors:
        # VOL-06 if the search was a volatility search, else SEL-06.
        has_vol = any(_is_volatility(c) for c in cands)
        if has_vol and arch_rejects:
            add_rule("VOL-06")
            add_reason("no_eligible_volatility_candidate")
            return out("abstain", "resolve_evidence", None)
        add_rule("SEL-06")
        add_reason("no_eligible_candidate")
        return out("abstain", "resolve_evidence", None)

    # Blocker 4 (comparability): likelihood conventions must agree among
    # survivors; mixed conventions make IC values incomparable.
    conventions = set()
    for c in survivors:
        conv = c.get("likelihood_convention")
        if isinstance(conv, str) and conv:
            conventions.add(conv)
    if len(conventions) > 1:
        add_rule("SEL-01")
        add_reason("likelihood_convention_mismatch")
        for cand in survivors:
            _mark(_eval_for(candidate_evaluations, cand.get("candidate_fit_id")),
                  "ineligible_evidence", "likelihood_convention_mismatch", "SEL-01")
        return out("abstain", "resolve_evidence", None)

    # SEL-04/05: BIC ascending on the common sample; fixed rounding buckets,
    # total order (bic_band, hqic, aic, parameter_count, candidate_id).
    def _sel_key(c: dict):
        bic = _num(c.get("bic"))
        band = _bic_band(bic, eps) if bic is not None else None
        hq = _num(c.get("hqic"))
        aic = _num(c.get("aic"))
        pc = _num(c.get("parameter_count"))
        cid = c.get("candidate_fit_id")
        # None criteria sort last within their component; candidate_id bytes last.
        return (0 if band is not None else 1, band if band is not None else 0,
                hq if hq is not None else float("inf"),
                aic if aic is not None else float("inf"),
                pc if pc is not None else float("inf"),
                str(cid).encode("utf-8") if isinstance(cid, str) else b"")

    # BIC is required for ranking eligibility (SEL-02 evidence); candidates
    # without BIC cannot win but remain listed.
    ranked = [c for c in survivors if _num(c.get("bic")) is not None and _bic_band(c.get("bic"), eps) is not None]
    if not ranked:
        add_rule("SEL-02")
        add_reason("no_eligible_candidate")
        for cand in survivors:
            _mark(_eval_for(candidate_evaluations, cand.get("candidate_fit_id")),
                  "ineligible_evidence", "bic_missing", "SEL-02")
        return out("abstain", "resolve_evidence", None)
    ranked.sort(key=_sel_key)
    for ev in candidate_evaluations:
        cand = by_id.get(ev.get("candidate_fit_id"))
        if cand in ranked:
            idx = ranked.index(cand)
            ev["eligibility"] = "eligible"
            ev["reason_codes"] = [r for r in ev["reason_codes"]
                                  if r not in ("noncommon_sample",)]
            ev["rank"] = idx + 1
        elif ev["eligibility"] == "eligible" and cand not in survivors:
            pass
        elif cand in survivors and cand not in ranked:
            _mark(ev, "ineligible_evidence", "bic_missing", "SEL-02")
    # Non-selected survivors keep eligibility 'eligible' with their rank;
    # gated-out candidates already marked. Normalise any leftover 'eligible'
    # without rank (e.g. seed) to ranked-out.
    for ev in candidate_evaluations:
        cand = by_id.get(ev.get("candidate_fit_id"))
        if cand in ranked:
            continue
        if ev["eligibility"] == "eligible":
            ev["eligibility"] = "ineligible_ranked_out"
            if "ranked_out" not in ev["reason_codes"]:
                ev["reason_codes"].append("ranked_out")
    best = ranked[0]
    add_rule("SEL-04")
    if len(ranked) > 1 and _sel_key(ranked[0])[0] == _sel_key(ranked[1])[0]:
        add_rule("SEL-05")
    return out("endorsed", None, None, best.get("candidate_fit_id"))


# ---------------------------------------------------------------------------
# Public seams: explain / override (compact conservative leaf implementations)
# ---------------------------------------------------------------------------

def _template_plan(decision: dict, intent: str) -> dict:
    """Deterministic template facts: every value slotted from the decision.

    Wording never asserts proof/guarantee/optimality (VAL-05) and never
    upgrades `abstain` into a recommendation.
    """
    disposition = decision.get("run_disposition") or "abstain"
    blocks = [{"kind": "disposition",
               "text": f"Disposition: {disposition}"}]
    if decision.get("selected_candidate_id") is not None:
        blocks.append({"kind": "fit_summary",
                       "text": "Selected candidate recorded."})
    if disposition == "abstain":
        blocks.append({"kind": "abstention_reason",
                       "text": "Sentinel abstained on current evidence."})
    if decision.get("robustness_required"):
        blocks.append({"kind": "robustness_note",
                       "text": "Robustness completions are required."})
    if decision.get("watermark"):
        blocks.append({"kind": "watermark_note",
                       "text": str(decision["watermark"])})
    return {"schema": PLAN_SCHEMA, "disposition_echo": disposition,
            "intent": intent, "blocks": blocks}


# Closed explanation-plan/1.0 schema (spec-sentinel §10.3 VAL-01): exactly
# these fields, every string drawn verbatim from a closed enum, no free text.
_PLAN_FIELDS = frozenset({
    "schema", "template_id", "phrasing_choices", "caveat_order", "fact_refs",
    "disposition_echo", "rank_echo", "model_echo", "watermark_echo",
})
_TEMPLATE_IDS = ("decision_summary", "diagnostics_summary", "model_choice",
                 "robustness_summary", "override_summary", "abstention_summary")
_PHRASING_IDS = ("disposition_reported_via_template",
                 "non_rejection_is_not_proof", "refit_required_by_default",
                 "abstention_is_not_a_failure")
_CAVEAT_IDS = ("inconclusive_consumed", "not_run_evidence", "not_applicable_evidence",
               "selection_honesty", "bounded_p_payload", "critical_values_only")
_DISPOSITIONS = ("endorsed", "endorsed_with_robust_covariance",
                 "endorsed_with_warnings", "rejected_recommendation",
                 "abstain", "hard_blocked_nonestimable", "overridden_disputed")


def _admitted_rank(decision: dict, snapshot: dict) -> int | None:
    """COIN-admitted rank for VAL-04 echo checks (None when not admitted)."""
    coin = snapshot.get("cointegration") if isinstance(snapshot, dict) else None
    integ = snapshot.get("integration") if isinstance(snapshot, dict) else None
    if not isinstance(coin, dict):
        return None
    if not (isinstance(integ, dict) and integ.get("classification") == "i1"):
        return None
    if _truthy(coin.get("sensitivity_reversed")) or _truthy(coin.get("provisional_break")):
        return None
    if not _truthy(coin.get("deterministics_mapped")):
        return None
    k_ar = _int_or_none(coin.get("k_ar_diff"))
    p_lev = _int_or_none(coin.get("p"))
    if k_ar is not None and p_lev is not None and k_ar != p_lev - 1:
        return None
    tr = _int_or_none(coin.get("trace_rank"))
    me = _int_or_none(coin.get("maxeig_rank"))
    kk = _int_or_none(coin.get("k"))
    if tr is None or me is None or tr != me:
        return None
    if kk is not None and not (0 <= tr <= kk):
        return None
    return tr


def _validated_provider_plan(plan: Any, decision: dict, snapshot: dict) -> bool:
    """VAL-01..VAL-06, all-or-nothing. Any failure rejects the whole plan."""
    if not isinstance(plan, dict):
        return False
    # VAL-01 schema: exact field set, closed enums only, no free text.
    if set(plan.keys()) != set(_PLAN_FIELDS):
        return False
    if plan.get("schema") != PLAN_SCHEMA:
        return False
    if plan.get("template_id") not in _TEMPLATE_IDS:
        return False
    if not isinstance(plan.get("phrasing_choices"), list) or not all(
            isinstance(x, str) and x in _PHRASING_IDS
            for x in plan["phrasing_choices"]):
        return False
    if not isinstance(plan.get("caveat_order"), list) or not all(
            isinstance(x, str) and x in _CAVEAT_IDS
            for x in plan["caveat_order"]):
        return False
    if not isinstance(plan.get("fact_refs"), list) or not all(
            isinstance(x, str) for x in plan["fact_refs"]):
        return False
    if plan.get("disposition_echo") not in _DISPOSITIONS:
        return False
    if not (plan.get("rank_echo") is None or isinstance(plan.get("rank_echo"), int)
            and not isinstance(plan.get("rank_echo"), bool)):
        return False
    if not (plan.get("model_echo") is None or isinstance(plan.get("model_echo"), str)):
        return False
    if not isinstance(plan.get("watermark_echo"), bool):
        return False
    # VAL-05 lexicon over the whole payload (defence in depth: the closed
    # enums above already exclude free text, but a hostile str subclass or
    # smuggled payload must still fail).
    try:
        blob = json.dumps(plan, sort_keys=True, default=str).lower()
    except (TypeError, ValueError):
        return False
    if any(word in blob for word in _FORBIDDEN_LEXICON):
        return False
    # VAL-02 citation closure: every fact_ref exists in the consumed snapshot.
    consumed = set(decision.get("evidence_refs") or [])
    if any(ref not in consumed for ref in plan["fact_refs"]):
        return False
    # Blocker 5: alpha agreement + canonical evidence hash. Every consumed
    # record carrying an alpha must agree with the decision alpha; the
    # decision's snapshot hash must equal the hash recomputed over the
    # canonical consumed evidence (not merely the reference list).
    dec_alpha = _num(decision.get("alpha"))
    snap_evs = [e for e in ((snapshot or {}).get("evidence") or [])
                if isinstance(e, dict)]
    for e in snap_evs:
        if e.get("diagnostic_id") in consumed:
            ra = _record_alpha(e)
            if ra is not None and dec_alpha is not None and ra != dec_alpha:
                return False
    stamped_hash = (decision.get("snapshot_hash") or decision.get("evidence_hash"))
    if stamped_hash is not None:
        if _canonical_evidence_hash(decision, snapshot) != stamped_hash:
            return False
    # VAL-04 echo equality (exact validated facts).
    disposition = decision.get("run_disposition") or "abstain"
    if plan.get("disposition_echo") != disposition:
        return False
    if plan.get("rank_echo") != _admitted_rank(decision, snapshot):
        return False
    # model_echo == selected/declared variant label or null under abstention.
    sel_id = decision.get("selected_candidate_id")
    expected_model = None
    if disposition != "abstain" and sel_id is not None:
        for cand in (snapshot.get("candidates") or []):
            if isinstance(cand, dict) and cand.get("candidate_fit_id") == sel_id:
                expected_model = _text(cand.get("model_variant_id")) or None
                break
    if plan.get("model_echo") != expected_model:
        return False
    if plan.get("watermark_echo") != (disposition == "overridden_disputed"):
        return False
    # VAL-06 authority: schema has no instruction fields (VAL-01); nothing
    # further can be encoded. VAL-03 numeric integrity: no numeric literals
    # other than rank_echo/type-checked fields exist in the closed schema.
    return True


# Blocker 5: recursively typed inference projection. Only these keys may
# survive, each with a strictly typed value; arbitrary strings/names/nested
# blobs are dropped. `construction`/`bound`/`reason` survive only when they
# are closed-enum tokens, never free text.
_INFERENCE_NUM_KEYS = ("value", "p_value", "statistic", "df")
_INFERENCE_LIST_KEYS = ("critical_values", "levels")
_INFERENCE_ENUM_KEYS = ("construction", "bound", "reason", "kind")
_INFERENCE_ALLOWED_KEYS = frozenset(
    _INFERENCE_NUM_KEYS + _INFERENCE_LIST_KEYS + _INFERENCE_ENUM_KEYS)
_INFERENCE_ENUM_VALUES = frozenset({
    "p_value", "p_bound", "critical_values", "none",
    "asymptotic_chi2", "mac(mackinnon)", "monte_carlo", "exact_conditional",
    "asymptotic_f", "brownian_bridge_asymptotic",
    "le_0.01", "ge_0.10", "le_0.05", "ge_0.05",
    "vif_has_no_p_value", "no_inferential_quantity",
})


def _typed_inference(inference: Any) -> dict | None:
    """Recursively typed inference projection (Blocker 5). Returns a dict
    containing ONLY allowlisted keys with typed values, or None."""
    if not isinstance(inference, dict):
        return None
    out: dict[str, Any] = {}
    for key in _INFERENCE_ALLOWED_KEYS:
        if key not in inference:
            continue
        val = inference[key]
        if key in _INFERENCE_NUM_KEYS:
            num = _num(val)
            if num is not None:
                out[key] = num
        elif key in _INFERENCE_LIST_KEYS:
            if isinstance(val, list):
                nums = [_num(v) for v in val]
                if all(n is not None for n in nums):
                    out[key] = nums
        elif key in _INFERENCE_ENUM_KEYS:
            if isinstance(val, str) and val in _INFERENCE_ENUM_VALUES:
                out[key] = val
    return out or None


def _record_alpha(rec: dict) -> float | None:
    settings = rec.get("settings") if isinstance(rec.get("settings"), dict) else {}
    for key in ("significance_level", "alpha"):
        v = _num(settings.get(key))
        if v is not None:
            return v
    return None


def _canonical_evidence_hash(decision: dict, snapshot: dict) -> str | None:
    """Recompute the snapshot hash over canonical consumed evidence records
    (Blocker 5). Falls back to the refs-based hash only when the snapshot
    carries no evidence records at all."""
    snap = snapshot if isinstance(snapshot, dict) else {}
    evs = [e for e in (snap.get("evidence") or []) if isinstance(e, dict)]
    consumed_refs = set(decision.get("evidence_refs") or [])
    consumed = [e for e in evs if e.get("diagnostic_id") in consumed_refs]
    snapshot_id = decision.get("evidence_snapshot_id")
    if not consumed:
        return _snapshot_hash(list(decision.get("evidence_refs") or []),
                              snapshot_id or "evs_unknown")
    canon = []
    for e in consumed:
        canon.append({
            "diagnostic_id": e.get("diagnostic_id"),
            "test_id": e.get("test_id"), "stage": e.get("stage"),
            "scope": e.get("scope"), "applicability": e.get("applicability"),
            "execution": e.get("execution"), "finding": e.get("finding"),
            "effective_sample_id": e.get("effective_sample_id"),
            "fit_id": e.get("fit_id"), "nobs": e.get("nobs"),
            "statistic": e.get("statistic"),
            "inference": _typed_inference(e.get("inference")),
            "significance_level": _record_alpha(e),
        })
    return _canon_hash({"snapshot": snapshot_id, "evidence": canon})


def _allowlisted_projection(decision: dict, snapshot: Any, intent: str) -> dict:
    """The ONLY payload an AI renderer may see (§10.2): slotted facts from
    eligible/current evidence, role aliases only, no rows/columns/actors/
    justification text. Raw snapshot evidence is never forwarded."""
    disposition = decision.get("run_disposition") or "abstain"
    snap = snapshot if isinstance(snapshot, dict) else {}
    evs = [e for e in (snap.get("evidence") or []) if isinstance(e, dict)]
    consumed_refs = list(decision.get("evidence_refs") or [])
    consumed = [e for e in evs if e.get("diagnostic_id") in set(consumed_refs)]
    integ = snap.get("integration") if isinstance(snap.get("integration"), dict) else {}
    coin = snap.get("cointegration") if isinstance(snap.get("cointegration"), dict) else {}
    projection = {
        "schema": PLAN_SCHEMA, "intent": intent,
        "sentinel_decision": {
            "run_disposition": disposition,
            "reason_codes": list(decision.get("reason_codes") or []),
            "rule_ids_fired": list(decision.get("rule_ids_fired") or []),
            "rules_version": decision.get("rules_version") or RULES_VERSION,
            "override_class": decision.get("override_class"),
            "watermark": (WATERMARK_TEXT if disposition == "overridden_disputed" else None),
            "recommended_action": decision.get("recommended_action"),
        },
        "integration_classification": integ.get("classification"),
        "admitted_rank": _admitted_rank(decision, snap),
        "trace_rank": coin.get("trace_rank") if isinstance(coin, dict) else None,
        "maxeig_rank": coin.get("maxeig_rank") if isinstance(coin, dict) else None,
        "evidence": [{
            "test_id": e.get("test_id"), "stage": e.get("stage"),
            "scope": e.get("scope"), "applicability": e.get("applicability"),
            "execution": e.get("execution"), "finding": e.get("finding"),
            "significance_level": _record_alpha(e),
            "inference": _typed_inference(e.get("inference")),
            "nobs": e.get("nobs") if isinstance(e.get("nobs"), (int, float))
            and not isinstance(e.get("nobs"), bool) else None,
            "effective_sample_id": e.get("effective_sample_id"),
            "statistic": _num(e.get("statistic")),
        } for e in consumed],
        "evidence_count": len(consumed),
        "evidence_snapshot_id": decision.get("evidence_snapshot_id"),
        "snapshot_hash": decision.get("snapshot_hash"),
    }
    return projection


def explain(decision: dict, snapshot: Any = None, intent: str = "decision",
            provider: Callable | None = None) -> dict:
    """Deterministic template always available; optional AI plan proposal.

    The provider receives ONLY the allowlisted projection (§10.2) -- never
    raw rows, column names, actor ids, or justification text. provider=None
    never calls anything. Validation is all-or-nothing (VAL-01..VAL-06):
    any schema/citation/numeric/echo/lexicon/authority failure rejects the
    whole plan and falls back to the template for the same decision.
    """
    dec = copy.deepcopy(decision) if isinstance(decision, dict) else {}
    snap = copy.deepcopy(snapshot) if isinstance(snapshot, dict) else {}
    safe_intent = intent if intent in _INTENTS else "decision"
    disposition = dec.get("run_disposition") or "abstain"
    watermark = WATERMARK_TEXT if disposition == "overridden_disputed" else None
    base = {"decision_id": dec.get("decision_id"),
            "run_id": dec.get("run_id"), "iteration_id": dec.get("iteration_id"),
            "rules_version": dec.get("rules_version"),
            "intent": safe_intent, "watermark": watermark,
            "disposition": disposition,
            "evidence_snapshot_id": dec.get("evidence_snapshot_id"),
            "snapshot_hash": dec.get("snapshot_hash")}
    if provider is None:
        return {**base, "renderer_id": "deterministic_template",
                "fallback_used": False, "fallback_reason": None,
                "validation": "pass",
                "plan": _template_plan(dec, safe_intent)}
    projection = _allowlisted_projection(dec, snap, safe_intent)
    try:
        plan = provider(copy.deepcopy(projection))
    except Exception:  # any provider failure -> template fallback
        plan = None
    if _validated_provider_plan(plan, dec, snap):
        return {**base, "renderer_id": "provider", "fallback_used": False,
                "fallback_reason": None, "validation": "pass", "plan": plan,
                "plan_hash": _canon_hash(plan)}
    return {**base, "renderer_id": "deterministic_template",
            "fallback_used": True, "fallback_reason": "validation_failed",
            "validation": "rejected",
            "plan": _template_plan(dec, safe_intent)}


def _override_reject(code: str, decision: dict, cls: Any = None) -> dict:
    return {"status": "rejected", "error": code, "code": code,
            "override_class": cls if cls is not None else decision.get("override_class"),
            "decision_id": decision.get("decision_id"),
            "hard_block": bool(decision.get("hard_block")),
            "active": False}


def _run_requester(dec: dict) -> str | None:
    for key in ("run_requester_id", "created_by", "requester_id"):
        v = dec.get(key)
        if isinstance(v, str) and v:
            return v
    return None


def _decision_candidate(dec: dict) -> Any:
    """Candidate the override would activate: selected, else declared, else
    the fist eligible evaluation's candidate (declared-mode disputed fit)."""
    if dec.get("overridden_candidate_id") is not None:
        return dec.get("overridden_candidate_id")
    if dec.get("selected_candidate_id") is not None:
        return dec.get("selected_candidate_id")
    if dec.get("declared_candidate_fit_id") is not None:
        return dec.get("declared_candidate_fit_id")
    for ev in (dec.get("candidate_evaluations") or []):
        if isinstance(ev, dict):
            return ev.get("candidate_fit_id")
    return None


def request_override(decision: dict, request: dict, principal: dict) -> dict:
    """Pending override record; validation order per hosted §16.1:
    run/tenant -> stale snapshot -> HARD_BLOCK -> NOT_ELIGIBLE ->
    justification/acknowledgement -> authority (researcher grant, scoped
    tenant, distinct-approver policy) -> stale binding.

    Authority: only a `researcher` (or admin) principal in the run's tenant
    may override; AI/UI/engine actors never hold override authority
    (AUTH-03). Self-approval by the run requester is permitted and recorded
    (`self_approved: true`); a tenant `override.distinct_approver` policy
    forbids it. A hard block can never be bypassed. Inputs are not mutated.
    """
    dec = copy.deepcopy(decision) if isinstance(decision, dict) else {}
    req = copy.deepcopy(request) if isinstance(request, dict) else {}
    prin = copy.deepcopy(principal) if isinstance(principal, dict) else {}
    cls = req.get("override_class") or dec.get("override_class")

    def reject(code: str, **extra: Any) -> dict:
        rec = _override_reject(code, dec, cls)
        rec.update(extra)
        return rec

    # Scoped identity: tenant binding fails closed (Blocker 2). The decision
    # must carry the trusted tenant stamp; a missing stamp or a principal
    # tenant mismatch is FORBIDDEN -- never defaulted to the caller.
    dec_tenant = _text(dec.get("tenant_id")) or None
    prin_tenant = _text(prin.get("tenant_id")) or None
    actor = _text(prin.get("actor_id")) or _text(req.get("actor_id"))
    role = _text(prin.get("role"))
    if not dec_tenant or not prin_tenant or prin_tenant != dec_tenant:
        return reject("FORBIDDEN")
    if dec.get("hard_block"):
        return reject("HARD_BLOCK")
    if not dec.get("eligible_for_override") \
            or dec.get("run_disposition") != "rejected_recommendation" \
            or cls not in OVR_CLASSES \
            or (dec.get("override_class") and cls != dec.get("override_class")):
        return reject("NOT_ELIGIBLE")
    justification = _text(req.get("justification_text") or req.get("justification")).strip()
    # Hosted §16.1(5): justification >= 20 chars; acknowledgement exactly the
    # code published for this decision/class. The system never pre-fills.
    if len(justification) < 20:
        return reject("INVALID_JUSTIFICATION")
    if req.get("acknowledgement_code") != ACK_BY_CLASS.get(cls):
        return reject("INVALID_ACKNOWLEDGEMENT")
    # Authority (hosted §16.1(6), sentinel §9.3): researcher grant required;
    # AI/UI/engine actors never qualify.
    if not actor or role not in ("researcher", "tenant_admin", "admin"):
        return reject("FORBIDDEN")
    if req.get("actor_id") and prin.get("actor_id") \
            and req.get("actor_id") != prin.get("actor_id"):
        return reject("FORBIDDEN")
    requester = _run_requester(dec)
    self_approved = bool(requester is not None and actor == requester)
    distinct_required = _truthy(prin.get("override_distinct_approver")) \
        or _truthy(dec.get("override_distinct_approver"))
    if distinct_required and self_approved:
        return reject("FORBIDDEN")
    # Exact identity binding (Blocker 3): decision id (either wire name),
    # evidence hash (either wire name), snapshot id, candidate fit, and
    # effective sample are ALL required and must equal the stamped decision.
    # Missing or mismatched identity is STALE_BINDING -- never an
    # unbound pending record (hosted §16.1(2)/§15.5).
    bound_decision_id = dec.get("decision_id")
    bound_snapshot_hash = (dec.get("snapshot_hash") or dec.get("evidence_hash"))
    bound_snapshot_id = dec.get("evidence_snapshot_id")
    bound_candidate = _decision_candidate(dec)
    bound_sample = (dec.get("effective_sample_id")
                    or dec.get("selected_effective_sample_id"))
    req_decision = (req.get("sentinel_decision_id") or req.get("decision_id"))
    req_hash = (req.get("evidence_hash") or req.get("snapshot_hash"))
    req_snap = req.get("evidence_snapshot_id")
    req_cand = req.get("candidate_fit_id")
    req_sample = req.get("effective_sample_id")
    if (not bound_decision_id or req_decision != bound_decision_id
            or not bound_snapshot_hash or req_hash != bound_snapshot_hash
            or not bound_snapshot_id or req_snap != bound_snapshot_id
            or not bound_candidate or req_cand != bound_candidate
            or not bound_sample or req_sample != bound_sample):
        return reject("STALE_BINDING")
    candidate_id = bound_candidate
    robust = list(dec.get("robustness_required")
                  or ROBUSTNESS_BY_CLASS.get(cls, []))
    rec = {"status": "pending", "state": "pending", "active": False,
           "hard_block": False, "override_class": cls, "actor_id": actor,
           "self_approved": self_approved, "self_override": self_approved,
           "decision_id": bound_decision_id,
           "sentinel_decision_id": bound_decision_id,
           "candidate_fit_id": candidate_id,
           "effective_sample_id": bound_sample,
           "run_id": dec.get("run_id"),
           "iteration_id": dec.get("iteration_id"),
           "tenant_id": dec_tenant,
           "snapshot_hash": bound_snapshot_hash,
           "evidence_hash": bound_snapshot_hash,
           "evidence_snapshot_id": bound_snapshot_id,
           "rules_version": dec.get("rules_version") or RULES_VERSION,
           "justification_text": justification,
           "acknowledgement_code": req.get("acknowledgement_code"),
           "robustness_required": robust,
           "robustness_plan": list(robust),
           "watermark": None}
    return rec


def _completed_robustness(outcomes: Any, bound_candidate: Any,
                            bound_decision: Any, bound_snapshot: Any = None,
                            bound_hash: Any = None, bound_sample: Any = None) -> set[str]:
    """Names of robustness checks completed AND fully bound to the original
    candidate + decision + snapshot/hash + sample (hosted §16.2, Blocker 3).

    Only typed dict outcomes count: execution == "completed" plus exact
    candidate_fit_id, decision_id, evidence_snapshot_id, snapshot/evidence
    hash and effective_sample_id equal to the bound values. Bare strings,
    booleans, "completed" markers, or partially-bound records never count.
    A completed check with an adverse finding still completes.
    """
    done: set[str] = set()

    def _counts(name: Any, outcome: Any) -> None:
        if not isinstance(name, str) or not name:
            return
        if not isinstance(outcome, dict):
            return
        if outcome.get("execution") != "completed":
            return
        if bound_candidate is not None and outcome.get("candidate_fit_id") != bound_candidate:
            return
        odec = outcome.get("decision_id") or outcome.get("sentinel_decision_id")
        if bound_decision is not None and odec != bound_decision:
            return
        if bound_snapshot is not None and outcome.get("evidence_snapshot_id") != bound_snapshot:
            return
        ohash = outcome.get("snapshot_hash") or outcome.get("evidence_hash")
        if bound_hash is not None and ohash != bound_hash:
            return
        if bound_sample is not None and outcome.get("effective_sample_id") != bound_sample:
            return
        done.add(name)

    if isinstance(outcomes, dict):
        for k, v in outcomes.items():
            _counts(k, v)
    elif isinstance(outcomes, list):
        for item in outcomes:
            if isinstance(item, dict):
                _counts(item.get("name") or item.get("id")
                        or item.get("robustness_required") or item.get("requirement"),
                        item)
    return done


def promote_override(override: dict, decision: dict, outcomes: Any) -> dict:
    """Activate only when every required robustness check completed on the
    same candidate/decision (hosted §16.2, sentinel §9.3).

    Returns a copy; inputs are not mutated. Hard blocks stay blocked;
    incomplete robustness leaves the override pending (host may later reject
    it as `robustness_incomplete`); a bound-to-other-candidate completion
    never activates. Activation attaches the exact watermark string and
    leaves the original SentinelDecision unchanged.
    """
    ovr = copy.deepcopy(override) if isinstance(override, dict) else {}
    dec = copy.deepcopy(decision) if isinstance(decision, dict) else {}
    if dec.get("hard_block") or ovr.get("hard_block"):
        ovr.update(status="rejected", state="rejected", error="HARD_BLOCK",
                   active=False, watermark=None)
        return ovr
    if ovr.get("status") not in (None, "pending"):
        return ovr
    if ovr.get("error") in ("HARD_BLOCK", "NOT_ELIGIBLE"):
        ovr["active"] = False
        return ovr
    required = list(dec.get("robustness_required")
                    or ovr.get("robustness_required")
                    or ROBUSTNESS_BY_CLASS.get(ovr.get("override_class"), []))
    if not required:
        ovr.update(status="rejected", state="rejected",
                   error="NO_ROBUSTNESS_REQUIREMENTS", active=False,
                   watermark=None)
        return ovr
    bound_candidate = ovr.get("candidate_fit_id") or _decision_candidate(dec)
    bound_decision = (ovr.get("decision_id") or ovr.get("sentinel_decision_id")
                      or dec.get("decision_id"))
    bound_snapshot = (ovr.get("evidence_snapshot_id")
                      or dec.get("evidence_snapshot_id"))
    bound_hash = (ovr.get("snapshot_hash") or ovr.get("evidence_hash")
                  or dec.get("snapshot_hash") or dec.get("evidence_hash"))
    bound_sample = (ovr.get("effective_sample_id")
                    or dec.get("effective_sample_id")
                    or dec.get("selected_effective_sample_id"))
    # Fail closed when the override/decision pair lacks exact identity:
    # an unbound override can never activate (Blocker 3).
    if (not bound_candidate or not bound_decision or not bound_snapshot
            or not bound_hash or not bound_sample
            or (ovr.get("decision_id") and ovr.get("decision_id") != dec.get("decision_id"))
            or (ovr.get("candidate_fit_id") and _decision_candidate(dec) is not None
                and ovr.get("candidate_fit_id") != _decision_candidate(dec))):
        ovr.update(status="pending", state="pending", active=False,
                   watermark=None,
                   robustness_missing=list(required))
        return ovr
    done = _completed_robustness(outcomes, bound_candidate, bound_decision,
                                 bound_snapshot, bound_hash, bound_sample)
    missing = [r for r in required if r not in done]
    ovr["robustness_required"] = required
    ovr["robustness_completed"] = [r for r in required if r in done]
    ovr["robustness_missing"] = missing
    ovr["candidate_fit_id"] = bound_candidate
    if missing:
        ovr.update(status="pending", state="pending", active=False,
                   watermark=None)
    else:
        ovr.update(status="active", state="active", active=True, error=None,
                   watermark=WATERMARK_TEXT)
    return ovr
