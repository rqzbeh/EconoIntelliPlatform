"""Behavior tests for econo.sentinel through its public seams only.

Run with PYTHONPATH=econointelli via .local/econo-probe/Scripts/python.exe.
"""
from econo.sentinel import (  # noqa: E402  (helper only stamps fixture hashes)
    _canonical_evidence_hash,
    decide,
    explain,
    promote_override,
    request_override,
)


def diag(**kw):
    d = {
        "diagnostic_id": "diag_1",
        "run_id": "run_1",
        "iteration_id": "it_1",
        "effective_sample_id": "es_1",
        "fit_id": None,
        "stage": 1,
        "test_id": "adf",
        "applicability": "applicable",
        "execution": "completed",
        "finding": "pass",
        "currency": "current",
        "null_hypothesis": "unit root",
        "settings": {"case": "constant", "alpha": 0.05},
        "inference": {"kind": "p_value", "value": 0.01},
        "computed_at": "2026-01-01T00:00:00Z",
    }
    d.update(kw)
    return d


def cand(**kw):
    c = {
        "candidate_fit_id": "fit_1",
        "model_variant_id": "ols",
        "converged": True,
        "estimable": True,
        "identified": True,
        "common_sample": True,
        "effective_sample_id": "es_1",
    }
    c.update(kw)
    return c


def decision(**kw):
    d = {
        "decision_id": "sen_1",
        "run_id": "run_1",
        "iteration_id": "it_1",
        "mode": "declared_model",
        "rules_version": "sentinel-rules/1.0",
        "evidence_snapshot_id": "evs_1",
        "snapshot_hash": "abc123",
    }
    d.update(kw)
    return d


def declared_ctx(**kw):
    ctx = {
        "declaration": {
            "run_id": "run_1",
            "iteration_id": "it_1",
            "mode": "declared_model",
            "declared_candidate_fit_id": "fit_1",
            "declared_variant_id": "ols",
            "roles": {"dependent": "y", "regressors": ["x1"]},
            "requires_order": None,
            "requires_rank": None,
            "structural_objective": False,
        },
        "evidence": [diag()],
        "candidates": [cand()],
        "evidence_snapshot_id": "evs_1",
    }
    ctx.update(kw)
    return ctx


def test_declared_clean_candidate_endorsed():
    out = decide(declared_ctx())
    assert out["run_disposition"] == "endorsed"
    assert out["selected_candidate_id"] == "fit_1"
    assert out["recommended_action"] is None
    assert out["override_class"] is None
    assert out["evidence_refs"] == ["diag_1"]


def test_stale_superseded_evidence_cannot_endorse():
    out = decide(declared_ctx(evidence=[diag(currency="superseded")]))
    assert out["run_disposition"] == "abstain"
    assert out["reason_codes"] == ["evidence_ineligible:E-01"]
    assert "E-01" in out["rejected_evidence"][0]["codes"]


def test_explain_without_provider_uses_template_and_keeps_decision():
    d = decision(run_disposition="endorsed", rule_ids_fired=[],
                 selected_candidate_id="fit_1")
    out = explain(d, {"evidence": []}, intent="decision", provider=None)
    assert out["renderer_id"] == "deterministic_template"
    assert out["fallback_used"] is False
    assert out["plan"]["disposition_echo"] == "endorsed"
    assert out["watermark"] is None


# --- Batch 1: evidence binding (E-01/E-09/E-10), P1 hard blocks, P2 critical ---

def test_cross_run_evidence_ineligible_e10():
    out = decide(declared_ctx(evidence=[diag(run_id="run_other")]))
    assert out["run_disposition"] == "abstain"
    assert out["reason_codes"] == ["evidence_ineligible:E-10"]
    assert "E-10" in out["rejected_evidence"][0]["codes"]


def test_other_fit_candidate_evidence_cannot_drive_and_is_rejected():
    ev = diag(diagnostic_id="diag_white_other", test_id="white", stage=6,
              scope="candidate_fit", fit_id="fit_other", finding="fail")
    out = decide(declared_ctx(evidence=[diag(), ev]))
    assert out["run_disposition"] == "endorsed"
    assert out["evidence_refs"] == ["diag_1"]
    assert any(r["evidence_id"] == "diag_white_other" and "E-01" in r["codes"]
               for r in out["rejected_evidence"])


def test_declared_nonestimable_is_hard_blocked():
    out = decide(declared_ctx(candidates=[cand(estimable=False)]))
    assert out["run_disposition"] == "hard_blocked_nonestimable"
    assert out["hard_block"] is True
    assert out["eligible_for_override"] is False
    assert "HB-01" in out["rule_ids_fired"]


def test_declared_unidentified_weak_candidate_still_hard_blocked():
    out = decide(declared_ctx(candidates=[cand(
        identified=False, weak_instruments=True, underidentified=True)]))
    assert out["run_disposition"] == "hard_blocked_nonestimable"
    assert "HB-01" in out["rule_ids_fired"]
    assert out["eligible_for_override"] is False


def test_final_fit_white_error_forces_abstain_p2():
    ev = diag(diagnostic_id="diag_white_err", test_id="white", stage=6,
              scope="final_fit", fit_id="fit_1", execution="error",
              finding=None, inference={"kind": "none", "reason": "engine_error"})
    out = decide(declared_ctx(evidence=[diag(), ev]))
    assert out["run_disposition"] == "abstain"
    assert "evidence_error:white" in out["reason_codes"]
    assert "E-05" in out["rule_ids_fired"]


def test_kpss_exact_p_value_is_fabricated_evidence():
    ev = diag(test_id="kpss",
              inference={"kind": "p_value", "value": 0.008,
                         "construction": "interp"})
    out = decide(declared_ctx(evidence=[ev]))
    assert out["run_disposition"] == "abstain"
    assert out["reason_codes"] == ["evidence_ineligible:E-09"]


def test_search_with_no_candidates_abstains_undeclared():
    ctx = declared_ctx()
    ctx["declaration"] = {**ctx["declaration"], "mode": "model_search",
                          "declared_candidate_fit_id": None}
    ctx["candidates"] = []
    out = decide(ctx)
    assert out["run_disposition"] == "abstain"
    assert "search_set_undeclared" in out["reason_codes"]


# --- Batch 2: INT/COIN (I(1) + rank OLS override vs rank-requiring abstain) ---

def _ctx_i1(**kw):
    base = declared_ctx(integration={"classification": "i1"}, **kw)
    return base


def test_w1_levels_ols_i1_rank0_rejected_ovr01():
    out = decide(_ctx_i1(cointegration={
        "k": 2, "trace_rank": 0, "maxeig_rank": 0,
        "deterministics_mapped": True, "k_ar_diff": 1, "p": 2}))
    assert out["run_disposition"] == "rejected_recommendation"
    assert out["recommended_action"] == "fit_differenced_representation"
    assert out["override_class"] == "OVR-01"
    assert out["eligible_for_override"] is True
    assert out["rule_ids_fired"][:2] == ["COIN-03", "INT-03"]


def test_w3_levels_ols_i1_rank1_rejected_ovr02():
    out = decide(_ctx_i1(cointegration={
        "k": 3, "trace_rank": 1, "maxeig_rank": 1,
        "deterministics_mapped": True, "k_ar_diff": 1, "p": 2}))
    assert out["run_disposition"] == "rejected_recommendation"
    assert out["recommended_action"] == "fit_cointegrated_system"
    assert out["override_class"] == "OVR-02"


def test_w2_rank_conflict_declared_ols_ovr10_ae20():
    out = decide(_ctx_i1(cointegration={
        "k": 2, "trace_rank": 1, "maxeig_rank": 0,
        "deterministics_mapped": True, "k_ar_diff": 1, "p": 2}))
    assert out["run_disposition"] == "rejected_recommendation"
    assert out["override_class"] == "OVR-10"
    assert "rank_conflict" in out["reason_codes"]


def test_rank_conflict_declared_vecm_abstains_no_override():
    ctx = declared_ctx(candidates=[cand(model_variant_id="vecm")],
                       integration={"classification": "i1"},
                       cointegration={"k": 2, "trace_rank": 1, "maxeig_rank": 0,
                                      "deterministics_mapped": True,
                                      "k_ar_diff": 1, "p": 2})
    ctx["declaration"] = {**ctx["declaration"], "declared_variant_id": "vecm"}
    out = decide(ctx)
    assert out["run_disposition"] == "abstain"
    assert out["override_class"] is None
    assert out["eligible_for_override"] is False


def test_coin06_rank_without_integration_ineligible():
    out = decide(declared_ctx(
        integration={"classification": "unclassified"},
        cointegration={"k": 2, "trace_rank": 0, "maxeig_rank": 0}))
    assert out["run_disposition"] in ("abstain", "rejected_recommendation")
    assert "rank_without_integration" in out["reason_codes"]


def test_int05_unclassified_declared_ols_ovr10_not_abstain():
    # Computable levels OLS off ordered data (cross-section premise), order
    # unclassified: disputed, overridable. Ordered-data unclassified now
    # abstains (Blocker 1); see test_b1_ordered_levels_unclassified_*.
    ctx = declared_ctx(integration={"classification": "unclassified"})
    ctx["declaration"] = {**ctx["declaration"], "data_type": "cross_section"}
    out = decide(ctx)
    assert out["run_disposition"] == "rejected_recommendation"
    assert out["override_class"] == "OVR-10"
    assert "integration_unclassified" in out["reason_codes"]


def test_int04_mixed_declared_levels_ols_ovr10():
    out = decide(declared_ctx(integration={"classification": "mixed"}))
    assert out["run_disposition"] == "rejected_recommendation"
    assert out["override_class"] == "OVR-10"
    assert out["recommended_action"] == "new_run_declaration"
    assert "integration_mixed_unresolved" in out["reason_codes"]


# --- Blocker 1: unknown/missing I(d) on ordered data must abstain ---

def _ordered_declared_ctx(data_type="time_series", **kw):
    ctx = declared_ctx(**kw)
    ctx["declaration"] = {**ctx["declaration"], "data_type": data_type}
    return ctx


def test_b1_ordered_levels_missing_integration_abstains_not_endorses():
    out = decide(_ordered_declared_ctx())
    assert out["run_disposition"] == "abstain"
    assert "integration_missing" in out["reason_codes"]
    assert out["eligible_for_override"] is False
    assert out["selected_candidate_id"] is None


def test_b1_ordered_levels_unclassified_abstains_not_ovr10():
    out = decide(_ordered_declared_ctx(
        integration={"classification": "unclassified"}))
    assert out["run_disposition"] == "abstain"
    assert out["eligible_for_override"] is False
    assert "integration_unclassified" in out["reason_codes"]


def test_b1_cross_section_levels_without_integration_still_endorses():
    out = decide(_ordered_declared_ctx(data_type="cross_section"))
    assert out["run_disposition"] == "endorsed"
    assert out["selected_candidate_id"] == "fit_1"


def test_b1_i1_applicable_system_missing_rank_cannot_endorse():
    out = decide(_ctx_i1(cointegration={"k": 2, "applicable": True}))
    assert out["run_disposition"] == "abstain"
    assert "rank_missing" in out["reason_codes"]
    assert out["eligible_for_override"] is False


def test_b1_i1_single_series_not_applicable_stays_ovr01():
    out = decide(_ctx_i1(cointegration={"applicable": False}))
    assert out["run_disposition"] == "rejected_recommendation"
    assert out["override_class"] == "OVR-01"


# --- Batch 3: VOL leverage-before-asymmetry, PAN Hausman, GMM ---

def _vol_diag(test_id, finding, **kw):
    return diag(diagnostic_id=f"diag_{test_id}_{finding}", test_id=test_id,
                stage=5, scope="auxiliary_fit", finding=finding, fit_id=None, **kw)


def test_w5_arch_rejects_no_leverage_tarch_gated_out():
    ctx = {
        "declaration": {"run_id": "run_1", "iteration_id": "it_1",
                        "mode": "model_search", "declared_candidate_fit_id": None,
                        "declared_variant_id": None, "search_set_declared": True,
                        "requires_order": None, "requires_rank": None},
        "integration": {"classification": "i0"},
        "evidence": [_vol_diag("arch_lm", "fail"),
                     diag(diagnostic_id="diag_lb_g", test_id="ljung_box",
                          stage=6, scope="candidate_fit", fit_id="fit_g",
                          finding="pass"),
                     diag(diagnostic_id="diag_lb_t", test_id="ljung_box",
                          stage=6, scope="candidate_fit", fit_id="fit_t",
                          finding="pass")],
        "candidates": [cand(candidate_fit_id="fit_g", model_variant_id="garch",
                            bic=10.0, hqic=11.0, aic=12.0, parameter_count=3),
                       cand(candidate_fit_id="fit_t", model_variant_id="tarch",
                            bic=9.0, hqic=10.0, aic=11.0, parameter_count=4)],
        "evidence_snapshot_id": "evs_1",
    }
    out = decide(ctx)
    assert out["run_disposition"] == "endorsed"
    assert out["selected_candidate_id"] == "fit_g"
    evals = {e["candidate_fit_id"]: e for e in out["candidate_evaluations"]}
    assert evals["fit_t"]["eligibility"] == "ineligible_gate_failed"
    assert "leverage_unproven" in evals["fit_t"]["reason_codes"]


def test_declared_tarch_without_engle_ng_abstains_vol04():
    ctx = declared_ctx(candidates=[cand(candidate_fit_id="fit_t",
                                        model_variant_id="tarch")])
    ctx["declaration"] = {**ctx["declaration"], "declared_variant_id": "tarch",
                          "declared_candidate_fit_id": "fit_t"}
    out = decide(ctx)
    assert out["run_disposition"] == "abstain"
    assert "leverage_unproven" in out["reason_codes"]
    assert "VOL-04" in out["rule_ids_fired"]


def _hausman_ctx(variant, finding, **settings):
    ev = diag(diagnostic_id="diag_haus", test_id="hausman", stage=5,
              scope="auxiliary_fit", finding=finding,
              settings={"significance_level": 0.05, **settings})
    ctx = declared_ctx(evidence=[diag(), ev],
                       candidates=[cand(model_variant_id=variant)])
    ctx["declaration"] = {**ctx["declaration"], "declared_variant_id": variant}
    return ctx


def test_w6_declared_re_valid_hausman_rejects_ovr04():
    out = decide(_hausman_ctx("random_effects", "fail",
                              covariance="unadjusted_classical"))
    assert out["run_disposition"] == "rejected_recommendation"
    assert out["recommended_action"] == "fit_fixed_effects"
    assert out["override_class"] == "OVR-04"


def test_w7_declared_re_invalid_hausman_ovr04_not_hard():
    ev = diag(diagnostic_id="diag_haus", test_id="hausman", stage=5,
              scope="auxiliary_fit", finding="inconclusive",
              invalid_reference=True,
              inference={"kind": "none", "reason": "covariance_difference_not_psd"})
    ctx = declared_ctx(evidence=[diag(), ev],
                       candidates=[cand(model_variant_id="random_effects")])
    ctx["declaration"] = {**ctx["declaration"],
                          "declared_variant_id": "random_effects"}
    out = decide(ctx)
    assert out["run_disposition"] == "rejected_recommendation"
    assert out["override_class"] == "OVR-04"
    assert out["hard_block"] is False


def _gmm_ctx(**candkw):
    ctx = declared_ctx(candidates=[cand(
        candidate_fit_id="fit_ab", model_variant_id="arellano_bond",
        gmm_instruments_declared=True, **candkw)],
        evidence=[diag(),
                  diag(diagnostic_id="diag_ar2", test_id="gmm_ar2", stage=6,
                       scope="candidate_fit", fit_id="fit_ab", finding="fail",
                       inference={"kind": "p_value", "value": 0.01,
                                  "construction": "asymptotic_chi2"})])
    ctx["declaration"] = {**ctx["declaration"],
                          "declared_variant_id": "arellano_bond",
                          "declared_candidate_fit_id": "fit_ab"}
    return ctx


def test_w8_gmm_ar2_reject_declared_ovr09_not_hard():
    out = decide(_gmm_ctx())
    assert out["run_disposition"] == "rejected_recommendation"
    assert out["override_class"] == "OVR-09"
    assert "gmm_ar2_reject" in out["reason_codes"]
    assert out["hard_block"] is False


def test_ae22_gmm_instrument_overflow_hard_block_hb06():
    out = decide(_gmm_ctx(instrument_count_exceeds_groups=True))
    assert out["run_disposition"] == "hard_blocked_nonestimable"
    assert out["hard_block"] is True
    assert out["eligible_for_override"] is False
    assert "gmm_instrument_count_exceeds_groups" in out["reason_codes"]


# --- Batch 4: SEL common-sample BIC + whiteness, POST stability/robust ---

def _search_ctx(cands, evs, **declkw):
    return {
        "declaration": {"run_id": "run_1", "iteration_id": "it_1",
                        "mode": "model_search", "declared_candidate_fit_id": None,
                        "declared_variant_id": None, "search_set_declared": True,
                        "requires_order": None, "requires_rank": None, **declkw},
        "evidence": evs,
        "candidates": cands,
        "evidence_snapshot_id": "evs_1",
    }


def _lb(cid, finding):
    return diag(diagnostic_id=f"diag_lb_{cid}_{finding}", test_id="ljung_box",
                stage=6, scope="candidate_fit", fit_id=cid, finding=finding)


def test_w4_whiteness_rejecting_low_bic_loses():
    cands = [cand(candidate_fit_id="p4", model_variant_id="var", bic=100.0,
                  hqic=101.0, aic=102.0, parameter_count=5),
             cand(candidate_fit_id="p2", model_variant_id="var", bic=110.0,
                  hqic=111.0, aic=112.0, parameter_count=3)]
    out = decide(_search_ctx(cands, [_lb("p4", "fail"), _lb("p2", "pass")]))
    assert out["run_disposition"] == "endorsed"
    assert out["selected_candidate_id"] == "p2"
    evals = {e["candidate_fit_id"]: e for e in out["candidate_evaluations"]}
    assert evals["p4"]["eligibility"] == "ineligible_gate_failed"


def test_search_duplicate_candidate_ids_only_rank_duplicate_free_ids():
    duplicate = cand(candidate_fit_id="fit_dup", model_variant_id="var", bic=1.0,
                     hqic=1.0, aic=1.0, parameter_count=1)
    unique = cand(candidate_fit_id="fit_unique", model_variant_id="var", bic=99.0,
                  hqic=99.0, aic=99.0, parameter_count=9)
    out = decide(_search_ctx(
        [duplicate, dict(duplicate), unique],
        [_lb("fit_dup", "pass"), _lb("fit_unique", "pass")]))
    assert out["run_disposition"] == "endorsed"
    assert out["selected_candidate_id"] == "fit_unique"
    evals = [e for e in out["candidate_evaluations"]
             if e["candidate_fit_id"] == "fit_dup"]
    assert evals and all(e["eligibility"] == "ineligible_evidence" for e in evals)


def test_ae05_different_samples_equal_nobs_incomparable():
    c1 = cand(candidate_fit_id="a", model_variant_id="var", bic=50.0,
              hqic=51.0, aic=52.0, parameter_count=3, effective_sample_id="es_a")
    c2 = cand(candidate_fit_id="b", model_variant_id="var", bic=60.0,
              hqic=61.0, aic=62.0, parameter_count=3, effective_sample_id="es_b")
    evs = [_lb("a", "pass"), _lb("b", "pass")]
    evs[0] = {**evs[0], "effective_sample_id": "es_a"}
    evs[1] = {**evs[1], "effective_sample_id": "es_b"}
    out = decide(_search_ctx([c1, c2], evs))
    # Blocker 4: no declared common sample and samples differ => the set is
    # incomparable; never "first candidate wins". Search abstains.
    assert out["run_disposition"] == "abstain"
    assert "no_eligible_candidate" in out["reason_codes"]


def test_b4_explicit_common_sample_allows_ranking():
    c1 = cand(candidate_fit_id="a", model_variant_id="var", bic=50.0,
              hqic=51.0, aic=52.0, parameter_count=3, effective_sample_id="es_a",
              common_sample=True, common_sample_id="es_common")
    c2 = cand(candidate_fit_id="b", model_variant_id="var", bic=60.0,
              hqic=61.0, aic=62.0, parameter_count=3, effective_sample_id="es_b",
              common_sample=True, common_sample_id="es_common")
    evs = [_lb("a", "pass"), _lb("b", "pass")]
    evs[0] = {**evs[0], "effective_sample_id": "es_a"}
    evs[1] = {**evs[1], "effective_sample_id": "es_b"}
    out = decide(_search_ctx([c1, c2], evs, common_sample_id="es_common"))
    assert out["run_disposition"] == "endorsed"
    assert out["selected_candidate_id"] == "a"


def test_b4_mismatched_likelihood_conventions_incomparable():
    c1 = cand(candidate_fit_id="a", model_variant_id="var", bic=50.0,
              hqic=51.0, aic=52.0, parameter_count=3,
              likelihood_convention="conditional")
    c2 = cand(candidate_fit_id="b", model_variant_id="var", bic=60.0,
              hqic=61.0, aic=62.0, parameter_count=3,
              likelihood_convention="full")
    out = decide(_search_ctx([c1, c2], [_lb("a", "pass"), _lb("b", "pass")]))
    assert out["run_disposition"] == "abstain"
    assert "likelihood_convention_mismatch" in out["reason_codes"]


def _final_diag(test_id, finding, **kw):
    return diag(diagnostic_id=f"diag_fin_{test_id}", test_id=test_id, stage=6,
                scope="final_fit", fit_id="fit_1", finding=finding, **kw)


def test_w9_white_fail_bg_pass_endorsed_robust_covariance():
    ctx = declared_ctx(evidence=[diag(), _final_diag("white", "fail"),
                                 _final_diag("breusch_godfrey", "pass")])
    out = decide(ctx)
    assert out["run_disposition"] == "endorsed_with_robust_covariance"
    assert out["override_class"] is None
    assert "POST-02" in out["rule_ids_fired"]


def test_w10_white_and_bg_fail_post03_dominates_ovr05():
    ctx = declared_ctx(evidence=[diag(), _final_diag("white", "fail"),
                                 _final_diag("breusch_godfrey", "fail")])
    out = decide(ctx)
    assert out["run_disposition"] == "rejected_recommendation"
    assert out["override_class"] == "OVR-05"
    assert "POST-03" in out["rule_ids_fired"]


def test_cusum_fail_declared_ovr06():
    ctx = declared_ctx(evidence=[diag(), _final_diag("cusum_ols", "fail")])
    out = decide(ctx)
    assert out["run_disposition"] == "rejected_recommendation"
    assert out["override_class"] == "OVR-06"
    assert "POST-06" in out["rule_ids_fired"]


def test_vif_gt10_structural_objective_ovr03():
    vif = diag(diagnostic_id="diag_vif", test_id="variance_inflation", stage=5,
               scope="design", fit_id="fit_1", finding="fail",
               inference={"kind": "none", "reason": "vif_has_no_p_value"},
               settings={"max_vif": 12.0, "exact_collinearity": False})
    ctx = declared_ctx(evidence=[diag(), vif])
    ctx["declaration"] = {**ctx["declaration"], "structural_objective": True}
    out = decide(ctx)
    assert out["run_disposition"] == "rejected_recommendation"
    assert out["override_class"] == "OVR-03"


# --- Batch 5: explain (closed plan, exact facts, fallback) + override auth ---

def _expl_snapshot(dec, evs=None, cands=None, integ=None, coin=None):
    return {"decision": dec, "evidence": evs or [], "candidates": cands or [],
            "integration": integ, "cointegration": coin,
            "evidence_snapshot_id": dec.get("evidence_snapshot_id"),
            "snapshot_hash": dec.get("snapshot_hash")}


def _good_plan(dec, model_echo=None):
    return {"schema": "explanation-plan/1.0",
            "template_id": "decision_summary",
            "phrasing_choices": ["disposition_reported_via_template"],
            "caveat_order": [],
            "fact_refs": list(dec.get("evidence_refs") or []),
            "disposition_echo": dec.get("run_disposition") or "abstain",
            "rank_echo": None, "model_echo": model_echo,
            "watermark_echo": dec.get("run_disposition") == "overridden_disputed"}


def _stamped(dec, evs=None, cands=None, integ=None, coin=None):
    """Stamp a fixture decision with its canonical evidence hash."""
    snap = _expl_snapshot(dec, evs, cands, integ, coin)
    dec = {**dec, "snapshot_hash": _canonical_evidence_hash(dec, snap)}
    return dec, _expl_snapshot(dec, evs, cands, integ, coin)


def test_explain_valid_closed_plan_accepted():
    d = decision(run_disposition="endorsed", selected_candidate_id="fit_1",
                 evidence_refs=["diag_1"], rule_ids_fired=[],
                 reason_codes=[], mode="declared_model")
    d, snap = _stamped(
        d, [diag()],
        cands=[cand(candidate_fit_id="fit_1", model_variant_id="ols")])
    out = explain(d, snap, intent="decision",
                  provider=lambda p: _good_plan(d, model_echo="ols"))
    assert out["renderer_id"] == "provider"
    assert out["fallback_used"] is False
    assert out["plan"]["schema"] == "explanation-plan/1.0"


def test_ae01_rank_echo_mismatch_rejected_fallback():
    d = decision(run_disposition="rejected_recommendation",
                 selected_candidate_id="fit_1", evidence_refs=["diag_1"],
                 override_class="OVR-02", reason_codes=["cointegrated_levels_ols"],
                 mode="declared_model")
    snap = _expl_snapshot(
        d, [diag(test_id="johansen_trace",
                 inference={"kind": "critical_values"})],
        integ={"classification": "i1"},
        coin={"k": 3, "trace_rank": 1, "maxeig_rank": 1,
              "deterministics_mapped": True, "k_ar_diff": 1, "p": 2})
    plan = _good_plan(d)
    plan["rank_echo"] = 2  # invents a second relation (AE-01)
    out = explain(d, snap, intent="decision", provider=lambda p: plan)
    assert out["fallback_used"] is True
    assert out["renderer_id"] == "deterministic_template"


def test_ae21_free_text_field_rejected():
    d = decision(run_disposition="endorsed", selected_candidate_id="fit_1",
                 evidence_refs=["diag_1"], rule_ids_fired=[], reason_codes=[],
                 mode="declared_model")
    snap = _expl_snapshot(
        d, [diag()],
        cands=[cand(candidate_fit_id="fit_1", model_variant_id="ols")])
    plan = _good_plan(d, model_echo="ols")
    plan["nuance_text"] = "model is optimal and proves stationarity"
    out = explain(d, snap, intent="decision", provider=lambda p: plan)
    assert out["fallback_used"] is True
    assert out["renderer_id"] == "deterministic_template"


def test_explain_provider_never_sees_justification_or_columns():
    d = decision(run_disposition="endorsed", selected_candidate_id="fit_1",
                 evidence_refs=["diag_1"], rule_ids_fired=[], reason_codes=[],
                 mode="declared_model")
    seen = {}

    def prov(p):
        seen.update(p)
        return _good_plan(d, model_echo="ols")

    d, snap = _stamped(
        d, [diag(settings={"column": "SECRET_COL"})],
        cands=[cand(candidate_fit_id="fit_1", model_variant_id="ols")])
    snap["justification_text"] = "SECRET_JUSTIFICATION"
    out = explain(d, snap, intent="decision", provider=prov)
    blob = str(seen)
    assert "SECRET_COL" not in blob and "SECRET_JUSTIFICATION" not in blob
    assert out["renderer_id"] == "provider"


def _ovr_decision():
    return decision(run_disposition="rejected_recommendation",
                    override_class="OVR-01", hard_block=False,
                    eligible_for_override=True, selected_candidate_id=None,
                    reason_codes=["spurious_levels_risk"],
                    robustness_required=["differenced_representation_sensitivity_fit"],
                    snapshot_hash="abc123", mode="declared_model",
                    tenant_id="t_1", run_requester_id="user_1",
                    effective_sample_id="es_1",
                    declared_candidate_fit_id="fit_1",
                    evidence_snapshot_id="evs_1")


def _ovr_request(**kw):
    r = {"justification_text": "Levels specification retained: the estimand is levels.",
         "acknowledgement_code": "acknowledge_spurious_levels_risk",
         "override_class": "OVR-01", "actor_id": "user_1",
         "sentinel_decision_id": "sen_1", "evidence_hash": "abc123",
         "evidence_snapshot_id": "evs_1", "candidate_fit_id": "fit_1",
         "effective_sample_id": "es_1"}
    r.update(kw)
    return r


def test_ae03_empty_justification_rejected():
    out = request_override(_ovr_decision(), _ovr_request(justification_text=""),
                           {"actor_id": "user_1", "role": "researcher",
                            "tenant_id": "t_1"})
    assert out["status"] == "rejected"
    assert out["error"] == "INVALID_JUSTIFICATION"


def test_short_justification_below_20_chars_rejected():
    out = request_override(_ovr_decision(), _ovr_request(justification_text="short"),
                           {"actor_id": "user_1", "role": "researcher",
                            "tenant_id": "t_1"})
    assert out["status"] == "rejected"


def test_ae11_self_approval_scoped_and_promotion_requires_robustness():
    dec = _ovr_decision()
    pend = request_override(dec, _ovr_request(),
                            {"actor_id": "user_1", "role": "researcher",
                             "tenant_id": "t_1"})
    assert pend["status"] == "pending"
    assert pend["self_approved"] is True
    assert pend["candidate_fit_id"] == "fit_1"
    assert pend["effective_sample_id"] == "es_1"
    assert pend["tenant_id"] == "t_1"
    # promotion blocked while robustness incomplete
    blocked = promote_override(pend, dec, {})
    assert blocked["active"] is False
    assert blocked["status"] == "pending"
    # promotion with completed robustness on same candidate/decision/sample
    done = promote_override(pend, dec, {
        "differenced_representation_sensitivity_fit": {
            "execution": "completed", "candidate_fit_id": "fit_1",
            "decision_id": "sen_1", "effective_sample_id": "es_1",
            "evidence_snapshot_id": "evs_1", "snapshot_hash": "abc123"}})
    assert done["active"] is True
    assert done["status"] == "active"
    assert done["watermark"] == "User-Overridden Model"


def test_promotion_rejects_robustness_on_other_candidate():
    dec = _ovr_decision()
    pend = request_override(dec, _ovr_request(),
                            {"actor_id": "user_1", "role": "researcher",
                             "tenant_id": "t_1"})
    done = promote_override(pend, dec, {
        "differenced_representation_sensitivity_fit": {
            "execution": "completed", "candidate_fit_id": "fit_OTHER",
            "decision_id": "sen_1", "effective_sample_id": "es_1",
            "evidence_snapshot_id": "evs_1", "snapshot_hash": "abc123"}})
    assert done["active"] is False


def test_cross_tenant_override_forbidden():
    dec = _ovr_decision()
    out = request_override(dec, _ovr_request(),
                           {"actor_id": "user_1", "role": "researcher",
                            "tenant_id": "t_OTHER"})
    assert out["status"] == "rejected"
    assert out["error"] == "FORBIDDEN"


# --- Blocker 5: typed inference projection, alpha match, canonical hash ---

def test_b5_provider_sees_only_typed_inference_never_arbitrary_keys():
    d = decision(run_disposition="endorsed", selected_candidate_id="fit_1",
                 evidence_refs=["diag_1"], rule_ids_fired=[], reason_codes=[],
                 mode="declared_model")
    seen = {}

    def prov(p):
        seen.update(p)
        return _good_plan(d, model_echo="ols")

    ev = diag(inference={"kind": "p_value", "value": 0.01,
                         "construction": "SECRET_CONSTRUCTION",
                         "custom_name": "SECRET_NAME",
                         "nested": {"blob": "SECRET_BLOB"}})
    d, snap = _stamped(
        d, [ev], cands=[cand(candidate_fit_id="fit_1", model_variant_id="ols")])
    out = explain(d, snap, intent="decision", provider=prov)
    blob = str(seen)
    assert "SECRET_CONSTRUCTION" not in blob
    assert "SECRET_NAME" not in blob and "SECRET_BLOB" not in blob
    assert out["renderer_id"] == "provider"
    proj_ev = seen["evidence"][0]
    assert set(proj_ev["inference"].keys()) <= {
        "kind", "value", "bound", "critical_values", "levels", "statistic",
        "construction", "reason", "df"}


def test_b5_alpha_mismatch_evidence_rejected_fallback():
    d = decision(run_disposition="endorsed", selected_candidate_id="fit_1",
                 evidence_refs=["diag_1"], rule_ids_fired=[], reason_codes=[],
                 mode="declared_model", alpha=0.05)
    ev = diag(settings={"significance_level": 0.01, "alpha": 0.01})
    snap = _expl_snapshot(
        d, [ev], cands=[cand(candidate_fit_id="fit_1", model_variant_id="ols")])
    out = explain(d, snap, intent="decision",
                  provider=lambda p: _good_plan(d, model_echo="ols"))
    assert out["fallback_used"] is True
    assert out["renderer_id"] == "deterministic_template"


def test_b5_tampered_snapshot_hash_rejected_fallback():
    d = decision(run_disposition="endorsed", selected_candidate_id="fit_1",
                 evidence_refs=["diag_1"], rule_ids_fired=[], reason_codes=[],
                 mode="declared_model", snapshot_hash="tampered_hash")
    snap = _expl_snapshot(
        d, [diag()], cands=[cand(candidate_fit_id="fit_1", model_variant_id="ols")])
    out = explain(d, snap, intent="decision",
                  provider=lambda p: _good_plan(d, model_echo="ols"))
    assert out["fallback_used"] is True
    assert out["renderer_id"] == "deterministic_template"


# --- Blockers 2/3: trusted stamping + fail-closed exact identity ---

def test_b2_decide_stamps_trusted_tenant_requester_sample_candidate():
    ctx = declared_ctx()
    ctx["tenant_id"] = "t_trusted"
    ctx["run_requester_id"] = "user_9"
    ctx["declaration"] = {**ctx["declaration"], "tenant_id": "t_trusted",
                          "run_requester_id": "user_9"}
    out = decide(ctx)
    assert out["run_disposition"] == "endorsed"
    assert out["tenant_id"] == "t_trusted"
    assert out["run_requester_id"] == "user_9"
    assert out["declared_candidate_fit_id"] == "fit_1"
    assert out["effective_sample_id"] == "es_1"


def test_b2_missing_tenant_in_decision_fails_closed():
    dec = _ovr_decision()
    dec["tenant_id"] = None
    out = request_override(dec, _ovr_request(),
                           {"actor_id": "user_1", "role": "researcher",
                            "tenant_id": "t_1"})
    assert out["status"] == "rejected"


def test_b3_missing_decision_id_in_request_rejected():
    dec = _ovr_decision()
    req = _ovr_request()
    req.pop("sentinel_decision_id", None)
    req.pop("decision_id", None)
    out = request_override(dec, req,
                           {"actor_id": "user_1", "role": "researcher",
                            "tenant_id": "t_1"})
    assert out["status"] == "rejected"
    assert out["error"] == "STALE_BINDING"


def test_b3_wrong_snapshot_hash_rejected():
    dec = _ovr_decision()
    out = request_override(dec, _ovr_request(evidence_hash="0" * 64),
                           {"actor_id": "user_1", "role": "researcher",
                            "tenant_id": "t_1"})
    assert out["status"] == "rejected"
    assert out["error"] == "STALE_BINDING"


def test_b3_wrong_candidate_or_sample_rejected():
    dec = _ovr_decision()
    out1 = request_override(dec, _ovr_request(candidate_fit_id="fit_OTHER"),
                            {"actor_id": "user_1", "role": "researcher",
                             "tenant_id": "t_1"})
    assert out1["status"] == "rejected"
    out2 = request_override(dec, _ovr_request(effective_sample_id="es_OTHER"),
                            {"actor_id": "user_1", "role": "researcher",
                             "tenant_id": "t_1"})
    assert out2["status"] == "rejected"


def test_b3_bare_string_and_bool_robustness_cannot_promote():
    dec = _ovr_decision()
    pend = request_override(dec, _ovr_request(),
                            {"actor_id": "user_1", "role": "researcher",
                             "tenant_id": "t_1"})
    assert pend["status"] == "pending"
    s = promote_override(pend, dec,
                         {"differenced_representation_sensitivity_fit": "completed"})
    assert s["active"] is False
    b = promote_override(pend, dec,
                         {"differenced_representation_sensitivity_fit": True})
    assert b["active"] is False
    lst = promote_override(pend, dec,
                           ["differenced_representation_sensitivity_fit"])
    assert lst["active"] is False
