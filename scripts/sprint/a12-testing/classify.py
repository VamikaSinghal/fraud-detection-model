"""Classify every collected test by what it verifies (sprint a12-testing, docs/test_suite_audit.md).

The labels are hand-assigned after reading each test (the table below); this script joins them with the tests pytest
actually collects, refuses to finish if any collected test has no label (so the table cannot silently go stale), and
writes experiments/results/a12-testing/test_classification.csv plus per-file and per-category counts.

    $PY scripts/sprint/a12-testing/classify.py

Categories (primary label of each test):
  code_path      the code runs and returns outputs of the right shape, type, keys or loose range
  numerical      exact values against a hand computation or an independent reference implementation; determinism
  scientific     a claim the reports make about the model or about the validity of an evaluation (incl. leakage)
  data           a property of the input data, generator, schema, splits or provenance
  statistical    coverage, error rates or sampling behaviour checked against theory or Monte Carlo
  security       API hardening, auth, input limits, pickle integrity, LLM gate and prompt isolation
  integration    two or more components agree end to end (served rule = evaluated rule, CLI = API, module chains)
Flags in `notes`: pin = strict expected failure for an open issue; same-oracle = expected value computed with the code
under test; shared = reads or mutates the session workspace; conditional = some assertions run only if an earlier test
left the shared bundle in a certain state; loose = bound far wider than the claim it stands for.
"""

import csv
import json
import os
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
OUT = REPO / "experiments" / "results" / "a12-testing"

L = {
    # ------------------------------------------------------------------ test_api.py
    "test_api.py::test_health_and_predict": ("code_path", "integration", "shared; response schema only"),
    "test_api.py::test_validation_rejects_bad_input": ("security", "data", ""),
    "test_api.py::test_api_key_is_enforced_when_set": ("security", "", ""),
    "test_api.py::test_evasion_risk_from_ensemble": ("code_path", "",
                                                     "shared; writes ensemble.joblib into the workspace"),
    "test_api.py::test_request_log_and_monitor_endpoint": ("integration", "security", "shared; ids not logged"),
    "test_api.py::test_version_and_fingerprint_header": ("integration", "", "shared"),
    "test_api.py::test_bench_measures_latency": ("code_path", "", "shared"),
    "test_api.py::test_request_id_is_echoed_and_logged": ("security", "integration", ""),
    # ------------------------------------------------------------------ test_audit_regressions.py
    "test_audit_regressions.py::test_aud01_review_band_is_chosen_on_validation": (
        "scientific", "", "leakage; same-oracle (re-derives the band with choose_band); mutates shared bundle"),
    "test_audit_regressions.py::test_aud02_conformal_scores_do_not_use_the_validation_fitted_calibrator": (
        "code_path", "", "pins an implementation detail (_probs is the raw score)"),
    "test_audit_regressions.py::test_aud03_conformal_quantile_with_too_few_points_always_includes_the_class": (
        "numerical", "statistical", "only the n < 1/alpha corner"),
    "test_audit_regressions.py::test_aud03_conformal_alpha_is_chosen_on_validation": (
        "scientific", "", "leakage; same-oracle; mutates shared bundle"),
    "test_audit_regressions.py::test_aud04_ood_envelope_does_not_flag_traffic_after_the_training_window": (
        "scientific", "data", "mutates shared bundle"),
    "test_audit_regressions.py::test_aud05_gate_does_not_read_digits_inside_feature_names": ("security", "", ""),
    "test_audit_regressions.py::test_aud05_gate_allows_history_words_only_when_history_is_in_the_evidence": (
        "security", "", ""),
    "test_audit_regressions.py::test_aud07_model_does_not_use_absolute_time": ("data", "scientific", "pin AUD-07"),
    "test_audit_regressions.py::test_aud08_test_frauds_go_to_destinations_unseen_in_training": (
        "data", "scientific", "pin AUD-08"),
    "test_audit_regressions.py::test_aud10_ece_penalises_a_constant_base_rate_predictor": (
        "statistical", "", "pin AUD-10"),
    "test_audit_regressions.py::test_aud12_replay_leaves_room_for_label_based_detection": (
        "scientific", "data", "pin AUD-12"),
    "test_audit_regressions.py::test_aud09_reported_recall_is_the_deployed_auto_block_recall": (
        "scientific", "", "pin AUD-09; skips (not xfails) if no calibrator is attached"),
    "test_audit_regressions.py::test_aud28_promotion_does_not_carry_score_dependent_attachments": (
        "integration", "", ""),
    "test_audit_regressions.py::test_aud29_policy_bands_are_chosen_on_validation_data": (
        "scientific", "", "leakage; same-oracle"),
    "test_audit_regressions.py::test_aud31_zero_history_does_not_license_history_claims": ("security", "", ""),
    "test_audit_regressions.py::test_aud24_gate_rejects_fabrication_without_banned_words": (
        "security", "", "pin AUD-24"),
    # ------------------------------------------------------------------ test_benchmark.py
    "test_benchmark.py::test_registry_metadata_is_complete_and_honest": ("data", "", "provenance"),
    "test_benchmark.py::test_canonical_validation_catches_problems": ("data", "", ""),
    "test_benchmark.py::test_content_fingerprint_tracks_content": ("data", "numerical", "provenance"),
    "test_benchmark.py::test_guard_refuses_incompatible_feature_schemas": ("data", "", ""),
    "test_benchmark.py::test_handbook_simulator_follows_its_documented_rules": ("data", "numerical", ""),
    "test_benchmark.py::test_entity_window_uses_only_strictly_earlier_rows_and_respects_delay": (
        "numerical", "scientific", "leakage-safe window by hand"),
    "test_benchmark.py::test_common_features_are_nan_where_a_dataset_lacks_the_field": ("data", "", ""),
    "test_benchmark.py::test_temporal_split_orders_time_and_is_disjoint": ("data", "scientific", ""),
    "test_benchmark.py::test_grouped_split_keeps_test_entities_out_of_training": ("data", "scientific", ""),
    "test_benchmark.py::test_frozen_test_set_cannot_change_silently": ("data", "", ""),
    "test_benchmark.py::test_metrics_by_hand": ("numerical", "", ""),
    "test_benchmark.py::test_open_download_loader_reads_the_file_and_enforces_the_checksum": (
        "data", "security", "offline, fake file"),
    "test_benchmark.py::test_unavailable_datasets_are_refused_not_faked": ("data", "", ""),
    "test_benchmark.py::test_smoke_run_writes_results_and_a_complete_manifest": ("integration", "code_path", ""),
    "test_benchmark.py::test_smoke_run_is_reproducible": ("integration", "numerical", "reproducibility"),
    "test_benchmark.py::test_transfer_without_shared_features_is_refused": ("code_path", "", ""),
    "test_benchmark.py::test_reports_render_and_label_the_data": ("code_path", "", ""),
    "test_benchmark.py::test_a_feature_on_a_handful_of_rows_is_not_available": ("numerical", "data", ""),
    "test_benchmark.py::test_verdicts_are_three_valued_from_intervals": ("numerical", "", ""),
    "test_benchmark.py::test_paired_intervals_detect_a_planted_calibration_gain": ("statistical", "", ""),
    # ------------------------------------------------------------------ small files
    "test_dashboard.py::test_dashboard_runs_headless": ("code_path", "", "shared"),
    "test_data.py::test_split_sizes_and_stratification": ("data", "", "loose: +-2 points on a 10% base rate"),
    "test_features.py::test_engineer_adds_expected_columns_and_drops_ids": ("code_path", "", ""),
    "test_features.py::test_engineer_values": ("numerical", "", "only errorBalanceOrig, hourOfDay and two flags"),
    "test_features.py::test_to_matrix_separates_target_and_one_hots_type": ("code_path", "", ""),
    "test_llm_path.py::test_llm_request_carries_only_the_facts": ("security", "", "fake client"),
    "test_llm_path.py::test_refusal_and_empty_answer_fall_back_to_the_template": ("code_path", "security",
                                                                                   "fake client"),
    "test_llm_path.py::test_fabricated_llm_note_is_rejected_and_logged": ("security", "", "fake client"),
    "test_llm_path.py::test_faithful_llm_note_is_accepted": ("security", "", "fake client"),
    "test_pipeline.py::test_full_pipeline": (
        "integration", "scientific", "shared; recall > 0.7 is measured on the whole raw file, 70% training rows"),
    "test_pipeline.py::test_tune_threshold_prefers_recall_when_fn_is_costly": ("numerical", "", "one hand case"),
    "test_properties.py::test_engineered_features_are_finite_and_label_free": ("numerical", "data", "hypothesis"),
    "test_properties.py::test_scores_are_probabilities_and_decisions_are_words": (
        "code_path", "", "hypothesis; shared"),
    "test_properties.py::test_schema_rejects_negatives_and_unknown_types": ("security", "data", "hypothesis"),
    "test_properties.py::test_training_is_deterministic_for_a_seed": (
        "numerical", "", "reproducibility; no check that the seed matters"),
    "test_research_dashboard.py::test_dashboard_renders_missing_sources_honestly": ("code_path", "", ""),
    "test_research_dashboard.py::test_dashboard_plots_recorded_intervals_and_escapes_text": ("code_path", "security",
                                                                                             ""),
    "test_research_dashboard.py::test_interval_chart_marks_points_without_intervals": ("code_path", "", ""),
    "test_schema.py::test_synthetic_data_passes": ("data", "", ""),
    "test_schema.py::test_errors_are_caught": ("data", "", ""),
    "test_schema.py::test_warnings_do_not_block": ("data", "", ""),
    "test_schema.py::test_label_required_when_asked": ("data", "", ""),
    "test_sequence.py::test_history_uses_only_strictly_earlier_steps": ("numerical", "scientific", "by hand"),
    "test_sequence.py::test_history_preserves_row_order_and_is_idempotent": ("numerical", "", ""),
    "test_sequence.py::test_same_step_rows_do_not_see_each_other": ("numerical", "scientific", ""),
    "test_sprint_integration.py::test_a05_03b_documents_never_credit_the_detector_with_an_evasion_it_flags_"
    "less_often": (
        "scientific", "", "report wording"),
    "test_sprint_integration.py::test_a05_03b_an_evasion_flagged_more_often_than_before_the_attack_is_caught": (
        "scientific", "", "report wording"),
    "test_tracking.py::test_record_stamps_provenance_and_is_valid_json": ("code_path", "data", "provenance"),
    "test_tracking.py::test_record_never_overwrites": ("code_path", "", "provenance"),
    "test_tracking.py::test_fingerprints_change_with_content": ("numerical", "data", "provenance"),
    "test_tracking.py::test_validate_load_compare": ("code_path", "", "provenance"),
    # ------------------------------------------------------------------ test_sprint_architecture.py
    "test_sprint_architecture.py::test_documents_are_unchanged_on_a_complete_artifact_set": (
        "code_path", "", "golden text"),
    "test_sprint_architecture.py::test_default_output_paths_are_the_documented_ones": ("code_path", "", ""),
    "test_sprint_architecture.py::test_every_missing_artifact_is_named_with_the_target_that_writes_it": (
        "code_path", "", "document honesty"),
    "test_sprint_architecture.py::test_threat_model_points_at_the_target_that_produces_the_artifact": (
        "code_path", "", ""),
    "test_sprint_architecture.py::test_hints_name_real_make_targets": ("code_path", "", ""),
    "test_sprint_architecture.py::test_nothing_missing_means_no_missing_note": ("code_path", "", ""),
    "test_sprint_architecture.py::test_outputs_follow_config_root_when_the_module_runs": (
        "code_path", "", "test isolation"),
    "test_sprint_architecture.py::test_config_path_helpers_follow_root": ("code_path", "", ""),
    "test_sprint_architecture.py::test_a_patched_output_attribute_still_wins": ("code_path", "", ""),
    "test_sprint_architecture.py::test_scorecard_rank_survives_an_axis_that_could_not_be_measured": (
        "numerical", "", ""),
    "test_sprint_architecture.py::test_scorecard_rank_is_unchanged_without_missing_values": ("numerical", "", ""),
    "test_sprint_architecture.py::test_importing_the_dashboard_does_not_run_the_app": ("code_path", "", "subprocess"),
    "test_sprint_architecture.py::test_documents_quote_the_disparity_line_fairness_uses": ("code_path", "", ""),
    "test_sprint_architecture.py::test_tune_drops_parameters_that_a_new_search_rejects": (
        "integration", "", "pin"),
    "test_sprint_architecture.py::test_make_real_tunes_before_it_trains": ("integration", "", "pin"),
    "test_sprint_architecture.py::test_make_real_writes_documents_after_the_modules_they_quote": (
        "integration", "", "pin"),
    "test_sprint_architecture.py::test_monitor_reference_records_the_model_it_describes": (
        "integration", "", "pin"),
    "test_sprint_architecture.py::test_provenance_stamp_describes_the_processed_data": ("data", "", "pin"),
    "test_sprint_architecture.py::test_serving_does_not_import_the_training_or_plotting_stack": (
        "code_path", "security", "pin; subprocess"),
    # ------------------------------------------------------------------ test_sprint_defenses.py
    "test_sprint_defenses.py::test_three_way_codes_match_calibration_decide": ("numerical", "", ""),
    "test_sprint_defenses.py::test_route_overrides_every_decision_or_only_allows": ("numerical", "", ""),
    "test_sprint_defenses.py::test_cap_demotes_only_blocks_below_their_segment_threshold": ("numerical", "", ""),
    "test_sprint_defenses.py::test_calibrated_two_way_rule_is_a_threshold_on_the_raw_score": ("numerical", "", ""),
    "test_sprint_defenses.py::test_near_threshold_placebo_reviews_the_requested_validation_volume": (
        "numerical", "", ""),
    "test_sprint_defenses.py::test_metrics_by_hand": ("numerical", "", ""),
    "test_sprint_defenses.py::test_counts_by_outcome_and_label": ("numerical", "", ""),
    "test_sprint_defenses.py::test_break_even_review_cost_by_hand": ("numerical", "", ""),
    "test_sprint_defenses.py::test_holm_by_hand": ("numerical", "", ""),
    "test_sprint_defenses.py::test_paired_bootstrap_is_paired_reproducible_and_discriminates": (
        "statistical", "", "planted difference"),
    "test_sprint_defenses.py::test_std_high_matches_the_api": ("integration", "", ""),
    "test_sprint_defenses.py::test_deployed_system_is_what_predict_score_serves": (
        "integration", "", "independent re-implementation of the stack"),
    "test_sprint_defenses.py::test_harden_subset_with_every_attack_reproduces_adversarial_harden": (
        "integration", "", ""),
    "test_sprint_defenses.py::test_shift_verdicts_compare_an_attack_with_the_same_frauds_unattacked": (
        "scientific", "", "report logic"),
    "test_sprint_defenses.py::test_ood_report_does_not_credit_the_detector_with_an_attack_it_flags_less_than_"
    "clean_frauds": (
        "scientific", "", "report wording"),
    "test_sprint_defenses.py::test_report_summary_does_not_say_ood_catches_combined_attack": (
        "scientific", "", "report wording; was a stale pin at 969af5f (TST-01), now a regression test"),
    "test_sprint_defenses.py::test_threat_model_does_not_say_ood_catches_combined_attack": (
        "scientific", "", "report wording; was a pin that could never flip at 969af5f (TST-01), assertion rewritten"),
    "test_sprint_defenses.py::test_model_card_does_not_say_ood_catches_combined_attack": (
        "scientific", "", "report wording; was a stale pin at 969af5f (TST-01), now a regression test"),
    # ------------------------------------------------------------------ test_sprint_novelty.py (tests of scripts)
    "test_sprint_novelty.py::test_prior_correction_inverts_class_weighting_exactly": ("numerical", "", "script"),
    "test_sprint_novelty.py::test_prior_correction_recovers_an_unweighted_logistic_model": (
        "statistical", "", "script"),
    "test_sprint_novelty.py::test_expected_selective_risk_matches_observed_risk_on_calibrated_scores": (
        "statistical", "", "script"),
    "test_sprint_novelty.py::test_paired_bootstrap_is_paired": ("numerical", "statistical", "script"),
    "test_sprint_novelty.py::test_tpr_at_low_fpr": ("numerical", "", "script"),
    "test_sprint_novelty.py::test_three_seed_sd_interval_is_wide": ("statistical", "", "script"),
    "test_sprint_novelty.py::test_published_real_data_c7_sd_is_consistent_with_the_threshold": (
        "scientific", "statistical", "reads published benchmark results (real ULB data)"),
    "test_sprint_novelty.py::test_c7_verdict_reflects_seed_uncertainty": (
        "scientific", "statistical", "pin; duplicates test_sprint_stats_regressions C7 pin"),
    # ------------------------------------------------------------------ test_sprint_redteam.py
    "test_sprint_redteam.py::test_ledger_reproduces_feature_store_history": (
        "numerical", "integration", "independent re-implementation of history"),
    "test_sprint_redteam.py::test_ledger_history_equals_recomputing_the_modified_ledger": ("numerical", "", ""),
    "test_sprint_redteam.py::test_same_hour_pieces_do_not_count_each_other": ("numerical", "", ""),
    "test_sprint_redteam.py::test_every_realized_grid_plan_is_valid": ("data", "", "attack validity"),
    "test_sprint_redteam.py::test_check_rejects_impossible_transactions": ("data", "", "attack validity"),
    "test_sprint_redteam.py::test_check_origin_chain": ("data", "", "attack validity"),
    "test_sprint_redteam.py::test_capability_tiers": ("security", "", "threat model"),
    "test_sprint_redteam.py::test_stack_reproduces_predict_score": (
        "integration", "", "independent re-implementation of the stack"),
    "test_sprint_redteam.py::test_invalid_plans_count_as_failures_even_if_the_model_allows_them": (
        "scientific", "", "attack accounting"),
    "test_sprint_redteam.py::test_query_search_respects_budget_and_white_box_bounds_it": ("security", "", ""),
    "test_sprint_redteam.py::test_summarise_intervals_cover_point_estimates": ("code_path", "statistical", ""),
    "test_sprint_redteam.py::test_split_pieces_count_earlier_pieces_and_never_overdraw": ("numerical", "data", ""),
    "test_sprint_redteam.py::test_amount_attacks_keep_the_banks_destination_booking": ("data", "", ""),
    "test_sprint_redteam.py::test_realistic_counterfactual_only_makes_transactions_that_can_exist": ("data", "", ""),
    "test_sprint_redteam.py::test_published_counterfactual_amount_edit_rebooks_a_frozen_destination": (
        "data", "scientific", ""),
    "test_sprint_redteam.py::test_counterfactual_amount_grid_never_sends_nothing": ("data", "", ""),
    "test_sprint_redteam.py::test_a_template_outside_the_ledger_is_not_subtracted": ("numerical", "", ""),
    "test_sprint_redteam.py::test_monitor_reference_watches_the_transaction_type_mix": (
        "scientific", "", "was pin RT-11; fixed, now a regression test"),
    # ------------------------------------------------------------------ test_sprint_security.py
    "test_sprint_security.py::test_oversized_body_is_refused_before_parsing_or_auth": ("security", "", ""),
    "test_sprint_security.py::test_streamed_body_is_cut_off_at_the_limit": ("security", "", ""),
    "test_sprint_security.py::test_a_full_1000_row_batch_still_fits_under_the_limit": ("security", "code_path", ""),
    "test_sprint_security.py::test_non_finite_and_out_of_range_numbers_are_refused": ("security", "", ""),
    "test_sprint_security.py::test_nan_input_is_a_422_not_a_500": ("security", "", ""),
    "test_sprint_security.py::test_an_extreme_row_cannot_ride_along_in_a_batch": ("security", "", ""),
    "test_sprint_security.py::test_empty_batch_is_an_empty_answer_not_a_500": ("security", "code_path", ""),
    "test_sprint_security.py::test_largest_accepted_values_still_score": ("security", "", ""),
    "test_sprint_security.py::test_monitor_skips_a_line_cut_short_by_a_crash": ("security", "", ""),
    "test_sprint_security.py::test_monitor_memory_follows_the_window_not_the_log": ("security", "", ""),
    "test_sprint_security.py::test_monitor_window_is_the_last_rows": ("code_path", "security", ""),
    "test_sprint_security.py::test_request_id_with_a_trailing_newline_is_replaced": ("security", "", ""),
    "test_sprint_security.py::test_require_api_key_fails_closed_without_a_key": ("security", "", ""),
    "test_sprint_security.py::test_without_the_switch_the_api_stays_open_as_documented": ("security", "", ""),
    "test_sprint_security.py::test_model_pin_refuses_a_tampered_file_before_it_runs": ("security", "", ""),
    "test_sprint_security.py::test_model_pin_accepts_the_genuine_file": ("security", "", ""),
    "test_sprint_security.py::test_unpinned_ensemble_is_not_loaded_next_to_a_pinned_model": ("security", "", ""),
    "test_sprint_security.py::test_pinned_ensemble_is_loaded": ("security", "", ""),
    "test_sprint_security.py::test_history_of_unrelated_accounts_survives_a_huge_step": (
        "security", "numerical", "was a pin; fixed in e058de3"),
    "test_sprint_security.py::test_history_amounts_of_other_accounts_stay_finite": (
        "security", "numerical", "was a pin; fixed in eb8430f"),
    "test_sprint_security.py::test_schema_rejects_infinite_amounts": ("security", "data", "was a pin; fixed"),
    "test_sprint_security.py::test_fingerprint_is_the_same_for_every_load_of_a_file": (
        "integration", "security", "pin; subprocess"),
    "test_sprint_security.py::test_fingerprint_changes_when_the_decision_rule_changes": (
        "integration", "security", "pin"),
    # ------------------------------------------------------------------ test_sprint_stats.py
    "test_sprint_stats.py::test_ranked_scores_match_sklearn_on_resampled_rows": ("numerical", "", ""),
    "test_sprint_stats.py::test_cell_bootstrap_metrics_equal_reference_for_any_weights_and_are_paired": (
        "numerical", "", ""),
    "test_sprint_stats.py::test_cell_bootstrap_draws_have_bootstrap_moments": ("statistical", "", ""),
    "test_sprint_stats.py::test_bootstrap_weights_reproduce_the_project_resamples": ("numerical", "", ""),
    "test_sprint_stats.py::test_jackknife_average_precision_matches_brute_force": ("numerical", "", ""),
    "test_sprint_stats.py::test_counts_summary_gives_population_ap": ("numerical", "", ""),
    "test_sprint_stats.py::test_binomial_intervals_known_values_and_exact_coverage": ("statistical", "", ""),
    "test_sprint_stats.py::test_percentile_and_bca_coverage_on_known_distributions": ("statistical", "", ""),
    "test_sprint_stats.py::test_cell_bootstrap_percentile_interval_covers_binormal_ap": ("statistical", "", ""),
    "test_sprint_stats.py::test_mcnemar_and_bootstrap_p_values": ("statistical", "", ""),
    "test_sprint_stats.py::test_holm_and_bh_known_values_and_error_control": ("statistical", "", ""),
    "test_sprint_stats.py::test_power_and_minimum_detectable_effects": ("statistical", "", ""),
    "test_sprint_stats.py::test_nested_variance_components_recover_known_values": ("statistical", "", ""),
    "test_sprint_stats_regressions.py::test_benchmark_c1_verdict_uses_a_test_of_the_difference": (
        "scientific", "statistical", "pin; reads published benchmark results"),
    "test_sprint_stats_regressions.py::test_benchmark_c7_verdict_accounts_for_three_seed_uncertainty": (
        "scientific", "statistical", "pin; duplicates test_sprint_novelty C7 pin"),
    "test_sprint_stats_regressions.py::test_confidence_report_states_the_resample_count_actually_used": (
        "code_path", "", "report text"),
    # ------------------------------------------------------------------ test_trust.py
    "test_trust.py::test_attacks_reduce_recall_and_hardening_recovers": (
        "scientific", "", "direction only; hardening checked on its own attacks (AUD-14); shared"),
    "test_trust.py::test_split_attack_keeps_group_ids": ("numerical", "", ""),
    "test_trust.py::test_calibration_writes_band_and_predict_uses_it": (
        "code_path", "", "decisions only checked to be words; mutates shared bundle"),
    "test_trust.py::test_tune_threshold_and_ece_basics": ("numerical", "", "loose: ECE < 0.5"),
    "test_trust.py::test_drift_excludes_time_index_and_writes_report": (
        "code_path", "numerical", "loose: temporal PR-AUC > 0.3; PSI only on two normal samples"),
    "test_trust.py::test_explanations_name_real_features": ("code_path", "", "shared"),
    "test_trust.py::test_narrative_faithfulness_rejects_invented_evidence": ("security", "", "fake client; shared"),
    "test_trust.py::test_gate_catches_invented_counts_and_context": ("security", "", "shared"),
    "test_trust.py::test_red_team_gate_after_hardening": (
        "security", "scientific", "claim on an in-sample corpus (AUD-24); shared"),
    "test_trust.py::test_template_narrative_is_faithful_to_its_own_facts": ("security", "", "shared"),
    "test_trust.py::test_fairness_audit_rates_and_disparity": ("code_path", "", "ranges only; shared"),
    "test_trust.py::test_group_rates_by_hand": ("numerical", "", ""),
    "test_trust.py::test_conformal_coverage_holds_on_test": (
        "statistical", "", "loose: 4-15 points of slack on one split; mutates shared bundle"),
    "test_trust.py::test_conformal_quantiles_by_hand": ("numerical", "", "n = 3, where the correction is invisible"),
    "test_trust.py::test_monitor_flags_shifted_batch": ("scientific", "", "a 50x shift; shared"),
    "test_trust.py::test_ablation_runs_on_two_groups": ("code_path", "", "shared"),
    "test_trust.py::test_runlog_records_training": ("code_path", "", "shared"),
    "test_trust.py::test_ensemble_uncertainty_rises_under_attack": (
        "scientific", "", "direction only (AUD-11: a score proxy); shared"),
    "test_trust.py::test_experiments_weighting_and_learning_curve": ("code_path", "", "shared"),
    "test_trust.py::test_threshold_policies_equalise_fpr": ("code_path", "numerical", "shared"),
    "test_trust.py::test_tune_writes_params_and_train_applies_them": (
        "integration", "", "retrains in the shared workspace, snapshots and restores models/"),
    "test_trust.py::test_report_compiles_with_partial_artifacts": ("code_path", "", "shared"),
    "test_trust.py::test_ood_detector_flags_shifted_inputs_and_forces_review": (
        "scientific", "integration", "conditional: the override is checked only if a calibrator is attached; "
                                     "mutates shared bundle"),
    "test_trust.py::test_counterfactual_search_flips_detected_frauds": (
        "code_path", "data", "conditional: full-stack branch needs a calibrator; field check is tautological"),
    "test_trust.py::test_membership_inference_audit": ("scientific", "numerical", "shared"),
    "test_trust.py::test_release_gate_compares_and_promotes": (
        "integration", "", "conditional: runs the attack itself if hardened.joblib is missing; shared"),
    "test_trust.py::test_prompt_injection_is_isolated_and_contained": ("security", "", "shared"),
    "test_trust.py::test_replay_detects_population_shift": (
        "scientific", "", "shared; its lag-0 assertion holds for a monitor that alerts every day (TST-07)"),
    "test_trust.py::test_feedback_loop_policies": ("code_path", "numerical", "shared"),
    "test_trust.py::test_poisoning_lowers_target_recall_and_sanitiser_removes_poison": (
        "scientific", "numerical", "direction allows no effect (<=); shared"),
    "test_trust.py::test_datasheet_is_computed_from_the_data": ("data", "", "shared"),
    "test_trust.py::test_policy_sensitivity_sweeps": ("numerical", "scientific", "conditional calibration; shared"),
    "test_trust.py::test_explanation_stability_checks": ("code_path", "numerical", "shared"),
    "test_trust.py::test_lineage_flags_stale_artifacts": ("code_path", "", "shared; touches mtimes"),
    "test_trust.py::test_scorecard_ranks_every_saved_model": ("code_path", "numerical", "shared"),
    "test_trust.py::test_calibration_parity_per_group": ("numerical", "", ""),
    "test_trust.py::test_threat_model_is_built_from_artifacts": ("code_path", "", "conditional; shared"),
    "test_trust.py::test_confidence_intervals_and_paired_bootstrap": ("statistical", "code_path", "shared"),
    "test_trust.py::test_site_is_self_contained": ("code_path", "security", "shared"),
    "test_trust.py::test_site_demotes_report_headings": ("code_path", "", ""),
    # ------------------------------------------------------------------ files merged after 9e70ce6
    "test_sprint_methodology.py::test_prior_amount_does_not_depend_on_other_accounts": (
        "numerical", "scientific", "leakage (other accounts' rows)"),
    "test_sprint_methodology.py::test_engineered_features_are_bit_identical_after_truncating_the_future": (
        "scientific", "numerical", "leakage; invariance under deleting the future"),
    "test_sprint_methodology.py::test_history_ignores_labels_and_same_step_rows": ("scientific", "", "leakage"),
    "test_sprint_methodology.py::test_weighting_study_can_choose_without_test_labels": (
        "scientific", "", "pin A01; leakage"),
    "test_sprint_methodology.py::test_privacy_leaf_sweep_can_choose_without_test_labels": (
        "scientific", "", "pin A01; leakage"),
    "test_sprint_methodology.py::test_fast_bootstrap_average_precision_matches_sklearn": ("numerical", "", ""),
    "test_sprint_llm_safety.py::test_llm02_a_hundred_times_a_real_amount_is_not_a_fact": ("security", "", ""),
    "test_sprint_llm_safety.py::test_llm02_log_odds_contributions_do_not_license_small_integers": (
        "security", "", ""),
    "test_sprint_llm_safety.py::test_llm02_honest_percentages_still_pass": ("security", "", ""),
    "test_sprint_llm_safety.py::test_llm03_text_a_reader_cannot_see_is_rejected": ("security", "", ""),
    "test_sprint_llm_safety.py::test_llm03_compatibility_forms_and_homoglyphs_cannot_dodge_the_word_checks": (
        "security", "", ""),
    "test_sprint_llm_safety.py::test_llm03_the_unicode_minus_sign_is_read_as_a_minus": ("security", "numerical", ""),
    "test_sprint_llm_safety.py::test_llm03_ordinary_typography_still_passes": ("security", "", ""),
    "test_sprint_llm_safety.py::test_llm01_free_text_in_type_is_refused_before_any_facts_are_built": (
        "security", "integration", "shared"),
    "test_sprint_llm_safety.py::test_llm01_build_facts_refuses_an_unknown_type": ("security", "", ""),
    "test_sprint_llm_safety.py::test_llm01_the_narrate_cli_runs_the_schema_gate": ("security", "integration", ""),
    "test_sprint_llm_safety.py::test_llm01_injection_eval_measures_the_type_field": (
        "security", "scientific", "shared; the eval measures what it reports"),
    "test_sprint_llm_safety.py::test_llm13_report_states_the_injection_sample_it_used": (
        "code_path", "", "report text"),
    "test_sprint_llm_safety.py::test_llm09_reference_substitution_does_not_depend_on_the_batch": (
        "numerical", "", "shared; batch invariance"),
    "test_sprint_llm_safety.py::test_open_gate_rejects_prose_that_contradicts_the_action": ("security", "", "pin"),
    "test_sprint_llm_safety.py::test_open_gate_rejects_magnitude_words": ("security", "", "pin"),
    "test_sprint_llm_safety.py::test_open_gate_rejects_probability_unit_confusion": ("security", "", "pin"),
    "test_sprint_llm_safety.py::test_open_gate_rejects_invented_fraud_history": ("security", "", "pin"),
    "test_sprint_llm_safety.py::test_open_gate_accepts_a_faithful_note_about_absent_history": (
        "security", "", "pin"),
    "test_sprint_llm_safety.py::test_open_facts_explain_a_novelty_forced_review": ("integration", "", "pin"),
    "test_sprint_llm_safety.py::test_open_template_is_not_confident_about_a_review": ("security", "", "pin"),
    "test_sprint_data_realism.py::test_default_output_is_byte_identical_to_the_original_generator": (
        "data", "numerical", "reproducibility (sha256)"),
    "test_sprint_data_realism.py::test_default_preset_and_default_object_are_the_original_generator": (
        "data", "", ""),
    "test_sprint_data_realism.py::test_variants_are_schema_valid_and_paired_with_the_default": ("data", "", ""),
    "test_sprint_data_realism.py::test_preset_name_and_object_give_the_same_rows": ("data", "", ""),
    "test_sprint_data_realism.py::test_consistent_removes_the_fraud_only_destination_identity_and_the_drain_defects":
        ("data", "scientific", "generator artifact"),
    "test_sprint_data_realism.py::test_harder_makes_every_bookkeeping_identity_class_symmetric": (
        "data", "scientific", "generator artifact"),
    "test_sprint_data_realism.py::test_one_knob_changes_only_its_mechanism": ("data", "", ""),
    "test_sprint_data_realism.py::test_mule_legit_share_routes_legit_money_to_mules": ("data", "", ""),
    "test_sprint_data_realism.py::test_invalid_realism_is_rejected": ("data", "code_path", ""),
    "test_sprint_data_realism.py::test_default_generator_writes_no_zero_amount_transactions": ("data", "", "pin"),
    "test_sprint_data_realism.py::test_default_legit_drains_credit_the_destination_with_the_recorded_amount": (
        "data", "", "pin"),
    "test_sprint_data_realism.py::test_psi_sees_a_shift_in_a_binary_feature": (
        "statistical", "", "was pin DR-08; fixed, now a regression test"),
    "test_sprint_data_realism.py::test_monitor_reference_covers_binary_features": (
        "statistical", "", "was pin DR-08; fixed, now a regression test"),
    "test_sprint_datasets.py::test_new_registry_entries_are_honest_about_what_the_data_is": (
        "data", "", "provenance"),
    "test_sprint_datasets.py::test_committed_lock_covers_the_new_downloads_with_the_published_sizes": (
        "data", "", "provenance"),
    "test_sprint_datasets.py::test_local_files_if_present_match_the_committed_lock": (
        "data", "", "provenance; skipped unless the datasets were downloaded"),
    "test_sprint_datasets.py::test_elliptic_loader_maps_classes_drops_unknown_and_keeps_time_out_of_the_features": (
        "data", "scientific", ""),
    "test_sprint_datasets.py::test_elliptic_loader_refuses_a_changed_file_and_an_unexpected_archive": (
        "data", "security", "checksum"),
    "test_sprint_datasets.py::test_paysim_mirror_reads_only_paysim_csv_and_matches_the_kaggle_path": (
        "data", "integration", ""),
    "test_sprint_datasets.py::test_paysim_mirror_refuses_wrong_layouts_and_changed_files": (
        "data", "security", "checksum"),
    "test_sprint_datasets.py::test_multi_file_download_records_each_file_and_refuses_changed_upstream": (
        "data", "security", "checksum; fake download"),
    "test_sprint_datasets.py::test_failed_single_file_download_leaves_no_temporary_file": ("code_path", "", ""),
    "test_sprint_datasets.py::test_ieee_cis_file_is_checksum_locked_like_every_other_dataset": (
        "data", "security", "checksum"),
    "test_sprint_datasets.py::test_lean_paysim_features_equal_the_benchmark_native_features": (
        "numerical", "integration", "independent implementation"),
    "test_sprint_datasets.py::test_paysim_experiment_reads_the_archive_exactly_like_the_loader": (
        "integration", "data", ""),
    "test_sprint_datasets.py::test_fast_weighted_average_precision_equals_sklearn_with_ties_and_weights": (
        "numerical", "", "reference implementation"),
    "test_sprint_datasets.py::test_every_registered_dataset_has_a_native_feature_builder": (
        "integration", "code_path", ""),
    # ------------------------------------------------------------------ test_sprint_integration.py (added later)
    "test_sprint_integration.py::test_rt06_summary_leads_with_the_realistic_fragility_when_it_is_measured": (
        "scientific", "", "report wording"),
    "test_sprint_integration.py::test_rt06_counterfactual_run_publishes_the_realistic_search": (
        "integration", "scientific", "shared; realistic flip rate <= unrestricted"),
    # ------------------------------------------------------------------ test_sprint_calibration.py
    # ("study library" = the test exercises scripts/sprint/<study>/, not the package under src/)
    "test_sprint_calibration.py::test_cal_b1_selective_table_scores_the_band_it_names": (
        "integration", "numerical", "table rows recounted with decide() on the stored band"),
    "test_sprint_calibration.py::test_cal_b1_high_cost_ratio_band_is_not_silently_widened": ("numerical", "", ""),
    "test_sprint_calibration.py::test_cal_b2_decide_does_not_auto_allow_an_undefined_probability": (
        "numerical", "security", "NaN goes to review"),
    "test_sprint_calibration.py::test_cal_b3_report_prints_counts_as_integers": ("code_path", "", "report format"),
    "test_sprint_calibration.py::test_isotonic_bayes_rule_is_the_cost_tuned_threshold_of_its_own_calibration_set": (
        "numerical", "scientific", "expected cost from evaluate.tune_threshold (inherits TST-03 on weak scores)"),
    "test_sprint_calibration.py::test_isotonic_gives_zero_probability_below_its_lowest_positive_and_parametric_maps_"
    "do_not": ("numerical", "", "study library"),
    "test_sprint_calibration.py::test_zero_fraud_part_of_the_log_loss_is_what_the_clip_charges_for_exact_zeros": (
        "numerical", "", "study library"),
    "test_sprint_calibration.py::test_parametric_calibrators_recover_a_known_map": (
        "statistical", "", "known-truth simulation; study library"),
    "test_sprint_calibration.py::test_platt_stays_finite_on_a_separable_calibration_set": (
        "numerical", "", "study library"),
    "test_sprint_calibration.py::test_prior_calibrator_inverts_balanced_class_weights": (
        "numerical", "", "study library"),
    "test_sprint_calibration.py::test_prior_shift_and_em_recover_a_new_prevalence": (
        "statistical", "", "known-truth simulation; study library"),
    "test_sprint_calibration.py::test_raw_cut_is_the_score_at_which_the_calibrated_rule_switches": (
        "numerical", "", "study library"),
    "test_sprint_calibration.py::test_cluster_sums_reproduce_plain_metrics_and_the_bootstrap_reweights_draws": (
        "numerical", "statistical", "study library"),
    "test_sprint_calibration.py::test_compression_preserves_the_sums_the_study_reports": (
        "numerical", "", "study library"),
    "test_sprint_calibration.py::test_oracle_cost_is_the_minimum_over_thresholds": (
        "numerical", "", "study library; expected minimum from evaluate.tune_threshold (inherits TST-03)"),
    "test_sprint_calibration.py::test_slope_and_intercept_detect_overconfidence_and_a_wrong_level": (
        "statistical", "", "known-truth simulation; study library"),
    "test_sprint_calibration.py::test_equal_mass_ece_sees_what_equal_width_ece_cannot": (
        "scientific", "statistical", "AUD-10 demonstrated on a simulation; study library"),
    "test_sprint_calibration.py::test_three_way_shares_match_calibration_decide": (
        "integration", "", "study library against calibration.decide"),
    "test_sprint_calibration.py::test_stratified_chunks_are_disjoint_with_the_requested_composition": (
        "data", "", "study library"),
    "test_sprint_calibration.py::test_results_files_carry_the_numbers_the_document_quotes": (
        "scientific", "", "result-file guard: asserts on stored experiment output, not on code"),
    # ------------------------------------------------------------------ test_sprint_fairness.py
    "test_sprint_fairness.py::test_threshold_for_fpr_meets_its_target_and_is_the_smallest_that_does": (
        "numerical", "", "30 seeded cases; both sides of the bound"),
    "test_sprint_fairness.py::test_threshold_for_fpr_on_the_documented_example": ("numerical", "", ""),
    "test_sprint_fairness.py::test_threshold_for_fpr_without_legit_rows_does_not_block_the_group": (
        "code_path", "", "edge case"),
    "test_sprint_fairness.py::test_capped_policy_meets_its_cap_on_the_validation_rows_it_was_fitted_on": (
        "numerical", "", ""),
    "test_sprint_fairness.py::test_a_group_missing_from_validation_gets_the_global_threshold_not_one": (
        "numerical", "integration", ""),
    "test_sprint_fairness.py::test_apply_refuses_an_unseen_group_without_a_default": ("code_path", "", ""),
    "test_sprint_fairness.py::test_fitted_bins_reproduce_the_within_frame_quintiles_on_the_frame_they_were_fitted_"
    "on": ("numerical", "", ""),
    "test_sprint_fairness.py::test_a_rows_group_does_not_depend_on_the_other_rows_it_is_scored_with": (
        "scientific", "data", "segment membership must not depend on the evaluated frame"),
    "test_sprint_fairness.py::test_threshold_policy_groups_test_rows_with_the_validation_bins": (
        "scientific", "integration", ""),
    "test_sprint_fairness.py::test_parity_gives_no_verdict_for_a_group_without_frauds": ("scientific", "", ""),
    "test_sprint_fairness.py::test_report_shows_no_rate_for_a_group_without_frauds_or_alerts": (
        "code_path", "", "report format"),
    "test_sprint_fairness.py::test_a_segment_whose_fraud_bearing_groups_have_the_same_fpr_is_not_flagged": (
        "scientific", "", "pin FAIR-05"),
    "test_sprint_fairness.py::test_ood_detector_does_not_hold_a_rare_legitimate_type_many_times_more_often": (
        "scientific", "", "pin FAIR-08"),
    # ------------------------------------------------------------------ test_sprint_observability.py
    "test_sprint_observability.py::test_alert_rate_z_counts_the_reference_sampling_error": (
        "statistical", "numerical", "window and reference of equal size, so which size is used cannot be told (M15)"),
    "test_sprint_observability.py::test_alert_rate_z_is_standard_normal_under_no_change": (
        "statistical", "", "Monte Carlo; equal sizes again"),
    "test_sprint_observability.py::test_sub_day_window_is_not_compared_with_the_whole_day_hour_profile": (
        "scientific", "", ""),
    "test_sprint_observability.py::test_psi_measures_binary_and_near_constant_features": (
        "numerical", "", "bounds, plus one exact check that decile bins are unchanged"),
    "test_sprint_observability.py::test_monitor_reference_covers_binary_and_near_constant_inputs": (
        "scientific", "", ""),
    "test_sprint_observability.py::test_daily_monitoring_leaves_recall_undefined_on_a_day_without_frauds": (
        "numerical", "", ""),
    "test_sprint_observability.py::test_reference_path_follows_the_models_directory": (
        "integration", "", "AUD-39's open part, fixed"),
    "test_sprint_observability.py::test_window_statistics_reproduce_check_features": (
        "integration", "numerical", "study library against monitor.check_features"),
    "test_sprint_observability.py::test_ks_statistic_matches_scipy_with_ties": ("numerical", "", "study library"),
    "test_sprint_observability.py::test_incremental_rescoring_equals_full_scoring": (
        "numerical", "", "study library"),
    "test_sprint_observability.py::test_scenarios_change_what_they_claim_and_nothing_else": (
        "data", "", "study library"),
    "test_sprint_observability.py::test_battery_holds_its_family_wise_false_alarm_rate": (
        "statistical", "", "Monte Carlo; study library"),
    "test_sprint_observability.py::test_label_delay_power_matches_simulation": (
        "statistical", "", "Monte Carlo; study library"),
    "test_sprint_observability.py::test_stratified_conditional_test_counts_the_comparison_sample": (
        "statistical", "", "Monte Carlo; study library"),
    "test_sprint_observability.py::test_retrain_check_summary_reads_the_counts_it_is_given": (
        "numerical", "", "study library"),
    "test_sprint_observability.py::test_coverage_check_measures_the_inputs_the_reference_drops": (
        "scientific", "", "study library"),
    # ------------------------------------------------------------------ test_sprint_perf.py
    "test_sprint_perf.py::test_score_is_identical_to_the_shipped_version_for_every_bundle_shape": (
        "numerical", "integration", "reference: the previous implementation, kept in the study's scripts"),
    "test_sprint_perf.py::test_score_keeps_overriding_a_decision_column_the_caller_brought": ("code_path", "", ""),
    "test_sprint_perf.py::test_score_does_not_modify_its_input": ("code_path", "", ""),
    "test_sprint_perf.py::test_score_with_matrix_returns_the_matrix_the_scores_came_from": ("integration", "", ""),
    "test_sprint_perf.py::test_ood_override_is_not_truncated_when_the_decision_labels_are_short": (
        "integration", "", "numpy string-width truncation of 'review'"),
    "test_sprint_perf.py::test_bench_leaves_request_logging_as_it_found_it": ("code_path", "", "side effect"),
    "test_sprint_perf.py::test_bench_records_the_machine_repeats_batches_and_splits_a_decision_into_steps": (
        "code_path", "", "keys and shapes of the benchmark output"),
    "test_sprint_perf.py::test_bench_report_does_not_rank_the_remainder_as_a_step": (
        "code_path", "scientific", "report wording"),
    "test_sprint_perf.py::test_bench_report_does_not_draw_a_product_conclusion_from_the_cost_of_reasons": (
        "scientific", "", "report wording"),
    "test_sprint_perf.py::test_bench_report_shows_the_load_at_both_ends_of_the_run_and_for_each_thread_setting": (
        "code_path", "", "report format"),
    "test_sprint_perf.py::test_bench_thread_sweep_passes_no_stages_on_to_its_children": ("code_path", "", ""),
    "test_sprint_perf.py::test_bench_summary_statistics": ("numerical", "", ""),
    "test_sprint_perf.py::test_array_based_features_equal_the_shipped_ones": (
        "numerical", "", "prototype against the shipped code; study library"),
    "test_sprint_perf.py::test_array_based_features_fall_back_on_frames_they_were_not_checked_on": (
        "code_path", "", "study library"),
    "test_sprint_perf.py::test_history_prototype_equals_add_history_on_arbitrary_small_ledgers": (
        "numerical", "", "hypothesis (not derandomised); prototype against sequence.add_history; study library"),
    "test_sprint_perf.py::test_history_prototype_handles_missing_accounts_ties_and_a_single_row": (
        "numerical", "", "study library"),
    "test_sprint_perf.py::test_compiled_ood_detector_equals_ood_flag": ("numerical", "", "study library"),
    "test_sprint_perf.py::test_patched_request_scoring_returns_what_the_api_returns": (
        "integration", "", "study library against the API"),
    "test_sprint_perf.py::test_log_line_prototype_writes_the_same_bytes": ("numerical", "", "study library"),
    "test_sprint_perf.py::test_vectorised_bin_thresholds_equal_scikit_learns": ("numerical", "", "study library"),
    "test_sprint_perf.py::test_model_fitted_with_the_vectorised_thresholds_is_the_same_model": (
        "numerical", "", "study library"),
    "test_sprint_perf.py::test_binning_shim_refuses_an_unchecked_scikit_learn": ("code_path", "", "study library"),
    "test_sprint_perf.py::test_api_engineers_a_request_once": ("code_path", "", "pin PERF-04"),
    "test_sprint_perf.py::test_shap_explainer_is_built_once_per_model": ("code_path", "", "pin PERF-07"),
    "test_sprint_perf.py::test_weighted_binning_sorts_each_feature_once": (
        "code_path", "", "pin PERF-01; the behaviour pinned is scikit-learn's, not this repository's"),
    # ------------------------------------------------------------------ test_sprint_privacy.py
    "test_sprint_privacy.py::test_attack_uses_every_member_instead_of_a_random_subsample": (
        "statistical", "numerical", "AUC equal to scikit-learn's"),
    "test_sprint_privacy.py::test_attack_still_caps_very_large_sides": ("code_path", "", ""),
    "test_sprint_privacy.py::test_auc_and_advantage_match_the_roc_curve_with_ties": ("numerical", "", ""),
    "test_sprint_privacy.py::test_no_leak_gets_an_interval_around_one_half_and_an_advantage_at_chance_level": (
        "statistical", "", "null simulation, one seed"),
    "test_sprint_privacy.py::test_memorised_members_get_an_interval_above_one_half": (
        "statistical", "", "known-truth simulation"),
    "test_sprint_privacy.py::test_asking_for_intervals_does_not_change_the_point_estimates": ("numerical", "", ""),
    "test_sprint_privacy.py::test_report_does_not_rank_models_whose_intervals_include_one_half": (
        "scientific", "", "report wording"),
    "test_sprint_privacy.py::test_report_names_no_leak_when_every_interval_includes_one_half": (
        "scientific", "", "report wording"),
    "test_sprint_privacy.py::test_report_keeps_an_interval_wholly_below_one_half_apart_from_one_that_includes_it": (
        "scientific", "", "report wording"),
    "test_sprint_privacy.py::test_report_survives_a_class_too_small_to_attack": ("code_path", "", ""),
    "test_sprint_privacy.py::test_leaf_sweep_carries_the_interval_of_each_attack_auc": ("code_path", "", ""),
    "test_sprint_privacy.py::test_tpr_at_fpr_is_conservative_with_ties_and_small_samples": (
        "numerical", "", "study library"),
    "test_sprint_privacy.py::test_auc_counts_ties_as_half": ("numerical", "", "study library"),
    "test_sprint_privacy.py::test_lira_finds_members_a_global_threshold_cannot": (
        "statistical", "", "known-truth simulation; study library"),
    "test_sprint_privacy.py::test_early_stopping_holdout_is_reconstructed_exactly": (
        "numerical", "scientific", "refit reproduces the model; study library"),
    "test_sprint_privacy.py::test_phi_is_the_logit_of_the_true_class_and_orders_like_the_loss": (
        "numerical", "", "study library"),
    "test_sprint_privacy.py::test_cluster_bootstrap_interval_reflects_between_cluster_spread": (
        "statistical", "", "study library"),
    "test_sprint_privacy.py::test_a_world_is_reproducible_and_shaped_like_the_pipeline": (
        "data", "numerical", "reproducibility; study library"),
    "test_sprint_privacy.py::test_model_recipes_are_the_repositorys": (
        "integration", "", "study library against train.build_models and tuned_params.json"),
    "test_sprint_privacy.py::test_ensemble_members_early_stop_on_rows_they_were_not_fitted_to": (
        "scientific", "", "pin (a08-privacy): bootstrap members early-stop on rows their trees were fitted to"),
    "test_sprint_privacy.py::test_request_log_is_on_by_default_and_keeps_exact_money_values_and_the_raw_score": (
        "security", "", "documents what the request log holds"),
    "test_sprint_privacy.py::test_an_account_id_sent_as_request_id_does_not_reach_the_log": (
        "security", "", "pin (a08-privacy)"),
    "test_sprint_privacy.py::test_request_log_is_readable_by_its_owner_only": ("security", "", "pin (a08-privacy)"),
    "test_sprint_privacy.py::test_results_the_served_recipe_leaks_frauds_and_the_placebo_does_not": (
        "scientific", "", "result-file guard: asserts on stored experiment output, not on code"),
    "test_sprint_privacy.py::test_results_randomly_sampled_legitimate_rows_show_no_leak_on_average": (
        "scientific", "", "result-file guard"),
    "test_sprint_privacy.py::test_results_atypical_legitimate_rows_are_too_few_in_the_sample_to_support_only_frauds_"
    "are_exposed": ("scientific", "", "result-file guard"),
    "test_sprint_privacy.py::test_results_early_stopping_holdout_rows_are_not_members": (
        "scientific", "", "result-file guard"),
    "test_sprint_privacy.py::test_results_adversarial_training_raises_the_leak": (
        "scientific", "", "result-file guard"),
    "test_sprint_privacy.py::test_results_hardening_gain_is_stated_pooled_and_per_world": (
        "scientific", "numerical", "result-file guard; recomputes the mean from the per-world rows"),
    "test_sprint_privacy.py::test_results_four_shadow_rows_are_compared_with_the_pooled_sd_rows": (
        "scientific", "", "result-file guard"),
    "test_sprint_privacy.py::test_results_longer_trained_draws_leak_more_but_better_draws_are_not_shown_to": (
        "scientific", "", "result-file guard"),
    "test_sprint_privacy.py::test_results_mitigations_have_the_stated_sign": ("scientific", "", "result-file guard"),
    "test_sprint_privacy.py::test_results_agree_with_an_independent_recomputation": (
        "scientific", "", "result-file guard"),
    "test_sprint_privacy.py::test_independent_likelihood_ratio_code_matches_the_library": (
        "numerical", "", "two implementations in the study's scripts"),
    "test_sprint_privacy.py::test_results_request_log_rows_link_back_to_the_ledger": (
        "scientific", "security", "result-file guard"),
    "test_sprint_privacy.py::test_results_request_log_linkage_states_its_ledger_and_its_sample": (
        "scientific", "security", "result-file guard"),
    "test_sprint_privacy.py::test_the_generator_rounds_amounts_to_cents_and_the_log_review_says_so": (
        "data", "", "also asserts on a docstring"),
    "test_sprint_privacy.py::test_document_keeps_the_corrections_from_independent_verification": (
        "scientific", "", "document-text guard: asserts on docs/privacy_deep_audit.md"),
    # ------------------------------------------------------------------ test_sprint_repro.py
    "test_sprint_repro.py::test_data_fingerprint_survives_a_copy_and_a_new_modification_time": (
        "data", "", "provenance; shared (read only)"),
    "test_sprint_repro.py::test_data_fingerprint_changes_when_one_byte_changes": ("data", "", "provenance"),
    "test_sprint_repro.py::test_data_fingerprint_is_none_without_the_splits": ("code_path", "", ""),
    "test_sprint_repro.py::test_data_fingerprint_identifies_the_files_not_the_rows": (
        "data", "", "provenance; states the limit of the fingerprint"),
    "test_sprint_repro.py::test_content_fingerprints_are_the_same_for_every_load_process_and_hash_seed": (
        "numerical", "", "reproducibility; subprocess"),
    "test_sprint_repro.py::test_forest_fingerprint_is_stable_although_its_pickle_is_not": (
        "numerical", "", "reproducibility; subprocess"),
    "test_sprint_repro.py::test_estimator_fingerprint_ignores_the_thread_count_recorded_at_fit_time": (
        "numerical", "", "provenance"),
    "test_sprint_repro.py::test_two_machines_that_learn_the_same_model_get_the_same_estimator_fingerprint": (
        "numerical", "", "reproducibility; subprocess; thread count stands in for a second machine"),
    "test_sprint_repro.py::test_legacy_model_fingerprint_does_not_depend_on_the_training_machines_thread_count": (
        "numerical", "", "pin (a15); subprocess"),
    "test_sprint_repro.py::test_estimator_fingerprint_changes_when_the_model_changes": ("numerical", "", "provenance"),
    "test_sprint_repro.py::test_xgboost_fingerprint_ignores_the_thread_count_in_the_pickled_booster": (
        "numerical", "", "skipped where xgboost cannot load (it cannot on this machine)"),
    "test_sprint_repro.py::test_decision_fingerprint_covers_the_rule_and_the_estimator_fingerprint_does_not": (
        "numerical", "integration", "provenance"),
    "test_sprint_repro.py::test_decision_fingerprint_changes_with_each_of_its_six_parts": (
        "numerical", "", "provenance; written after a verifier's mutant survived the first version"),
    "test_sprint_repro.py::test_fingerprints_handle_an_object_whose_pickled_state_is_not_a_container": (
        "code_path", "numerical", ""),
    "test_sprint_repro.py::test_estimator_fingerprint_leaves_out_verbose_and_n_jobs_and_nothing_else_among_the_"
    "parameters": ("numerical", "", "provenance"),
    "test_sprint_repro.py::test_canonical_walk_ignores_dict_order_and_padding_and_reads_values": (
        "numerical", "", ""),
    "test_sprint_repro.py::test_lineage_audit_and_report_carry_the_content_identifiers": (
        "integration", "", "shared (read only)"),
    "test_sprint_repro.py::test_lineage_report_does_not_promise_more_than_was_checked": (
        "scientific", "", "report wording"),
    "test_sprint_repro.py::test_run_log_entry_says_which_code_data_parameters_and_libraries": (
        "integration", "data", "provenance"),
    "test_sprint_repro.py::test_run_log_marks_a_dirty_tree_and_handles_a_directory_that_is_not_a_checkout": (
        "code_path", "", "builds its own git repository in a temporary directory"),
    "test_sprint_repro.py::test_fraud_runs_prints_old_and_new_entries": ("code_path", "", ""),
    "test_sprint_repro.py::test_default_synthetic_data_is_the_file_the_committed_numbers_were_computed_on": (
        "data", "numerical", "SHA-256 of the 300,000-row file; skipped off the recorded platform and library versions"),
    "test_sprint_repro.py::test_reproduce_target_tunes_first_names_the_candidates_and_cannot_run_in_parallel": (
        "code_path", "", "reads the Makefile's text; make is not run"),
    "test_sprint_repro.py::test_training_records_which_candidate_models_were_unavailable": (
        "data", "", "pin (a15)"),
    "test_sprint_repro.py::test_results_report_names_the_data_it_was_computed_from": ("data", "", "pin (a15)"),
    "test_sprint_repro.py::test_shap_summary_figure_is_the_same_file_on_every_run": (
        "numerical", "", "pin (a15); subprocess"),
    # ------------------------------------------------------------------ test_sprint_testing.py (this audit)
    "test_sprint_testing.py::test_decision_rules_do_not_depend_on_test_labels": (
        "scientific", "integration", "leakage; private workspace copy"),
    "test_sprint_testing.py::test_history_matches_a_brute_force_reference": ("numerical", "", "hypothesis"),
    "test_sprint_testing.py::test_history_window_boundary_is_pinned": ("numerical", "", ""),
    "test_sprint_testing.py::test_temporal_split_windows_are_disjoint_and_in_time_order": ("data", "scientific", ""),
    "test_sprint_testing.py::test_same_seed_gives_identical_predictions_and_the_seed_matters": (
        "numerical", "", "reproducibility"),
    "test_sprint_testing.py::test_seed_variance_study_retrains_with_each_seed": ("scientific", "", ""),
    "test_sprint_testing.py::test_predictions_do_not_depend_on_pythonhashseed": (
        "numerical", "integration", "reproducibility; subprocess"),
    "test_sprint_testing.py::test_cost_tuned_threshold_is_the_brute_force_optimum": ("numerical", "", "hypothesis"),
    "test_sprint_testing.py::test_balance_error_and_delta_features_by_hand": ("numerical", "", ""),
    "test_sprint_testing.py::test_psi_by_hand_uses_the_reference_deciles": ("numerical", "", ""),
    "test_sprint_testing.py::test_monitor_alert_rate_z_uses_the_batch_size": (
        "statistical", "numerical", "two-sample z by hand, window 25 times smaller than the reference"),
    "test_sprint_testing.py::test_faithfulness_gate_number_tolerance": ("security", "", ""),
    "test_sprint_testing.py::test_isotonic_calibration_repairs_class_weight_inflation": (
        "statistical", "scientific", "known-truth simulation"),
    "test_sprint_testing.py::test_conformal_coverage_matches_finite_sample_theory": (
        "statistical", "", "Monte Carlo against exact theory"),
    "test_sprint_testing.py::test_stratified_split_puts_the_expected_fraud_count_in_each_part": ("data", "", ""),
    "test_sprint_testing.py::test_deployed_decision_is_the_calibrated_three_way_rule": ("integration", "", "stubs"),
    "test_sprint_testing.py::test_out_of_distribution_rows_are_always_reviewed": ("integration", "security",
                                                                                 "stubs"),
    "test_sprint_testing.py::test_chosen_review_band_respects_the_budget": ("numerical", "", "hypothesis"),
    "test_sprint_testing.py::test_ensemble_abstention_uses_the_ensembles_own_threshold": (
        "scientific", "", "private workspace copy"),
    "test_sprint_testing.py::test_cli_and_api_give_the_same_decisions": ("integration", "", ""),
    "test_sprint_testing.py::test_tune_threshold_counts_false_positives_where_no_fraud_is_flagged": (
        "numerical", "", "pin TST-03 (new)"),
    "test_sprint_testing.py::test_threshold_policy_report_survives_a_policy_with_no_false_positives": (
        "code_path", "", "pin TST-14 (new)"),
    "test_sprint_testing.py::test_monitor_is_quiet_on_a_batch_like_its_reference_and_names_the_feature_that_moved": (
        "statistical", "", "known-truth simulation"),
    "test_sprint_testing.py::test_replay_monitor_is_not_already_alerting_before_the_shift": (
        "scientific", "", "pin TST-07 (AUD-32 seen from the suite); private workspace copy"),
    "test_sprint_testing.py::test_runlog_test_does_not_depend_on_running_before_the_release_test": (
        "code_path", "", "pin TST-05 (new): an order dependence in test_trust.py; calls that test on a private log"),
    # ------------------------------------------------------------------ test_sprint_testing_fix.py (correction pass)
    "test_sprint_testing_fix.py::test_tst05_pin_reason_states_the_shuffled_runs_that_failed": (
        "scientific", "", "result-file guard: the TST-05 pin's stated evidence against isolation.json, not code"),
    "test_sprint_testing_fix.py::test_hand_mutant_count_is_recorded_without_a_detection_rate_interval": (
        "scientific", "", "result-file guard: the registry record of the 24 hand mutants carries no interval"),
}
CATEGORIES = ("code_path", "numerical", "scientific", "data", "statistical", "security", "integration")


def collected() -> dict[str, list[str]]:
    """nodeid -> fixture closure, for every test pytest collects."""
    dump = OUT / "fixtures_per_test.json"
    OUT.mkdir(parents=True, exist_ok=True)
    here = Path(__file__).resolve().parent
    env = {**os.environ, "FIXTURE_DUMP": str(dump), "PYTHONPATH": f"{os.environ.get('PYTHONPATH', '')}:{here}"}
    subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider", "-p",
                    "shuffle_plugin"], cwd=REPO, capture_output=True, text=True, check=True, env=env)
    return json.loads(dump.read_text())


def main():
    assert all(v[0] in CATEGORIES and (not v[1] or v[1] in CATEGORIES) for v in L.values())
    rows, missing = [], []
    fixtures = collected()
    for node in fixtures:
        path, name = node.split("::", 1)
        func = re.sub(r"\[.*\]$", "", name)
        key = f"{Path(path).name}::{func}"
        if key not in L:
            missing.append(key)
            continue
        cat, second, notes = L[key]
        rows.append({"file": Path(path).name, "test": name, "function": func, "category": cat, "secondary": second,
                     "pin": bool(re.match(r"pin(\W|$)", notes)),
                     "uses_workspace": "trained_workspace" in fixtures[node], "notes": notes})
    if missing:
        raise SystemExit(f"unlabelled tests: {sorted(set(missing))}")
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "test_classification.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    funcs = {(r["file"], r["function"]): r for r in rows}
    summary = {"collected": len(rows), "functions": len(funcs),
               "by_category_collected": dict(Counter(r["category"] for r in rows)),
               "by_category_functions": dict(Counter(r["category"] for r in funcs.values())),
               "pins": sum(r["pin"] for r in funcs.values()),
               "uses_workspace_functions": sum(r["uses_workspace"] for r in funcs.values()),
               "uses_workspace_collected": sum(r["uses_workspace"] for r in rows),
               "by_file": {f: dict(Counter(r["category"] for (ff, _), r in funcs.items() if ff == f))
                           for f in sorted({r["file"] for r in rows})},
               "unused_labels": sorted(set(L) - {f"{a}::{b}" for a, b in funcs})}
    (OUT / "test_classification_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: summary[k] for k in ("collected", "functions", "by_category_functions", "pins",
                                              "uses_workspace_functions", "unused_labels")}, indent=1))


if __name__ == "__main__":
    main()
