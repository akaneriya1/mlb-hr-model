"""Research archive: feature groups, sub-models and one-off evaluations
that were studied but are NOT part of the production model.

Everything here was evaluated under pre-registered rules recorded in
``OVERNIGHT_REPORT.md`` and either rejected or kept only to serve a
shadow column. Modules were moved here unchanged (2026-12, portfolio
restructure); their data paths still resolve through ``hrmodel.config``.

Live dependencies from the production path (keep importable):
- ``final_eval.candidate_predict``  -> ``p_candidate`` shadow (predict.py)
- ``group_s.compute_live``          -> group-S columns computed live in predict.py
                                       (logged only; no served model consumes them)
- ``phase2_features.birthdates``    -> ``g_batter_age`` (production feature)
- ``ablation`` / ``phase2_study``   -> ``p_track2`` shadow (model/p_track2.py)

Index (phase -> outcome):
- Phase 1: ``extras``, ``stuff``, ``embed``, ``ablation``, ``seed_study``,
  ``ensemble``, ``final_eval``, ``decision_bootstrap`` — ensemble shelved
  (frozen-test edge not separable from zero); served as ``p_candidate``.
- Phase 2: ``park_xhr``, ``phase2_features``, ``phase2_study``,
  ``phase2_final_eval``, ``second_half_diag`` — features rejected;
  the top-shrink calibrator was promoted (lives in model/calibration.py).
- Phase 4: ``phase4_study``, ``phase4_final_eval`` — Track 1 promoted
  (its builder stays in build/phase4_track1.py).
- Phase 5C: ``pa_count``, ``starter_bf``, ``group_s``, ``phase5c_gate`` —
  seed gate failed; sub-models retained.
"""
