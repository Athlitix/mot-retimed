# AMENDMENT 2 (2026-10-19, later the same day) to PREREGISTRATION_v1 — factual correction

Committed before any run it governs. No test episode has been read out.

1. **Correction of a factual statement.** Prereg §4 and Amendment 1 (item on V-JEPA 2 weights) state that the HF
   `VJEPA2Model` encoder is the EMA *target* encoder and that the online encoder ships only in
   `original/model.pth`. This is wrong. Verified on 2026-10-19 (`tests/test_vjepa2_context.py::
   test_hf_encoder_is_online_not_ema`): the HF encoder weights are bit-identical to
   `original/model.pth["encoder"]` (the **online** context encoder the predictor was trained with); the EMA target
   encoder is `original/model.pth["target_encoder"]` (max |Δw| ≈ 0.015 vs HF).
2. **What the frozen protocol actually does (unchanged):** every V-JEPA 2 row uses the HF encoder — i.e. the
   online encoder — for the context path and for the targets z_A, z_B. Context is therefore exactly as in training;
   targets come from the online rather than the EMA encoder.
3. **Sensitivity row replaced.** The pre-registered "online vs target context" sensitivity is void (both were the same
   weights; the Kaggle dev rows tagged `vjepa2-vitl-online_a1` are identical to `vjepa2-vitl_a1` and are reported as
   such). It is replaced by **EMA targets** (`vjepa2-vitl-ema`: targets from `target_encoder`, context unchanged),
   dev split, V-JEPA 2-L, m2 and vj2, reported, never used to choose the primary rows.
4. `docs/DECISIONS.md` entries of 2026-10-19 that describe the HF weights as the EMA target encoder are superseded by
   this amendment.
