# AMENDMENT 3 (2026-10-19, later the same day) to PREREGISTRATION_v1 — S-ctrl accuracy criterion

Committed before any run it governs. No test episode has been read out. Source: `docs/reviews/ADVISOR_REVIEW_G1_amended.md`.

1. **Outcome disclosed.** The amended G1 of Amendment 1 **failed** on dev: S-ctrl for `videomae-base-short` on
   k400 gave acc_oracle 0.579 [0.497, 0.662] (n = 145, 16 excluded for no P2 token), margin_oracle 0.0191
   [0.0144, 0.0243]. Every other component passed (DINOv2 null; VideoMAE-B-short A-ablated CI ∋ 50 % on
   m2/m4/k400/m8; V-JEPA 2 leak test; S-ctrl on m2: acc 0.608 [0.524, 0.685], margin 0.0181 [0.0136, 0.0230]).
   `docs/results/E4/gates_dev_a1.json` is retained unchanged as the record.
2. **Diagnosis, not relaxation.** The accuracy criterion "lower bound of acc_oracle > 0.5" is withdrawn because
   (i) it compares against 0.5 rather than the row's own full condition and is therefore confounded by the
   A-ablated baseline bias: on dev it passed V-JEPA 2-L vj2 (0.634 [0.563, 0.705]) where acc_full_P2 = acc_oracle
   = 0.634 and **no episode changes sign** between the full and oracle conditions; (ii) at the fixed dev n its
   power is ≈ 0.5 at the effect sizes observed (threshold acc > 0.5805 at n = 145; 80 % power needs ≈ 0.614); the
   dev split cannot grow and a re-run is deterministic; (iii) the k400 fail and the m2 pass are the same
   observation (139 shared episodes, sign agreement 0.93; one episode separates fail from pass). This change is
   made after the dev outcome and is disclosed as such in the paper together with Amendment 1 item 1.
3. **Corrected S-ctrl.** Conditions, token sets (P1, P2), scores and the exclusion of episodes without a P2 token
   are unchanged from Amendment 1 item 2. Two components per (model, window), pooled over usable dev episodes with
   ≥ 1 P2 token, reportable bins, 95 % episode bootstrap (B = 10,000, seed 0):
   **(M)** margin_oracle = mean(s_oracle_P2 − s_full_P2); passes iff lower bound > 0.
   **(S)** lift_oracle = P(s_oracle_P2 > 0) − P(s_full_P2 > 0), paired over episodes; passes iff lower bound > 0.
   acc_oracle, acc_full_P2 and acc_abl_P2 are still reported for every row; none is a criterion. DINOv2: both
   components are 0 by construction and are reported as **n/a**, not as a fail.
4. **Amended G1 (A3)** = DINOv2 g_pred and g_enc within ±2 pts of 0 at every reportable bin ∧ VideoMAE-B-short
   A-ablated 95 % CI ∋ 50 % on every window ∧ V-JEPA 2 leak test ∧ S-ctrl (M) **and** (S) pass for
   `videomae-base-short` on m2 and k400. It is evaluated on the existing dev rows (no model re-run) and recorded
   in `docs/results/E4/gates_dev_a3.json`. G1′ unchanged.
5. **Labels, fixed from dev, never re-evaluated on test.** A (model, window) that fails (M) is labelled
   "instrument-insensitive (S-ctrl fail)" with every consequence of Amendment 1 item 2 (g_pred and margin reported
   as pre-registered; no floor / no-measurable-horizon / knee wording; H1 pairs and (a) TOST pairs that involve it
   "not evaluable", never "pass"; excluded from the A13 refit). A row that passes (M) but fails (S) is labelled
   "sign-form insensitive (S-ctrl S fail)": its g_pred, per-bin accuracies and every other accuracy-form statistic
   carry the label and support no inferential statement (no G1′-type claim, no 2σ accuracy claim); its margin-form
   statistics (G_r, knee, (a), (b), (c), intervention) are evaluable; it is excluded from the A13 refit. S-ctrl
   computed on test rows (the E5 local driver records it) is reported descriptively and never changes a label;
   Kaggle V-JEPA 2 test rows are run **without** S-ctrl (labels come from dev; decided now, before any test row).
6. **Dev outcome under this amendment (disclosed).** (M) passes on every video row. (S) fails on: `vjepa-vitl16`
   m2 (0.035 [−0.007, 0.077]; mi1 identical), `vjepa2-vitl` vj2 (0.000 [0.000, 0.000]; online identical),
   `vjepa2-vitl-mi0` vj2 (0.016 [−0.005, 0.044], sensitivity row). (S) passes on: videomae-base-short k400 / m2 /
   m4 / m8 (+0.062 / +0.105 / +0.087 / +0.073, lower bounds +0.028 / +0.056 / +0.026 / +0.027), vjepa-vitl16
   k400 (+0.076, lo +0.021) and m4 (+0.043, lo +0.009), vjepa2-vitl m2 (+0.098, lo +0.049) and m4 (+0.061,
   lo +0.009), vjepa2-vitl-ema m2, vjepa2-vitl-mi0 m2. Amended G1 (A3): **pass**.
7. **Switch rule (Amendment 1 item 6 / R4) re-evaluated under item 3:** V-JEPA 2 mask index 1 and index 0 both
   pass (M) on m2 and vj2, both pass (S) on m2, both fail (S) on vj2 → the rule does not fire; index 1 stays.
   V-JEPA v1 index 0 stays (0 vs 1 indistinguishable).
8. **Student instrument check.** Before the E7 pilot read-out: S-ctrl (M) and (S) on dev, windows m4, m2, m8,
   for the step-0 ViT-S student at 160 px and for the pilot arms `pi_star-s0` and `pi_ctrl-s0` (20k steps).
   Intervention rows on a window carry the labels of the step-0 student's S-ctrl on that window (item 5); the arms'
   S-ctrl is reported. Dev-only; no paper number; no gate on the pilot (G4 is sign-only).
9. **Order of test read-outs** (replaces Amendment 1 item 10): after this amendment is committed and
   `gates_dev_a3.json` shows the pass in item 4 — VideoMAE rows 1–4 and S2, V-JEPA v1, DINOv2 (local); V-JEPA 2
   rows (dev vj2 S-ctrl already recorded) on Kaggle without S-ctrl; the E7 pilot read-out after item 8.
10. Nothing in this amendment changes a quantity that enters a paper number. Items 2–3 are the second
    outcome-dependent change to G1; the paper reports the Amendment-1 outcome (item 1) and the Amendment-3
    outcome (item 6) side by side.
