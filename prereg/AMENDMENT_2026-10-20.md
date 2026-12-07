# AMENDMENT 4 (2026-10-20) to PREREGISTRATION_v1 — student read-out resolution

Committed before any run it governs. No intervention read-out exists on test; no arm contrast (π* − π_ctrl) has been
computed on any split at any resolution. Source: `docs/reviews/ADVISOR_REVIEW_student_instrument.md`.

1. **Outcome disclosed (Amendment 3 item 8).** At the pre-registered 160-px read-out (§7) the step-0 ViT-S student
   fails S-ctrl (M) and (S) on dev on every window: margin_oracle m4 +0.00001 [−0.00063, +0.00069] (n = 115),
   m2 −0.00024 [−0.00115, +0.00068] (n = 143), m8 −0.00032 [−0.00090, +0.00022] (n = 110); lift_oracle −0.017 /
   −0.014 / −0.009, CIs ∋ 0. Pilot arms (seed 0, 20k): π* (M) m4 +0.00133 [−0.00032, +0.00303], m2 +0.00021
   [−0.00138, +0.00181], m8 +0.00121 [−0.00043, +0.00287]; π_ctrl m4 +0.00024 [−0.00188, +0.00242], m2 −0.00097
   [−0.00319, +0.00130], m8 +0.00276 [+0.00067, +0.00517]. `videomae-base-short` at 224 px on the same episodes and
   code path passes (M) on m4/m2/m8/k400 (lower bounds +0.0085 / +0.0136 / +0.0048 / +0.0144).
   `docs/results/E4/sctrl_students_dev.json` is retained unchanged as the record.
2. **Consequence under the frozen rules.** By Amendment 3 items 5 and 8 every intervention row at 160 px on m4, m2 and
   m8 is labelled "instrument-insensitive (S-ctrl fail)". The §6 intervention test at 160 px is **not evaluable** on
   all three windows: its statistic is computed and reported exactly as pre-registered, but it supports neither the
   positive claim nor the kill (null) claim. "Not evaluable" is a third value of the §8 intervention column: C1-as-designed
   and Fallback (i) are unreachable; the submission is Fallback (ii) framing or Fallback (ii)/C5 according to (b) ∧ (c);
   the permitted abstract sentence of the "negative" row is **not** permitted; the only permitted abstract wording
   about the intervention is none, or "the pre-registered sampler intervention could not be evaluated: the student's
   predictor is insensitive to the identity instrument at the pre-registered read-out". H2(iii) is not evaluable. The
   Holm family stays m = 12 with the three intervention members counted as not rejected. G4 is not evaluable at
   160 px; Day-14 is then decided by G1 ∧ G2 ∧ G3. (c) runs as pre-registered on all rows; A13 excludes the student rows.
3. **Diagnosis, not treatment.** The step-0 student is untreated; its S-ctrl is blind to π* vs π_ctrl. The student was
   pretrained at 224 px (14×14 tokens); §7 fixed the read-out at the continued-training resolution 160 px (10×10),
   which the weights saw for 0.3 % of their training. At 160 px the step-0 decoder's P2 prediction shift when A's
   crop is in context one tubelet earlier has per-episode SD 0.0036 (VideoMAE-B-short at 224 px, same 115 m4
   episodes: 0.036), direction consistency 47 % (75 %), and an upper CI bound (+0.0007) below the half-width of the
   step-0 student's own pooled-gain CI on dev (0.0012). The §5 remedy for a validity failure — fix the protocol, amend,
   re-run on dev — is applied to the read-out resolution only.
4. **One alternative, decided by one dev statistic, before any arm is read at it.** The student family's read-out
   resolution becomes **224 px** (config `image_size = 224`, grid 14, the pretraining geometry and the code path of
   every VideoMAE ledger row; packs, windows, token-mask rule, score and all of §6 unchanged) **iff** the step-0 student
   passes S-ctrl **(M) on m4** at 224 px on dev (B = 10,000, seed 0; recorded in `docs/results/E4/sctrl_students_dev_224.json`,
   field `a4_adopt_224`). (S) at 224 px sets the sign-form label per Amendment 3 item 5. If it fails (M) on m4 at
   224 px: the intervention remains not evaluable on m4 at every resolution (item 2 stands); the 224-px m2/m8 labels
   are recorded but **no secondary window is promoted to primary**; no third resolution, source crop, token rule,
   score form or instrument is tried; the 160-px read-out remains the record.
5. **Execution order, fixed now.** (a) commit this amendment; (b) export step-0 at 224 px and run `run_readout.py
   --sctrl --split dev` on m4, m2, m8; (c) emit the JSON and commit it; (d) only then: pilot arms `pi_star-s0` and
   `pi_ctrl-s0` (20k) at 224 px on dev with S-ctrl (reported; labels stay with step-0, Amendment 3 item 8), and the
   held norm-pix loss of the 128 held clips at **both** 160 and 224 px for step-0 and every arm checkpoint
   (descriptive, never a criterion); (e) the E7 pilot read-out (G4, sign only) on the test primary set at the adopted
   resolution, **and** at 160 px for the record; (f) E9 read-outs at the adopted resolution (100 % checkpoints, all
   arms and seeds, including the step-0 anchor of the within-family fit), plus the 160-px read-out of the 100 %
   checkpoints on the primary set m4 only, reported in the appendix under its label beside the adopted-resolution
   statistic. Nothing in (b)–(f) runs before the step before it is committed.
6. **Resolution transfer, pre-stated.** The arms were continued at 160 px and are read at 224 px. The contrast is
   matched (identical resolution histories in both arms), so a transfer cost is common to both arms and can shrink
   but not create π* − π_ctrl. A positive at 224 px is a positive. A null at 224 px kills as pre-registered (§6, §8);
   the paper states that the null is "under a resolution transfer whose cost is quantified by the held-loss table
   (item 5d)". The 160-px rows are never used for inference.
7. **Inversion guard, the only arm-dependent rule.** If on dev at the adopted resolution any arm's 100 % checkpoint
   (seed 0) has S-ctrl (M) **upper** bound < 0 on m4 (the oracle makes the decoder prefer B), that arm-window is
   "instrument-inverted" and the m4 intervention test is not evaluable (item 2 applies). An arm merely failing (M)
   with a CI ∋ 0 changes no label (Amendment 3 item 8 stands); its S-ctrl is printed beside every intervention number.
8. **What this amendment does not change.** §6 (primary set, statistic, paired bootstrap, seeds, one-sided test,
   kill rule, m = 12, MDE statement), §7 training (arms, samplers, budget, 160-px training, checkpoints), §8 routing
   cells and their sentences (item 2 only adds the not-evaluable value), the E5 ledger and E6 scale controls, and
   every label fixed on dev for ledger rows. The step-0 anchor of the (α, β) fit moves to 224 px with the arms.
9. **Disclosure.** This is the first amendment to a §7 quantity and the third outcome-dependent amendment; the
   outcome it depends on is an instrument statistic on an untreated model. The paper reports the 160-px failure
   (item 1), the 224-px check (item 4), and both resolutions' intervention tables, in those words.
