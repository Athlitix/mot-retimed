# AMENDMENT 1 (2026-10-19) to PREREGISTRATION_v1

Committed before any run it governs. Source: Advisor review `docs/reviews/ADVISOR_REVIEW_G1_dev.md` (§3, R1–R8; required actions R5 decision rule and R4 switch rule are part of this amendment as written there).

**Amendment 1 to pre-registration v1 — 2026-10-19.** Applies to §4 (encoder side), §5 (gates, positive control,
(c) likelihood) and §8 routing wording. No test episode has been read out. Dev split (E4, 300 episodes) results
that motivated this amendment are disclosed in `docs/results/E4/gates_dev_v1.json` and
`docs/reviews/ADVISOR_REVIEW_G1_dev.md`.

1. **Withdrawn gate component.** "video g_enc > 0 at Δ < 0.5 s" is removed from G1. Observed before this amendment
   (VideoMAE-B-short, reportable bins only): g_enc m2 −0.017, m4 −0.020, k400 +0.034; margin z 1.7 / 1.0 / 1.0;
   per-frame encoder identity accuracy 0.50–0.56. Reason: the quantity is a property of the model's encoder, not
   of the protocol, and both of its terms are at chance; it cannot fail through a protocol bug. g_enc remains the
   A2 secondary (accuracy and continuous forms, with CIs).
2. **New gate component S-ctrl.**

For a (model, window) and a usable episode (n_pre > 0, ≥ 1 post-tube token), let τ₁ be the tubelet index of the
first post tubelet (the one containing the t_r sample). P1 = post-tube tokens with tubelet index τ₁; P2 = post-tube
tokens with tubelet index > τ₁. Episodes with no P2 token are excluded from S-ctrl and counted. Three conditions,
each **scored on P2 tokens only**, with the pre-registered score s of that model (V-JEPA: mean cos(ẑ, z_A) − cos(ẑ,
z_B); VideoMAE: MSE_B − MSE_A on per-patch-normalised pixels), context pixels = world A as in every existing row:
`full_P2`: hidden = all post-tube tokens; `abl_P2`: hidden = post ∪ pre tube tokens; `oracle_P2`: hidden = P2 tokens
only (P1 visible, i.e. A's pasted crop at the first post tubelet is in the context; pre tube visible). Statistics,
pooled over all usable dev episodes with ≥ 1 P2 token, all reportable bins (Δ is irrelevant to the oracle):
acc_oracle = P(s_oracle_P2 > 0) and margin_oracle = mean(s_oracle_P2 − s_full_P2), each with a 95 % episode
bootstrap (B = 10,000, seed 0). **S-ctrl passes for a row iff the lower bound of acc_oracle > 0.5 and the lower
bound of margin_oracle > 0.** DINOv2: s_oracle_P2 = s_full_P2 by construction (per-frame); reported as 0.

Amended G1: DINOv2 g_pred and g_enc within ±2 pts of 0 at every reportable bin **and** the 95 % CI of VideoMAE-B-short's
A-ablated accuracy contains 50 % on every window **and** the V-JEPA 2 leak test passes **and** S-ctrl passes for
`videomae-base-short` on m2 and k400 (the rows that carry G1′). S-ctrl is run and recorded for **every** ledger
(model, window) on dev, including vj2 for V-JEPA 2 before any V-JEPA 2 test row (R7). A row that fails S-ctrl is
labelled "instrument-insensitive (S-ctrl fail)" in every table and figure; its g_pred and margin are still reported
exactly as pre-registered; no "floor", "no measurable horizon" or knee wording is attached to it; H1 pairs that
involve it are reported as not evaluable; (a) TOST pairs that involve it are "not evaluable", never "pass". (c) runs
as pre-registered on all rows; **A13** = (c) refitted without S-ctrl-failing rows is added as a labelled sensitivity.
g_enc is retained as the A2 secondary, reported in both the accuracy form and the continuous form (mean enc_ctx −
enc_pf) with CIs, never as a gate.

3. **Amended G1** = DINOv2 null (unchanged) ∧ VideoMAE-B-short A-ablated CI ∋ 50 % on every window (unchanged) ∧
   V-JEPA 2 leak test (unchanged) ∧ S-ctrl passes for videomae-base-short on m2 and k400. G1′ is unchanged and
   passed on dev (videomae-base-short, m2, 0.2 s, g_pred +0.061, lo +0.015; 1 hit in 64 looks, disclosed).
4. **Positive control** restated as (i) S-ctrl and (ii) the descriptive across-gap row at the shortest reportable
   bin per window; (ii) is not a gate. The 0.1 s bin is n/a under every ledger window.
5. **n/a rule in pooled statistics.** Every pooled statistic (gates, (b)(i)/(ii), positive control) is computed
   over reportable bins only; `analyze_e4.py` violated this before the amendment and is corrected.
6. **V-JEPA 2 predictor mask-token index = 1** (HF default; unstated before). Dev-only sensitivity: index 0 vs 1
   for V-JEPA 2-L (m2, vj2) and V-JEPA v1 (m2, k400). Switch rule: only on S-ctrl, as in R4.
7. **A-ablated baseline diagnostics** (dev-only, VideoMAE-B-short and V-JEPA v1, m2 and m4): B-tube-masked and
   gap-masked variants with the decision rule in R5. The primary rows are unchanged unless that rule fires, in
   which case a second dated amendment precedes any test row.
8. **m8 dev validation row** for videomae-base-short (oov coverage), no paper number.
9. **(c) likelihood:** per-model σ_r (heteroscedastic Gaussian) replaces the common σ; everything else in §5(3)
   unchanged.
10. **Order of test read-outs:** VideoMAE rows and V-JEPA v1 after the amended G1 passes on dev; V-JEPA 2 rows after
    the dev vj2 read-out and S-ctrl on vj2.
11. Nothing in this amendment changes a quantity that enters a paper number; the only outcome-dependent step
    (withdrawing item 1) is disclosed as such in the paper.

## Decision rules carried over verbatim

**R4. Disclose the V-JEPA 2 predictor mask-token index** (HF default 1) and add it to the pre-registered dev-only
sensitivity list next to `context_weights="online"`: report mask index 0 vs 1 for V-JEPA 2-L (m2, vj2) and for V-JEPA
v1 (m2, k400). **Switch rule, fixed now:** the frozen index stays unless it fails S-ctrl and the other index passes
S-ctrl on the same rows; in that case the amendment records the switch before any test row. g_pred and margin
outcomes play no part in the choice.

**R5. Two dev-only ablation diagnostics for the A-ablated baseline (fact 7), VideoMAE-B-short and V-JEPA v1, m2 and
m4, 300 dev episodes.** (i) *B-tube masked*: additionally hide the tokens overlapping B's own box in the post frames
(prereg §4 already names this A-series check). (ii) *Gap masked*: additionally hide, in the A-ablated condition only,
the tokens overlapping the linear interpolation of A's box from b⁻ to b⁺ in the hidden-gap samples, dilated by one
token. Report the ablated accuracy under none / (i) / (ii) / both, by class. **Decision rule, fixed now:** the frozen
protocol stays unless, for **both** models on **both** windows, the un-modified ablated accuracy CI excludes 50 % on
occ and variant (ii) brings it inside; only then is gap masking added to the A-ablated condition by a second
amendment, with dev re-run. Variant (i) is never adopted into the primary rows (B's visibility is part of the scene by
design); it is reported.


