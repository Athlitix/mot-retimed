# Pre-registration v1 — The Permanence Horizon of a Recipe

Status: FROZEN at git tag `prereg-v1` (2026-10-19); never edited after that. Changes go into
`prereg/AMENDMENT_<yyyy-mm-dd>.md`, committed before the affected read-out runs.

Commit of the frozen version and `sha256(predictions_v1.json)`: recorded in §10 at tagging time.
No read-out on any **test** episode has been run when this file is tagged. Protocol smoke runs used
≤20 **dev** episodes and are logged as SMOKE in `docs/EXPERIMENT_LOG.md`.

## 1. Hypotheses and forward predictions

- **H1 (forward prediction).** For window-bounded video SSL recipes, the predictor-side identity
  horizon is ordered by the recipe's completed-occlusion-episode dose $D_r(\Delta)$, computed from the
  recipe alone (`prereg/predictions_v1.json`, script `scripts/run_forward_model.py`). Summary statistic
  per recipe: dose-threshold horizon Δ_θ (§1.1), with its range over the hazard family 𝓗. Data-free ceiling $\Delta_{max}=S-2a$ per recipe (table in §1.1).
- **H2 (within-family contrasts, primary family (b)).** More completed-episode dose at fixed
  architecture and mask gives a longer horizon: (i) `videomae-base` (1600 ep) > `videomae-base-short`
  (800 ep), on K400; (ii) `videomae-base-ssv2` (2400 ep) > `videomae-base-short-ssv2` (800 ep) —
  counted only if its sign is invariant over 𝓗 (it is: same recipe, $N_w$ ratio 3); (iii) the
  intervention π* > π_ctrl in the margin gain at 1–3 s (§6; the prediction follows from H4, see §7).
- **H3 (scale controls, (a)).** At fixed recipe, horizon does not depend on model size: knee ratio
  V-JEPA 2 H/L and g/L, and VideoMAE L/B (both K400 1600 ep), CI ∋ 1 and TOST equivalence at ±25%.
- **H4 (out-of-sample law, (c)).** $G_r(\Delta)=G_r(0)\,\sigma(\alpha+\beta\log(1+D_r(\Delta)))$ with
  (α, β) fitted only on within-family points (intervention arms at matched steps; VideoMAE 800/1600),
  then predicts the released ledger with zero free parameters better than every rival (§5).

### 1.1 Recipe table (from `configs/recipes/*.yaml`; `[verify]` fields carry the stated ranges)
| Recipe | row | S (s) | a (s) | ceiling S−2a (s) | log10 N_w | predicted horizon Δ_θ median [min, max] over 𝓗 (s) |
|---|---|---|---|---|---|---|
| videomae-base-short | 1 | 2.00 | 0.27 | 1.47 | 8.28 | 0.43 [0.18, 0.63] |
| videomae-base | 2 | 2.00 | 0.27 | 1.47 | 8.59 | 0.60 [0.23, 0.81] |
| videomae-base-short-ssv2 | 3 | 2.50 | 0.33 | 1.83 | 8.13 | 0.36 [0.16, 0.59] |
| videomae-base-ssv2 | 4 | 2.50 | 0.33 | 1.83 | 8.61 | 0.63 [0.24, 0.94] |
| videomae-large | S2 | 2.00 | 0.27 | 1.47 | 8.59 | 0.60 [0.23, 0.81] |
| vjepa-vitl16 | 6 | 2.00 | 0.27 | 1.47 | 8.44 | 0.52 [0.20, 0.71] |
| vjepa2-vitl | 7 | 3.75/15.75 | 0.50/0.50 | 14.75 | 8.89 | 1.57 [0.42, 7.02] |
| vjepa2-vith | S1 | 3.75/15.75 | 0.50/0.50 | 14.75 | 8.89 | 1.57 [0.42, 7.02] |
| vjepa2-vitg | S1 | 3.75/15.75 | 0.50/0.50 | 14.75 | 8.89 | 1.57 [0.42, 7.02] |

Predicted knee = dose-threshold horizon Δ_θ: the largest Δ with $D_r(Δ) ≥ θ$, θ = 0.1 × the geometric mean of the ledger's $D_r(0.1\,s)$ under the same hazard (λ cancels). It carries $N_w$ (unlike the dose half-life, which is identical for 800 and 1600 epochs). θ multipliers 10⁻², 10⁻¹ and 10⁰ were inspected before this choice: Kendall τ_min = 0.67 / 0.97 / 1.00; 10⁰ is degenerate (every VideoMAE horizon is 0), 10⁻² is governed by the hazard tail. The primary is 10⁻¹; all three are reported. Three kernel supports exist among the eight released rows (K400 16×s4, SSv2 16×s2, V-JEPA 2), so the ledger ordering is coarse (R2); (b) contrasts and the intervention carry the inferential weight.

θ was fixed after inspecting τ at the three multipliers (disclosed above); to remove the resulting degree of
freedom, H1's ordering claim is restricted to the **12 pairs of distinct recipes whose predicted order is
sign-invariant over 𝓗 × θ ∈ {10⁻², 10⁻¹}**: every pair involving `vjepa2-vitl`, every pair involving
`videomae-base-ssv2`, `videomae-base` > `videomae-base-short`, `videomae-base` > `vjepa-vitl16`,
`vjepa-vitl16` > `videomae-base-short`; `videomae-base-short` > `videomae-base-short-ssv2` is **not** claimed, nor
are `videomae-base` / `vjepa-vitl16` vs `videomae-base-short-ssv2` (these three flip with the hazard at 10⁻²).
τ is computed on the 6 distinct recipes (S1 = row 7, S2 = row 2 are duplicates): τ_min = 0.966 (10⁻¹), 0.50
(10⁻²), 0.667 (half-life). H1 is tested descriptively (Kendall τ between predicted Δ_θ and measured knee, n = 6)
plus the sign of each robust pair; it carries no Holm-corrected claim.

Hazard family 𝓗: empirical DanceTrack-train-**pool** and SportsMOT-train-**pool** (ℓ, δ, footprint);
Exp(μ), μ ∈ {0.3, 0.5, 1, 2} s; Pareto(α, x_m = 0.1 s), α ∈ {1.5, 2.5}; δ = v·ℓ with v and footprint
resampled from pool episodes with ℓ ≥ 0.3 s. λ = 1 (common; cancels in every ordering).
G2 (hazard invariance): min pairwise Kendall τ-b of Δ_θ orderings (5% log bins as ties) = 0.968 → **pass** (≥ 0.9). Sensitivity at θ×0.1: 0.667 (knee claims at that threshold are bands).

## 2. Episodes, partition and the dev/test split

- Sources: DanceTrack val + train, SportsMOT val + train (GT); MOT17 is census-only.
- Episode = GT identity absent for ≥ 2 frames that returns. ℓ = (ts[f_r] − ts[f_d])·n/(n+1), n hidden
  frames, on the re-timed clock (`data/derived/timebase/`, E2: drop periods {2, 4, 5}).
- Class: oov iff a border box (5% margin) at b− or b+ **and** the motion-propagated centre (constant
  image velocity over ≤ 5 visible frames, composed with CMC affines, first ≤ 0.5 s, forward from b− or
  backward from b+) leaves the image; otherwise occ.
- Look-alike set $\mathcal B_e$ = identities visible at f_r within 2·max(w⁺, h⁺) of b⁺'s centre ∪ the
  top-3 DINOv2-B confusers at f_r; candidate B = argmax of DINOv2-B p(c) over $\mathcal B_e\setminus\{A\}$;
  |$\mathcal B_e$| = 0 → excluded.
- **Partition:** train sequences split 50/50 per dataset (SportsMOT stratified by sport), seed 0:
  *pool* (intervention frames, π* episode pool, π_ctrl anchors, pool hazards, h_app temperature) and
  *held*. **Read-out set = val ∪ train-held**; no read-out episode is ever seen by the intervention.
- **Crop-source rule:** both two-worlds crops come from one frame f* outside the union of all read-out
  windows where A and B are visible and each centre is ≥ 0.5·max(w⁺, h⁺) from b⁺'s centre; episodes
  without such f* are excluded (210 of 2,513; the rule depends on the DINOv2-B candidate B being visible at
  f*, so it is model-independent across the ledger but not GT-only; a further 5 fall outside the
  [0.07, 18) s bins). The authoritative exclusion record is `data/derived/episodes/split_manifest.json`
  (`excluded_no_source_frame`) and the `has_source` column; no other file is used.
- Re-timing failures (E2, R11) are pixel-level on `v_i2_L4qquVg0` and partial on `v_ITo3sCnpw_k`; their episodes
  (47 and 68 in test) **stay in the read-out set** (ℓ error ≤ one source frame) and in every primary statistic; A8
  re-runs the primary statistics without them (39 of the 318 m4 primary episodes). DanceTrack is re-timed with the
  same model (61/65 sequences carry a 2/4/5-frame cadence); ℓ and the bins are on the re-timed clock for both
  datasets; the intervention samplers address raw frame indices (stride 4 frames), so the student's continued dose
  in §7 is bookkept on frame indices and ℓ from the re-timed table.
- **Split:** dev = 200 DanceTrack + 100 SportsMOT episodes, stratified by class × Δ bin (seed 0); dev
  is used only for protocol validation (E4) and never enters a paper number. Test = the rest.
  n = 2,298 (dev 300, test 1,998). Test-id sha256 = `146ae437ad379129db5c9136debf7fb425ba5789c643c26a3b730be1b307981a`
  (`docs/results/E1/test_ids.txt`); read-out table sha256 in `docs/results/E1/readout_set.sha256`.
- Test counts with ℓ > 1 s: occ 196, oov 414 (pooled 610).

## 3. Bins, censoring, reporting rules

Δ bins (centres 0.1 … 12.8 s; edges [0.07, 0.14, 0.28, 0.57, 1.13, 2.26, 4.5, 9, 18) s). A (model,
window) reports a bin only if the bin centre ≥ the window's frame interval; sub-frame bins are n/a.
Episodes whose pre-occlusion appearance of A falls outside the window (no pre-tube sample) are
right-censored for that window and excluded from that window's g_pred (their counts are reported).
Knees only if $G_r(0)$'s 95% CI excludes 0, else "no measurable horizon (< 0.14 s)". Knees are fitted on
pooled Δ curves only; no 2σ claim per bin × class × tercile. 6.4 / 12.8 s bins are oov-only; the
V-JEPA 2 cooldown ceiling (≈ 14.75 s) is not testable and never claimed as tested.

## 4. Metrics (definitions as in `docs/METRICS.md` §2–3, with these operational details)

- Windows: grids on the re-timed clock with one sample at t_r and ¼ of the samples after it;
  m2 = 16 f over 2 s, m4 = 16 f over 4 s (matched, every model); native: K400/V-JEPA v1 16 f at 2/15 s,
  SSv2 16 f at 1/6 s, V-JEPA 2 64 f at 0.25 s. Frames: 256 px square crop (side = image height, centred
  between b− and b+), resized to each model's input.
- Worlds: both worlds paste a canonical (96×48) crop resized into A's box at every post sample;
  pixels outside A's post boxes are identical in the two worlds.
- Candidate B stays visible at its own position in the post frames of both worlds and both conditions (it is a
  real look-alike in the scene); this cancels in g_pred but shifts absolute accuracies and the margin baseline. A
  dev-split variant that also masks B's own post tube is an A-series check if time allows.
- Token masks: a token is in a tube if its patch overlaps the tube box in any frame of its tubelet.
  Full context hides the post tube; A-ablated context hides post ∪ pre tube.
- Scores: V-JEPA 2 s = mean over post tokens of cos(ẑ, z_A) − cos(ẑ, z_B), ẑ from the leak-free
  context path (masked tokens dropped before layer 1), targets from the target encoder with
  layer-norm on full composite clips; VideoMAE s = MSE_B − MSE_A on per-patch-normalised pixels at
  post tokens, plus the mandatory re-encode row (symmetric de-normalisation, encoder cosine).
  Correct iff s > 0. $g_{pred}$ = acc(full) − acc(A-ablated); margin gain = mean(s_full − s_abl).
  V-JEPA 2: context and targets both use the HF encoder, which is the EMA **target** encoder (official loader
  `checkpoint_key="target_encoder"`); the online encoder the predictor was trained against ships only in
  `original/model.pth`. This is frozen for every V-JEPA 2 row. Sensitivity (reported, dev split, L only):
  `context_weights="online"` vs `"target"` g_pred and margin on the 300 dev episodes, m2 and native. The HF
  full-clip path leaks (+0.0034 ± 0.0014 world-swap contrast on smoke-20) and is never used for a number.
  V-JEPA v1: official code (encoder masks at the input), target encoder + layer-norm targets, predictor
  mask-token index 0; 16-frame windows only (m2, m4, m8, k400).
  Windows also include **m8** = 16 f over 8 s (dt 0.5 s), a secondary window for the intervention only.
- $h_{app}$: DINOv2-B CLS crop features, A at f_d vs candidates at f_r, T = 0.105 (ECE on pool, ℓ < 0.2 s);
  terciles on the read-out set (edges in `docs/results/E1/split_manifest.json`; test sizes 641 / 681 / 676).
  The "high-h subset" for V-JEPA 2 H and g (§5(a)) is the top tercile of the test set (h_tercile = 2, n = 676).
  Each model's own h_app is secondary.
- Encoder side: in-context = pooled encoder tokens of the post tube (world A vs B) vs pooled pre-tube
  tokens, one clip; per-frame = the same on static clips of the last pre and first post tubelet frame.

## 5. Tests (primary family, Holm-corrected)

1. **(a) scale controls:** knee ratio (bootstrap over episodes) CI ∋ 1 and TOST ±25% for V-JEPA 2 H/L,
   g/L (H, g on the high-h_app test subset × {native, m2}) and VideoMAE L/B (m2, m4, native).
2. **(b) fixed-architecture contrasts** (H2 i–iii) in the predicted direction at 2σ (paired bootstrap
   over episodes; seeds for the intervention), on the margin gain pooled over Δ < 0.5 s for (i)/(ii)
   (where n ≈ 1,400 test episodes) and per §6 for (iii).
3. **(c) law vs rivals** on the released ledger with zero free parameters after the within-family fit:
   nested rivals (span-only = drop $M_m$ and $N_w$; rate-only = drop $N_w$) by LR χ²; non-nested rivals
   (params-only, context-only, objective-family, $D_{mask}$) by Vuong test with ΔAIC; n stated beside
   every p. Spearman ρ descriptive only. Window-free rows: none public; (c) covers window-bounded
   models only.
   Unit: one row per (test episode, model) with y = margin gain s_full − s_abl under the model's **native** window;
   model: E[y] = G_r(0)·σ(α + β log(1 + D_r(ℓ_e))), G_r(0) = the model's measured mean gain in the two shortest
   reportable bins (plug-in, not fitted), Gaussian likelihood with a common σ; (α, β) fitted by least squares on the
   within-family rows only, then frozen. **D_r uses the episode's own-domain empirical hazard (dancetrack-pool for
   DanceTrack episodes, sportsmot-pool for SportsMOT episodes); the other six hazards are A7 sensitivity.** Nested
   rivals are tested as sub-models of the two-covariate super-model E[y] = G_r(0)·σ(α + β log(1 + D_r) + γ log(1 +
   D_rival)) by LR χ² on γ (and on β); non-nested rivals replace D_r in the same form and are compared by Vuong with
   episode-clustered SEs and ΔAIC. n = episodes × models stated beside every p, together with the number of
   **distinct dose values** (6 released recipes + 3 arms + the step-0 student), which bounds what (c) can distinguish.
4. **Intervention** (§6).
Secondary (uncorrected, labelled): A1–A12 (A8 includes the raw-clock SportsMOT row), positive control, R1 construct test, and P-tube (A10, descriptive):
the vendored tube generator gives M(δ) = 0.30–0.38 for δ ∈ [0, 4] patches on our footprints (persons span ~4
patches vertically), so the kernel predicts **no** stationary-object blind spot and a displaced/stationary g_pred
ratio ≤ 1.25 for VideoMAE. A10 is reported as a check of M, not as a test of the thesis; a large δ effect would
count **against** the kernel.

Validity gates on the **dev** split (E4): G1 = DINOv2 g_pred and g_enc within ±2 pts of 0 at every
bin **and** video g_enc > 0 at Δ < 0.5 s **and** the 95% CI of VideoMAE's A-ablated accuracy contains 50% **and** V-JEPA 2
leak test passes. G1′ = ≥ 1 released predictor with g_pred or margin gain > 0 at 2σ in some bin.
G1 failure → fix the protocol, amend, re-run on dev. G1′ failure → no tuning; headline routes to the
intervention + ceiling.

## 6. Primary intervention statistic

π* − π_ctrl at matched steps (100 % checkpoints), **pooled occ + oov, test episodes with ℓ > 1 s that have a
pre-occlusion tube sample inside the window** (right-censored episodes are excluded by the §3 rule; under m4 this
is 1 s < ℓ ≲ 3 s), continuous margin gain (mean s_full − s_abl), primary window **m4** (n = 318: occ 143, oov 175; ids in `docs/results/E1/primary_set_m4.txt`, sha256 `f079d1fd…`),
secondary m2 (n = 115) and m8 (n = 507: occ 183, oov 324; m8 lies inside π*/π_ctrl's trained support but not π_a's, so it is
secondary only). 3 seeds. **MDE at one-sided 2σ ≈ 6.6 accuracy-point-equivalents (standardised paired effect
d ≈ 0.09–0.11)**; the held-out partition and the m4 censoring together cost power relative to the plan's 3.6-pt
MDE, and the paper states this. **Kill if the test below fails** (C1-as-designed dies; routing §8). Per-class
accuracy gains secondary.

Test: one-sided in the predicted direction. Estimate: for each seed s, the paired per-episode difference
d_e,s = gain_π*(e, s) − gain_π_ctrl(e, s); statistic T = mean over seeds of mean over episodes of d_e,s. CI: paired
**episode** bootstrap, B = 10,000, resampling episodes with replacement jointly across arms and seeds; pass iff the
one-sided 97.5 % bootstrap bound excludes 0 in the predicted direction (= 2σ). Seeds are fixed effects: the three
per-seed estimates and their SD are reported; the inference generalises over episodes, not seeds. The **kill rule
is evaluated on this raw one-sided test**; Holm is applied afterwards to the reported family, which is enumerated
as: (b)(i), (b)(ii), intervention [3 directional], (a) H/L, g/L, L/B [3 TOST], (c) six rivals [6]; m = 12.
(b)(i)/(ii) are evaluated on the native window (k400 / ssv2 grid) pooled over the reportable bins with centre
< 0.5 s; m2 is secondary (the 0.1 and 0.2 s bins are n/a under m4).

## 7. Intervention budget and samplers (frozen)

- Student: VideoMAE ViT-S/16 K400 1600-ep pretrain checkpoint with decoder (GitHub zoo, Google Drive
  id `1nU-H1u3eJ-VuyCveU7v-WIOcAVxs5Hww`), decoder depth 4.
- Data: pool sequences (DanceTrack-train-pool + SportsMOT-train-pool) at 180 px short side, uint8 memmap.
- Identical across arms: tube mask ρ = 0.9 (official generator), 16 frames, a 180-px full-height square crop at a
  uniform horizontal position, resized to 160 px, random horizontal flip (`scripts/train_mae.py`; sample i is a
  deterministic function of (seed, i), so resumed runs see identical data), norm-pix MAE loss, AdamW (β = 0.9,
  0.95; wd 0.05 on weight matrices, 0 on biases/norms), peak LR 5e-5, 2,000 warm-up steps, cosine to 1e-6,
  batch 32, **40,000 steps**, fp16 autocast with GradScaler, seeds {0, 1, 2}; checkpoints at
  25/50/75/100%. Sampler code: `src/permahorizon/intervention/samplers.py` at the tagged commit.
  Runs on the local RTX 3060 (measured 165–169 clips/s).
- **Read-out of every arm, including the un-continued ViT-S (step 0, the π_a baseline at zero continued dose), at
  160 px input** (`intervention/student.py`), same packs and windows as the ledger. The step-0 read-out anchors the
  within-family (α, β) fit at D_continued = 0.
- π_a: 16 frames at stride 4, uniform start. π*: pool episode drawn with w(e) ∝ 1[ℓ ≤ 6 s]/D̂_πa(ℓ)
  (D̂ = π_a completion density smoothed in 12 log-ℓ bins, floor at its 1st percentile, weights
  clipped at the 99th percentile); 5 frames at stride 4 ending at f_d, 6 at geometric offsets inside
  (f_d, f_r), 5 at stride 4 from f_r. π_ctrl: identical offsets and ℓ draw, anchored at a time drawn
  from a fixed anchor set of the same cardinality as π*'s episode set (sampled once per seed).
- Predicted continued dose (simulated with the samplers on pool GT, 20,000 windows per arm):

| Arm | completed pool episodes per window with ℓ ≥ 0.4 / 1.0 / 1.6 / 3.2 / 6.0 s |
|---|---|
| pi_a | 0.307 / 0.097 / 0.035 / 0.000 / 0.000 |
| pi_star | 1.950 / 1.484 / 1.227 / 0.504 / 0.018 |
| pi_ctrl | 0.440 / 0.232 / 0.142 / 0.024 / 0.001 |

Mean tube-mask validity at the student grid (10×10): 0.22. Predicted direction: π* > π_ctrl at ℓ > 1 s (continued-dose ratio ≈ 10 at 1.6 s); π_ctrl ≈ π_a beyond 2 s. Δ_θ is a ledger-scale summary (θ ≈ 10⁷ windows) and is **not** the prediction used for the intervention: the continued dose (≤ 4×10⁵) cannot move Δ_θ (arms differ by < 0.15 s under every hazard, `student_arm_horizon_k-1`). The intervention prediction follows from H4 instead: for 1.5 s < ℓ ≤ 3 s the base dose of the K400-1600 student is exactly 0 (ceiling 1.47 s), so the arms' total dose is the continued dose alone, and log(1 + D) rises from 10.3 (π_ctrl) to 12.7 (π*) at 1.6 s — a 2.3-nat logit shift, three times the 0.7-nat shift of the 800→1600 contrast. H2(iii) therefore predicts π* > π_ctrl in the margin gain at 1–3 s whenever β > 0; it predicts nothing about Δ_θ. A positive result does not contradict the threshold summary and a null does not confirm it.
- Pilot (E7): π* and π_ctrl, seed 0, 20,000 steps; G4 = sign of π* − π_ctrl at ℓ > 1 s (no significance).

## 8. Kill criteria, gates and routing (from `docs/PLAN.md` §2, frozen)

Day-14: GO iff G1 ∧ G2 ∧ (G3 ∨ G4). G1 ∧ G2 but ¬G3 ∧ ¬G4 → writing shifts to C5, E9 still runs.

Nov 9 routing and the **only abstract-level claim permitted in each cell**:

| Intervention (π* − π_ctrl ≥ 2σ) | Law (b) and (c) | Submission | Abstract claim permitted |
|---|---|---|---|
| positive | positive | C1 as designed (+ C5 §2) | "A recipe's completed-occlusion dose, computed before evaluation, predicts how long a video model's predictor keeps a hidden object's identity, and adding completed episodes at fixed mask statistics causally raises the predictor's identity signal for objects hidden 1–3 s." |
| positive | negative / degenerate | Fallback (i) | "Training windows that contain completed occlusion episodes, at identical mask statistics and frame budget, causally raise a video model's predictor identity signal for objects hidden 1–3 s; released checkpoints are characterised but their ordering is not predicted by the dose." |
| negative | positive | Fallback (ii) framing | "We measure the predictor-side identity horizon of released video SSL models on real look-alike occlusions and report pre-registered forward predictions from their recipes; a sampler intervention at our scale did not change the horizon." (no *causal*, *sets*, or *law* in title/abstract) |
| negative | negative | Fallback (ii) or C5 standalone | "Released video SSL predictors lose a hidden look-alike's identity within <horizon>; MOT ground truth must be re-timed and split into occlusions and exits before it can measure this." |

## 9. Not tested

The data-free ceiling beyond ≈ 6 s (V-JEPA 2 cooldown ≈ 14.75 s); window-free models (no public
checkpoint); the compositor read-out set (full paper); MOT17 dynamics; within-domain cross-class
checks are reported as too few (SportsMOT interior and DanceTrack border episodes).

## 10. Freeze record

- Frozen version = the commit tagged `prereg-v1` (the tag, not this text, identifies it; a file cannot contain its
  own hash). Any later change is a dated amendment in `prereg/AMENDMENT_<yyyy-mm-dd>.md`.
- `prereg/predictions_v1.json` sha256 = `3b26b3acfbc31fc0d94e0859ae8ae588f8355b231da73110174e8a884da38910`; produced by `scripts/run_forward_model.py
  --n-mc 1000 --n-windows 20000 --seed 0` on a clean tree (last E3 commit touching it: `8239551`; the first E3 run at
  `cbd2fba` was flagged dirty only because `experiments/kaggle_jobs.jsonl` was being appended; the clean re-run
  reproduced the identical hash).
- Test-id sha256 = `146ae437ad379129db5c9136debf7fb425ba5789c643c26a3b730be1b307981a`; primary-set id lists and
  hashes in `docs/results/E1/primary_sets.json` (m2 `808aee1b…`, m4 `f079d1fd…`, m8 `6f699dfa…`).
- Read-outs run before the tag: smoke-20 dev episodes only (DINOv2, VideoMAE-B-short, V-JEPA 2-L variants,
  V-JEPA v1; logged SMOKE). No test episode has been read out by any model.
- Advisor review of this draft: `docs/reviews/ADVISOR_REVIEW_prereg_v1.md` (approve-with-changes; R1–R11 applied).
