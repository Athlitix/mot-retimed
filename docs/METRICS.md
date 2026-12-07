# Evaluation metrics and statistical tests

Status: v1.1 (2026-10-19), Advisor review v1 applied. Thresholds marked **(prereg)** are frozen in `prereg/` on Oct 23 and
cannot change afterwards without a dated amendment.

## 1. Unit of measurement

One **episode** e = a GT identity A that disappears at t<sub>d</sub> and reappears at t<sub>r</sub>, hidden
duration ℓ = t<sub>r</sub> − t<sub>d</sub> (seconds, re-timed), class occ/oov, displacement δ, look-alike set 𝓑<sub>e</sub>.
Every model is evaluated on the **same frozen episode set** (ids listed in the pre-registration),
so comparisons between models are paired.

Δ bins (prereg), named by centre {0.1, 0.2, 0.4, 0.8, 1.6, 3.2, 6.4, 12.8} s with **geometric edges**
[0.07,0.14), [0.14,0.28), [0.28,0.57), [0.57,1.13), [1.13,2.26), [2.26,4.5), [4.5,9), [9,18) s.

Freezable rules (prereg):
- Minimum hidden duration **2 frames**; 1-frame gaps excluded.
- Episodes longer than the evaluation window are right-censored at the window span.
- A (model, window) pair reports a bin only if the bin centre ≥ 1/f_window; sub-frame bins are **n/a, not 0**.
- A knee is reported only if G<sub>r</sub>(0)'s 95% CI excludes 0; otherwise the row reads "no measurable horizon (< 0.14 s)".
- Knees are fitted on **pooled** Δ curves; no 2σ claim is made per bin × class × tercile (cells of n≈35–70 cannot carry one; review v1 §6).
- The 6.4 s and 12.8 s bins are **oov-only** in practice (occ has 12 and 3 val episodes). The data-free ceiling S − 2a for V-JEPA 2's cooldown (≈15.75 s) is therefore **not testable** and is never claimed as tested.
- Fps is per dataset: DanceTrack **20 fps**, SportsMOT 25 fps (re-timed). The 0.1 s bin is ≈ one tubelet at 20 fps.

## 2. Primary metric — predictor-side in-context identity gain g<sub>pred</sub>(Δ)

The two-worlds look-alike protocol (adapted from 2610.07355 from presence to identity):
1. Mask A's whole post-reappearance box tube; keep the pre-occlusion context.
2. Run the model's predictive pathway (V-JEPA predictor → ẑ; VideoMAE decoder → x̂).
3. Build two composite-matched worlds through the same pasting routine: X<sup>(A)</sup> = A's own later crop at b<sup>+</sup>; X<sup>(B)</sup> = the most look-alike candidate's crop at b<sup>+</sup>.
4. Score in the model's own target space:
   - V-JEPA: s = cos(ẑ, z<sup>(A)</sup>) − cos(ẑ, z<sup>(B)</sup>) with the target encoder.
   - VideoMAE: s = MSE<sup>(B)</sup> − MSE<sup>(A)</sup> on per-patch-normalised pixels, **plus the mandatory re-encode row** (decoded clip re-encoded by the encoder, cosine in feature space).
5. Correct iff s > 0.

> g<sub>pred</sub>(Δ) = acc<sub>full context</sub>(Δ) − acc<sub>A-ablated context</sub>(Δ)

The A-ablated context also masks A's pre-occlusion tube, so the gain is exactly the information
carried *across the gap*. Reported alongside it:
- **continuous margin** s̄(Δ) (full − ablated mean margin), more sensitive near the floor (R3);
- raw accuracies, for transparency.

## 3. Secondary metrics

| Metric | Definition | Purpose |
|---|---|---|
| Encoder-side gain g<sub>enc</sub>(Δ) | acc of NN identity match from pooled encoder tokens in b<sup>+</sup> vs pre-occlusion tokens, in-context minus per-frame | "the information is there" control (A2) |
| h<sub>app</sub>(e) | entropy (bits) of the temperature-calibrated softmax over candidates from per-frame **DINOv2-B** crop features (model-independent reference; each model's own h_app is secondary); T calibrated by ECE on Δ<0.2 s episodes | stratifier: low-h = appearance-separable (ReID), high-h = needs temporal evidence |
| Knee Δ<sup>50</sup><sub>r</sub> | Δ where G<sub>r</sub>(Δ) = ½ G<sub>r</sub>(0) under the link fit; bootstrap 95% CI over episodes (and seeds for the intervention) | headline per model |
| High-h − low-h gap | one **pooled** high-h minus low-h g<sub>pred</sub> contrast with CI (terciles by DINOv2-B h<sub>app</sub>, model-independent; each model's own h<sub>app</sub> secondary) | dose effect should concentrate in high-h (A4) |
| Matched-window Δ≈0 accuracy drop | acc(M) − acc(N) at the shortest bin | R5 health check (>5 pts flags the model) |
| PersistBench score | leave-FOV permanence on its object-permanence subset, our read-outs | external anchor, oov |
| ITTO AJ_RD | training-free patch-NN re-detection of reappearing points | external anchor, point level |

## 4. Forward-model quantities (computed before evaluation)

| Quantity | Formula | File |
|---|---|---|
| Kernel | K<sub>π,m</sub>(ℓ,δ) = (S − ℓ − 2a)<sub>+</sub> · χ<sub>shot</sub> · χ<sub>fps</sub> · M<sub>m</sub>(δ) | `recipes/kernel.py` |
| Dose | D<sub>r</sub>(Δ) = N<sub>w</sub> λ ∫<sub>ℓ ≥ Δ</sub> ∫ K h(ℓ, δ) | `recipes/dose.py` |
| Rival dose | D<sub>mask</sub>(Δ) = N<sub>w</sub> Pr<sub>m</sub>[object tube masked ≥ Δ] | `recipes/dose.py` |
| Ceiling | Δ<sub>max</sub> = S − 2a (hazard-free) | `recipes/kernel.py` |
| Predicted knee ordering | per hazard in 𝓗; Kendall τ across hazard pairs | `recipes/predict.py` |

## 5. Statistical tests (prereg)

| Test | Statistic | Pass criterion |
|---|---|---|
| **G1 validity** (dev split) | DINOv2 g<sub>pred</sub>/g<sub>enc</sub> at every bin; video g<sub>enc</sub> at Δ<0.5 s; VideoMAE A-ablated accuracy | DINOv2 within ±2 pts of 0 (95% CI) **and** video g<sub>enc</sub> > 0 **and** ablated acc within 50 ± 5% |
| **G1′ measurability** (dev split) | released predictors' g<sub>pred</sub> or margin | ≥1 released predictor > 0 at 2σ in some bin. Failure is **not** a protocol failure: headline routes to intervention + ceiling |
| **Positive control** (dev split) | every video predictor at the 0.1–0.2 s bins | g<sub>pred</sub> > 0 at 2σ; if none, the protocol is insensitive and floors are uninterpretable |
| **(a) scale controls** | knee ratio V-JEPA 2 H/L, g/L; **`videomae-large` (K400 1600 ep, decoder depth 12) vs `videomae-base` (K400 1600 ep, decoder depth 4)** | CI ∋ 1 **and** TOST equivalence at ±25%. The L/B pair also differs in decoder depth; the TOST is on knee ratio, so a decoder-depth effect is absorbed into "architecture" |
| **(b) fixed-arch contrasts** | 800 vs 1600 ep (VideoMAE-B K400, short-Δ bins where n≈2,300, SE≈1.2 pts); π* vs π_ctrl | predicted direction at 2σ. K400 vs SSv2 counted only if its sign is invariant over 𝓗 (corpus confound, R2) |
| **(c) out-of-sample law** | dose model vs rivals on the released ledger, zero free parameters after within-family fit. **Nested** (span-only, rate-only): LR χ². **Non-nested** (params-only, context-only, objective-family, D<sub>mask</sub>): Vuong test + ΔAIC | dose model preferred at p<0.05 over every rival; n (8 ledger rows + 3 within-family arms) stated beside every p. Spearman ρ ≥ 0.643 descriptive only (R2). Window-free rows: none public, so (c) covers window-bounded models only and the abstract says so |
| **Intervention (co-primary)** | **pooled occ+oov, Δ>1 s, continuous-margin** contrast π<sup>∗</sup> − π<sub>ctrl</sub> at matched steps, 3 seeds; per-class accuracy gains secondary | ≥ 2σ (episode×seed bootstrap). **MDE ≈ 3.6 pts at 2σ (power ≈0.6 at 4 pts)**, written into prereg and paper. **Kill if < 2σ** |
| **Hazard invariance (G2)** | Kendall τ of predicted orderings across all hazard pairs | τ ≥ 0.9, else knee claims drop to bands; ceiling claim survives |
| **R1 construct test** | real interrupting occluder vs mask-only hide, same crops | gap grows with Δ for low-dose recipes and shrinks for π* |
| **P-tube** | VideoMAE g<sub>pred</sub> for δ≈0 vs displaced episodes | ≈0 for δ≈0, >0 for displaced |

Power reference (Advisor review v1 §6): SE of g<sub>pred</sub> ≈ 0.59/√n per model; occ Δ>1 s ≈390
episodes (train+val), oov ≈700, pooled ≈1,090.

Multiple comparisons: the primary family is {(a), (b), (c), intervention}; Holm correction over it.
Everything else is secondary and reported with uncorrected CIs, labelled as such.

## 6. Section 2 (C5) data-hygiene metrics

| Metric | Definition | Target |
|---|---|---|
| Lag-5 pixel ACF | autocorrelation of frame-difference energy at lag 5 vs lags 4/6 | detects the drop pattern (0.94 vs 0.77/0.74 on affected seqs) |
| GT lag-5 acceleration ACF | ACF of GT box acceleration at lag 5 | +0.124 raw → ≈0 after re-timing |
| Stride-power survival | 3.5–5 Hz power of GT motion on DanceTrack-matched controls | survives re-timing (not over-smoothed) |
| Exactly-linear triplet % | fraction of consecutive GT triplets on a straight line at constant speed | MOT17 keyframe cadence (28.6%) |
| Border-exit fraction | share of ≥2 s absences classified oov | ~98% on SportsMOT |
| Filter survival | fraction of episodes surviving each production filter, by stratum | data cards |
| Extraction price | wall-clock CPU/GPU-s per statistic on our hardware | price column |
