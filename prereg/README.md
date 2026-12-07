# Pre-registration

Process (CLAUDE.md, hard rule):
1. By **Fri Oct 23**, write `PREREGISTRATION_v1.md` and generate `predictions_v1.json` with `scripts/run_forward_model.py`.
2. Commit both, then `git tag prereg-v1`. Record `sha256sum predictions_v1.json` in the markdown.
3. Never edit these files again. Changes go into `AMENDMENT_<yyyy-mm-dd>.md`, committed **before** the affected read-out runs, stating what changed and why.
4. No read-out on **test** episodes runs before the tag exists. Protocol validation (E4) runs on the disjoint **dev** split before the tag; dev episodes never enter a paper number. Hard latest tag date: Oct 25.

`PREREGISTRATION_v1.md` must contain:
1. Hypotheses H1–H4 and the predictions file hash.
2. Episode rules (2-frame minimum, occ/oov rule, look-alike rule), the **dev/test split** and the test-id hash.
3. Δ bin edges, censoring, n/a and knee-reporting rules (METRICS §1).
4. Metric definitions; **h_app reference = DINOv2-B** for terciles and the confuser (each model's own h_app secondary).
5. Tests and thresholds (METRICS §5): nested rivals by LR, non-nested (params-only, context-only, objective-family, $D_{mask}$) by Vuong + ΔAIC; Holm over the primary family.
6. **Primary intervention statistic**: pooled occ+oov, Δ>1 s, continuous margin, 3 seeds; per-class accuracy gains secondary; MDE ≈3.6 pts.
7. Intervention training budget and samplers (π* weight formula, matched-cardinality π_ctrl anchors, steps/batch/LR/warm-up/resolution/seeds).
8. Kill criteria, the Day-14 and Nov 9 routing tables (PLAN §2), and **the abstract-level claim permitted in each routing cell** (one sentence each).
9. What is **not** tested: the data-free ceiling beyond ~6 s; window-free models; the compositor read-out set.
