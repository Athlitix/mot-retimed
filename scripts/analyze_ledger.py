#!/usr/bin/env python
"""E8/E10 (lean, revised per docs/reviews/ADVISOR_REVIEW_day14.md R3): pre-registered ledger statistics on
the TEST split (prereg §3–§5, Amendments 1–4).

Writes docs/results/E8/: per_bin_test.csv, rows.csv (per-row table incl. power and instrument range),
contrasts_b.json, scale_a.json, law_c.json, ablations.json, h1_pairs.csv, holm.json, day14.json.
Margin form is primary for every inferential statement (A3 item 5). Labels come from dev S-ctrl
(gates_dev_a3.json + the late dev block); test S-ctrl is descriptive only."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize, stats

from permahorizon.census.episodes import BIN_CENTRES
from permahorizon.law.rivals import NATIVE_SPAN, at, curves
from permahorizon.law.stats import boot, load_rows, per_bin, reportable, sctrl_stats, usable

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "results" / "E8"
OUT.mkdir(parents=True, exist_ok=True)
B = 10000
LEDGER = {
    "dinov2-base": (None, ["m2", "m4"]), "videomae-base-short": ("k400", ["k400", "m2", "m4"]),
    "videomae-base": ("k400", ["k400", "m2", "m4"]), "videomae-large": ("k400", ["k400", "m2", "m4"]),
    "videomae-base-short-ssv2": ("ssv2", ["ssv2", "m2", "m4"]), "videomae-base-ssv2": ("ssv2", ["ssv2", "m2", "m4"]),
    "vjepa-vitl16": ("k400", ["k400", "m2", "m4"]), "vjepa2-vitl": ("vj2", ["vj2", "m2", "m4"]),
    "vjepa2-vith": ("vj2", ["vj2", "m2"]), "vjepa2-vitg": ("vj2", ["vj2", "m2"]),
}
NONRETIME = ("v_i2_L4qquVg0", "v_ITo3sCnpw_k")
PRED = json.loads((ROOT / "prereg" / "predictions_v1.json").read_text())


def dev_sctrl(model, win):
    """Dev S-ctrl record for a row: from gates_dev_a3 (pre-test) or from the late dev rows (post-test,
    disclosed). None if the row was never S-ctrl'd on dev."""
    g = json.loads((ROOT / "docs" / "results" / "E4" / "gates_dev_a3.json").read_text())["rows"]
    if f"{model}|{win}" in g:
        return g[f"{model}|{win}"]["sctrl"], "pre-test"
    p = ROOT / "results" / "readout" / f"{model}_a1" / win / "dev"
    if p.exists():
        return sctrl_stats(load_rows(f"{model}_a1", win, "dev"), B=B, seed=0, image_model=model.startswith("dinov2")), "late (after test)"
    return None, "none"


def label_of(rec):
    if rec is None:
        return "instrument unchecked (no dev S-ctrl)"
    return rec.get("label", "n/a")


def gains(d):
    u = usable(d[reportable(d)])
    return u.assign(gain=u.s_full - u.s_abl, gp=(u.s_full > 0).astype(float) - (u.s_abl > 0).astype(float))


def pava_decreasing(y, w):
    """Weighted isotonic (non-increasing) regression."""
    y, w = list(-np.asarray(y, float)), list(np.asarray(w, float))
    blocks = [[y[i], w[i], 1] for i in range(len(y))]
    i = 0
    while i < len(blocks) - 1:
        if blocks[i][0] > blocks[i + 1][0]:
            a, b = blocks[i], blocks[i + 1]
            blocks[i] = [(a[0] * a[1] + b[0] * b[1]) / (a[1] + b[1]), a[1] + b[1], a[2] + b[2]]
            del blocks[i + 1]
            i = max(0, i - 1)
        else:
            i += 1
    out = []
    for v, _, n in blocks:
        out += [-v] * n
    return np.array(out)


def knee(d, rb):
    """METRICS: Δ where the (monotone) gain curve falls to ½ G(0); G(0) = mean gain in the two shortest
    reportable bins. Monotone non-increasing fit over reportable bins, log-interpolated crossing."""
    c = np.log(BIN_CENTRES[rb])
    m = np.array([d.gain[d.bin == b].mean() if (d.bin == b).any() else np.nan for b in rb])
    n = np.array([(d.bin == b).sum() for b in rb])
    ok = n > 0
    g0 = d[d.bin.isin(rb[:2])].gain.mean()
    if not np.isfinite(g0) or g0 <= 0:
        return np.nan
    f = pava_decreasing(m[ok], n[ok])
    cc = c[ok]
    half = 0.5 * g0
    below = np.where(f <= half)[0]
    if len(below) == 0:
        return float(np.exp(cc[-1]))
    i = below[0]
    if i == 0:
        return float(np.exp(cc[0]))
    x0, x1, y0, y1 = cc[i - 1], cc[i], f[i - 1], f[i]
    t = (y0 - half) / (y0 - y1) if y0 != y1 else 0.0
    return float(np.exp(x0 + t * (x1 - x0)))


rows, tabs, R = {}, [], []
for m, (nat, ws) in LEDGER.items():
    for w in ws:
        raw = load_rows(m, w, "test")
        d = gains(raw)
        rows[(m, w)] = d
        t = per_bin(raw, B=2000)
        sc, when = dev_sctrl(m, w)
        lab = label_of(sc) if not m.startswith("dinov2") else "n/a (image model)"
        t.insert(0, "label", lab)
        t.insert(0, "window", w)
        t.insert(0, "model", m)
        tabs.append(t)
        rb = np.array(sorted(d.bin.unique()))
        g0 = d[d.bin.isin(rb[:2])].gain.values
        e, lo, hi = boot(g0, np.mean, B)
        se = float(d.gain.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else np.nan
        oracle = sc["margin_oracle"][0] if sc and isinstance(sc.get("margin_oracle"), (list, tuple)) else np.nan
        shortest = float(BIN_CENTRES[int(rb[0])])
        rec = {"model": m, "window": w, "label": lab, "dev_sctrl": when, "n": len(d), "shortest_bin_s": shortest,
               "G0": e, "G0_lo": lo, "G0_hi": hi, "pooled_margin": float(d.gain.mean()), "se": se,
               "pooled_z": float(d.gain.mean() / se) if se and se > 0 else np.nan,
               "pooled_hi95": float(d.gain.mean() + 1.96 * se) if se == se else np.nan,
               "MDE_2.8se": 2.8 * se, "MDE_1.96se": 1.96 * se, "oracle_margin_dev": oracle}
        for k in ("pooled_margin", "pooled_hi95", "MDE_2.8se"):
            rec[f"{k}/oracle"] = rec[k] / oracle if oracle == oracle and oracle > 0 else np.nan
        evaluable = not lab.startswith("instrument-insensitive")
        if not evaluable:
            rec["knee"] = "not evaluable (instrument-insensitive)"
        elif lo <= 0:
            rec["knee"] = f"no measurable G(0) at the shortest reportable bin ({shortest:g} s)"
        else:
            ids = d.episode_id.unique()
            rng = np.random.default_rng(0)
            ks = []
            byep = {k: v for k, v in d.groupby("episode_id")}
            for _ in range(1000):
                s = rng.choice(ids, len(ids))
                ks.append(knee(pd.concat([byep[i] for i in s]), rb))
            ks = np.array([k for k in ks if k == k])
            kl, kh = np.percentile(ks, [2.5, 97.5])
            first, last = BIN_CENTRES[int(rb[0])], BIN_CENTRES[int(rb[-1])]
            rec["knee_point"] = knee(d, rb)
            rec["knee_ci"] = [float(kl), float(kh)]
            rec["knee"] = ("not localised (CI reaches the first or last reportable bin)"
                           if kl <= first * 1.0001 or kh >= last * 0.9999 else f"{rec['knee_point']:.2f} s [{kl:.2f}, {kh:.2f}]")
        R.append(rec)
pd.concat(tabs).to_csv(OUT / "per_bin_test.csv", index=False)
rt = pd.DataFrame(R)
rt["knee_localised"] = rt.knee.astype(str).str.match(r"^\d")
_nat = rt.apply(lambda r: LEDGER[r.model][0] == r.window, axis=1)
KNEES_NATIVE = rt[rt.knee_localised & _nat]
KNEES_OTHER = rt[rt.knee_localised & ~_nat]
loc = lambda m, w: bool(rt[(rt.model == m) & (rt.window == w)].knee_localised.any())  # noqa: E731
rt.to_csv(OUT / "rows.csv", index=False)


def paired(m1, m0, w, short=True):
    a, b = rows[(m1, w)].set_index("episode_id"), rows[(m0, w)].set_index("episode_id")
    j = a[["gain", "bin"]].join(b[["gain"]], rsuffix="_0", how="inner")
    if short:
        j = j[j.bin.map(lambda x: BIN_CENTRES[int(x)] < 0.5)]
    dd = (j.gain - j.gain_0).values
    e, lo, hi = boot(dd, np.mean, B)
    se = float(dd.std(ddof=1) / np.sqrt(len(dd)))
    return {"n": len(dd), "diff": e, "lo95": lo, "hi95": hi, "pass_2sigma_one_sided": bool(lo > 0),
            "direction_ok": bool(e > 0), "MDE_2.8se": 2.8 * se}


contr = {}
for name, (m1, m0, w) in {"b_i_K400_1600_vs_800": ("videomae-base", "videomae-base-short", "k400"),
                          "b_ii_SSv2_2400_vs_800": ("videomae-base-ssv2", "videomae-base-short-ssv2", "ssv2")}.items():
    contr[name] = {"native (pre-registered)": paired(m1, m0, w), "m2 (secondary)": paired(m1, m0, "m2"),
                   "m4 (exploratory: not a pre-registered (b) window)": paired(m1, m0, "m4")}
contr["b_iii_intervention"] = "not evaluable (Amendment 4: step-0 student fails S-ctrl (M) on m4 at 160 and 224 px)"
(OUT / "contrasts_b.json").write_text(json.dumps(contr, indent=1, default=float))

scale = {}
for name, (m1, m0, ws) in {"vjepa2_H_over_L": ("vjepa2-vith", "vjepa2-vitl", ["vj2", "m2"]),
                           "vjepa2_g_over_L": ("vjepa2-vitg", "vjepa2-vitl", ["vj2", "m2"]),
                           "videomae_L_over_B": ("videomae-large", "videomae-base", ["k400", "m2", "m4"])}.items():
    scale[name] = {w: {"TOST_knee_ratio": ("evaluable" if loc(m1, w) and loc(m0, w) else
                                           "not evaluable (knee not localised in both rows of the pair)"),
                       "pooled_margin_diff_descriptive": paired(m1, m0, w, short=False)} for w in ws}
(OUT / "scale_a.json").write_text(json.dumps(scale, indent=1, default=float))

# ---------------- (c) law vs rivals, ML heteroscedastic fit (Amendment 1 item 9) ----------------
cache = {}


def cov(model, hazard):
    if (model, hazard) not in cache:
        cache[(model, hazard)] = curves(model, hazard)
    return cache[(model, hazard)]


def feats(c, ell, w):
    return {"dose": np.log1p(at(c["dose"], c["grid"], ell)), "rate_only": np.log1p(at(c["rate_only"], c["grid"], ell)),
            "span_only": np.log1p(at(c["span_only"], c["grid"], ell)), "dmask": np.log1p(at(c["dmask"], c["grid"], ell)),
            "params": np.full(len(ell), c["params"]), "context": np.full(len(ell), NATIVE_SPAN.get(w, 4.0)),
            "objective": np.full(len(ell), c["objective"])}


recs = []
for m in [m for m, (nat, _) in LEDGER.items() if nat]:
    w = LEDGER[m][0]
    d = rows[(m, w)]
    g0 = rt[(rt.model == m) & (rt.window == w)].G0.iloc[0]
    for ds, hzname in (("dancetrack", "dancetrack-pool"), ("sportsmot", "sportsmot-pool")):
        s = d[d.dataset == ds]
        if len(s):
            recs.append(pd.DataFrame({"episode_id": s.episode_id.values, "model": m, "y": s.gain.values, "G0": g0,
                                      "label": rt[(rt.model == m) & (rt.window == w)].label.iloc[0], "within": False,
                                      **feats(cov(m, hzname), s.ell.values, w)}))
# within family: VideoMAE K400 800/1600 + the student rows (step-0 and seed-0 arms, full-test m4), if read
for m in ("videomae-base-short", "videomae-base"):
    pass
STUD = {"vits-step0": None, "pi_star-s0-40k": "pi_star", "pi_ctrl-s0-40k": "pi_ctrl", "pi_a-s0-40k": "pi_a"}
stud_rows = []
for sm, arm in STUD.items():
    p = ROOT / "results" / "readout" / f"{sm}_full" / "m4" / "test"
    if not p.exists():
        continue
    d = gains(load_rows(f"{sm}_full", "m4", "test"))
    rb = sorted(d.bin.unique())
    g0 = d[d.bin.isin(rb[:2])].gain.mean()
    for ds, hzname in (("dancetrack", "dancetrack-pool"), ("sportsmot", "sportsmot-pool")):
        s = d[d.dataset == ds]
        c = dict(cov("videomae-base", hzname))  # ViT-S K400-1600 = the K400 1600-ep recipe
        if arm:
            c["dose"] = c["dose"] + np.array(PRED["student"][arm]["continued_D"])
        f = feats(c, s.ell.values, "m4")
        f["params"] = np.full(len(s), np.log(22.0))
        stud_rows.append(pd.DataFrame({"episode_id": s.episode_id.values, "model": sm, "y": s.gain.values, "G0": g0,
                                       "label": "instrument-insensitive (S-ctrl fail)", "within": True, **f}))
L = pd.concat(recs + stud_rows, ignore_index=True)
L.loc[L.model.isin(["videomae-base-short", "videomae-base"]), "within"] = True
from scipy.special import expit as sig  # overflow-safe logistic


def nll(params, X, df):
    mu = df.G0.values * sig(params[0] + X @ params[1:])
    r = df.y.values - mu
    tot = 0.0
    for m in df.model.unique():
        k = (df.model == m).values
        s2 = max(np.mean(r[k] ** 2), 1e-18)
        tot += 0.5 * np.sum(np.log(2 * np.pi * s2) + r[k] ** 2 / s2)
    return tot


def fit_ml(cols, df, starts=((0, 0), (-3, 0.5), (3, -0.5), (-5, 1.0), (0, 2.0))):
    X = np.column_stack([df[c].values for c in cols])
    best = None
    for st in starts:
        x0 = np.r_[st[0], [st[1]] * len(cols)]
        r = optimize.minimize(nll, x0, args=(X, df), method="Nelder-Mead", options={"maxiter": 4000, "xatol": 1e-6, "fatol": 1e-6})
        if best is None or r.fun < best.fun:
            best = r
    return best.x, best.fun


def ll_rows(params, cols, df):
    X = np.column_stack([df[c].values for c in cols])
    mu = df.G0.values * sig(params[0] + X @ params[1:])
    r = df.y.values - mu
    out = np.zeros(len(df))
    for m in df.model.unique():
        k = (df.model == m).values
        s2 = max(np.mean(r[k] ** 2), 1e-18)
        out[k] = -0.5 * (np.log(2 * np.pi * s2) + r[k] ** 2 / s2)
    return out, mu


law = {"n_within_rows": int(L.within.sum()), "n_ledger_rows": int((~L.within).sum()), "n_episodes": int(L.episode_id.nunique()),
       "within_family_models": sorted(L[L.within].model.unique()), "distinct_dose_values_ledger": 6,
       "student_rows_included": bool(len(stud_rows)), "rivals": {},
       "covariate_correlation": L[["dose", "rate_only", "span_only", "dmask", "params", "context", "objective"]].corr().round(3).to_dict()}
W, led = L[L.within], L[~L.within]
fits = {k: fit_ml([k], W)[0] for k in ("dose", "rate_only", "span_only", "dmask")}
law["alpha_beta_dose"] = fits["dose"].tolist()
# episode bootstrap of (alpha, beta) on the within-family rows
rng = np.random.default_rng(0)
eps = W.episode_id.unique()
byep = {k: v for k, v in W.groupby("episode_id")}
bb = []
for _ in range(200):
    s = rng.choice(eps, len(eps))
    bb.append(fit_ml(["dose"], pd.concat([byep[i] for i in s]), starts=((fits["dose"][0], fits["dose"][1]),))[0])
bb = np.array(bb)
law["alpha_beta_dose_boot95"] = {"alpha": np.percentile(bb[:, 0], [2.5, 97.5]).tolist(), "beta": np.percentile(bb[:, 1], [2.5, 97.5]).tolist()}
law["alpha_beta_note"] = ("not separately identifiable within family (ridge: alpha ~ -beta * mean dose); not a paper "
                          "number. Report only var(mu)/var(y) and the LR tests")
law["distinct_dose_values_total"] = law["distinct_dose_values_ledger"] + sum(STUD[m] is not None for m in {r.model.iloc[0] for r in stud_rows})  # step-0 shares the K400-1600 dose
# A13 (Amendment 3 item 5, Amendment 4 item 2, Day-14 R1(c)): refit without S-ctrl-failing rows (both labels) and
# without the student rows; within family and ledger alike.
W13 = W[W.label == "ok"]
law["A13_note"] = ("A13 excludes every row labelled instrument-insensitive or sign-form insensitive (Amendment 3 item 5) "
                   "and the student rows (Amendment 4 item 2, Day-14 R1(c)), from the within-family fit and the ledger")
if W13.model.nunique() < 2:
    law["rivals"]["A13_no_labelled"] = (f"not identifiable ({W13.model.nunique()} dose value(s) within family after excluding "
                                        "S-fail and student rows: " + ", ".join(sorted(W13.model.unique())) + ")")
subsets = [("all", led, fits)]
if W13.model.nunique() >= 2:
    subsets.append(("A13_no_labelled", led[led.label == "ok"], {k: fit_ml([k], W13)[0] for k in fits}))
for subset_name, sub, fs in subsets:
    ll_d, mu_d = ll_rows(fs["dose"], ["dose"], sub)
    law["rivals"][subset_name] = {"var_mu_over_var_y_dose": float(np.var(mu_d) / np.var(sub.y.values))}
    for rv in ("rate_only", "span_only", "dmask"):
        ll_r, _ = ll_rows(fs[rv], [rv], sub)
        diff = pd.Series(ll_d - ll_r).groupby(sub.episode_id.values).sum()
        z = float(diff.mean() / (diff.std(ddof=1) / np.sqrt(len(diff))))
        law["rivals"][subset_name][rv] = {"dLL": float(ll_d.sum() - ll_r.sum()), "dAIC": float(-2 * (ll_d.sum() - ll_r.sum())),
                                          "vuong_z": z, "p_one_sided": float(1 - stats.norm.cdf(z)), "n_rows": len(sub),
                                          "n_episodes": len(diff)}
    for rv in ("params", "context", "objective"):
        law["rivals"][subset_name][rv] = "not identifiable within family (constant covariate over the within-family rows)"
# nested LR on gamma (rival adds to dose) and on beta (dose adds to rival): super-model on all rows, ML
for rv in ("rate_only", "span_only"):
    full, nf = fit_ml(["dose", rv], L, starts=((0, 0), (-3, 0.3), (3, -0.3)))
    red_d, nd = fit_ml(["dose"], L)
    red_r, nr = fit_ml([rv], L)
    law[f"LR_{rv}"] = {"gamma_chi2": float(2 * (nd - nf)), "gamma_p": float(1 - stats.chi2.cdf(max(2 * (nd - nf), 0), 1)),
                       "beta_chi2": float(2 * (nr - nf)), "beta_p": float(1 - stats.chi2.cdf(max(2 * (nr - nf), 0), 1)),
                       "df": 1, "n_rows": len(L)}
(OUT / "law_c.json").write_text(json.dumps(law, indent=1, default=float))

# ---------------- ablations ----------------
abl = {}
for m, (nat, ws) in LEDGER.items():
    if not nat:
        continue
    d = rows[(m, nat)]
    hi, lo = d[d.h_tercile == 2].gain.values, d[d.h_tercile == 0].gain.values
    if len(hi) and len(lo):
        abl.setdefault("A4_high_minus_low_h", {})[m] = {"diff": float(hi.mean() - lo.mean()),
                                                       "se": float(np.sqrt(hi.var() / len(hi) + lo.var() / len(lo)))}
    k = ~d.seq.str.startswith(NONRETIME)
    abl.setdefault("A8_drop_nonretimable", {})[m] = {"pooled_margin_all": float(d.gain.mean()), "pooled_margin_drop": float(d[k].gain.mean()),
                                                    "n_dropped": int((~k).sum())}
    e = d.dropna(subset=["enc_ctx"])
    if len(e):
        if e.enc_pf.notna().any():
            x = (e.enc_ctx - e.enc_pf).values
            v, l, h = boot(x, np.mean, B)
            abl.setdefault("A2_encoder_side", {})[m] = {"g_enc_continuous": v, "ci": [l, h], "form": "enc_ctx - enc_pf (pre-registered)"}
        else:
            v, l, h = boot(e.enc_ctx.values, np.mean, B)
            abl.setdefault("A2_encoder_side", {})[m] = {"enc_ctx": v, "ci": [l, h],
                                                        "form": "appearance match, no per-frame baseline (not a gain)"}
    abl.setdefault("A1_matched_vs_native", {})[m] = {w: float(rows[(m, w)].gain.mean()) for w in LEDGER[m][1]}
for m in ("videomae-base-short", "videomae-base"):
    d = rows[(m, "k400")]
    st, dp = d[d.delta_norm < 0.02].gain.values, d[d.delta_norm >= 0.02].gain.values
    diff = st.mean() - dp.mean()
    se = np.sqrt(st.var(ddof=1) / len(st) + dp.var(ddof=1) / len(dp))
    abl.setdefault("A10_delta", {})[m] = {"stationary": float(st.mean()), "n_st": len(st), "displaced": float(dp.mean()),
                                          "n_dp": len(dp), "diff": float(diff), "ci": [float(diff - 1.96 * se), float(diff + 1.96 * se)],
                                          "ratio": float(st.mean() / dp.mean()) if dp.mean() != 0 else None,
                                          "prereg": "a large δ effect would count against the kernel (prereg §5, P-tube)"}
(OUT / "ablations.json").write_text(json.dumps(abl, indent=1, default=float))

# ---------------- H1 robust pairs (measurability level), Holm, Day-14 ----------------
H1 = [("vjepa2-vitl", x) for x in ("videomae-base-short", "videomae-base", "videomae-base-short-ssv2", "videomae-base-ssv2", "vjepa-vitl16")]
H1 += [("videomae-base-ssv2", x) for x in ("videomae-base-short", "videomae-base", "videomae-base-short-ssv2", "vjepa-vitl16")]
H1 += [("videomae-base", "videomae-base-short"), ("videomae-base", "vjepa-vitl16"), ("vjepa-vitl16", "videomae-base-short")]
hp = []
for hi_m, lo_m in H1:
    a = rt[(rt.model == hi_m) & (rt.window == LEDGER[hi_m][0])].iloc[0]
    b = rt[(rt.model == lo_m) & (rt.window == LEDGER[lo_m][0])].iloc[0]
    ma, mb = a.G0_lo > 0, b.G0_lo > 0
    status = ("contradicted at measurability level" if (mb and not ma) else
              "consistent at measurability level" if (ma and not mb) else "both measurable: unresolved" if ma else "both unmeasurable: unresolved")
    hp.append({"predicted_longer": hi_m, "predicted_shorter": lo_m, "measurable_longer": bool(ma), "measurable_shorter": bool(mb),
               "status": status, "label_longer": a.label, "label_shorter": b.label})
pd.DataFrame(hp).to_csv(OUT / "h1_pairs.csv", index=False)
holm = {"m": 12, "members": {"(b)(i)": contr["b_i_K400_1600_vs_800"]["native (pre-registered)"]["pass_2sigma_one_sided"],
                             "(b)(ii)": contr["b_ii_SSv2_2400_vs_800"]["native (pre-registered)"]["pass_2sigma_one_sided"],
                             "intervention x3": "not evaluable (counted as not rejected, A4 item 2)",
                             "(a) x3": ("not evaluable (no localised knee in any (a) pair)" if not any(
                                 v["TOST_knee_ratio"] == "evaluable" for p in scale.values() for v in p.values()) else "see scale_a.json"),
                             "(c) x6": "null / not identifiable"},
        "rejected": 0,
        "tau_H1": (f"not computable ({len(KNEES_NATIVE)} localised knees at native windows; {len(KNEES_OTHER)} localised at a "
                   "matched window: " + ", ".join(f"{r.model}/{r.window} ({r.label}, {r.knee}; exploratory)" for r in KNEES_OTHER.itertuples()) + ")"
                   if len(KNEES_NATIVE) < 2 else "see h1_pairs.csv"),
        "exploratory_looks": {"row_level_G0_tests": len(rt), "row_G0_lower_bound_gt_0": int((rt.G0_lo > 0).sum()),
                              "expected_under_null_one_sided_2.5pct": round(0.025 * len(rt), 2), "b_window_looks": 6,
                              "per_bin_cells": "many (descriptive only)",
                              "localised_knees": [f"{r.model}/{r.window}: {r.knee} ({r.label})" for r in rt[rt.knee_localised].itertuples()],
                              "h1_status_note": "h1_pairs.csv statuses are a post-hoc measurability reading; H1 as pre-registered "
                                                "(knee ordering) is not computable"}}
(OUT / "holm.json").write_text(json.dumps(holm, indent=1, default=str))
g3 = any(contr[c][w]["direction_ok"] for c in ("b_i_K400_1600_vs_800", "b_ii_SSv2_2400_vs_800")
         for w in ("m2 (secondary)", "m4 (exploratory: not a pre-registered (b) window)"))
day14 = {"G1": True, "G2": True, "G3_direction": g3, "G3_2sigma": False, "G3_null_pass_probability": "15/16",
         "G4": "not evaluable (A4)", "GO": bool(g3),
         "note": "GO by the letter only: G3-by-direction passes under the null with probability 15/16; substantive "
                 "outcome is not-G3 and G4 not evaluable -> C5-led (user decision 2026-10-20)."}
(OUT / "day14.json").write_text(json.dumps(day14, indent=1))
print(rt[["model", "window", "label", "dev_sctrl", "n", "G0", "G0_lo", "pooled_z", "pooled_margin/oracle", "MDE_2.8se/oracle", "knee"]].round(4).to_string(index=False))
print(json.dumps({k: v for k, v in law.items() if k not in ("rivals", "covariate_correlation")}, indent=1, default=float))
print(json.dumps(law["rivals"], indent=1, default=float))
