"""Read-out statistics (prereg §3–§5): per-bin accuracies, in-context gains and margins with
episode-bootstrap CIs, applying the frozen reporting rules.

  - a (model, window) reports bin b only if centre_b >= the window's frame interval (else n/a);
  - episodes with no pre-occlusion tube sample in the window are right-censored (excluded from g_pred);
  - g_pred = acc(s_full > 0) - acc(s_abl > 0); margin gain = mean(s_full - s_abl);
  - g_enc  = acc(enc_ctx > 0) - acc(enc_pf > 0) (VideoMAE / DINOv2 only).
"""
from __future__ import annotations

import glob
from pathlib import Path

import numpy as np
import pandas as pd

from ..census.episodes import BIN_CENTRES

ROOT = Path(__file__).resolve().parents[3]


def load_rows(model: str, window: str, split: str, root: Path | None = None) -> pd.DataFrame:
    base = (root or ROOT / "results" / "readout") / model / window / split
    parts = sorted(glob.glob(str(base / "part-*.parquet")))
    if not parts:
        raise FileNotFoundError(base)
    d = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
    ep = pd.read_parquet(ROOT / "data" / "derived" / "episodes" / "readout_set.parquet")
    keep = ["episode_id", "dataset", "cls", "ell", "bin", "h_app", "h_tercile", "delta_norm", "seq"]
    return d.merge(ep[keep], on="episode_id", how="left")


def boot(values: np.ndarray, fn, B: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    v = np.asarray(values)
    est = fn(v)
    if len(v) < 2:
        return est, np.nan, np.nan
    idx = rng.integers(0, len(v), (B, len(v)))
    bs = np.array([fn(v[i]) for i in idx])
    return float(est), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def usable(d: pd.DataFrame) -> pd.DataFrame:
    """Drop skipped rows and right-censored episodes (no pre-tube sample in the window)."""
    d = d[d.get("skip", pd.Series(index=d.index, dtype=object)).isna()] if "skip" in d else d
    return d[d.n_pre > 0]


def reportable(d: pd.DataFrame) -> pd.Series:
    """Frozen n/a rule (prereg §3): a bin is reportable for a window iff its centre >= the window's
    frame interval. Applies to every per-bin AND every pooled statistic (Amendment 1, item 5)."""
    centre = pd.Series(BIN_CENTRES[d.bin.clip(0, 7).astype(int).values], index=d.index)
    return (centre >= d.dt - 1e-9) & d.bin.between(0, 7)


def per_bin(d: pd.DataFrame, by_class: bool = False, B: int = 2000) -> pd.DataFrame:
    dt = float(d.dt.iloc[0])
    rows = []
    groups = [("all", d)] if not by_class else list(d.groupby("cls"))
    for cls, g0 in groups:
        g0 = usable(g0)
        for b, c in enumerate(BIN_CENTRES):
            g = g0[g0.bin == b]
            r = {"cls": cls, "bin": c, "n": len(g), "reportable": bool(c >= dt - 1e-9)}
            if not r["reportable"] or len(g) == 0:
                rows.append(r)
                continue
            full = (g.s_full.values > 0).astype(float)
            abl = (g.s_abl.values > 0).astype(float)
            r["acc_full"] = full.mean()
            r["acc_abl"], r["acc_abl_lo"], r["acc_abl_hi"] = boot(abl, np.mean, B)
            r["g_pred"], r["g_pred_lo"], r["g_pred_hi"] = boot(full - abl, np.mean, B)
            m = g.s_full.values - g.s_abl.values
            r["margin"], r["margin_lo"], r["margin_hi"] = boot(m, np.mean, B)
            r["margin_z"] = float(m.mean() / (m.std(ddof=1) / np.sqrt(len(m)))) if len(m) > 1 and m.std() > 0 else np.nan
            if "enc_pf" in g and g.enc_pf.notna().any():
                e = g.dropna(subset=["enc_ctx", "enc_pf"])
                ge = (e.enc_ctx.values > 0).astype(float) - (e.enc_pf.values > 0).astype(float)
                r["g_enc"], r["g_enc_lo"], r["g_enc_hi"] = boot(ge, np.mean, B)
            if "s_re_full" in g:
                re = (g.s_re_full.values > 0).astype(float) - (g.s_re_abl.values > 0).astype(float)
                r["g_pred_re"], r["g_pred_re_lo"], r["g_pred_re_hi"] = boot(re, np.mean, B)
                r["acc_abl_re"] = float((g.s_re_abl.values > 0).mean())
            rows.append(r)
    return pd.DataFrame(rows)


def pooled(d: pd.DataFrame, mask: np.ndarray, B: int = 10000, seed: int = 0) -> dict:
    """Pooled margin gain and g_pred over the masked rows, reportable bins only (n/a rule)."""
    g = usable(d[np.asarray(mask) & reportable(d).values])
    m = g.s_full.values - g.s_abl.values
    gp = (g.s_full.values > 0).astype(float) - (g.s_abl.values > 0).astype(float)
    est, lo, hi = boot(m, np.mean, B, seed)
    e2, l2, h2 = boot(gp, np.mean, B, seed)
    return {"n": len(g), "margin": est, "margin_lo": lo, "margin_hi": hi, "g_pred": e2, "g_pred_lo": l2, "g_pred_hi": h2}


def sctrl_stats(d: pd.DataFrame, B: int = 10000, seed: int = 0, image_model: bool = False) -> dict:
    """S-ctrl (Amendment 1 item 2, criterion per Amendment 3 item 3), over usable rows (reportable bins)
    with >= 1 P2 token, 95% episode bootstrap:
      (M) margin_oracle = mean(s_oracle_P2 - s_full_P2)              pass iff lower bound > 0
      (S) lift_oracle   = P(s_oracle_P2 > 0) - P(s_full_P2 > 0), paired pass iff lower bound > 0
    acc_oracle, acc_full_P2, acc_abl_P2 are reported, not criteria. Image models: n/a."""
    g = usable(d[reportable(d)])
    n_all = len(g)
    g = g[g.get("n_P2", pd.Series(0, index=g.index)).fillna(0) > 0].dropna(subset=["s_oracle_P2", "s_full_P2"])
    out = {"n": len(g), "n_excluded_noP2": n_all - len(g)}
    if image_model:
        return out | {"pass_M": "n/a", "pass_S": "n/a", "pass": "n/a"}
    if len(g) == 0:
        return out | {"pass_M": False, "pass_S": False, "pass": False}
    o = (g.s_oracle_P2.values > 0).astype(float)
    f = (g.s_full_P2.values > 0).astype(float)
    out["acc_oracle"] = boot(o, np.mean, B, seed)
    out["acc_full_P2"] = float(f.mean())
    out["acc_abl_P2"] = float((g.s_abl_P2.values > 0).mean()) if "s_abl_P2" in g else float("nan")
    out["margin_oracle"] = boot(g.s_oracle_P2.values - g.s_full_P2.values, np.mean, B, seed)
    out["lift_oracle"] = boot(o - f, np.mean, B, seed)
    out["pass_M"] = bool(out["margin_oracle"][1] > 0)
    out["pass_S"] = bool(out["lift_oracle"][1] > 0)
    out["pass"] = out["pass_M"] and out["pass_S"]
    out["label"] = ("ok" if out["pass"] else "instrument-insensitive (S-ctrl fail)" if not out["pass_M"]
                    else "sign-form insensitive (S-ctrl S fail)")
    return out
