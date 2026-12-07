"""S-ctrl instrument-sensitivity control (prereg Amendment 1, item 2).

P1 = post-tube tokens of the first post tubelet; P2 = post-tube tokens of later tubelets. Three
conditions scored on P2 only: full (hide post), abl (hide post ∪ pre), oracle (hide P2 only, so A's
pasted crop at P1 is context). Each adapter supplies s_on(xa, xb, hide, score) in its own score space.
"""
from __future__ import annotations

import numpy as np


def split_post(post_tok: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """post_tok (T', G, G) bool -> (P1, P2) flat bool masks."""
    t_any = post_tok.reshape(post_tok.shape[0], -1).any(1)
    if not t_any.any():
        z = np.zeros(post_tok.size, bool)
        return z, z
    t1 = int(np.argmax(t_any))
    p1 = np.zeros_like(post_tok)
    p1[t1] = post_tok[t1]
    p2 = post_tok.copy()
    p2[: t1 + 1] = False
    return p1.reshape(-1), p2.reshape(-1)


def sctrl(model, wa, wb, post_tok, pre_tok) -> dict:
    p1, p2 = split_post(post_tok)
    post = post_tok.reshape(-1)
    pre = pre_tok.reshape(-1) & ~post
    out = {"n_P1": int(p1.sum()), "n_P2": int(p2.sum())}
    if p2.sum() == 0:
        return out
    xa, xb = model.prep(wa), model.prep(wb)
    for cond, hide in (("full", post), ("abl", post | pre), ("oracle", p2)):
        out[f"s_{cond}_P2"] = model.s_on(xa, xb, hide, p2)
    return out
