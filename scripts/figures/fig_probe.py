#!/usr/bin/env python
"""Probe schematic, drawn into a given axes (used as Fig. 2a by fig_ledger.py): one episode on a time axis
(A visible -> hidden for Delta -> A returns), the three contexts that decide what the model sees (full: pre-tube
visible; A-ablated: pre-tube hidden; oracle = S-ctrl: first post tubelet revealed), and the two candidate worlds
(A's own crop vs the look-alike B's crop pasted into A's post box). Pure schematic, no data."""
from matplotlib.patches import FancyBboxPatch, Rectangle

BLUE, ORANGE, GREY, DARK = "#2a78d6", "#eb6834", "#9a9a9a", "#333333"
FS = 6.8


def draw_probe(ax):
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6.0)
    ax.axis("off")
    x0, xd, xr, x1 = 2.35, 4.5, 6.55, 9.95  # start, disappear, reappear, end
    ax.annotate("", xy=(x1, 5.45), xytext=(x0, 5.45), arrowprops=dict(arrowstyle="->", lw=0.8, color=DARK))
    ax.text(x0 - 0.12, 5.45, "time", ha="right", va="center", fontsize=FS, color=DARK)
    for a, b, lab in ((x0, xd, "A visible"), (xd, xr, "hidden $\\Delta$"), (xr, x1, "A returns")):
        ax.text((a + b) / 2, 5.72, lab, ha="center", fontsize=FS, color=DARK)
    for x in (xd, xr):
        ax.plot([x, x], [1.95, 5.45], color=GREY, lw=0.6, ls=":")

    def cell(x, y, w, kind, label):
        st = {"seen": dict(fc=BLUE, ec=BLUE), "gap": dict(fc="white", ec=GREY, ls="--"),
              "hid": dict(fc="#dddddd", ec=GREY, hatch="////")}[kind]
        ax.add_patch(Rectangle((x, y), w, 0.7, lw=0.6, **st))
        if label:
            ax.text(x + w / 2, y + 0.35, label, ha="center", va="center", fontsize=FS,
                    color="white" if kind == "seen" else DARK,
                    bbox=None if kind == "seen" else dict(fc="#dddddd", ec="none", pad=0.4))

    rows = [("full context", [("seen", x0, xd - x0, "A seen"), ("gap", xd, xr - xd, ""), ("hid", xr, x1 - xr, "predicted")]),
            ("A-ablated", [("hid", x0, xd - x0, "A hidden"), ("gap", xd, xr - xd, ""), ("hid", xr, x1 - xr, "predicted")]),
            ("oracle (S-ctrl)", [("seen", x0, xd - x0, "A seen"), ("gap", xd, xr - xd, ""), ("seen", xr, 0.9, "A"),
                                 ("hid", xr + 0.9, x1 - xr - 0.9, "predicted")])]
    for i, (name, cells) in enumerate(rows):
        y = 4.35 - i * 1.05
        ax.text(x0 - 0.12, y + 0.35, name, ha="right", va="center", fontsize=FS, color=DARK)
        for kind, x, w, lab in cells:
            cell(x, y, w, kind, lab)

    ax.add_patch(FancyBboxPatch((0.1, 0.08), 9.85, 1.62, boxstyle="round,pad=0.02", fc="#f4f4f4", ec=GREY, lw=0.5))
    for y, c, lab, txt in ((1.2, BLUE, "A", "world A: A's own crop pasted in A's returning box"),
                           (0.72, ORANGE, "B", "world B: the look-alike's crop in the same box")):
        ax.add_patch(Rectangle((0.3, y - 0.19), 0.55, 0.38, fc=c, ec=c, hatch=None if lab == "A" else "...."))
        ax.text(0.575, y, lab, ha="center", va="center", fontsize=FS, color="white")
        ax.text(1.0, y, txt, va="center", fontsize=FS, color=DARK)
    ax.text(0.3, 0.3, "$s$ = match(A) $-$ match(B);   gain = $s$(full) $-$ $s$(A-ablated)", va="center",
            fontsize=FS, color=DARK)


if __name__ == "__main__":
    from pathlib import Path

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42})
    fig, ax = plt.subplots(figsize=(3.3, 2.1))
    draw_probe(ax)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
    out = Path(__file__).resolve().parents[2] / "paper" / "figures" / "fig_probe"
    fig.savefig(f"{out}.png", dpi=300)
    print("wrote", out)
