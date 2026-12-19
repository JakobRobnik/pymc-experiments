"""Figure of the diagnostic ranking table.

Usage: python plot_table.py RANKING_JSON OUT.png    (RANKING_JSON is written by diagnostic.py; needs only matplotlib)
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, MUTED, ACCENT, BACKGROUND, STRIPE = "#1d1d1f", "#6e6e73", "#b3341f", "#faf8f3", "#f1ede3"
COLUMNS = {"rank": 3, "model": 7, "diag": 68, "fail": 77, "seeds": 99}


def draw(rows, path):
    """rows: (rank, diagnostic, model, fails, seeds converged) tuples."""
    n = len(rows)
    fig, ax = plt.subplots(figsize=(8.0, 0.4 * n + 1.1), dpi=200)
    fig.patch.set_facecolor(BACKGROUND)
    ax.set_facecolor(BACKGROUND)
    ax.set_xlim(0, 100)
    ax.set_ylim(n + 1.9, -1.6)
    ax.axis("off")
    head = dict(fontsize=8.5, color=MUTED, fontfamily="serif", va="center")
    ax.text(COLUMNS["rank"], -0.6, "rank", ha="right", **head)
    ax.text(COLUMNS["model"], -0.6, "model", ha="left", **head)
    ax.text(COLUMNS["diag"], -0.6, "diagnostic", ha="right", **head)
    ax.text(COLUMNS["fail"], -0.6, "fails", ha="center", **head)
    ax.text(COLUMNS["seeds"], -0.6, "seeds converged", ha="right", **head)
    ax.plot([1, 99.5], [-0.05, -0.05], color=INK, lw=1.1)
    for i, (rank, diagnostic, model, fails, seeds) in enumerate(rows):
        y = i + 0.75
        colour = ACCENT if fails else INK
        if i % 2 == 0:
            ax.add_patch(plt.Rectangle((1, y - 0.5), 98.5, 1.0, color=STRIPE, lw=0, zorder=0))
        ax.text(COLUMNS["rank"], y, str(rank), ha="right", va="center", fontsize=10, color=MUTED, fontfamily="serif")
        ax.text(COLUMNS["model"], y, model, ha="left", va="center", fontsize=8.6, color=colour, fontfamily="monospace")
        ax.text(COLUMNS["diag"], y, f"{diagnostic:.2f}", ha="right", va="center", fontsize=9.5, color=colour,
                fontfamily="serif")
        ax.text(COLUMNS["fail"], y, "yes" if fails else "no", ha="center", va="center", fontsize=9.5, color=colour,
                fontfamily="serif", fontweight="bold" if fails else "normal")
        ax.text(COLUMNS["seeds"], y, seeds, ha="right", va="center", fontsize=9.5, color=colour, fontfamily="serif")
    ax.plot([1, 99.5], [n + 0.25, n + 0.25], color=INK, lw=1.1)
    caption = ("MCLMC, 1000 adaptation samples. Convergence: 5 seeds x 4 chains, 4000 production samples;\n"
               "a model fails if fewer than half of the seeds match the nutpie reference (worst-coordinate\n"
               "W1 <= 3 x floor). Diagnostic: worst-coordinate W1 between full and half step size runs,\n"
               "8 chains, 2000 samples, one seed.")
    ax.text(1, n + 0.85, caption, ha="left", va="top", fontsize=7.2, color=MUTED, fontfamily="serif", linespacing=1.5)
    fig.savefig(path, dpi=400, bbox_inches="tight", facecolor=fig.get_facecolor())


if __name__ == "__main__":
    import json
    import sys

    draw([tuple(r) for r in json.load(open(sys.argv[1]))], sys.argv[2])
