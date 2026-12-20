"""Entry point for a toy illustration on synthetic data.

Inspired by Chen et al., PTGPO: Prefix Tree Group Policy Optimization
(arXiv:2610.14737).

Part A. When later actions also move the return, the per-sample residual
(return minus group mean) can give the same first action opposite signs.
The script measures how often that happens as later actions matter more.

Part B. For groups of different sizes, it measures by depth how often a
prefix node still holds two or more samples, and how well the child minus
parent mean return tracks the known true increment of the synthetic task.

All settings (horizon, noise, group sizes, split rule) are the toy's own.
All computation uses the standard library with fixed seeds. The figure is
drawn with matplotlib when it is installed, otherwise with a small built-in
PNG writer (src/simple_png.py). results.json does not depend on which.
Run from the repo root with: python3 src/run_demo.py
"""

import json
import math
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import simple_png  # noqa: E402
from toy_tree import (  # noqa: E402
    analytic_conflict_rate,
    pearson,
    prefix_edge_credits,
    sample_group,
    true_increments,
)

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except Exception:  # matplotlib (or its numpy dependency) is missing or broken
    plt = None

HORIZON = 6          # binary decisions per sequence
P_GOOD = 0.5         # chance of the good action at each step
NOISE_SD = 0.5       # sd of the Gaussian return noise
W_FIRST = 1.0        # weight of the first action in Part A
LAMBDAS = [round(0.25 * i, 2) for i in range(13)]  # weight of each later action, 0 to 3
GROUP_A = 64         # group size used in Part A
REPS_A = 500         # groups per setting in Part A
GROUP_SIZES = [8, 32, 128]
TOTAL_SAMPLES = 40000  # samples per group size in Part B
OUT_DIR = "results"
STYLES = {8: ("o", "-"), 32: ("s", "--"), 128: ("^", ":")}
PNG_DASH = {"-": None, "--": (6, 4), ":": (2, 3)}


def _sign(x):
    return (x > 0) - (x < 0)


def part_a(rng):
    """Simulated and formula sign conflict rates for the first action."""
    emp, ana = [], []
    for lam in LAMBDAS:
        weights = [W_FIRST] + [lam] * (HORIZON - 1)
        conflicts = total = 0
        for _ in range(REPS_A):
            acts, ret = sample_group(rng, GROUP_A, HORIZON, P_GOOD, weights, NOISE_SD)
            mean = math.fsum(ret) / len(ret)
            for a, r in zip(acts, ret):
                truth0 = W_FIRST * (a[0] - P_GOOD)
                conflicts += _sign(r - mean) != _sign(truth0)
            total += len(ret)
        emp.append(conflicts / total)
        ana.append(analytic_conflict_rate(lam, HORIZON, P_GOOD, W_FIRST, NOISE_SD))
    return emp, ana


def part_b(rng):
    """Correlation with truth and share of expanded edges, by depth and group size."""
    weights = [1.0] * HORIZON
    corr, cover = {}, {}
    for n in GROUP_SIZES:
        reps = TOTAL_SAMPLES // n
        xs = [[] for _ in range(HORIZON)]
        ys = [[] for _ in range(HORIZON)]
        n_expanded = [0] * HORIZON
        total = 0
        for _ in range(reps):
            acts, ret = sample_group(rng, n, HORIZON, P_GOOD, weights, NOISE_SD)
            credits, expanded = prefix_edge_credits(acts, ret)
            for a, c, e in zip(acts, credits, expanded):
                t = true_increments(a, P_GOOD, weights)
                for k in range(HORIZON):
                    xs[k].append(c[k])
                    ys[k].append(t[k])
                    n_expanded[k] += e[k]
            total += n
        corr[n] = [pearson(xs[k], ys[k]) for k in range(HORIZON)]
        cover[n] = [n_expanded[k] / total for k in range(HORIZON)]
    return corr, cover


def make_figure_mpl(emp, ana, corr, cover, path):
    """Three black and white panels, 900 x 408 px at dpi 120, via matplotlib."""
    plt.rcParams.update({"font.size": 8})
    fig, axes = plt.subplots(1, 3, figsize=(7.5, 3.4), dpi=120)

    ax = axes[0]
    ax.plot(LAMBDAS, emp, color="k", marker="o", ms=4, label="simulated")
    ax.plot(LAMBDAS, ana, color="0.5", ls="--", label="large-group formula")
    ax.set_xlabel("weight of each later action")
    ax.set_ylabel("share of samples with sign conflict")
    ax.set_title("A. first action, residual sign", fontsize=9)
    ax.set_ylim(0, 0.55)
    ax.legend(fontsize=7, loc="lower right")

    depths = list(range(HORIZON))
    for n in GROUP_SIZES:
        mk, ls = STYLES[n]
        axes[1].plot(depths, corr[n], color="k", marker=mk, ls=ls, ms=4, label=f"group of {n}")
        axes[2].plot(depths, cover[n], color="k", marker=mk, ls=ls, ms=4, label=f"group of {n}")
    axes[1].set_xlabel("action depth (0 is the first action)")
    axes[1].set_ylabel("corr(child minus parent mean, truth)")
    axes[1].set_title("B. credit vs known increment", fontsize=9)
    axes[1].set_ylim(0, 1)
    axes[1].legend(fontsize=7, loc="lower left")
    axes[2].set_xlabel("action depth (0 is the first action)")
    axes[2].set_ylabel("share of edges with parent of 2+ samples")
    axes[2].set_title("C. node support by depth", fontsize=9)
    axes[2].set_ylim(0, 1.05)
    axes[2].legend(fontsize=7, loc="lower left")

    fig.suptitle("Toy illustration on synthetic data (one anchor state, 6 binary steps)", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, dpi=120)
    plt.close(fig)


def make_figure_png(emp, ana, corr, cover, path):
    """Same three panels, 900 x 408 px grayscale, standard library only."""
    width, height = 900, 408
    cv = simple_png.Canvas(width, height)
    cv.text(width // 2, 8, "Toy illustration on synthetic data (one anchor state, 6 binary steps)",
            anchor="center")
    boxes = [(300 * i + 62, 46, 300 * i + 288, 340) for i in range(3)]
    depths = list(range(HORIZON))
    tick01 = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]

    ax = simple_png.Axes(cv, boxes[0], (0.0, 3.0), (0.0, 0.55))
    ax.frame([0, 1, 2, 3], [0.0, 0.1, 0.2, 0.3, 0.4, 0.5], lambda v: f"{v:g}", lambda v: f"{v:.1f}")
    ax.labels("A. first action, residual sign", "weight of each later action",
              "share of samples with sign conflict", 10)
    ax.plot(LAMBDAS, ana, v=120, dash=(6, 4))
    ax.plot(LAMBDAS, emp, v=0, marker="o")
    ax.legend([("simulated", 0, None, "o"), ("large-group formula", 120, (6, 4), None)],
              loc="lower right")

    panels = [
        (boxes[1], (0.0, 1.0), corr, "B. credit vs known increment",
         "corr(child minus parent mean, truth)", 310),
        (boxes[2], (0.0, 1.05), cover, "C. node support by depth",
         "share of edges with parent of 2+ samples", 610),
    ]
    for box, ylim, data, title, ylabel, ylabel_x in panels:
        ax = simple_png.Axes(cv, box, (-0.3, HORIZON - 0.7), ylim)
        ax.frame(depths, tick01, lambda v: f"{v:d}", lambda v: f"{v:.1f}")
        ax.labels(title, "action depth (0 is the first action)", ylabel, ylabel_x)
        entries = []
        for n in GROUP_SIZES:
            mk, ls = STYLES[n]
            ax.plot(depths, data[n], v=0, dash=PNG_DASH[ls], marker=mk)
            entries.append((f"group of {n}", 0, PNG_DASH[ls], mk))
        ax.legend(entries, loc="lower left")
    cv.save(path)


def main():
    """Run both parts, print a summary, write results.json and figure.png."""
    os.makedirs(OUT_DIR, exist_ok=True)
    emp, ana = part_a(random.Random(0))
    corr, cover = part_b(random.Random(1))

    i0, i1, i3 = LAMBDAS.index(0.0), LAMBDAS.index(1.0), LAMBDAS.index(3.0)

    def r4(x):
        x = float(x)
        return None if math.isnan(x) else round(x, 4)

    results = {
        "horizon": HORIZON,
        "conflict_lam0": r4(emp[i0]),
        "conflict_lam1": r4(emp[i1]),
        "conflict_lam3": r4(emp[i3]),
        "conflict_formula_lam1": r4(ana[i1]),
        "corr_d0_n8": r4(corr[8][0]),
        "corr_d3_n8": r4(corr[8][3]),
        "corr_d0_n128": r4(corr[128][0]),
        "corr_d3_n128": r4(corr[128][3]),
        "cover_d3_n8": r4(cover[8][3]),
        "cover_d5_n8": r4(cover[8][5]),
        "cover_d5_n128": r4(cover[128][5]),
    }
    with open(os.path.join(OUT_DIR, "results.json"), "w") as f:
        json.dump(results, f, indent=2)

    fig_path = os.path.join(OUT_DIR, "figure.png")
    if plt is not None:
        make_figure_mpl(emp, ana, corr, cover, fig_path)
        backend = "matplotlib"
    else:
        make_figure_png(emp, ana, corr, cover, fig_path)
        backend = "built-in PNG writer (matplotlib not available)"

    print("Toy illustration on synthetic data. All numbers below come from this run.")
    print("Part A. Share of samples whose residual sign conflicts with the true first-action effect")
    for lam, e, a in zip(LAMBDAS, emp, ana):
        print(f"  later weight {lam:4.2f}  simulated {e:.3f}  formula {a:.3f}")
    print("Part B. By depth: corr(child minus parent mean, truth) and share of expanded edges")
    for n in GROUP_SIZES:
        c = " ".join(f"{v:.2f}" for v in corr[n])
        s = " ".join(f"{v:.2f}" for v in cover[n])
        print(f"  group of {n:3d}  corr [{c}]  expanded [{s}]")
    print(f"Wrote {OUT_DIR}/results.json and {OUT_DIR}/figure.png (figure via {backend})")


if __name__ == "__main__":
    main()
