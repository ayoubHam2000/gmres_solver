#!/usr/bin/env python3
"""Turn the CSV written by collect.sh into comparison graphs.

    python3 plot.py                       # reads results.csv, writes plots/
    python3 plot.py --csv other.csv --outdir /tmp/p

Five figures are produced, each answering one question:

    time_vs_size          how does wall-clock scale with the problem?
    time_per_iter         ... with the differing iteration counts divided out
    residual_vs_size      does the cheaper basis cost any accuracy?
    iters_vs_size         do the two orthogonalization schemes converge alike?
    accessor_comparison   at the largest size, what does each basis policy buy?

Fair-timing note: the GPU binary uploads A, b and x inside every timed call,
while Ginkgo times the apply alone and reports the upload separately. Every
time plotted here is therefore best_s + setup_s, which is 0 for the GPU rows
because that cost already sits inside best_s.
"""

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

# ---------------------------------------------------------------------------
# Encoding. Seven series is past what any palette can separate by hue, and
# seven hues would be exactly the cycled-palette mistake. So the two things the
# chart compares get one channel each:
#
#     colour + marker  ->  basis precision   (f64, f32, f20, f16)
#     line style       ->  implementation    (GPU solid, Ginkgo dashed)
#
# That leaves only four hues to keep apart, and it puts each GPU/Ginkgo pair in
# the same colour -- which is the comparison this whole directory exists for, so
# the pairing is now visible rather than something the reader has to reconstruct
# from the legend.
#
# The four are two hues at two lightnesses: hue splits the native IEEE widths
# (8/4 bytes) from the packed ones (3/2), and dark -> light tracks decreasing
# width inside each. Slots are assigned in fixed order and never cycled.
# Validated against surface #fcfcfb over ALL pairs, not just adjacent ones:
# worst CVD dE 20.4, worst normal-vision dE 19.9, both passes. Two of the four
# sit below 3:1 against the surface, which obliges the direct end labels and the
# printed table below -- do not drop either.
# ---------------------------------------------------------------------------
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"

# basis precision -> (colour, marker, bytes per element)
BASIS = {
    "f64": ("#1f5fb8", "o", 8),
    "f32": ("#57a2e0", "s", 4),
    "f20": ("#a34a12", "D", 3),
    "f16": ("#f0993a", "^", 2),
}
IMPL_LS = {"gpu": "-", "ginkgo": "--"}

# label -> (implementation, basis precision), in draw order.
SERIES = {
    "GPU basis=f64":        ("gpu",    "f64"),
    "GPU basis=f32":        ("gpu",    "f32"),
    "GPU basis=f20":        ("gpu",    "f20"),
    "GPU basis=f16":        ("gpu",    "f16"),
    "Ginkgo keep (f64)":    ("ginkgo", "f64"),
    "Ginkgo reduce1 (f32)": ("ginkgo", "f32"),
    "Ginkgo reduce2 (f16)": ("ginkgo", "f16"),
}
BASIS_BYTES = {p: b for p, (_, _, b) in BASIS.items()}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans"],
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "axes.edgecolor": AXIS,
    "axes.labelcolor": INK_2,
    "axes.titlecolor": INK,
    "text.color": INK,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "xtick.labelcolor": INK_2,
    "ytick.labelcolor": INK_2,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "legend.frameon": False,
    "figure.dpi": 130,
})


def load(path):
    df = pd.read_csv(path)
    ok = df["status"].isin(["converged", "not_converged"]) & df["unknowns"].notna()
    dropped = df[~ok]
    for _, r in dropped.iterrows():
        print(f"  skipping {r['label']:<22} grid {r['grid']:>5}  ({r['status']})",
              file=sys.stderr)
    df = df[ok].copy()
    if df.empty:
        sys.exit("error: no usable rows in the CSV")

    # Ginkgo pays its upload once, outside the timed apply; the GPU pays it on
    # every call. Adding setup_s is what puts the two on the same footing.
    df["setup_s"] = df["setup_s"].fillna(0.0)
    df["total_s"] = df["best_s"] + df["setup_s"]
    df["ms_per_iter"] = 1e3 * df["total_s"] / df["iters"].where(df["iters"] > 0)
    df["basis_mib"] = ((df["restart"] + 1) * df["unknowns"]
                       * df["basis_prec"].map(BASIS_BYTES)) / (1 << 20)
    return df


def series_order(df):
    """Fixed slot order, restricted to what is actually present."""
    return [lab for lab in SERIES if lab in set(df["label"])]


def style(label):
    """(colour, linestyle, marker) for a series, composed from the two channels."""
    impl, prec = SERIES.get(label, (None, None))
    if prec not in BASIS:
        return MUTED, "-", "o"
    color, marker, _ = BASIS[prec]
    return color, IMPL_LS.get(impl, "-"), marker


def end_labels(ax, points):
    """Direct-label each line at its right end, nudged apart so they do not
    collide. `points` is [(label, x, y, color)]; the axes must already be
    scaled, because the nudging happens in display space."""
    if not points:
        return
    placed = []
    for label, x, y, color in sorted(points, key=lambda p: p[2]):
        yd = ax.transData.transform((x, y))[1]
        while any(abs(yd - p) < 11 for p in placed):
            yd += 11
        placed.append(yd)
        y_adj = ax.transData.inverted().transform((0, yd))[1]
        ax.annotate(label, xy=(x, y_adj), xytext=(6, 0),
                    textcoords="offset points", va="center", ha="left",
                    fontsize=7.5, color=color, clip_on=False)


#: Two series closer than this everywhere are one line on screen, whatever the
#: last few digits say.
COINCIDENT_RTOL = 2e-3


def coincident(df, value, labels):
    """Map label -> (rank, size, group id) among series that plot on top of one
    another. Basis precision leaves the iteration count and the final residual
    essentially untouched, so those series land on the same pixels; drawn
    naively, all but the last would be invisible and a reader would think the
    series were missing. The caller widens the ones underneath into a halo
    instead, which shows the agreement rather than hiding it.

    The test is visual, not exact -- the residuals agree to about six digits,
    not to the bit, and an exact comparison would miss them."""
    curves = {}
    for label in labels:
        d = df[df["label"] == label].sort_values("unknowns").dropna(subset=[value])
        curves[label] = (tuple(d["unknowns"]), d[value].to_numpy())

    groups = []  # [(x, y, [labels])], first member is the representative
    for label in labels:
        x, y = curves[label]
        for gx, gy, members in groups:
            if gx == x and len(gy) == len(y) and \
                    np.allclose(gy, y, rtol=COINCIDENT_RTOL, atol=0):
                members.append(label)
                break
        else:
            groups.append((x, y, [label]))

    out = {}
    for gid, (_, _, members) in enumerate(groups):
        for rank, label in enumerate(members):
            out[label] = (rank, len(members), gid)
    return out


def encoding_legend(ax, labels):
    """Two small legends instead of one seven-row block: the hues, then the two
    line styles. Listing all seven combinations would be three times as wide and
    would still leave the reader to notice that colour means precision -- this
    way the legend states the encoding, and the direct end labels at the right
    name the individual lines."""
    present_prec = [p for p in BASIS if any(SERIES[l][1] == p for l in labels)]
    present_impl = [i for i in IMPL_LS if any(SERIES[l][0] == i for l in labels)]

    swatches = [Line2D([], [], color=BASIS[p][0], marker=BASIS[p][1],
                       linestyle="-", linewidth=2.4, markersize=6,
                       markeredgecolor=SURFACE, markeredgewidth=1.2,
                       label=f"{p}  ({BASIS[p][2]} B)")
                for p in present_prec]
    styles = [Line2D([], [], color=INK_2, linestyle=IMPL_LS[i], linewidth=2,
                     label={"gpu": "GPU (this repo)", "ginkgo": "Ginkgo CB-GMRES"}[i])
              for i in present_impl]

    # Stacked, both left-aligned. Side by side reads more compactly but the
    # first block is as wide as the axes once there are four precisions, so the
    # second would land on top of it.
    first = ax.legend(handles=swatches, loc="upper left",
                      bbox_to_anchor=(0.0, -0.15), ncols=len(swatches),
                      title="Krylov basis storage", alignment="left",
                      fontsize=8.5, labelcolor=INK_2, columnspacing=1.4,
                      handletextpad=0.6)
    first.get_title().set(fontsize=8, color=MUTED)
    ax.add_artist(first)  # a second legend() call would otherwise replace it

    second = ax.legend(handles=styles, loc="upper left",
                       bbox_to_anchor=(0.0, -0.33), ncols=len(styles),
                       title="implementation", alignment="left",
                       fontsize=8.5, labelcolor=INK_2, columnspacing=1.4,
                       handletextpad=0.6)
    second.get_title().set(fontsize=8, color=MUTED)


def line_chart(df, value, title, ylabel, path, logy=True, note=None):
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    labels = series_order(df)
    tips = []
    overlap = coincident(df, value, labels)
    stacked = any(size > 1 for _, size, _ in overlap.values())

    for label in labels:
        d = df[df["label"] == label].sort_values("unknowns").dropna(subset=[value])
        if d.empty:
            continue
        color, ls, marker = style(label)
        # Members of a coincident group are drawn widest-first, so every colour
        # in the group stays visible as a ring around the one on top.
        rank, size, _ = overlap.get(label, (0, 1, -1))
        extra = size - 1 - rank
        ax.plot(d["unknowns"], d[value], color=color, linestyle=ls, marker=marker,
                linewidth=2 + 2.4 * extra, markersize=5.5 + 3.4 * extra,
                markeredgecolor=SURFACE, markeredgewidth=1.2,
                label=label, zorder=3 + rank)
        tips.append((label, d["unknowns"].iloc[-1], d[value].iloc[-1], color))

    if stacked:
        groups = {}
        for label, (rank, size, gid) in overlap.items():
            if size > 1:
                groups.setdefault(gid, []).append((rank, label))
        joined = ";  ".join(" = ".join(lab for _, lab in sorted(members))
                            for _, members in sorted(groups.items()))
        extra_note = f"indistinguishable, drawn as a halo:  {joined}"
        note = f"{note}\n{extra_note}" if note else extra_note

    ax.set_xscale("log")
    if logy:
        ax.set_yscale("log")
    ax.set_xlabel("unknowns  (grid$^2$)")
    ax.set_ylabel(ylabel)
    # The note sits between the axes and the title and grows upward, so the
    # title has to be pushed clear of however many lines it ended up with.
    note_lines = note.count("\n") + 1 if note else 0
    ax.set_title(title, fontsize=12, fontweight="bold", loc="left",
                 pad=10 + 11 * note_lines)
    if note:
        ax.text(0, 1.015, note, transform=ax.transAxes, fontsize=8,
                color=MUTED, ha="left", va="bottom", linespacing=1.35)
    ax.grid(True, which="major", axis="both")
    ax.grid(True, which="minor", axis="both", linewidth=0.4, alpha=0.5)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    # Below the axes: with seven series and a log scale there is no interior
    # corner that stays clear of the data at every problem size.
    encoding_legend(ax, labels)

    # Direct labels are the relief for the sub-3:1 slots; leave room for them.
    ax.margins(x=0.02)
    fig.subplots_adjust(right=0.78)
    end_labels(ax, tips)

    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"  {path}")


def accessor_chart(df, path):
    """At the largest problem that every variant completed: what each basis
    policy costs and what it buys."""
    common = None
    for label in series_order(df):
        got = set(df[df["label"] == label].dropna(subset=["total_s"])["unknowns"])
        common = got if common is None else (common & got)
    if not common:
        print("  (no size completed by every variant -- skipping accessor chart)",
              file=sys.stderr)
        return
    n = max(common)
    d = df[df["unknowns"] == n].set_index("label")
    labels = [lab for lab in series_order(df) if lab in d.index]
    # Horizontal, so the variant names read straight and cannot collide, and
    # every bar grows from a common zero baseline -- which rules out a log axis
    # for the residual panel; the requested tolerance is drawn as the reference
    # instead, since "did it get under the tolerance" is the actual question.
    ypos = range(len(labels))
    rel_tol = float(d["rel_tol"].iloc[0])

    # Height follows the bar count, so adding a variant widens the figure's rows
    # instead of squeezing them.
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 1.4 + 0.46 * len(labels)),
                             sharey=True)
    panels = [
        ("total_s", "time (s)"),
        ("true_residual_rel", "true relative residual"),
        ("basis_mib", "Krylov basis (MiB)"),
    ]
    for ax, (col, xlabel) in zip(axes, panels):
        vals = [d.loc[lab, col] for lab in labels]
        colors = [style(lab)[0] for lab in labels]
        # A GPU variant and its Ginkgo counterpart share a hue by design. Bars
        # have no line style to carry the implementation, so it becomes texture
        # here -- otherwise the two bars of a pair would be indistinguishable
        # once the reader stops tracking the row labels.
        hatches = [None if SERIES.get(lab, ("gpu", ""))[0] == "gpu" else "///"
                   for lab in labels]
        bars = ax.barh(list(ypos), vals, color=colors, height=0.62,
                       edgecolor=SURFACE, linewidth=2, hatch=hatches, zorder=3)
        ax.set_xlabel(xlabel)
        ax.set_xlim(0, max(vals) * 1.28)
        if col == "true_residual_rel":
            ax.axvline(rel_tol, color=INK_2, linestyle=":", linewidth=1.4, zorder=4)
            # Anchored to the x-axis transform so it rides just above the axes
            # instead of being clipped against the (inverted) category range.
            ax.text(rel_tol, 1.01, f"requested {rel_tol:g}",
                    transform=ax.get_xaxis_transform(), fontsize=7.5,
                    color=INK_2, ha="center", va="bottom")
            ax.set_xlim(0, max(max(vals), rel_tol) * 1.45)
        ax.grid(True, axis="x")
        ax.grid(False, axis="y")
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.tick_params(axis="y", length=0)
        # A value on every bar is fine here: one bar per variant, and the
        # numbers are the comparison itself.
        for bar, v in zip(bars, vals):
            ax.annotate(f"{v:.3g}", xy=(bar.get_width(),
                                        bar.get_y() + bar.get_height() / 2),
                        xytext=(4, 0), textcoords="offset points",
                        ha="left", va="center", fontsize=7.5, color=INK_2)

    axes[0].set_yticks(list(ypos))
    axes[0].set_yticklabels(labels, fontsize=8.5, color=INK_2)
    axes[0].invert_yaxis()

    grid = int(d["grid"].iloc[0])
    fig.suptitle(f"Storage policy at {int(n):,} unknowns  ({grid}x{grid} grid, "
                 f"restart {int(d['restart'].iloc[0])})",
                 fontsize=12, fontweight="bold", x=0.005, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"  {path}")


def table(df):
    """The table view -- the required relief for the low-contrast slots, and the
    thing to read when a line chart is ambiguous."""
    print("\n  " + "-" * 86)
    print(f"  {'variant':<22}{'unknowns':>10}{'iters':>8}{'true resid':>13}"
          f"{'time (s)':>11}{'ms/iter':>10}{'basis MiB':>11}")
    print("  " + "-" * 86)
    for label in series_order(df):
        d = df[df["label"] == label].sort_values("unknowns")
        for _, r in d.iterrows():
            flag = "" if r["status"] == "converged" else "  *"
            print(f"  {label:<22}{int(r['unknowns']):>10}{int(r['iters']):>8}"
                  f"{r['true_residual_rel']:>13.3e}{r['total_s']:>11.4f}"
                  f"{r['ms_per_iter']:>10.3f}{r['basis_mib']:>11.1f}{flag}")
        print()
    if (df["status"] != "converged").any():
        print("  * did not reach the tolerance within max_iters\n")


def main():
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", default=here / "results.csv", type=Path)
    ap.add_argument("--outdir", default=here / "plots", type=Path)
    args = ap.parse_args()

    if not args.csv.exists():
        sys.exit(f"error: {args.csv} not found -- run collect.sh first")
    df = load(args.csv)
    args.outdir.mkdir(parents=True, exist_ok=True)

    print(f"plots from {args.csv}:")
    line_chart(df, "total_s",
               "Time to solve", "seconds  (best of the repetitions)",
               args.outdir / "time_vs_size.png",
               note="GPU includes host<->device transfers; Ginkgo = apply + setup")
    line_chart(df, "ms_per_iter",
               "Cost per iteration", "ms / iteration",
               args.outdir / "time_per_iter.png",
               note="divides out the differing iteration counts of the two solvers")
    line_chart(df, "true_residual_rel",
               "Accuracy reached", "||b - Ax|| / ||b||, recomputed in double",
               args.outdir / "residual_vs_size.png",
               note="recomputed on the host, independently of either solver")
    line_chart(df, "iters",
               "Iterations to converge", "Arnoldi steps", logy=False,
               path=args.outdir / "iters_vs_size.png",
               note="both classical Gram-Schmidt + reorthogonalization; they differ in when\nthe second pass is spent and in where they round")
    accessor_chart(df, args.outdir / "accessor_comparison.png")
    table(df)


if __name__ == "__main__":
    main()
