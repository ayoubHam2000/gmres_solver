#!/usr/bin/env python3
"""Turn the CSV written by collect.py into the two graphs and a table.

    python3 plot.py                       # reads results.csv, writes plots/
    python3 plot.py --csv other.csv --outdir /tmp/p

    plots/time_vs_size.png       problem size vs execution time, per basis precision
    plots/residual_vs_size.png   problem size vs achieved residual, per basis precision
    results.md                   the same numbers as markdown tables

The residual graph plots the fixed-iteration-budget run, not the solve that ran
to the tolerance -- see the module docstring of collect.py for why the latter
would measure the stopping rule rather than the basis. A CSV collected with
--budget 0 has no such column, and the graph then falls back to the residual at
convergence, saying so in its subtitle.

The same numbers are also printed as a table. That table is not decoration: two
of the four series sit below 3:1 contrast against the chart surface, and the
residual curves routinely land on top of one another, so the table is the thing
to read when the lines are ambiguous.
"""

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Palette. Two hues x two lightnesses, which is what makes four series legible
# under colour-vision deficiency: hue groups the wide pair (8/4 bytes) against
# the narrow one (3/2 bytes), and dark -> light tracks decreasing width inside
# each group. Slots are assigned in fixed order and never cycled; line style and
# marker carry the same distinction, so no series is told apart by hue alone.
#
# Validated against surface #fcfcfb, all pairs: worst CVD dE 20.4, worst
# normal-vision dE 19.9, both passes. Two slots fall below 3:1 contrast, which
# obliges the direct end labels and the printed table -- do not drop either.
# ---------------------------------------------------------------------------
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"

# basis precision -> (colour, linestyle, marker, bytes per element)
SERIES = {
    "f64": ("#1f5fb8", "-",  "o", 8),
    "f32": ("#57a2e0", "-",  "s", 4),
    "f20": ("#a34a12", "--", "D", 3),
    "f16": ("#f0993a", "--", "^", 2),
}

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
    for _, r in df[~ok].iterrows():
        print(f"  skipping basis={r['basis_prec']:<4} grid {r['grid']:>5}"
              f"  ({r['status']})", file=sys.stderr)
    df = df[ok].copy()
    if df.empty:
        sys.exit("error: no usable rows in the CSV")

    df["basis_mib"] = ((df["restart"] + 1) * df["unknowns"]
                       * df["basis_bytes"]) / (1 << 20)
    return df


def has_budget(df):
    """True when the CSV carries a usable fixed-budget run. A column of all-NaN
    is what an older CSV or --budget 0 leaves behind; pandas types it as float,
    so testing the values rather than the column name covers both."""
    return ("budget_residual_rel" in df
            and df["budget_residual_rel"].notna().any())


def series_order(df):
    """Fixed slot order, restricted to what is actually present."""
    present = set(df["basis_prec"])
    return [p for p in SERIES if p in present]


#: Two series closer than this everywhere are one line on screen, whatever the
#: last few digits say.
COINCIDENT_RTOL = 2e-3


def coincident(df, value, precisions):
    """Map precision -> (rank, size, group id) among series that plot on top of
    one another. Narrowing the basis often leaves the final residual essentially
    untouched, so those curves land on the same pixels; drawn naively, all but
    the last would be invisible and a reader would conclude the series were
    missing. The caller widens the ones underneath into a halo instead, which
    shows the agreement rather than hiding it."""
    curves = {}
    for p in precisions:
        d = df[df["basis_prec"] == p].sort_values("unknowns").dropna(subset=[value])
        curves[p] = (tuple(d["unknowns"]), d[value].to_numpy())

    groups = []  # [(x, y, [precisions])], first member is the representative
    for p in precisions:
        x, y = curves[p]
        for gx, gy, members in groups:
            if gx == x and len(gy) == len(y) and \
                    np.allclose(gy, y, rtol=COINCIDENT_RTOL, atol=0):
                members.append(p)
                break
        else:
            groups.append((x, y, [p]))

    out = {}
    for gid, (_, _, members) in enumerate(groups):
        for rank, p in enumerate(members):
            out[p] = (rank, len(members), gid)
    return out


def end_labels(ax, points):
    """Direct-label each line at its right end, nudged apart so they do not
    collide. `points` is [(text, x, y, colour)]; the axes must already be
    scaled, because the nudging happens in display space."""
    placed = []
    for text, x, y, color in sorted(points, key=lambda p: p[2]):
        yd = ax.transData.transform((x, y))[1]
        while any(abs(yd - p) < 11 for p in placed):
            yd += 11
        placed.append(yd)
        y_adj = ax.transData.inverted().transform((0, yd))[1]
        ax.annotate(text, xy=(x, y_adj), xytext=(6, 0),
                    textcoords="offset points", va="center", ha="left",
                    fontsize=8, color=color, clip_on=False)


def line_chart(df, value, title, ylabel, path, note=None, hline=None):
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    precisions = series_order(df)
    overlap = coincident(df, value, precisions)
    tips = []

    for p in precisions:
        d = df[df["basis_prec"] == p].sort_values("unknowns").dropna(subset=[value])
        if d.empty:
            continue
        color, ls, marker, nbytes = SERIES[p]
        # Members of a coincident group are drawn widest-first, so every colour
        # in the group stays visible as a ring around the one on top.
        rank, size, _ = overlap.get(p, (0, 1, -1))
        extra = size - 1 - rank
        ax.plot(d["unknowns"], d[value], color=color, linestyle=ls, marker=marker,
                linewidth=2 + 2.4 * extra, markersize=6 + 3.4 * extra,
                markeredgecolor=SURFACE, markeredgewidth=1.2,
                label=f"basis={p}  ({nbytes} B)", zorder=3 + rank)
        tips.append((f"basis={p}", d["unknowns"].iloc[-1], d[value].iloc[-1], color))

    if any(size > 1 for _, size, _ in overlap.values()):
        groups = {}
        for p, (rank, size, gid) in overlap.items():
            if size > 1:
                groups.setdefault(gid, []).append((rank, p))
        joined = ";  ".join(" = ".join(p for _, p in sorted(members))
                            for _, members in sorted(groups.items()))
        extra = f"indistinguishable, drawn as a halo:  {joined}"
        note = f"{note}\n{extra}" if note else extra

    if hline is not None:
        ax.axhline(hline, color=INK_2, linestyle=":", linewidth=1.3, zorder=2)
        ax.annotate(f"requested tolerance {hline:g}", xy=(0.01, hline),
                    xycoords=ax.get_yaxis_transform(), xytext=(0, 4),
                    textcoords="offset points", fontsize=7.5, color=INK_2,
                    ha="left", va="bottom")

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("problem size — unknowns  (grid$^2$)")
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
    # A narrow range spans one or two decade ticks, which leaves the axis
    # effectively unlabelled -- and a reader with only one labelled tick cannot
    # judge how big the spread between the series actually is. Label the minor
    # steps as well whenever that happens.
    lo, hi = ax.get_ylim()
    majors = [t for t in ax.yaxis.get_majorticklocs() if lo <= t <= hi]
    if len(majors) < 3:
        ax.yaxis.set_minor_formatter(
            ticker.LogFormatterSciNotation(minor_thresholds=(np.inf, np.inf)))
        ax.tick_params(axis="y", which="minor", labelsize=7.5)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    # Below the axes: on a log scale there is no interior corner that stays
    # clear of the data at every problem size.
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncols=4,
              fontsize=8.5, labelcolor=INK_2, columnspacing=1.6,
              handletextpad=0.6)

    # Direct labels are the relief for the sub-3:1 slots; leave room for them.
    ax.margins(x=0.02)
    fig.subplots_adjust(right=0.8)
    end_labels(ax, tips)

    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"  {path}")


def table(df):
    """The table view -- the required relief for the low-contrast slots, and the
    thing to read when the residual curves sit on top of each other."""
    budget = has_budget(df)
    head = (f"  {'basis':<8}{'unknowns':>10}{'iters':>8}{'time (s)':>11}"
            f"{'ms/iter':>10}{'basis MiB':>11}{'resid':>13}")
    if budget:
        head += f"{'resid @' + str(int(df['budget'].dropna().iloc[0])):>15}"
    print("\n  " + "-" * (len(head) - 2))
    print(head)
    print("  " + "-" * (len(head) - 2))
    for p in series_order(df):
        d = df[df["basis_prec"] == p].sort_values("unknowns")
        for _, r in d.iterrows():
            flag = "" if r["status"] == "converged" else "  *"
            ms = 1e3 * r["best_s"] / r["iters"] if r["iters"] else float("nan")
            line = (f"  {p:<8}{int(r['unknowns']):>10}{int(r['iters']):>8}"
                    f"{r['best_s']:>11.4f}{ms:>10.3f}{r['basis_mib']:>11.1f}"
                    f"{r['true_residual_rel']:>13.3e}")
            if budget:
                line += f"{r['budget_residual_rel']:>15.3e}"
            print(line + flag)
        print()
    if (df["status"] != "converged").any():
        print("  * did not reach the tolerance within max_iters\n")


def md_table(rows, align):
    """One GitHub-flavoured table. `rows[0]` is the header; `align` is one of
    'l'/'r' per column."""
    sep = {"l": ":---", "r": "---:"}
    out = ["| " + " | ".join(rows[0]) + " |",
           "| " + " | ".join(sep[a] for a in align) + " |"]
    out += ["| " + " | ".join(r) + " |" for r in rows[1:]]
    return "\n".join(out)


def markdown(df, path, source):
    """The same numbers as table(), as a file that renders in a browser or a
    pull request. Generated from the CSV on every plot run rather than written
    by hand, so it cannot drift from the data the graphs were drawn from."""
    budget = int(df["budget"].dropna().iloc[0]) if has_budget(df) else None
    sizes = sorted(df["unknowns"].unique())
    precisions = series_order(df)
    r0 = df.iloc[0]
    reps = int(r0["repeat"])

    def cell(p, n, col):
        d = df[(df["basis_prec"] == p) & (df["unknowns"] == n)]
        return None if d.empty else d.iloc[0][col]

    doc = [
        "# Results",
        "",
        f"Generated by `plot.py` from `{source.name}` — do not edit by hand.",
        "",
        f"GMRES({int(r0['restart'])}) on the 2-D convection-diffusion problem "
        f"(beta={r0['conv']:g}, sigma={r0['shift']:g}), "
        f"relative tolerance {float(r0['rel_tol']):g}, "
        f"cap {int(r0['max_iters'])} iterations, "
        f"best of {reps} timed repetition{'s' if reps != 1 else ''}.",
        "",
        "`MST`, `VST` and the arithmetic type are `double` in every row; only the "
        "Krylov basis storage varies.",
        "",
    ]

    # --- the full sweep, one row per (variant, size) -------------------------
    head = ["basis", "bytes", "grid", "unknowns", "iters", "time (s)",
            "ms/iter", "basis MiB", "residual"]
    align = ["l", "r", "r", "r", "r", "r", "r", "r", "r"]
    if budget:
        head.append(f"residual @{budget} it")
        align.append("r")

    rows = [head]
    for p in precisions:
        d = df[df["basis_prec"] == p].sort_values("unknowns")
        for _, r in d.iterrows():
            ms = 1e3 * r["best_s"] / r["iters"] if r["iters"] else float("nan")
            flag = "" if r["status"] == "converged" else " \\*"
            row = [f"`{p}`", f"{int(r['basis_bytes'])}", f"{int(r['grid'])}",
                   f"{int(r['unknowns']):,}", f"{int(r['iters'])}{flag}",
                   f"{r['best_s']:.4f}", f"{ms:.3f}", f"{r['basis_mib']:.1f}",
                   f"{r['true_residual_rel']:.3e}"]
            if budget:
                row.append(f"{r['budget_residual_rel']:.3e}")
            rows.append(row)

    doc += ["## Full sweep", "", md_table(rows, align), ""]
    if (df["status"] != "converged").any():
        doc += ["\\* did not reach the tolerance within `max_iters`.", ""]

    # --- the two graphs, as numbers -----------------------------------------
    # Same shape as the figures: problem size down, basis precision across.
    doc += ["## Execution time (s) — `time_vs_size.png`", ""]
    rows = [["unknowns"] + [f"`{p}`" for p in precisions]]
    for n in sizes:
        rows.append([f"{int(n):,}"] +
                    [f"{v:.4f}" if (v := cell(p, n, "best_s")) is not None
                     else "—" for p in precisions])
    doc += [md_table(rows, ["r"] * len(rows[0])), ""]

    col, title = (("budget_residual_rel", f"Residual after {budget} iterations")
                  if budget else ("true_residual_rel", "Residual at convergence"))
    doc += [f"## {title} — `residual_vs_size.png`", ""]
    if not budget:
        doc += ["Collected with `--budget 0`: every variant stops on the first "
                "restart under the tolerance, so this measures the stopping rule "
                "as much as the basis.", ""]
    rows = [["unknowns"] + [f"`{p}`" for p in precisions] + ["worst / best"]]
    for n in sizes:
        vals = [cell(p, n, col) for p in precisions]
        got = [v for v in vals if v is not None]
        spread = f"{max(got) / min(got):.2f}×" if len(got) > 1 and min(got) else "—"
        rows.append([f"{int(n):,}"] +
                    [f"{v:.3e}" if v is not None else "—" for v in vals] +
                    [spread])
    doc += [md_table(rows, ["r"] * len(rows[0])), ""]

    path.write_text("\n".join(doc))
    print(f"  {path}")


def main():
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", default=here / "results.csv", type=Path)
    ap.add_argument("--outdir", default=here / "plots", type=Path)
    ap.add_argument("--md", default=here / "results.md", type=Path,
                    help="markdown table of the same numbers")
    args = ap.parse_args()

    if not args.csv.exists():
        sys.exit(f"error: {args.csv} not found -- run collect.py first")
    df = load(args.csv)
    args.outdir.mkdir(parents=True, exist_ok=True)

    restart = int(df["restart"].iloc[0])
    print(f"plots from {args.csv}:")

    line_chart(df, "best_s",
               "Execution time vs problem size",
               "seconds  (best of the repetitions)",
               args.outdir / "time_vs_size.png",
               note=(f"GMRES({restart}) run to a relative residual of "
                     f"{float(df['rel_tol'].iloc[0]):g}; each time includes the "
                     "host↔device transfers"))

    if has_budget(df):
        budget = int(df["budget"].dropna().iloc[0])
        line_chart(df, "budget_residual_rel",
                   f"Residual after {budget} iterations vs problem size",
                   "$\\Vert b - Ax \\Vert \\;/\\; \\Vert b \\Vert$",
                   args.outdir / "residual_vs_size.png",
                   note=("a fixed iteration budget, so the curves show what the "
                         "basis costs rather than where the solver stopped;\n"
                         "recomputed on the host in double, independently of the "
                         "solver's own estimate"))
    else:
        # --budget 0: all that is left is the residual each variant stopped at,
        # which is bounded by the tolerance it was asked for.
        line_chart(df, "true_residual_rel",
                   "Residual at convergence vs problem size",
                   "$\\Vert b - Ax \\Vert \\;/\\; \\Vert b \\Vert$",
                   args.outdir / "residual_vs_size.png",
                   note=("collected with --budget 0: every variant stops on the "
                         "first restart under the tolerance,\nso this measures "
                         "the stopping rule as much as the basis"),
                   hline=float(df["rel_tol"].iloc[0]))

    markdown(df, args.md, args.csv)
    table(df)


if __name__ == "__main__":
    main()
