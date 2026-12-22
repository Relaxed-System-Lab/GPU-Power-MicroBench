"""Per-case and cross-case figures for analyze.py."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np


INK = "#152e43"
MUTED = "#4d6072"
LIGHT = "#e5edf2"
ACCENT = "#007c72"
PALETTE = ["#b75714", "#91509a", "#137e83", "#1d54ac"]


def clean(ax, axis="y"):
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=6, labelsize=9)
    ax.set_axisbelow(True)
    ax.grid(axis=axis, color=LIGHT, linewidth=0.9)


def overview(folder, chosen, names):
    """Show the energy–speed compromise using the same scales for all cases."""
    picks = chosen[chosen.policy == "best95"].set_index("case")
    if picks.empty:
        return
    minimum = chosen[chosen.policy == "minimum"].set_index("case").loc[picks.index]
    y = np.arange(len(picks))
    fig = plt.figure(figsize=(13.6, max(5.5, 3.45 + 0.53 * len(picks))))
    fig.text(0.04, 0.93, "H100 PCIe   /   Energy savings by workload", size=19, weight="bold")
    fig.text(0.04, 0.87, "Relative to automatic clocks at 350 W. Each point represents a setting selected from the measured medians.",
             color=MUTED, size=10.8)
    grid = fig.add_gridspec(1, 4, left=0.04, right=0.985, bottom=0.20, top=0.75,
                            width_ratios=[1.6, 0.87, 1.64, 1.62], wspace=0.11)
    labels, config, saved, retained = [fig.add_subplot(grid[0, i]) for i in range(4)]
    for ax, title in zip([labels, config, saved, retained],
                         ["Workload", "MHz / W at ≥95%", "Energy saved", "Throughput retained"]):
        ax.set_title(title, loc="left", pad=13, weight="bold", size=11)
        ax.set_ylim(len(picks)-0.5, -0.5)
        ax.set_yticks([])
        for i in y:
            ax.axhline(i+0.5, color=LIGHT, lw=0.8, clip_on=False)
    for ax in [labels, config]:
        ax.set_xlim(0, 1)
        ax.axis("off")
    for i, (case, pick) in enumerate(picks.iterrows()):
        labels.text(0, i, case, ha="left", va="center", fontsize=10, weight="bold")
        labels.text(0.16, i, names[case].replace("GEMM   ", ""), va="center", fontsize=9.5)
        config.text(0, i, f"{pick.clock_mhz} / {pick.power_limit_w}", va="center", color=ACCENT, weight="bold")
    for ax, metric, xmax in [(saved, "saved_pct", max(10, minimum.saved_pct.max())),
                             (retained, "retained_pct", max(100, minimum.retained_pct.max(), picks.retained_pct.max()))]:
        clean(ax, "x")
        if metric == "retained_pct":
            left = max(0, min(85, minimum[metric].min() - 10))
            ax.axvline(95, ls="--", lw=1, color=MUTED)
        else:
            left = min(0, picks[metric].min())
        span = xmax - left
        ax.set_xlim(left-0.04*span, xmax+0.35*span)
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.set_xticks([x for x in ax.get_xticks() if left-0.04*span <= x <= xmax+span*0.03])
        ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        ax.hlines(y, minimum[metric], picks[metric], color="#adbaca", zorder=2, lw=2)
        ax.scatter(minimum[metric], y, marker="D", color="#cf671d", s=48, label="Minimum energy, any throughput", zorder=3)
        ax.scatter(picks[metric], y, color=ACCENT, s=43, label="Minimum energy, ≥95% throughput", zorder=4)
        for i, val in enumerate(picks[metric]):
            ax.text(xmax+span*0.33, i, f"{val:.1f}%", fontsize=9, va="center", ha="right",
                    color=ACCENT, weight="bold")
    handles, legends = saved.get_legend_handles_labels()
    fig.legend(handles[::-1], legends[::-1], loc="lower left", bbox_to_anchor=(0.03, 0.055),
               ncol=2, frameon=False, fontsize=10)
    fig.text(0.04, 0.025, "GEMM dimensions are M × N × K. MHz indicates the requested SM clock. Power limits apply to the GPU board.",
             size=9, color=MUTED)
    fig.savefig(folder / "overview.png", dpi=165)
    plt.close(fig)


def line_panel(ax, rows, metric, title, caps, clocks):
    clean(ax)
    ax.set_title(title, loc="left", weight="bold", size=12, pad=10)
    fixed = [int(c) for c in clocks if c != "auto"]
    auto_x = max(fixed)+290
    ax.axvline(auto_x-145, color="#b6c8d3", ls="--", lw=1)
    for i, power in enumerate(caps):
        subset = rows[rows.power_limit_w == power].set_index("clock_mhz")
        line = subset[metric].reindex([str(f) for f in fixed])
        ax.plot(fixed, line, color=PALETTE[i], marker="o", lw=1.65, ms=4.5)
        if "auto" in subset.index:
            ax.scatter(auto_x + (i-1.5)*32, subset.loc["auto", metric], c=PALETTE[i], s=24)
    ax.set_xticks(fixed+[auto_x], [str(c) for c in fixed]+["Auto"])
    ax.set_xlabel("Requested SM clock (MHz)", size=9, color=MUTED, labelpad=8)
    ax.set_ylim(0, rows[metric].max()*1.12)


def heatmap(ax, rows, pick, caps, clocks):
    table = rows.pivot(index="clock_mhz", columns="power_limit_w", values="efficiency")
    table = table.reindex(index=clocks[::-1], columns=caps)
    ax.set_title("Efficiency   /   " + rows.efficiency_unit.iloc[0], loc="left", weight="bold", size=12, pad=10)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=6, labelsize=9)
    ax.set_xticks(range(len(caps)), [f"{n} W" for n in caps])
    ax.set_yticks(range(len(clocks)), [v.capitalize() for v in table.index])
    ax.set_ylabel("Requested SM clock (MHz)", size=9, color=MUTED)
    image = ax.imshow(table, aspect="auto", vmin=0, vmax=rows.efficiency.max(), cmap="YlGnBu")
    for (i,j), val in np.ndenumerate(table.to_numpy()):
        if np.isfinite(val):
            ax.text(j, i, f"{val:.3g}", color="white" if image.norm(val)>0.61 else INK,
                    ha="center", va="center", size=9.7)
        else:
            ax.text(j, i, "—", color=MUTED, ha="center", va="center", size=9)
    if pick is not None:
        x, y = caps.index(pick.power_limit_w), table.index.get_loc(pick.clock_mhz)
        ax.add_patch(plt.Rectangle((x-0.48, y-0.45), 0.96, 0.9, ec="#e79030", fc="none", lw=2.6))


def frontier(ax, rows, pick, caps):
    clean(ax, "both")
    ax.set_title("Energy and throughput", loc="left", weight="bold", size=12, pad=10)
    ax.set_xlabel("Board energy per call (mJ)", size=9, color=MUTED, labelpad=8)
    ax.set_ylabel(rows.throughput_unit.iloc[0], size=9, color=MUTED)
    edge = rows[rows.pareto].sort_values("j_per_call")
    ax.plot(edge.j_per_call*1000, edge.throughput, color=INK, lw=1.35, label="Pareto frontier")
    for i, cap in enumerate(caps):
        s = rows[rows.power_limit_w == cap]
        ax.scatter(s.j_per_call*1000, s.throughput, s=30, color=PALETTE[i], alpha=0.78, zorder=3)
    if pick is not None:
        base = rows[rows.baseline].iloc[0]
        ax.axhline(base.throughput*0.95, color=MUTED, lw=1, ls="--", label="95% threshold")
        ax.scatter(1000*base.j_per_call, base.throughput, marker="s", s=96, facecolors="none",
                   edgecolors=INK, linewidth=1.5, label="Reference", zorder=4)
        ax.scatter(1000*pick.j_per_call, pick.throughput, s=182, facecolors="none",
                   edgecolors="#e79030", linewidth=2, label="Selected", zorder=5)
    ax.margins(x=0.09, y=0.12)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.38), ncol=4, frameon=False,
              handlelength=1.5, columnspacing=1, fontsize=8.5)


def case_figure(folder, name, rows, chosen, caps, clocks):
    case = rows.case.iloc[0]
    precision = "BF16 GEMM, M × N × K" if case.startswith("G") else "FP32, 1 GiB per array"
    picks = chosen[(chosen.case == case) & (chosen.policy == "best95")]
    pick = None if picks.empty else picks.iloc[0]
    fig, ax = plt.subplots(2, 2, figsize=(13.6, 9.5))
    fig.subplots_adjust(left=0.083, right=0.97, top=0.79, bottom=0.155, hspace=0.55, wspace=0.24)
    fig.text(0.04, 0.94, f"{case}   /   {name}", weight="bold", size=19)
    fig.text(0.04, 0.9, f"H100 PCIe    •    {precision}    •    {len(rows)} settings    •    "
             f"{int(rows.repeats.sum())} trials    •    Medians across repeats", color=MUTED, size=10.5)
    if pick is not None:
        clock = "auto" if pick.clock_mhz == "auto" else f"{pick.clock_mhz} MHz"
        fig.text(0.04, 0.852, f"Lowest energy at ≥95% throughput    /    {clock}, {pick.power_limit_w} W    •    "
                 f"{pick.mean_sm_mhz:,.0f} MHz observed    •    {pick.saved_pct:.1f}% energy saved    •    "
                 f"{pick.retained_pct:.1f}% throughput retained", color=ACCENT, weight="bold", size=10.5)
    fig.legend([Line2D([], [], marker="o", color=PALETTE[i], ms=5) for i in range(len(caps))],
               [f"{w} W" for w in caps], loc="upper right", bbox_to_anchor=(0.979, 0.963),
               ncol=len(caps), frameon=False, handlelength=1.7, columnspacing=1.2, fontsize=10)
    line_panel(ax[0,0], rows, "throughput", "Throughput   /   " + rows.throughput_unit.iloc[0], caps, clocks)
    line_panel(ax[0,1], rows, "avg_power_w", "Average board power   /   W", caps, clocks)
    heatmap(ax[1,0], rows, pick, caps, clocks)
    frontier(ax[1,1], rows, pick, caps)
    note = "FLOPs count two operations per multiply-add." if case.startswith("G") else "GB counts logical bytes read and written."
    fig.text(0.04, 0.03, f"{note}  Darker cells show higher efficiency. The outline marks the selected setting when a reference is available.",
             color=MUTED, size=9)
    fig.savefig(folder / f"{case}.png", dpi=160)
    plt.close(fig)


def make_figures(folder, data, chosen, names, clocks, caps):
    folder.mkdir(exist_ok=True)
    with plt.rc_context({"font.family": "DejaVu Sans", "text.color": INK, "axes.titlecolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED}):
        overview(folder, chosen, names)
        for case, rows in data.groupby("case"):
            case_figure(folder, names[case], rows, chosen, caps, clocks)
