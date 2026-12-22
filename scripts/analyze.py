#!/usr/bin/env python3
"""Summarize valid measurements from one H100 sweep.

Run python3 scripts/analyze.py RESULTS_DIR. Requires pandas and NumPy.
Install matplotlib for the optional figures or use --no-plots.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


NAMES = {
    "G1": "GEMM   1 × 14,336 × 4,096", "G2": "GEMM   32 × 14,336 × 4,096",
    "G3": "GEMM   256 × 14,336 × 4,096", "G4": "GEMM   2,048 × 14,336 × 4,096",
    "G5": "GEMM   4,096 × 4,096 × 4,096", "G6": "GEMM   8,192 × 8,192 × 8,192",
    "H1": "Copy", "H2": "Scale", "H3": "Fused triad", "H4": "ReLU",
}
CLOCKS = ["345", "600", "900", "1200", "1500", "1755", "auto"]
CAPS = [200, 250, 310, 350]
KEY = ["case", "clock_mhz", "power_limit_w"]
METRICS = [
    "j_per_call", "throughput", "efficiency", "avg_power_w", "mean_sm_mhz",
    "mean_mem_mhz", "cap_fraction", "max_temp_c", "mean_util_pct",
]


def load_trials(path):
    raw = pd.read_csv(path, dtype={"clock_mhz": str})
    if raw.empty:
        raise ValueError("No completed trials")
    raw["clock_mhz"] = raw.clock_mhz.str.strip().str.lower()
    raw["case"] = raw.case.str.strip().str.upper()
    if raw.duplicated(KEY + ["repeat"]).any():
        raise ValueError("Duplicate repeats. Supply a single run with one valid trial per setting and repeat.")
    if not raw.case.isin(NAMES).all():
        raise ValueError("Unknown benchmark ID")
    if not (raw.clock_mhz.isin(CLOCKS) & raw.power_limit_w.isin(CAPS)).all():
        raise ValueError("Unexpected target clock or power cap for the proposed sweep")
    numeric = METRICS + ["elapsed_s", "energy_j", "calls", "min_sm_mhz", "max_sm_mhz"]
    if not np.isfinite(raw[numeric].to_numpy(float)).all():
        raise ValueError("Missing or non-finite measurement")
    if (raw[["elapsed_s", "energy_j", "calls"] + METRICS[:4]] <= 0).any().any():
        raise ValueError("Invalid duration, energy, work, or power")
    if not raw.cap_fraction.between(0, 1).all():
        raise ValueError("cap_fraction must be in [0, 1]")
    raw["power_limit_w"] = raw.power_limit_w.astype(int)
    return raw


def summarize(raw):
    """Compute each metric per trial first, then take medians across repeats."""
    agg = {
        "repeats": ("repeat", "size"),
        "sm_min_mhz": ("min_sm_mhz", "min"),
        "sm_max_mhz": ("max_sm_mhz", "max"),
        "peak_temp_c": ("max_temp_c", "max"),
    }
    for metric in METRICS:
        agg[metric] = (metric, "median")
        for stat in ("min", "max"):
            agg[f"{metric}_{stat}"] = (metric, stat)
    data = raw.groupby(KEY, as_index=False).agg(**agg)
    data = data.sort_values(KEY, key=lambda x: x.map(CLOCKS.index) if x.name == "clock_mhz" else x)
    is_gemm = data.case.str.startswith("G")
    data["throughput_unit"] = np.where(is_gemm, "TFLOP/s", "GB/s")
    data["efficiency_unit"] = np.where(is_gemm, "TFLOP/J", "GB/J")
    target = pd.to_numeric(data.clock_mhz, errors="coerce")
    data["sm_delta_mhz"] = data.mean_sm_mhz - target
    data["off_target"] = data.sm_delta_mhz.abs() > 15
    data["baseline"] = (data.clock_mhz == "auto") & (data.power_limit_w == 350)
    reference = data[data.baseline].set_index("case")
    base_perf = data.case.map(reference.throughput)
    base_energy = data.case.map(reference.j_per_call)
    data["retained_pct"] = 100 * data.throughput / base_perf
    data["saved_pct"] = 100 * (1 - data.j_per_call / base_energy)
    data["meets_95"] = data.throughput >= 0.95 * base_perf
    data["all_repeats_meet_95"] = data.throughput_min >= 0.95 * base_perf
    data["pareto"] = False
    selections = []
    for _, rows in data.groupby("case"):
        # A tie in both objectives does not dominate another setting.
        perf = rows.throughput.to_numpy()
        cost = rows.j_per_call.to_numpy()
        faster = perf[:, None] >= perf
        cheaper = cost[:, None] <= cost
        strict = (perf[:, None] > perf) | (cost[:, None] < cost)
        data.loc[rows.index, "pareto"] = ~(faster & cheaper & strict).any(axis=0)
        order = rows.sort_values(["j_per_call", "throughput", "baseline"], ascending=[True, False, False])
        ranked = {
            "baseline": rows[rows.baseline],
            "best95": order[order.meets_95],
            "minimum": order,
            "fastest": order.sort_values("throughput", ascending=False, kind="stable"),
        }
        for policy, candidates in ranked.items():
            if not candidates.empty:
                selections.append((policy, candidates.index[0]))
    chosen = data.loc[[i for _, i in selections]].copy()
    chosen.insert(1, "policy", [p for p, _ in selections])
    return data, chosen


def setting(row):
    return f"{row.clock_mhz} / {row.power_limit_w}"


def percent(n):
    return f"{n:.1f}%" if pd.notna(n) else "—"


def write_report(folder, raw, data, chosen, plots):
    complete = len(data) == len(NAMES) * len(CLOCKS) * len(CAPS) and data.repeats.eq(3).all()
    out = [
        "# H100 PCIe power and performance",
        "",
        f"Measured {len(raw):,} valid trials across {raw.case.nunique()} cases and "
        f"{len(data)} case–setting pairs. Timed windows totaled "
        f"{raw.elapsed_s.sum()/60:.1f} minutes and {raw.energy_j.sum()/3.6e6:.4f} kWh of GPU board energy.",
        "",
    ]
    if not complete:
        out += [
            "**Partial sweep.** Comparisons cover the available rows only. "
            "Cases without an automatic 350 W reference have no relative metrics. "
            "The planned sweep has 10 cases, 28 settings per case and three repeats per setting.",
            "",
        ]
    out += [
        "Each row reports medians over repeats for one setting. The reference for each case "
        "is automatic clocks at 350 W. The selection rule minimizes joules per call while "
        "retaining at least 95% of reference throughput. All comparisons use unrounded values.",
        "",
        "GEMM throughput is in TFLOP/s and efficiency in TFLOP/J. Streaming throughput is in "
        "logical GB/s and efficiency in GB/J, calculated from two GiB per call for copy, "
        "scale and ReLU and three GiB for triad. These are algorithmic byte counts. "
        "Direct measurements of DRAM traffic require separate profiling.",
        "",
    ]
    if plots and (chosen.policy == "best95").any():
        out += ["![Energy savings and throughput](figures/overview.png)", ""]
    if (folder / "findings.md").exists():
        out += [(folder / "findings.md").read_text(encoding="utf-8").rstrip(), ""]
    titles = {
        "best95": "Lowest energy with at least 95% of reference throughput",
        "baseline": "Reference settings",
        "minimum": "Lowest energy without a throughput constraint",
        "fastest": "Highest throughput",
    }
    for policy, title in titles.items():
        rows = chosen[chosen.policy == policy]
        if rows.empty:
            continue
        out += [
            f"## {title}", "",
            "| Case | MHz / W requested | SM MHz observed | W | mJ/call | Throughput | Efficiency | Retained | Energy saved |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for r in rows.itertuples():
            out.append(f"| {r.case} | {setting(r)} | {r.mean_sm_mhz:,.0f} | {r.avg_power_w:.1f} | "
                       f"{1000*r.j_per_call:.4g} | {r.throughput:.4g} | {r.efficiency:.4g} | "
                       f"{percent(r.retained_pct)} | {percent(r.saved_pct)} |")
        out.append("")
    out += [
        "## Repeat variability at the selected settings", "",
        "Ranges span the measured trials. The 95% rule applies to the median. "
        "The last column checks every repeat against the same reference median. "
        "Small differences within the observed ranges may reflect measurement variability.",
        "",
        "| Case | Trials | mJ/call range | Throughput range | Power cap active | Every trial ≥95% |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for r in chosen[chosen.policy == "best95"].itertuples():
        out.append(f"| {r.case} | {r.repeats} | {1000*r.j_per_call_min:.4g}–{1000*r.j_per_call_max:.4g} | "
                   f"{r.throughput_min:.4g}–{r.throughput_max:.4g} | {percent(100*r.cap_fraction)} | "
                   f"{'Yes' if r.all_repeats_meet_95 else 'No'} |")
    out += [
        "", "## Clock behavior and data", "",
        f"Across timed windows, mean HBM clocks ranged from {raw.mean_mem_mhz.min():,.1f} "
        f"to {raw.mean_mem_mhz.max():,.1f} MHz. Peak GPU temperature reached {raw.max_temp_c.max():.0f} °C. "
        f"In {data.off_target.sum()} of {data.clock_mhz.ne('auto').sum()} fixed-clock settings the "
        "median observed SM clock differed from the requested clock by more than 15 MHz. "
        "The power cap activity column gives the median fraction of telemetry samples with the software power cap active.",
        "",
        "The [full table](summary.csv) reports medians and ranges. "
        "[Selected settings](selections.csv) includes all four policies. "
        "Each entry on the [Pareto frontier](pareto.csv) has no other measured setting for its case "
        "with lower or equal energy and higher or equal throughput and a strict gain in at least one of the two. "
        "[Raw trials](measurements.csv) are available for reanalysis.",
        "", "## Cases", "",
        "GEMM dimensions follow M × N × K. Streaming kernels use 1 GiB per FP32 array.", "",
    ]
    for case in sorted(data.case.unique()):
        label = f"{case} • {NAMES[case]}"
        out.append(f"- [{label}](figures/{case}.png)" if plots else f"- {label}")
    (folder / "report.md").write_text("\n".join(out) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--no-plots", action="store_true", help="Generate only CSVs and Markdown")
    args = parser.parse_args()
    folder = args.results
    raw = load_trials(folder / "measurements.csv")
    data, chosen = summarize(raw)
    data.to_csv(folder / "summary.csv", index=False)
    chosen.to_csv(folder / "selections.csv", index=False)
    data[data.pareto].sort_values(["case", "j_per_call"]).to_csv(folder / "pareto.csv", index=False)
    if not args.no_plots:
        from benchmark_plots import make_figures
        make_figures(folder / "figures", data, chosen, NAMES, CLOCKS, CAPS)
    write_report(folder, raw, data, chosen, not args.no_plots)
    print(f"{len(raw)} trials, {len(data)} case–setting pairs. See {folder / 'report.md'}")


if __name__ == "__main__":
    main()
