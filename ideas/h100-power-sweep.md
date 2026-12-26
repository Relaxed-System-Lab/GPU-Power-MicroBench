# What two H100 power sweeps tell us about kernel search

**Start with a simple operating policy and a fixed implementation.** On the four streaming workloads, requesting 600 MHz at 350 W retained at least 98.8% of default throughput in both sweeps. Across the two sweeps, the largest extra saving from searching all 28 settings was **0.9 percentage points** of default energy, using the rounded results and the report's 95% throughput constraint. A kernel generator has to show what changing the code adds to this inexpensive baseline.

The [background guide](./background-summary.md#when-lower-power-costs-more-energy) explains the arithmetic. The [research plan](./updated-idea-gemini-carbon.md#first-experiment) turns the observations into a test. The [20-row CSV](./h100-sweep.csv) contains the published summary values for both runs.

## What was measured

The *H100 PCIe GPU Power Micro-Benchmark Duplication Comparison Report* and *GPU Power Micro-Benchmark Code Audit & Duplication Key Findings* describe **the same two sweeps** of GPU-Power-MicroBench on 22 December 2026. Both used one H100 PCIe 80 GB, driver 570.195.03 and CUDA 12.8 on the same day. This note checks the supplied tables and derives comparisons from them. The benchmark source, raw traces and timed binaries were outside this review.

Each sweep varied 10 workloads across seven SM clock requests (automatic, 345, 600, 900, 1200, 1500 and 1755 MHz) and four power limits (200, 250, 310 and 350 W). Three passes in the same seeded order gave **840 timed windows per sweep**. Each had 2 s of warmup and about 5 s of timing. The report counts 840 valid windows and 42,840 telemetry samples per sweep. The 100 ms logging interval says how often the benchmark polled the device. Samples within a window share the same execution history. [Report pp. 1–2, findings §§1, 3]

Total timed energy fell 0.118% in the repeat, while the number of completed calls fell 1.13%. The calls span different amounts of work. Compare joules per call **within each workload**. Averaging total joules over this changing mix would obscure the result.

## Where lowering power helped

Each row compares one **requested SM clock in MHz / power limit in W** with automatic clocks at 350 W for the same case and run. Retention is throughput divided by reference throughput. Savings are 100 × (1 − candidate energy per call / reference energy per call). A negative saving means more energy. [Report p. 4, Tables 5A–5B and curves on pp. 8–12, findings §2]

| Workload | Request | Throughput retained, original → repeat | Energy saved, original → repeat |
|---|---|---:|---:|
| H1 · Copy | 600/350 | 98.8% → 98.9% | 29.7% → 29.4% |
| H2 · Scale | 600/350 | 99.1% → 99.1% | 29.5% → 29.7% |
| H3 · Fused triad | 600/350 | 99.7% → 99.8% | 30.4% → 30.1% |
| H4 · ReLU | 600/350 | 99.0% → 99.0% | 30.1% → 29.8% |
| G1 · 1-row projection | 1200/350 | 96.7% → 95.6% | 20.0% → 20.9% |
| G2 · 32-row projection | 1200/350 | 96.5% → 96.6% | 21.2% → 21.4% |
| G3 · 256-row projection | auto/250 | 66.9% → 66.0% | −7.7% → −8.2% |
| G4 · 2,048-row projection | auto/250 | 68.9% → 68.5% | −3.9% → −4.4% |
| G5 · 4,096 square GEMM | auto/250 | 68.2% → 68.1% | −6.6% → −5.0% |
| G6 · 8,192 square GEMM | auto/250 | 68.4% → 66.4% | −4.7% → −7.5% |

G1–G4 multiply matrices with the same 14,336 output columns and 4,096 reduction terms. Increasing the row count changes how much work can reuse the weights. The two interventions above also differ. H1–H4 and G1–G2 reduce the requested clock at the original cap. G3–G6 reduce the cap under automatic clock control. This comparison cannot isolate workload type from the choice of intervention.

**Why keep G3 separate?** The matched Nsight Compute profiles put it between the two extremes. The percentages below measure throughput relative to each subsystem's peak. They cannot be added or read as shares of board watts. The table uses the original kernel profiles, collected separately from the power sweeps. [Report p. 7, findings §4]

| Cases | DRAM throughput | SM throughput | What to test next |
|---|---:|---:|---|
| H1–H4 | 91.1–93.4% | 7.5–9.2% | Check how far the SM clock can fall before memory throughput drops. |
| G1–G2 | 86.1–86.7% | 16.2–16.4% | Both read about 112 MiB. Test clock sensitivity separately from streaming copies. |
| G3 | 81.6% | 62.7% | Vary row count around 256 to locate the transition for each implementation. |
| G4–G6 | 34.9–38.4% | 92.2–96.5% | Look for code changes that reduce traffic or cycles at a fixed cap. |

## How much did an exhaustive choice add?

The report's **best95** selects the lowest median energy per call among settings retaining at least 95% of that run's default throughput. Compare it with a simple rule suggested by these same results. Use 600/350 for H1–H4, 1200/350 for G1–G2 and **auto/350** for G3–G6. The 250 W test in the table above fails the throughput constraint on all four larger cases.

| Cases | Extra savings from best95 in the original | Extra savings in the repeat |
|---|---:|---:|
| H1, H2, H3, H4 | 0.1, 0.2, 0.1, 0.9 pp | 0.1, 0.2, 0.6, 0.2 pp |
| G1, G2 | 2.5, 0.0 pp | 1.0, 0.5 pp |
| G3, G4, G5, G6 | 2.0, 1.6, 1.5, 0.9 pp | 0.8, 1.1, 1.5, 1.8 pp |

Subtract the simple rule's savings from best95 savings in **percentage points** (pp) of default energy. For example, original H4 gives 31.0 − 30.1 = 0.9 pp. The simple rule uses zero savings for G3–G6. This is a retrospective comparison on a finite grid. It says little about the gains available from changing code, or what either policy will achieve in a new session. [Derived from report Tables 5A and 6A]

**A reference can change the verdict.** In the repeat, G1 at 1200/350 delivered 1.686 TFLOP/s. That is **95.6%** of its own default (1.764), **91.7%** of its fastest observed setting (1.839), and **91.4%** of the original default (1.844). The same result passes only the first 95% test. Choose the service requirement before tuning and always report the absolute rate. [Report pp. 4–6]

## What could mislead a search procedure?

**A different implementation can look like a power effect.** The startup tuner timed short batches outside CUDA Graphs. Across 28 settings, changing from tile 196 to 200 on G1 coincided with a median throughput change of −3.428%. On G6, changing from 24 to 23 coincided with −0.165%. Neither comparison randomizes tile choice. The two builds have different hashes, and even G2 and G3 changed the number of calls per graph. The report's `--match-log` replayed configurations for profiling only. A timed comparison needs its own check that the selected implementation ran. [Report pp. 1–3, 6–7, findings §3]

**A small median can hide a large error on a candidate.** Among 224 case–setting pairs with the same selected kernel (G2–G5 and H1–H4), median absolute cross-run differences were 0.043% in throughput and 0.320% in energy per call. Maxima reached 2.62% and 3.15%. These are differences between three-repeat medians on one board. Estimate uncertainty for each target from fresh, paired blocks before accepting a small gain. [Report p. 3]

**A requested clock is a poor control unless verified.** In the repeat, 123 of 240 fixed-clock settings missed the target by more than 15 MHz. At 350 W, G1 and H1–H4 reached 1,620 MHz on a 1,755 MHz request, while automatic control reached 1,755 MHz. Separately, 45 of 210 windows requesting 200 W averaged over 205 W. H3's repeat best95 request of 345/200 yielded a median window average of 215.3 W. A policy with a hard 200 W mean-power budget would reject that result. The observations do not establish a universal minimum clock or the controller's cause. [Report pp. 1, 5–6, findings §4]

**A different winning label need not imply useful adaptation.** Eight of ten best95 requests changed. G2 switched from 1200/350 to 1200/310, yet both achieved 1,200 MHz and about 261 W. By contrast, H4 at 1500/200 changed from 406 to 358 MHz across sweeps. For a policy test, freeze the first choice, replay it in a new session, check feasibility first and then compare its energy with the best feasible alternative on that session. Comparing two separately selected minima cannot answer that question. [Report p. 5]

## Checks on the source numbers

- Table 6A gives G3 at 32.30 → 32.74 mJ/call (**+1.36%**) and H4 at 237.8 → 240.7 (**+1.22%**) using the rounded values. The summaries' blanket claim of less than 1.2% is too strong. Use **about 1.4%** for the largest difference between displayed minima.
- The direction of the fixed tests repeated. The size of the penalty moved more than the summary suggests. Table 5A reports changes in savings of **+1.61 pp for G5** and **−2.88 pp for G6**. Subtracting its rounded columns gives +1.6 and −2.8 pp.
- The [CSV](./h100-sweep.csv) transcribes Tables 5A (`test_*`), 5B (`ref_*`, auto/350), 6A (`best95_*`) and 6B (`fastest_rate`) from `duplication_comparison_report.pdf`. Clock requests are MHz or `auto`. Rates use the row's unit. Percentages retain the report's rounding and separate per-metric medians. The companion `key_findings.md` provides the audit context. Neither file supplies trial-level observations for new confidence intervals.
