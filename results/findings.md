## Which settings are useful?

A single 600 MHz clock target with a 350 W ceiling worked well across all four streaming kernels. They drew 206–215 W and kept 98.8–99.7% of their reference throughput. Energy fell 29.5–30.4% per pass. The device reached 600 MHz on all four workloads. The 350 W ceiling isolated the effect of changing the core clock.

| Workload | Requested setting | Reference throughput | Throughput at setting | Retained | Energy saved per call |
|---|---|---:|---:|---:|---:|
| G1 · One row | 1,200 MHz / 350 W | 1.844 TFLOP/s | 1.784 TFLOP/s | 96.7% | 20.0% |
| G2 · 32 rows | 1,200 MHz / 350 W | 57.17 TFLOP/s | 55.18 TFLOP/s | 96.5% | 21.2% |
| H1 · Copy | 600 MHz / 350 W | 1,852 GB/s | 1,831 GB/s | 98.8% | 29.7% |
| H2 · Scale | 600 MHz / 350 W | 1,851 GB/s | 1,834 GB/s | 99.1% | 29.5% |
| H3 · Triad | 600 MHz / 350 W | 1,898 GB/s | 1,894 GB/s | 99.7% | 30.4% |
| H4 · ReLU | 600 MHz / 350 W | 1,852 GB/s | 1,833 GB/s | 99.0% | 30.1% |

For G3–G6, keep automatic clocks at 350 W unless a repeated workload warrants further tuning. The best tested changes saved just 0.9–2.0%. With automatic clocks and a 250 W ceiling, those products retained only 66.9–68.9% of reference throughput and consumed 3.9–7.7% more energy per product. The longer runtime outweighed the lower power draw.

**Clock targets can be misleading.** The selected ReLU point requested 1,500 MHz at 200 W. The median of the three observed mean clocks was 406 MHz. At least two of the three trials showed the software power-cap flag in every sample. For the large square product G6, 1,755 MHz at 350 W produced an observed 902 MHz. Always read the measured frequency with each target.

**A 200 W request did not guarantee 200 W measured power.** All telemetry samples reported the configured enforced limit. In 65 of 210 windows at 200 W, average board power exceeded 205 W. The largest was 221.7 W on H3, with the core already at 345 MHz. Power figures here come from measured energy and elapsed time.

## Scope and quality checks

The [audit](audit.json) reconciled 42,840 telemetry samples with 840 retained trials and zero discarded trials. The run took 100.3 minutes including warm-up, clock changes and setup. The 0.2863 kWh above covers only the measured windows. The median absolute difference between sampled average watts and the energy-derived estimate was 0.27%. Both readings come from the same board. The original 1,600 MHz target (1,605 MHz observed) and 350 W limit were [restored at exit](after.json).

All six GEMMs passed sampled numerical checks and all four streaming kernels passed full output comparisons. The [validation log](validation.log) records the algorithms and graph sizes. HBM stayed at 1,593 MHz in every sample. The separate Nsight Compute pass was left unrun when the instance was needed elsewhere. The streaming results quantify useful bytes per second. Physical HBM bytes, cache hits and saturation remain unverified. These results apply to this board and these kernels. The choices use the same three repeats used for comparison, so small rankings can change on a new run.
