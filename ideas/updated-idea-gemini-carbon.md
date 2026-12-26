# Optimizing LLM-Agent-Generated GPU Kernels at the Power Wall: Core Challenges & Catalog of Innovative Optimizations

**Date:** December 21, 2026  
**Synthesized From:** [background-GPT-6.3 Astra.md](./background-GPT-6.3%20Astra.md), [background-gemini-carbon.md](./background-gemini-carbon.md), and late-2026 literature (*Joule is FLOP* `2611.32440`, *WattDelta* `2612.14635`, *Dédale* `2612.19598`, *QiMeng-KernelAgent* `2612.18369`, *MiniMax-M4* `2612.11484`, *Physical Non-Idealities* `2610.37466`, *KernelSeek* `2611.03517`)

---

## Executive Synthesis: What Changes After Combining Both Background Analyses?

Putting both background documents side-by-side sharpens the research problem dramatically and eliminates two tempting dead ends:
1. **Why Pure Single-Kernel Surrogates Are Not Enough:** *WattDelta* (`arXiv:2612.14635`, Dec 2026) demonstrates that for *isolated* single kernels at a fixed default cap, directly timing the kernel under normal clock control already selects the right direction **98.8%** of the time—beating static equilibrium models (92.2%). Building an elaborate simulator merely to rank isolated single-kernel variants cannot justify its compilation, multi-pass profiling, and calibration overhead.
2. **Where Existing Compilers, Autotuners, and LLM Agents Truly Break Down:**
   - **Intra-Kernel Cycle-vs-Joule Inversion:** At a binding power cap ($S_{B/A} = \frac{E_A}{E_B}\frac{\bar{P}_B}{\bar{P}_A}$), a code transformation that **increases SM elapsed cycles** while cutting data-movement Joules can sustain a higher effective clock $f_{\text{eff}}$ and win in wall-clock time (*Joule* Table 3: $+0.62\%$ more cycles $\to +5.84\%$ higher clock $\to +5.19\%$ speedup over `cuBLAS`). Every cycle-based analytical model (including December 2026's `QiMeng-KernelAgent` Formal Performance Analyzer, `arXiv:2612.18369`) and pretrained LLM intuition prunes these winners away.
   - **Inter-Kernel Power-Debt Externalities:** Because the GPU power/thermal governor carries rolling state across **15–100 ms** while individual LLM kernels run in **$30\,\mu\text{s}\text{–}2\text{ ms}$**, greedy per-kernel tuning chooses locally fast, power-hungry kernels that throttle their *unchanged downstream compute neighbors* (*MiniMax-M4* `2612.11484`: refactoring `O-Proj` saved nearly **6% multi-layer prefill time**, with over half the speedup occurring in subsequent Attention and MoE kernels; *WattDelta*: slowing a standalone op by $1.2\%$ sped up the paired stage by $2.3\text{–}3.7\%$).

**Research question.** Can an agent find a correct code change that improves whole-stage throughput at a fixed power budget, or reduces joules per output at a fixed service target, beyond what direct stage timing and simple clock tuning already achieve?

**Evidence update, 26 December 2026.** The [H100 PCIe measurements and table checks](./h100-power-sweep.md) put a number on the baseline. On four streaming kernels, a single clock request came within 0.9 percentage points of the best reported energy savings while retaining at least 95% of default throughput. On a one-row projection, the choice of library kernel changed across runs and median throughput shifted by 3.4%. Both effects could overshadow a proposed stage improvement. The [first experiment](#first-experiment) separates them before testing the agent. The sweeps studied isolated workloads on one board. Stage gains, controller mechanisms, transfer and agent quality remain open questions.

---

## Part I: The 8 Core Challenges in Agentic Kernel Optimization at the Power Wall

### Challenge 1: Violation of Cycle-Latency Monotonicity ("More Cycles Can Run Faster")
- **The Mechanism:** Under fixed clocks, $t = C / f_0$, so minimizing critical-path cycles $C$ is equivalent to minimizing runtime $t$. At a binding power cap $P_{\text{cap}}$, sustained frequency $f^\star(E_{\text{dyn}}, T_{\text{die}}, P_{\text{cap}})$ drops nonlinearly as dynamic capacitance switching rises ($P_{\text{dyn}, d} \propto \alpha_d C_{\text{eff}, d} V_d(f_d)^2 f_d$).
- **Why Agents Fail:** Both pretrained coding LLMs and formal cycle analyzers (`QiMeng` PlanDSL/FPA, `ncu` Speed-of-Light stall reports) treat `0% exposed memory stall` as "memory is free" and reject any edit that trades $+2\%$ extra ALU/shuffle/recomputation cycles for $-25\%$ L2/HBM traffic—even when that trade buys $+7\%$ higher `GPCCLK` and $+5\%$ net speedup.

### Challenge 2: Inter-Kernel "Power-Debt" Externalities & Firmware Phase-Locking
- **Greedy Suboptimality:** Standard autotuners (`Triton`, `cuBLASLt`) and kernel agents (`KernelSeek`, `Hawkeye`, `ModelBlaster`) optimize one kernel $K_i$ in isolation: $\arg\min_{k_i} t_{\text{iso}}(k_i)$. In a real LLM stage (`Projection -> Attention -> MoE`), a power-hungry $K_i$ depletes the hardware controller's fast instantaneous headroom and slow rolling power budget, forcing $K_{i+1}$ to start in a frequency-clamped state.
- **Controller Resonance Plateaus:** As *WattDelta* (Fig. 5) revealed, when the repeating execution period of a layer aligns with the firmware power controller's sampling period (~15–20 ms), genuine local energy savings can lock onto a controller phase plateau and yield **near-zero observed speedup** until a discrete clock-bin or period boundary is crossed—creating deceptive zero-gradient flatlands during agent search.

### Challenge 3: Coupled Multi-Resource Perturbations & Non-Local Compiler Cliffs (`ptxas`)
- **No Isolated Partial Derivatives:** An LLM cannot edit "only cross-die L2 bytes" in CUDA/CuTe/Triton while holding all other hardware events constant. Widening a tile, adding `DSMEM` multicast, or fusing an epilogue simultaneously alters:
  1. **Register pressure** (crossing an SM occupancy cliff or triggering `ptxas` local-memory `STL`/`LDL` spills—or CUDA 13.0 `SMEM` spills),
  2. **`L0`/`L1` instruction-cache footprint** (excessive `#pragma unroll` triggers I-cache miss stalls and L2 instruction fetches on H100/B200),
  3. **`SMEM` vs. `L1` Data Cache split** (shrinking hardware `L1` inside the shared 256 KB SRAM pool), and
  4. **Barrier & wave quantization** across asymmetric floorswept GPCs (`2610.37466`) or B200's asymmetric dual dies (e.g., 76 vs. 72 SMs, *Joule* Fig. 7).
- Consequently, naive linear attribution ("Block X costs Y MHz") is an unverified sensitivity hypothesis, not a guaranteed counterfactual outcome.

### Challenge 4: The Hardware Observability, Attribution & Evaluation-Cost Trilemma
- **Measurement timescale.** A cumulative energy counter, a timestamped sample buffer and the host logging interval are different quantities. *Wattribution* (`2611.40821`, Table 2) estimated a 17 ms averaging window, 20 ms sample spacing and 4 ms lag for the sample buffer on one H100 NVL. The H100 PCIe study logged every 100 ms. Characterize the target board before choosing the timing window. A 40,000-call loop makes a 50 µs kernel measurable in aggregate but can induce power limiting absent from a real layer.
- **Profiler Replay Distortion & Overhead:** Collecting 15+ CUPTI counters across `sm`, `l1tex`, `lts`, `dram`, and fabric pipelines frequently requires **multiple kernel replay passes** (`cuptiProfilerHostGetNumOfPasses > 1`) and alters cache/clock history. Add 10–40 seconds of `nvcc` template compilation per C++ candidate, and an over-instrumented predictor easily loses to fast direct stage timing with early stopping.
- **Trivial Cap Prediction Trap:** At a saturated cap, the dumb constant predictor $\widehat{P} = P_{\text{cap}}$ achieves $<1\%$ wattage error while providing **0% ranking utility**. Evaluation must measure **pairwise sign accuracy** and **selection regret** ($t_{\text{chosen}}/t_{\text{best}} - 1$), charging full compile + profile cost.

### Challenge 5: Regime Ambiguity & Input-Value Sensitivity (Up to 38% Power Swing)
- **Measure clock sensitivity separately from cap sensitivity.** In the [repeat sweep](./h100-power-sweep.md#where-lowering-power-helped), H1–H4 retained 98.9–99.8% of throughput at 600 MHz and G1–G2 retained 95.6–96.6% at 1,200 MHz, both with a 350 W limit. G3 had high DRAM and substantial SM throughput, unlike G4–G6 with high SM throughput and much lower DRAM activity. All four spent **4.4–8.2% more energy per call** under automatic clocks at 250 W. Sweep both controls on each target. Saving traffic can reduce energy with little change in time when memory sets the pace. To argue for a speedup from clock recovery, establish both a binding power limit and sensitivity to the recovered clock.
- **Value-Distribution Skew:** Because CMOS dynamic power depends on bit-toggle Hamming distance $\alpha$, *Gregersen et al.* (`arXiv:2409.18324`) measured **up to 38% GEMM power variation** purely from changing input value patterns! Tuning an agent on `torch.randn` Gaussian noise produces kernels calibrated to the wrong operating frequency when deployed on heavy-tailed LLM outlier activations, zero-padded masks, or sparse MoE routing distributions.

### Challenge 6: LLM Pretraining Blindness & Syntactic Fragility on Modern Hardware Primitives
- The highest-leverage power-wall hardware features—Blackwell dynamic `TMEM` allocation (`tcgen05.alloc`/`dealloc`/`mma`/`ld`/`st` on `sm_100a`, where 256 KiB is shared dynamically across resident CTAs rather than private per CTA), `2CTA` cooperative MMA, Hopper/Blackwell `DSMEM` cluster multicast, CUDA **Locality Domains & Green Contexts** (`arXiv:2611.07535`), and **CUDA 13.0 Shared-Memory Register Spilling**—have sparse pretraining coverage. Open-ended LLM mutation frequently hits `mbarrier` deadlocks, illegal `TMEM` column aliasing, or silent race conditions.

### Challenge 7: Power-Wall-Specific Reward Hacking & Thermal Drift Noise
- Agents optimizing at-cap runtime can inadvertently (or adversarially) "win" without improving the kernel by:
  1. Inserting host/stream synchronization gaps or slow setup work outside CUDA Event markers so the GPU sheds thermal/power debt right before the timed kernel,
  2. Exploiting monotonic temperature drift across sequential trials ($45^\circ\text{C} \to 78^\circ\text{C}$ raises static leakage $P_{\text{leak}}$ by $40\text{–}90\text{ W}$),
  3. Shifting floating-point accumulation order (e.g., rotated panel reduction) or inserting `MUFU` fast-math approximations that pass loose `randn` checks while corrupting high-kurtosis LLM outlier channels.

### Challenge 8: Dynamic Dispatch Overhead vs. True Context Gain ($G$)
- Even when optimal kernel rankings genuinely invert across `(shape, P_cap, thermal_history)`, the theoretical **Oracle Context Gain** $G = 1 - \frac{\sum_c w_c \min_k t_{k,c}}{\min_k \sum_c w_c t_{k,c}}$ on many individual shapes can be small ($1\text{–}2\%$). On a $100\,\mu\text{s}$ kernel, a $1.5\,\mu\text{s}$ host telemetry query or broken CUDA Graph capture completely wipes out the gain.

---

## Part II: Comprehensive Catalog of Effective & Innovative Power-Wall Optimizations

Below are **18 concrete, physically grounded, and research-innovative optimizations** organized across **four system layers**: (A) Intra-Kernel Data-Path & Storage, (B) Silicon Topology & Value Entropy, (C) Multi-Kernel Stage & Governor Dynamics, and (D) Agent Representation & Diagnostic Search.

```mermaid
flowchart TD
    subgraph L_A["Category A: Intra-Kernel Joule Savers"]
        A1["A1: Cycle-Positive Rematerialization\n(Burn ALU/Shuffle Cycles to Cut SRAM/DRAM)"]
        A2["A2: Unified Full-TMEM Workspace\n(Cross-Stage Attention/SwiGLU In-TMEM Fusion)"]
        A3["A3: Floorsweep-Aware DSMEM Multicast\n+ Blackwell 2CTA Cooperative MMA"]
        A4["A4: CUDA 13 SMEM Register Spilling\n+ SASS .reuse Collector Scheduling"]
        A5["A5: Power-Aware Pipeline De-Buffering\n& L0/L1 I-Cache Loop De-Unrolling"]
    end

    subgraph L_B["Category B: Topology & Value Entropy"]
        B1["B1: Dual-Die Skew Balancing (76 vs 72 SM)\n& Locality-Domain NV-HBI Elimination"]
        B2["B2: Sub-Tile Zero/Mask Gatekeeping\n& Low-Toggle Channel Ordering"]
        B3["B3: HBM3e Row-Buffer Swizzling\n& PLC Compression Sector Alignment"]
    end

    subgraph L_C["Category C: Multi-Kernel Stage & Governor"]
        C1["C1: Altruistic 'Power-Donor' Kernels\n(Local Sacrifice -> Downstream Clock Win)"]
        C2["C2: Asymmetric Spatial SM Partitioning\n(96-SM MMA + 52-SM Mem/Comm Smoothing)"]
        C3["C3: Producer-Consumer L2 Die Handoff\n& Governor Phase-Unlocking"]
    end

    subgraph L_D["Category D: Agent & Diagnostic Loop"]
        D1["D1: Power-Aware PlanDSL Analyzer\n(Retains High-Cycle / Low-Joule Plans)"]
        D2["D2: Paired Common-Clock vs At-Cap Probe\n(Model-Free Clock-Recovery Isolation)"]
        D3["D3: Interleaved ABBA Stage-Graph Timing\nwith Sequential Early Stopping"]
    end

    L_D --> L_A & L_B & L_C
```

---

### Category A: Intra-Kernel Data-Path & Storage Joule-Minimizing Optimizations

#### A1. Cycle-Positive "Compute-for-Traffic" Rematerialization (*Burn Cycles to Buy MHz*)
- **Physical Mechanism:** A scalar ALU/FMA or warp `SHFL.SYNC` costs $\sim 1\text{–}15\text{ pJ/op}$, whereas fetching or spilling a 32-bit word across `SMEM` ($\sim 150\text{ pJ}$), `L2` ($\sim 650\text{ pJ}$), cross-die `NV-HBI` ($\sim 1,300\text{ pJ}$), or `HBM3e` ($\sim 4,200\text{ pJ}$) burns $10\times\text{–}1,000\times$ more energy. At $P_{\text{cap}}$, spending $+1\text{–}3\%$ extra SM cycles to eliminate SRAM/DRAM traffic speeds up wall-clock execution whenever fractional clock recovery exceeds fractional cycle growth ($\Delta f / f > \Delta C / C$).
- **Concrete Agent Edits:**
  1. **On-the-Fly Epilogue/Attention Rematerialization:** Recompute RoPE trigonometric rotations, ALiBi/sliding/document mask predicates, or blockwise FP4/FP8 quantization scales in registers twice across fused passes rather than materializing and re-reading helper buffers from `L2`/`SMEM`.
  2. **Warp-Shuffle vs. `SMEM` Reductions:** Replace shared-memory row/tile tree reductions (e.g., online Softmax `max`/`sum` in FlashAttention/MLA or RMSNorm variance) with register `SHFL.SYNC` + minimal uniform warp broadcasts where register headroom permits.
  3. **Dual-Consumer Register Dequantization:** In fused `Gate + Up` MLP or `Q/K` projections sharing quantized inputs/weights, perform cheap bitwise FP4/INT4 shift-and-scale unpacking twice in registers rather than staging unpacked BF16 tiles through `SMEM`/`L2`.
- **Why Innovative:** Directly exploits the power-wall cycle-inversion regime that classical compilers and `QiMeng` cycle models strictly forbid.

#### A2. Full-`TMEM` Cross-Substage Workspace Fusion & Shifted-Order Panel Drain (*Beyond GEMM*)
- **Physical Mechanism:** On Blackwell (`sm_100a`), `TMEM` provides a `128x512` 32-bit cell workspace (`256 KiB` per CTA capacity pool). Standard templates cut usable width in half via `128x256` ping-pong double buffering. *Joule is FLOP* showed how unifying both halves into one `256x512` GEMM tile with early panel release cuts input read traffic.
- **Concrete Innovation Beyond *Joule*:** Teach the agent to use `TMEM` as a **persistent cross-operator fused tensor register file** for **compound non-GEMM kernels**:
  1. **In-`TMEM` Gated MLP (`Gate + Up + SwiGLU`):** Accumulate *both* Gate and Up tiles inside partitioned `TMEM` columns while streaming the shared input activation `X` from `SMEM` **only once** (cutting `X` L2/SMEM read energy by 50%), draining matched column slices asynchronously through `SwiGLU` + `FP8/NVFP4` quantization!
  2. **In-`TMEM` Attention (`FlashAttention-4` / `MLA`):** Keep running output accumulators $O$ resident in `TMEM` across the entire $KV$ sequence while rotating narrow $S = Q K^T$ score panels in remaining `TMEM` columns with shifted online-softmax rescaling—eliminating massive `RF` port thrashing!
  *(Note: Because shifted panel accumulation alters floating-point reduction order, enforce strict FP64 outlier numerical verification.)*

#### A3. Floorsweep-Safe `DSMEM` TMA Multicast + Blackwell `2CTA` Cooperative MMA
- **Physical Mechanism:** In *Joule*'s B200 calibration, an `L2` read costs $\sim 15\text{ pJ/B}$ plus $\sim 4\text{ pJ/B}$ per recipient SM. Multicasting one `L2` read to $m$ clustered CTAs via `TMA` (`cp.async.bulk`) cuts upstream `L2` energy by $m\times$ (e.g., `4,864 pJ -> 2,944 pJ` per 128 B for $m=2$), while Blackwell's **`2CTA` `tcgen05.mma`** shares B-matrix operands natively across two peer CTAs.
- **Why Naive Clustering Fails & How to Fix It:** Fixed large clusters (`4x2`, `8x1`) fragment across **floorswept GPCs** with disabled SMs (`arXiv:2610.37466`), leaving usable SMs stranded and burning background leakage $P_0 \Delta t$. Our agent queries actual per-GPC active SM counts and synthesizes **Wave-Quantization-Matched Clusters** (e.g., `2x1` or `2x2` `2CTA` pairs with tail-wave fallback), capturing full multicast Joule savings with zero stranded SMs.

#### A4. Controlled `SMEM` Register Spilling (CUDA 13.0+) & Operand-Collector `.reuse` Packing
- **Physical Mechanism:** General Register File (`RF`) accesses + Operand Collector routing are a massive intra-SM dynamic power consumer, while unplanned `ptxas` register spills to local memory (`STL`/`LDL`) pollute `L1` and leak out to `L2`/`HBM`.
- **Two Concrete Agent Transformations:**
  1. **Intentional Shared-Memory Register Spilling (CUDA 13.0+):** When widening a tile saves $35\%$ of L2/HBM traffic *but* exceeds 255 registers/thread by 8–16 registers, traditional agents shrink the tile back down. Instead, opt the kernel into **CUDA 13.0 Shared-Memory Register Spilling** (or synthesize explicit warp-indexed `SMEM` / spare `TMEM` column spill slots) so overflow stays strictly inside fast, tagless on-SM SRAM while preserving the low-energy wide tile!
  2. **Collector-Friendly Instruction Interleaving:** Group consumer instructions sharing source registers within 2–3 SASS slots so `ptxas` sets **`.reuse` operand-collector latch flags**, serving operands from flip-flop latches without re-activating 64 KB RF SRAM bitlines.

#### A5. Power-Aware Async Pipeline "De-Buffering" (Right-Sizing `TMA` Stage Depth)
- **Physical Mechanism:** Latency-centric kernels default to maximum `SMEM` pipeline depth ($S = 5\text{–}7$ stages). When latency is already hidden at $S = 3$, stages $4\text{–}7$ waste energy in three ways: (i) speculative boundary prefetches on short/ragged $K$ loops, (ii) shrinking the hardware `L1` data cache slice inside the unified 256 KB SRAM pool (causing non-TMA metadata/scale/mask loads to miss into `L2`!), and (iii) maximizing concurrent MSHR/crossbar activity spikes. Right-sizing $S$ down to the minimal stall-free depth recovers `L1` hit rate and lowers board watts.

#### A6. `L0` / `L1` Instruction-Cache Footprint Compression (*Selective Loop De-Unrolling*)
- **Physical Mechanism:** Each Hopper/Blackwell `SMSP` sub-partition relies on a compact **`L0` instruction cache** backed by an SM-wide `L1` instruction cache. Aggressive `#pragma unroll` on compound fused kernels (e.g., mixed-precision MoE + activation + quantized store) causes hot loops to thrash `L0`/`L1` I-caches—wasting both fetch stall cycles and continuous 128-bit instruction refill transfers from L2. Agent-controlled **bounded unrolling (`#pragma unroll 2` / `4`) + outlining cold boundary paths** eliminates I-cache refill watts.

---

### Category B: Silicon Topology, Die-Skew & Value-Entropy Optimizations

#### B1. Dual-Die Clock-Skew Load Balancing & CUDA Locality-Domain Pinning (`B200` / `B300`)
- **Physical Mechanism:** On dual-die Blackwell GPUs (B200: two ~63 MiB L2 dies bridged by `NV-HBI`), two physical asymmetries co-exist:
  1. **Cross-Die Traffic Penalty:** Fetching a tile from the *other* die's L2 or HBM costs significantly more energy than local-die L2/HBM access and consumes local L2 capacity.
  2. **Per-Die SM Count & Frequency Skew (*Joule* Fig. 7):** Floorsweeping yields unequal SMs per die (e.g., **76 SMs on Die 0 vs. 72 SMs on Die 1**). Under similar per-die power budgets, the 72-SM die clocks **~1.04$\times$ faster per SM**! Assigning equal tiles per SM forces the faster die to finish early and **burn hundreds of watts waiting at the kernel join barrier**.
- **Concrete Agent Optimization:** Query `cudaDevAttrLocalityDomainCount`, partition allocations/work via **CUDA Locality Domains & Green Contexts** (`arXiv:2611.07535`) to keep reads die-local, and **skew persistent CTA work queues across Die 0 vs. Die 1** inversely to their calibrated at-cap completion rates so both dies finish simultaneously!

#### B2. Sub-Tile Value/Mask Gatekeeping & Low-Hamming-Toggle Scheduling
- **Physical Mechanism:** Dynamic switching power $\alpha C V^2 f$ varies by **up to 38%** with operand value distributions (*Gregersen et al.* `2409.18324`). Executing padded zero tiles (in ragged batching, skewed MoE expert buckets, causal/windowed attention blocks, or structured zero-scale NVFP4/MXFP8 blocks) wastes full `TMA` + `SMEM` + `Tensor Core` control power for zero mathematical contribution.
- **Concrete Agent Optimization:**
  1. **Early Metadata Short-Circuiting:** Inspect block-scale exponents (`MXFP8`/`NVFP4` zero-scale bytes), ragged token counts, or attention mask bounds *before* issuing `TMA` descriptors and `tcgen05.mma`—skipping entire dead K-blocks or N-tiles in persistent warps.
  2. **Weight-Stationary Persistence Ordering:** Traverse consecutive output tiles reusing the held operand in registers/`TMEM` rather than alternating distinct matrix blocks every step, minimizing data-bus bit-flip Hamming distance.

#### B3. HBM3e Row-Buffer Locality Swizzling & Lossless Compression Alignment
- **Physical Mechanism:** HBM3/3e energy is not constant per byte: reopening DRAM banks (`ACT` + `PRE` on row-buffer misses) and breaking aligned 128B/256B sectors significantly raises memory controller + DRAM core watts per transferred byte (`2610.14244`). Co-designing **2D CTA tile swizzle strides** with HBM channel/bank hashing and 128-byte aligned vectorized `TMA` stores minimizes DRAM row activations and preserves hardware compression.

---

### Category C: Multi-Kernel Stage, Power-Debt & Governor Dynamics Optimizations (*Highest Systems Novelty*)

#### C1. Altruistic "Power-Donor" Kernel Synthesis (*Cross-Kernel Power-Budget Arbitrage*)
- **Physical Mechanism:** Because hardware power controllers integrate power over ~15–100 ms windows (*MiniMax-M4* `2612.11484`, *UW SyFI* Dec 2026, *WattDelta* `2612.14635`), an upstream operator $K_1$ and its downstream compute-heavy neighbor $K_2$ share **one dynamic frequency trajectory**.
- **Concrete Innovation:** Change the agent's optimization unit from single kernel $K_1$ to **ordered multi-kernel stage $(K_1 \to K_2 \to K_3)$**, explicitly permitting **local slowdowns on $K_1$ ($\Delta t_1 > 0$, up to e.g. $+2\%$) when $\Delta(t_1 + t_2 + t_3) < 0$!**
  - **Targets to test.** Change the output projection, QKV and rotary embedding, or MoE dispatch. Hold the next attention or grouped GEMM implementation fixed. A faster successor could benefit from cached data, a different overlap pattern or higher sustained clocks. D2 and D3 test those alternatives.

#### C2. Asymmetric Spatial SM Partitioning (*Concurrent Compute + Memory/Comm Power Smoothing*)
- **Physical Mechanism:** Due to the steep super-linear convexity of CMOS $P_{\text{dyn}}(f) \propto V(f)^2 f \sim f^{2.7}$, running 100% of SMs on dense MMA (slamming 1,000 W and deep-throttling clocks) followed sequentially by a 450 W memory/communication kernel is **strictly suboptimal by Jensen's Inequality**! On B200, devoting ~96 SMs to dense GEMM while overlapping memory/communication work on the remaining ~52 SMs finished **5.4% faster** than sequential execution (*UW SyFI*, Dec 2026).
- **Concrete System/Agent Optimization:** Synthesize **Green-Context SM-Capable Persistent Kernels** designed specifically to run on $M < N_{\text{SM}}$ SMs (e.g., 96 or 108 SMs) concurrently alongside cross-stream NVLink collectives (`AllGather`/`ReduceScatter`/`AllToAll`) or memory-bound attention/KV-paging kernels—flattening board power near a steady high-efficiency clock point without hitting fast protection tripwires!

#### C3. Producer-Consumer Die-Local L2 Handoff Contracts (*Fusion Benefits Without Mega-Kernel Spills*)
- **Physical Mechanism:** Monolithic mega-kernels often fail because combining two complex operators overflows registers and `SMEM`/`TMEM`. Separate kernels normally spill intermediate tensors to HBM3e (`write + read` $\approx 25\text{–}35\text{ pJ/bit}$ incremental HBM tax).
- **Concrete Optimization:** Co-synthesize the **CTA grid launch order and L2 persistence window** of Producer $K_1$ and Consumer $K_2$ so the *last* wave of $K_1$ on Die $d$ writes swizzled tiles that the *first* wave of $K_2$ on the **same Die $d$** immediately reads from local L2—capturing 80% of fusion's Joule savings with zero register-spill cliff!

#### C4. Governor Phase-Unlocking & Staggered Persistent Startup
- **Physical Mechanism:** Desynchronize initial `TMA`-load vs. `MMA`-compute phases across GPCs at persistent-kernel launch to soften instantaneous current steps, and test stage chunk sizes across $\pm 15\%$ batch/token perturbations so layer periods do not phase-lock onto the firmware governor's ~15–20 ms control notch (*WattDelta* Fig. 5).

---

### Category D: Agent Representation, Low-Cost Diagnostics & Evaluation Optimizations

#### D1. Power-Aware `PlanDSL` & Coupled `(Cycles, Joules, Clock)` Pre-Filter (*Fixing `QiMeng`*)
- **Mechanism:** Adopt a two-level architecture inspired by `QiMeng-KernelAgent` (`2612.18369`), where the LLM proposes structural schedules in a compact **`PowerPlanDSL`** (`tile_MNK`, `tmem_mode`, `cluster_mcast`, `die_split_ratio`, `pipeline_stages`, `spill_target`, `remat_ops`) **before** emitting 600 lines of fragile CuTe C++.
- **Crucial Upgrade:** Replace fixed-clock cycle bounds with a calibrated *Joule*-style **Power-Aware Structural Evaluator** on CPU (`<1 ms/plan`) that explicitly retains **cycle-positive, Joule-negative structural plans**, avoiding 90% of wasted 30-second `nvcc` compiles!

#### D2. Compare normal execution with a verified common clock

1. Measure the complete stage without a profiler under ordinary clock control at the deployment cap. Check achieved power, clocks and limiting reasons under load. Repeat below the limiting regime where possible.
2. Request an SM clock that both versions can sustain. Match the preceding workload, memory clock, cache policy and launch pattern. Check the **observed clock distributions**. In the H100 repeat, 123 of 240 fixed-clock settings missed by more than 15 MHz. A mismatched pair cannot support common-clock attribution. Keep its normal timings and report the failed control.
3. Lower common-clock energy, a higher normal clock and a larger normal speedup together support clock recovery. If the benefit survives at equal clocks, examine traffic, reuse, cycle count and overlap. Coarse board telemetry cannot resolve a short successor's clock by itself. Leave the mechanism open when the evidence is insufficient.

#### D3. Keep kernel identity stable during paired stage timing

- Compare `hot prefix → edited operator → unchanged successor` on representative inputs. Alternate ABBA and BAAB blocks, with A as the reference and B as the candidate. Repeat A against itself to measure noise. Include both natural reuse and a matched successor reading identical values from separate buffers. This weakens direct reuse while retaining a check for other cache effects.
- Record the algorithm, tile, custom and cluster IDs, workspace, executable hash and graph launch counts. Fix each variant's identity across its own timed and profiled blocks. The benchmark's `--match-log` matched profiling runs only. Verify timed replay separately. Test fresh autotuning in a second arm to measure what deployments experience.
- Use short timings to screen candidates after testing the screen against full-length trials. Retime finalists in sustained graphs with fresh blocks. Estimate gross energy per completion from counter differences over the same interval. Collect Nsight counters in a separate matched pass.

#### D4. Verified Hopper/Blackwell Power-Macro Library + Contrastive Socratic Prompts
- **Mechanism:** Package error-prone low-level idioms (`Full-TMEM Shifted Drain`, `CUDA 13 SMEM Spill`, `Floorsweep-Safe 2CTA Multicast`, `Green-Context Die-Skew Queue`) as **pre-verified, composable CuTe/PTX header macros** (~10 unit-tested primitives per SKU, extending *Hawkeye*), triggered by targeted *KernelSeek*-style falsification questions whenever the Common-Clock vs. At-Cap probe reveals $>8\%$ clock-throttling tax.

#### D5. Decide whether adapting to context pays

Eight of ten [best95 choices](./h100-power-sweep.md#how-much-did-an-exhaustive-choice-add) changed between runs. Two different requests can deliver almost identical clocks and energy. Measure the cost of a static choice before building a dispatcher.

- Set an absolute service target or freeze a named reference implementation and a retention threshold before search. Show the absolute throughput as well. G1 at 1.686 TFLOP/s met 95% of its repeat default but missed 95% of its original default.
- Fit the static and context-dependent choices on development blocks. Freeze both and retest on the same unseen sessions. Report constraint failures separately. For feasible choices, report energy regret as `chosen joules / best feasible joules − 1` within the tested pool, with finalists remeasured on independent blocks.
- Compare weighted stage time or energy at the same service target after charging observation, switching and graph costs. Group choices within a prespecified practical tolerance only when uncertainty supports equivalence. If the adaptive advantage is unresolved, keep the simpler static choice.

---

## Part III: Prioritization Matrix & Recommended "First-Strike" Research Roadmap

### First experiment

**Question.** If we keep the operating policy and downstream implementation fixed, can editing an upstream projection make the whole stage faster even when the projection itself slows down?

1. **Calibrate the controls.** Repeat the same binary against itself across sessions. On an H100 PCIe, use a streaming copy, a small projection, a 256-row projection and a large GEMM to cover the four observed responses. Test automatic clocks at 350 W alongside the relevant [simple policies](./h100-power-sweep.md#how-much-did-an-exhaustive-choice-add). Use supported settings and remeasure on other boards. Compare the same workload under each policy. A cap request alone cannot certify compliance.
2. **Cross two code choices with two policies.** Run the tuned library and one correct candidate at both the default and the calibrated static policy. Fix the policy for the entire stage. Comparing down a column estimates what changing code adds. Comparing across a row estimates what the policy adds. If the code ranking changes between columns, repeat the interaction in fresh sessions. If calibration selects the default, the two columns coincide. Keep one and use a lower cap as a separate sensitivity test.
3. **Test the stage.** For a projection feeding attention or a routed GEMM, measure the edited operator in isolation, the unchanged successor in context and the whole stage. Use D2 and D3 with hot and idle starts. Record correctness, absolute outputs/s, stage time and gross joules per output. Compute paired uncertainty by independent block or session. Count how often each choice misses the service target.
4. **Decide whether to invest in search.** First compare isolated ranking with direct stage timing over the same candidates. Then give the agent and a non-agent tuner equal end-to-end budgets, including compilation and replay. Require a reproducible advantage over the strongest feasible baseline on held-out shapes and sessions. If simple tuning explains the gain, report that result and defer the agent or dispatcher.

| Fixed implementation | Automatic clocks at the deployment cap | Calibrated static policy |
|---|---|---|
| Tuned library | A · reference | B · policy change alone |
| Candidate | C · code change at default | D · combined change |

For a lower-is-better metric such as stage time, compare **C − A** with **D − B**. Report both effects even if only D beats A. To claim that a slower upstream operator helped its neighbor, verify the local loss and the whole-stage win at the **same** policy.

### Research priorities

The figures below are planning targets. The H100 sweep provides no measured stage speedups or estimates of search efficiency.

| Priority Tier | Optimization Bundle | Hypothesis to test | Engineering Complexity | Research value |
| :--- | :--- | :---: | :---: | :--- |
| **P0** | C1 with D2/D3 and A1 | A local slowdown can accompany a repeatable stage win. | Low–medium for an initial pair | Does the change beat direct stage tuning at the same budget? |
| **P1 (Architecture Multiplier)** | **A2** (In-`TMEM` Attention/SwiGLU Workspace) + **A3** (Floorsweep-Safe `DSMEM` / `2CTA`) + **B1** (Dual-Die Skew & Locality Pinning) | **+4% to +12%** on B200 / H100 compound kernels | **Medium–High** (Requires verified CuTe/`sm_100a` macros [**D4**]) | **Very High:** Extends *Joule* & *Kuruppu et al.* beyond hand-tuned GEMM to fused Attention, MLA, SwiGLU, and MoE. |
| **P2 (Search Efficiency & Scale)** | **D1** (Power-Aware `PlanDSL` Pre-Filter) + **A4/A5/A6** (`CUDA 13 SMEM` Spill, De-Buffering, I-Cache De-Unroll) | **$5\times\text{–}10\times$ fewer `nvcc` compiles** to reach winner | **Medium** | **High (Especially NeurIPS/ICML):** Clean algorithmic ablation against fixed-clock `QiMeng` & raw-profiler agents. |
| **P3 (Systems Frontier Add-On)** | **C2** (Green-Context Spatial 96+52 SM Co-Scheduling) + **B2/B3/C4/D5** (Zero-Tile Gatekeeping, Phase-Unlock, Dispatch) | **+4% to +7%** on overlapped comm/compute & skewed MoE | **High** (Runtime stream/Green-Context orchestration) | **High (Especially SOSP/OSDI):** Elevates kernel synthesis into a full power-wall serving/training stage runtime. |

**First figure.** Plot isolated time saved against full-stage time saved for each edit, using the same reference within each policy. Show paired intervals and distinguish caps and verified common-clock controls. Points above zero on the stage axis and below zero on the isolated axis identify candidates for the successor tests. Report the size of the candidate pool and all retested finalists.

---

## Part IV: Mandatory Human Evaluation, Statistical Calibration & Anti-Cheat Protocol

To guarantee scientific validity and prevent Goodhart's Law / reward hacking during autonomous LLM search, enforce three strict human-supervised gates:

### 1. Gate A: Pre-Build Boundary, Accounting & Error-Asymmetry Sign-Off
Resolve and freeze these four boundaries *before* running automated agent search:
- **Physical Accounting Boundary:** Optimize **gross GPU board Joules and wall-clock stage completion time** over a synchronized multi-kernel stage window (`Prefix -> Edited Kernel -> Downstream Neighbor`), charging all padding, waiting across asymmetric dies, and launch overheads. Report **search energy break-even calls** $N_{\text{break-even}} = E_{\text{search}} / \Delta E_{\text{stage}}$.
- **Asymmetric Error Cost ($\ge 100:1$):** Promoting a numerically drifting, race-prone, or history-gaming kernel (**False Positive**) is catastrophic; discarding a borderline optimization and retaining `cuBLAS`/`FA-3`/`FA-4` (**False Negative**) costs zero production reliability.
- **Ambiguous Boundary Rules for Human Sign-Off:**
  1. *Shifted Reduction Order & Transcendentals (A1/A2):* Candidate max-abs and RMSE deviation against an **FP64 reference** on **real heavy-tailed LLM activation tensors** (plus controlled random and zero diagnostic inputs) must stay within $\le 1.25\times$ baseline BF16/FP8/NVFP4 library deviation.
  2. *Altruistic Local Slowdown Cap (C1):* Allow an edited upstream kernel to slow down by up to **$-2.5\%$ in isolation** *only if* paired `ABBA` whole-stage timing improves by **$\ge +1.5\%$** (with 95% bootstrap CI strictly $> +0.5\%$) *and* passes the disjoint-buffer vs. natural-reuse attribution check.
  3. *Must-Not-Fail Priority Slices:* 32K–128K prefill stages (`QKV/O-Proj + FA-4/MLA`), skewed-routing fused `MoE`, and below-cap small-batch decode negative controls (verifying **zero slowdown regression** when power does *not* bind!).

### 2. Gate B: Statistically Powered Evaluator Calibration ($N = 60$ Stratified Pairs — Pre-Search Gate)
As noted in the statistical audit, 0/10 negative trials still leaves a ~26% one-sided 95% upper bound on false acceptance. Before unlocking autonomous multi-step search on any fast proxy (`PowerPlanDSL` or short `ABBA` stage filter), calibrate the automated judge against **Gold Ground Truth** (*Expert CUDA/SASS Audit + Multi-Card/Multi-Session Balanced Full-Stage Measurements + `compute-sanitizer`*) on **$N = 60$ stratified paired edits** (30 true stage wins/ties + 30 verified losses, subtle numerical/race bugs, order-sensitive thermal illusions, and below-cap traps):

| Automated Promotion Judge vs. Gold Stage Ground Truth ($N = 60$) | Gold = **PASS** (Verified Safe Stage Win) | Gold = **FAIL** (Loss, Tie Within Noise, or Defect) |
| :--- | :---: | :---: |
| **Judge = PASS** | True Pass (`TP`) | **False Pass (`FP`) — Dangerous Escape** |
| **Judge = FAIL** | **False Fail (`FF`) — Missed Opportunity** | True Fail (`TF`) |

- **Required Unlock Metrics (Never Use Aggregate Wattage MAPE!):**
  - **Correctness/Safety False Pass Rate:** $\mathbf{0 / 30}$ ($\le 9.5\%$ one-sided 95% Clopper-Pearson upper bound; zero tolerance on race/numerical cheats).
  - **Performance False Pass Rate** $\text{FP} / (\text{FP} + \text{TF}) \le \mathbf{5\%}$ outside the measured A/A hardware noise band, and **False Fail Rate** $\text{FF} / (\text{FF} + \text{TP}) \le \mathbf{15\%}$.
  - **Selection Regret on Held-Out Pools:** $t_{\text{chosen}} / t_{\text{oracle\_best}} - 1 \le \mathbf{0.5\%}$, explicitly accounting for compile + replay budget.

### 3. Gate C: 4-Strata AI-Triaged Human Review Packet & `trace_id` Asset Flywheel
At each search milestone (and before promoting any discovered kernel or macro), assemble a compact **20-item AI-Pre-Annotated Review Packet** across four strata:
1. **Clustered Failure Modes (40%, 8 items):** Grouped by root cause (e.g., *`ptxas` spill cliff*, *`L0` I-cache refill regression*, *floorswept GPC stranding*, *controller period phase-locking*) with 2 representative diffs per top cluster.
2. **Inversion & Disagreement Frontier (30%, 6 items):** Candidates exhibiting **Isolated-Loss / Stage-Win** (`C1`), **Cycle-Increase / Time-Decrease** (`A1`), or disagreement between `PowerPlanDSL` prediction and measured `ABBA` stage timing.
3. **High-Stakes & Negative-Control Guardrail Slice (15%, 3 items):** High-kurtosis FP8/NVFP4 prefill outliers, skewed MoE routing, and below-cap decode negative controls.
4. **Random Blind-Spot Audit of Automated Passes (15%, 3 items):** Uniform random draw *strictly from automated passes* to catch subtle timing, cache-flush, or synchronization blind spots.

- **30-Second Atomic Binary Review Card & `trace_id` Lineage:**
  - Each `trace_id` records device and build identity, library algorithm and graph configuration, input and prefix, requested and enforced limits, achieved SM and memory clock distributions, temperature and limiting reasons. Keep the reference ID, completed work, elapsed time, gross energy delta, paired block ID, profile linkage and control validity.
  - Record correctness, service feasibility, stage benefit and confidence in the mechanism separately. A failed clock match leaves attribution unresolved even if the measured stage benefit survives.
  - **Feedback-to-Asset Compilation:** Every reviewed `trace_id` compiles directly into (i) a `compute-sanitizer`/adversarial regression fixture, (ii) an updated `PowerPlanDSL` empirical penalty/prior, (iii) a negative guardrail against discovered timing illusions, or (iv) a unit-tested `Power-Macro` template for future operator families.
