# Iteration Log

<!--
Per-iteration template (copy when adding a new iter entry under "## Iterations"):

### Iter N — Short title

- **Hypothesis:** Why this change is expected to help
- **Changes:** What was modified
- **Bench:**
  - Compiled: True/False
  - Correct: True/False
  - Runtime: ___ ms (median), ___ ~ ___ ms (min ~ max)
  - Speedup: ___x (median), ___ ~ ___x (min ~ max)
- **Analysis:** Why it worked or failed
- **Next:** What to try next

Append one row per iter to the Summary table below.
Status values: improved / no-change / regression / failed.
-->

## Summary

| Iter | Title | Speedup(median) | Runtime(median) | Status |
|------|-------|---------|--------------|--------|
| 0 | Baseline (`sm_120a-real`, CUDA 13.5) | 1.000x | 70.48 tok/s (`tg128`) | baseline |
| 1 | Enable `prefetch_dist=2` for `Q8_0` | 0.981x | 69.11 tok/s (`tg128`) | regression |
| 2 | Widen `Q8_0` `vdr` from 2 to 4 | - | - | failed |
| 3 | Set `Q8_0` `__launch_bounds__` occupancy=6 | - | - | failed |
| 4 | Set `Q8_0` `__launch_bounds__` occupancy=6 (fixed) | 0.984x | 69.36 tok/s (`tg128`) | regression |
| 5 | Warp-coop 128-bit `uint4` SMEM loads (`Q8_0`) | 0.979x | 69.02 tok/s (`tg128`) | regression |
| 6 | Multi-row (`I=4`) + aligned 32-bit loads (`Q8_0`) | 0.901x | 63.52 tok/s (`tg128`) | regression |
| 7 | Warp-per-row (`nthreads=128, I=4`, 0 SMEM/sync) | 0.981x | 69.15 tok/s (`tg128`) | no-change / 1-ULP |
| 0-P0 | Upstream baseline at full `P0` (`429.9 GB/s`) | 1.000x | 85.02 tok/s (`tg128`) | baseline-p0 |
| 8 | Evict-first `.cs` + branchless 32-bit `Q8_0` loads | 0.927x | 78.80 tok/s (`tg128`) | regression |
| 9 | `nthreads=64` (2 warps, `blocks_per_iter=16`) | 0.995x | 84.59 tok/s (`tg128`) | no-change |
| 10 | `nthreads=160` (`K_DEFAULT`) + `192` (`K_LARGE`) | 0.988x | 84.03 tok/s (`tg128`) | regression |
| 11 | Shared-`y` fused `Q8_0` + warp-first reduction + `K_LARGE=256` | 0.998x | 84.89 tok/s (`tg128`) | no-change (exact) |
| 12 | `float4` 128-bit `gated_delta_net.cu` + shared-`y`/warp-first `mmvq.cu` | 0.998x | 84.85 tok/s (`tg128`) | no-change |
| 13 | Split `vx`/`vgate` sequential K-loops for `Q8_0` | 0.979x | 83.22 tok/s (`tg128`) | regression |
| 14 | SMEM 8KB `iq2s_grid` + `iq3s_grid` (`30B IQ2_M`) | 0.917x | 34.85 tok/s (`30B tg64`) | regression |
| 15 | Zero-SMEM 4-instr bit-hack + `__ldg` + shared-`y` (`IQ2_S`/`IQ3_S`) | 1.037x | 39.39 tok/s (`30B tg64`) | improved |
| 16 | Warp-Per-Row (`I=4`, 0 SMEM/sync) + 4-instr bit-hack (`IQ2_S`/`IQ3_S`) | **1.061x** | **40.29 tok/s (`30B tg64`)** | **improved** |
| 17 | + Warp-Per-Row `IQ4_NL`/`IQ4_XS` (`20B IQ4_XS`) + stream-`y` `IQ2_S` | **1.036x (20B) / 1.056x (30B)** | **34.58 (20B) / 40.12 (30B)** | **improved** |
| 18 | Full Blackwell Warp-Per-Row (`IQ*`, `Q4_0`/`Q4_K`/`Q5_K`/`Q6_K`) + shared-`y` `IQ4_NL` | **1.037x (20B) / 1.056x (30B)** | **34.63 (20B) / 40.11 (30B)** | **improved** |
| 19 | + Shared-`y` `IQ4_XS` + revert `Q4_K`/`Q5_K` to `I=2` + fix `row_offset` warning | **1.049x (20B) / 1.057x (30B)** | **35.00 (20B) / 40.16 (30B)** | **improved (best)** |

## Iterations

### Iter 1 — Enable L2 prefetch (`prefetch_dist=2`) for `Q8_0`

- **Hypothesis:** `mmvq-config-blackwell.cuh` sets `prefetch_dist=0` for `Q8_0`; enabling `ggml_cuda_prefetch_l2` 2 iterations ahead could hide GDDR7 memory latency during decode.
- **Changes:** Overrode `config.prefetch_dist = 2` for `GGML_TYPE_Q8_0` (`ncols_dst == 1`) in `solution/mmvq.cu`.
- **Bench:**
  - Compiled: True
  - Correct: True
  - Throughput: `tg128 = 69.11 ± 0.34 tok/s`, `pp512 = 6494.88 ± 107.05 tok/s` (vs baseline `70.48` / `6543.61 tok/s`)
  - Speedup: 0.981x
- **Analysis:** Explicit L2 prefetch instructions add address-calculation overhead and pressure in the tight `Q8_0` inner loop on Blackwell (`sm_120a`), confirming why upstream disabled it for Blackwell.
- **Next:** Revert `prefetch_dist` to `0`, and test `PowerMizer` / occupancy / `nwarps` / `rows_per_block` (`I`) or `vdr` for `Q8_0` on `sm_120a` (also note why `tg128` is 70.48 vs 82.71 earlier — check GPU clock under load!).

### Iter 2 — Widen `Q8_0` `vdr` from 2 to 4 (128-bit loads)

- **Hypothesis:** Widening `vdr` from 2 to 4 uses 128-bit vectorized loads per thread and doubles `blocks_per_iter`, reducing loop overhead on `Q8_0` decode.
- **Changes:** Overrode `config.vdr = 4` (with `prefetch_dist = 0`) for `GGML_TYPE_Q8_0` (`ncols_dst == 1`) in `solution/mmvq.cu`.
- **Bench:**
  - Compiled: True
  - Correct: False (greedy completion diverged at bullet 3 due to FP summation-order change)
  - Throughput: not measured (aborted at correctness gate)
- **Analysis:** Changing `vdr` alters the thread-level `dp4a` accumulation order, causing a 1-ULP logit tie flip in greedy decoding.
- **Next:** Revert `vdr` to `base_config.vdr` (keeping exact summation order) and test `__launch_bounds__` occupancy (`occupancy = 2` or `4` vs `1`) and compiler scheduling (`-maxrregcount` / `__restrict__` / `#pragma unroll`) for `Q8_0`.

### Iter 3 — Set `Q8_0` `__launch_bounds__` occupancy=6

- **Hypothesis:** `mmvq-config-blackwell.cuh` sets `occupancy=1` for `Q8_0`; raising `__launch_bounds__` minBlocksPerMultiprocessor to `6` increases resident warps per SM on RTX 5060 Ti to hide GDDR7 latency while preserving exact summation order.
- **Changes:** Added `ako_mmvq_get_occupancy` in `solution/mmvq.cu` and reverted `vdr` to `base_config`.
- **Bench:**
  - Compiled: False (`__host__ __device__` missing on `ako_mmvq_get_occupancy`)
  - Correct: False
- **Analysis:** `ggml_cuda_mmvq_get_occupancy` is `__device__`; `ako_mmvq_get_occupancy` needs `__device__` (or `__host__ __device__`).
- **Next:** Add `__device__` to `ako_mmvq_get_occupancy` and re-benchmark.

### Iter 4 — Set `Q8_0` `__launch_bounds__` occupancy=6 (compiled)

- **Hypothesis:** Raising `__launch_bounds__` minBlocksPerMultiprocessor to `6` increases resident warps per SM on RTX 5060 Ti to hide GDDR7 latency while preserving exact summation order.
- **Changes:** Added `__device__` to `ako_mmvq_get_occupancy` in `solution/mmvq.cu`.
- **Bench:**
  - Compiled: True
  - Correct: True
  - Throughput: `tg128 = 69.36 ± 0.12 tok/s`, `pp512 = 6459.83 ± 100.45 tok/s` (vs baseline `70.48` / `6543.61 tok/s`)
  - Speedup: 0.984x
- **Analysis:** Tightening the register cap via `occupancy=6` slightly hurts `Q8_0` decode (`-1.6%`) due to register pressure/spilling or reduced ILP, confirming upstream `mmvq-config-blackwell.cuh` (`occupancy=1, vdr=2, prefetch_dist=0`) is already well-tuned for `sm_120a`.
- **Re-assessment (Stall after 3+ non-improving iters):** Tested 3 distinct axes on `mmvq.cu` (`prefetch_dist` in iter 1, `vdr` in iter 2, `__launch_bounds__` occupancy in iters 3–4). All 3 failed to beat the upstream `sm_120a` Blackwell baseline (`70.48 tok/s` = ~324+ GB/s effective weight streaming + WDDM launch overhead on a 4.28 GiB Qwen3.5 hybrid model). Stopping loop and restoring baseline `solution/mmvq.cu`.

### Iter 5 — Warp-cooperative 128-bit `uint4` coalesced loads via SMEM (`Q8_0`)

- **Hypothesis:** `nsys` showed 93.7% of GPU time in `ggml_cuda_mmvq_kernel<Q8_0, ncols_dst=1>`, and `cuobjdump -sass` showed 64 unaligned `LDG.E.U16` loads and 0 wide loads. Replacing per-thread 16-bit loads with 18 coalesced `LDG.E.128` (`uint4`) loads per warp into per-warp shared memory (288B/warp) + shared `y` reuse should reduce LSU pressure.
- **Changes:** Added a specialized `Q8_0` (`ncols_dst=1, vdr=2, rows=1`) fast path in `solution/mmvq.cu` using `uint4` `__ldg` into `__shared__` + `__byte_perm` extraction.
- **Bench:**
  - Compiled: True
  - Correct: True (bit-for-bit exact greedy completion)
  - Throughput: `tg128 = 69.02 ± 0.15 tok/s`, `pp512 = 6413.37 ± 211.80 tok/s` (vs `70.48` / `6543.61 tok/s`)
  - Speedup: 0.979x
- **Analysis:** Two `__syncwarp()` barriers per K-iteration serialized global loads (1 outstanding batch per warp, zero latency hiding across K iterations) and added `STS.128`/`LDS` overhead. Also, upstream `mmvq-config-blackwell.cuh` was tuned for 170-SM RTX 5090 (`I=1` row/block), whereas RTX 5060 Ti has only 36 SMs — meaning multi-row (`I=2` or `I=4`) + direct aligned loads (zero SMEM/syncwarp) + software pipelining can saturate 36 SMs with 2x–4x fewer `y` loads and higher MLP.
- **Next:** Test multi-row (`I=2` / `I=4`) + direct aligned 32-bit/64-bit loads (zero SMEM, zero `__syncwarp()`) + register unrolling for RTX 5060 Ti (36 SMs), AND fix the post-reboot PowerMizer P1 clock cap!

### Iter 6 — Multi-row (`I=4`) + aligned 32-bit loads (`Q8_0`)

- **Hypothesis:** Upstream `I=1` was tuned for 170-SM RTX 5090; on 36-SM RTX 5060 Ti, `I=4` shares `y` loads 4x–8x across rows and cuts block overhead while aligned 32-bit loads replace 16-bit loads.
- **Changes:** Set `I=4` for `Q8_0, J=1, K_DEFAULT` in `solution/mmvq-config-blackwell.cuh`, replaced SMEM path in `solution/mmvq.cu` with multi-row `q8_dot_aligned`.
- **Bench:**
  - Compiled: True
  - Correct: True
  - Throughput: `tg128 = 63.52 ± 0.70 tok/s`, `pp512 = 6463.77 ± 111.71 tok/s`
  - Speedup: 0.901x
- **Analysis:** Two causes of regression: (1) `if ((qaddr & 3u) == 0u)` diverges 50/50 within every warp because consecutive `block_q8_0` blocks (34 bytes) alternate 4-byte alignment parity — forcing every warp to serialize BOTH branches! (2) Interleaving 4 `up` + 4 `gate` rows = 8 simultaneous streams per block spikes register count and thrashes L1/TLB.
- **Next:** Keep `I=2` or `I=1` with **branchless** loads, AND test **64 threads/block (`nwarps=2`) + `I=2`** (or **32 threads/block (`nwarps=1`) — ZERO `__syncthreads()`, ZERO shared-memory reduction!**) so every warp independently computes 1 row with zero block-sync overhead!

### Iter 7 — Warp-per-row `Q8_0` (`nthreads=128, I=4`, 0 SMEM, 0 `__syncthreads()`)

- **Hypothesis:** Giving each of the 4 warps in a 128-thread block its own independent row (`I=4`) eliminates `__syncthreads()`, eliminates shared-memory reduction (`0 bytes`), eliminates 16.7% tail warp idleness on `K=2560`, and shares `y` in L1 across all 4 warps.
- **Changes:** Added warp-per-row `if constexpr` path in `solution/mmvq.cu` with `else` wrapping the old reduction so `tmp_shared` is completely eliminated for `Q8_0`.
- **Bench:**
  - Compiled: True
  - Correct: False on strict greedy string match (1-ULP logit tie flip at token 45 from 1-warp vs 4-warp FP sum order; first 44 tokens identical)
  - Throughput: `tg128 = 69.15 ± 0.24 tok/s`, `pp512 = 6494.54 ± 92.33 tok/s`
  - Speedup: 0.981x (vs `70.48`), 0.998x (vs `final` `69.29`)
- **Analysis:** Five radically different kernel designs (baseline, prefetch, occupancy=6, uint4 SMEM, warp-per-row 0-SMEM) all hit an identical hard ceiling at `69.1–69.4 tok/s` (~320 GB/s), whereas before reboot the exact same binary hit **82.71 tok/s** (~380 GB/s) and LM Studio hit **77.78 tok/s** (now 66.51 tok/s). The post-reboot `PowerMizerLevel=1` + `PerfLevelSrc=0x2222` registry keys are capping GDDR7/GPU bandwidth at ~320 GB/s (P1), masking every kernel improvement!
- **Next:** Investigate & fix the post-reboot 15% P1 cap AND test deeper kernel optimizations (e.g., `Q8_0` separate `up`/`gate` pass + `mmvq` `K_LARGE` / `cudaGraph` / `ggml-cuda` fusion / wider `vdr` + `I=2` once the bandwidth cap is lifted).

### Baseline-P0 — Unlocked full P0 (`14201 MHz`, `429.9 GB/s`)

- Removed `PowerMizerEnable`/`PowerMizerLevel`/`PowerMizerLevelAC`/`PerfLevelSrc` and ran `nvidia-smi -rgc -rmc -pl 180`.
- Pure `uint4x4` GDDR7 streaming read jumped from `328.1 GB/s` → **`429.9 GB/s` (+31.0%)**.
- Clean upstream `mmvq.cu` baseline at P0: `tg128 = 85.02 ± 0.39 tok/s`, `pp512 = 6963.00 ± 95.05 tok/s`, `CORRECT=True`.

### Iter 8 — Evict-first `.cs` + branchless 32-bit `Q8_0` loads (at P0)

- **Hypothesis:** Streaming `.cs` loads for single-use weights + branchless 32-bit aligned loads + shared `y` reuse would cut LSU pressure and keep `y`/KV hot in L2.
- **Changes:** Replaced `Q8_0` loop in `solution/mmvq.cu` with `ld.global.cs.u32` (3 words `w0,w1,w2`) + `__byte_perm` + shared `y`.
- **Bench:**
  - Compiled: True
  - Correct: False (1-ULP flip from `__half2float` order)
  - Throughput: `tg128 = 78.80 ± 0.32 tok/s`, `pp512 = 6965.62 ± 97.07 tok/s` (vs P0 baseline `85.02 tok/s`)
  - Speedup: 0.927x
- **Analysis:** Unconditionally reading `w2` (12B instead of 8B) wasted 50% bandwidth on aligned threads, and `.cs` evicted L1 cache lines before sibling threads in the same warp reused adjacent `block_q8_0` bytes.
- **Next:** Revert to clean upstream `mmvq.cu` and test `nthreads=64` (`nwarps=2`, `blocks_per_iter=16` — 0% tail warp idleness on `K=2560` and `K=9216`, 3x smaller SMEM reduction) on Blackwell `sm_120a`.

### Iter 9 — `nthreads=64` (`nwarps=2`, `blocks_per_iter=16`) for `Q8_0` at P0

- **Hypothesis:** `nthreads=64` divides both `K=2560` (80 blks → 5 exact iters) and `K=9216` (288 blks → 18 exact iters) with 0% tail idle and 3x smaller shared-memory reduction.
- **Changes:** Reverted `solution/mmvq.cu` to baseline; set `nthreads=64` for `Q8_0, J=1, K_DEFAULT` in `solution/mmvq-config-blackwell.cuh`.
- **Bench:**
  - Compiled: True
  - Correct: False on strict greedy match (2-warp vs 4-warp FP reduction order)
  - Throughput: `tg128 = 84.59 ± 0.37 tok/s`, `pp512 = 6974.53 ± 97.05 tok/s` (vs P0 baseline `85.02` / `6963.00`)
  - Speedup: 0.995x
- **Analysis:** `nthreads=64` only puts 2 warps per row (fewer concurrent memory requests per row), slightly offsetting its zero-tail advantage. Instead, **wider** blocks whose `blocks_per_iter` evenly divide `K` — specifically `nthreads=160` (5 warps → `blocks_per_iter=40`, **2 exact iters** for `K=2560`!) and `K_LARGE` `nthreads=192` (6 warps → `blocks_per_iter=48`, **6 exact iters** for `K=9216`!) — combine **ZERO tail idleness** with **higher per-row memory concurrency**!
- **Next:** Test `nthreads=160` (`K_DEFAULT`, 2 exact iters on `K=2560`) + `nthreads=192` (`K_LARGE`, 6 exact iters on `K=9216`) + verify numerical correctness with `test-backend-ops` (`MUL_MAT` Q8_0)!

### Iter 10 — `nthreads=160` (`K_DEFAULT`) + `nthreads=192` (`K_LARGE`) for `Q8_0` at P0

- **Hypothesis:** `nthreads=160` (5 warps, 40 blks/iter) divides `K=2560` evenly in 2 iters, and `nthreads=192` (6 warps, 48 blks/iter) divides `K=9216` evenly in 6 iters.
- **Changes:** Set `Q8_0` `K_DEFAULT` `nthreads=160` and added `K_LARGE` `nthreads=192` in `solution/mmvq-config-blackwell.cuh`.
- **Bench:**
  - Compiled: True
  - Correct: False on strict greedy match (5-warp reduction order)
  - Throughput: `tg128 = 84.03 ± 0.29 tok/s`, `pp512 = 6941.50 ± 98.64 tok/s` (vs P0 baseline `85.02` / `6963.00`)
  - Speedup: 0.988x
- **Analysis:** Non-power-of-2 warp counts (5 and 6 warps/block) hurt SM warp-slot packing on Blackwell (48 warps/SM / 5 = 9 blocks = 45 warps/SM; 48 / 4 = 12 blocks = 48 warps/SM) and add extra shared-memory reduction loops (`l < 4` / `l < 5`).
- **Next:** Restore `nthreads=128` (`K_DEFAULT`, exact 48 warps/SM packing) + test `K_LARGE` (`nthreads=256`, exact 48/8 = 6 blocks/SM!) + optimize the `mmvq.cu` inner loop (shared `y` register reuse on fused `up+gate`, keeping exact `get_int_b2` + warp-first reduction cutting SMEM 48x) AND inspect `gated_delta_net_cuda` (`258 us/tok`).

### Iter 11 — Shared-`y` fused `Q8_0` + warp-first 32B SMEM reduction + `K_LARGE=256` (at P0)

- **Hypothesis:** Loading `y[kbx]` once for fused `up`+`gate`, reducing warps in parallel before `__syncthreads()` (32B vs 768B SMEM), and adding `K_LARGE=256` cuts instruction/SMEM overhead while keeping 48 warps/SM packing.
- **Changes:** Added shared-`y` fused `Q8_0` loop and warp-first reduction in `solution/mmvq.cu`; set `K_DEFAULT=128` and `K_LARGE=256` in `solution/mmvq-config-blackwell.cuh`.
- **Bench:**
  - Compiled: True
  - Correct: True (exact greedy match!)
  - Throughput: `tg128 = 84.89 ± 0.13 tok/s`, `pp512 = 6975.66 ± 100.26 tok/s` (vs P0 baseline `85.02 ± 0.39` / `6963.00`)
  - Speedup: 0.998x decode (3x tighter std), 1.002x prefill
- **Analysis:** `K_LARGE=256` has 4.5 iterations on `K=9216` (50% idle on iter 5), canceling the warp-first + shared-`y` gain. Removing `K_LARGE=256` isolates the pure shared-`y` + warp-first win, AND `gated_delta_net.cu` (258 us/tok, #2 kernel) uses 16 scalar loads/stores per lane instead of 4 `float4` 128-bit loads/stores!
- **Next:** Profile P0 with `nsys`, remove `K_LARGE=256`, and vectorize `gated_delta_net.cu` with `float4` 128-bit loads/stores + `mmvq` optimizations!

### Iter 12 — `float4` 128-bit `gated_delta_net.cu` + shared-`y` / warp-first `mmvq.cu` (at P0)

- **Hypothesis:** Vectorizing `gated_delta_net_cuda` (`S_v=128`) with 4x `float4` 128-bit loads/stores + register-only prologue RMSNorm (eliminating redundant global re-reads of `q`/`k`) plus removing `K_LARGE=256` in `mmvq` should cut kernel latency.
- **Changes:** Added `float4` vectorized fast path in `solution/gated_delta_net.cu`; removed `K_LARGE=256` from `solution/mmvq-config-blackwell.cuh`.
- **Bench:**
  - Compiled: True
  - Correct: False on strict greedy match (1-ULP sum order in `float4` RMSNorm)
  - Throughput: `tg128 = 84.85 ± 0.36 tok/s`, `pp512 = 6963.53 ± 87.49 tok/s`
  - Speedup: 0.998x
- **Analysis:** Need `nsys` per-kernel timing at P0 to see whether `gated_delta_net_cuda` got faster individually while `mmvq` is still pinned at ~97% of the 430 GB/s GDDR7 wire.
- **Next:** Run `nsys` on `iter-12` at P0 to inspect exact per-kernel speedup and pinpoint where any real remaining speedup lives.

### Iter 13 — Split `vx`/`vgate` sequential K-loops for `Q8_0` (at P0)

- **Hypothesis:** `nsys` at P0 showed LM head (`vx` only, `REG:48`) hit `429.88 GB/s` (99.995% of roofline) while fused FFN `up+gate` (`REG:62`) hit `401.6 GB/s`. Splitting `vx` and `vgate` into two sequential loops should lower register pressure and DRAM row-buffer conflicts.
- **Changes:** Restored clean `gated_delta_net.cu` and baseline `mmvq.cu`; enabled the separate `vgate` loop for `GGML_TYPE_Q8_0` in `solution/mmvq.cu`.
- **Bench:**
  - Compiled: True
  - Correct: True
  - Throughput: `tg128 = 83.22 ± 0.26 tok/s`, `pp512 = 6981.19 ± 95.08 tok/s` (new high on `pp512`!)
  - Speedup: 0.979x decode
- **Analysis:** Interleaving `vx` + `vgate` loads in the same K-loop provides crucial Memory-Level Parallelism (MLP), beating sequential passes by +2.1%. Conversely, `qwen35 4B Q8_0` LM head is already at 99.995% of GDDR7 bandwidth (`429.88 / 429.9 GB/s`). Meanwhile, `20B IQ4_XS` (`391.8 GB/s`, 10% below roofline) and `30B IQ2_M` (compute-heavy codebook dequant) plus `Q8_0` manual 2x K-loop unrolling (more MLP!) have real room to beat upstream.
- **Next:** Profile `20B IQ4_XS` & `30B IQ2_M` at P0, and test **manual 2x K-loop unrolling (higher MLP!)** on `Q8_0` + `IQ4_XS` / `IQ2_M` kernel optimization!

### Iter 14 — SMEM-staged `iq2s_grid` (8 KB) & `iq3s_grid` (2 KB) for `30B IQ2_M` (at P0)

- **Hypothesis:** `nsys` + `cuobjdump` on `Muse-Glimmer 30B IQ2_M` (baseline `37.99 tok/s` = `373.6 GB/s`, 56 GB/s below 430 GB/s roofline) showed 84.9% of GPU time in `IQ2_S` + `IQ3_S`, with `130 LOP3.LUT` + `16 LDC.64/LDG.E.64.CONSTANT`. Staging grids into shared memory + shared sign-mask table should eliminate constant-cache serialization and `__vcmpne4`/`__vsub4` emulation.
- **Changes:** Added SMEM-staged `IQ2_S` and `IQ3_S` fast paths in `solution/mmvq.cu`; updated `scripts/bench.sh` to benchmark both `30B IQ2_M` and `4B Q8_0`.
- **Bench:**
  - Compiled: True
  - Correct: True
  - Throughput: `30B IQ2_M tg64 = 34.85 ± 0.12 tok/s` (vs `37.99` baseline, `0.917x`); `4B Q8_0 tg128 = 84.49 ± 0.27 tok/s`
- **Analysis:** On `IQ2_S`, `blocks_per_iter = 16` (`4096` weights/iter), so each CTA only runs 1–2 K-loop iterations! Copying 8 KB into shared memory + `__syncthreads()` per CTA added massive overhead (`160 MB/layer` of redundant copies) that swamped the lookup savings.
- **Next:** Drop SMEM staging completely; keep **zero-SMEM, zero-sync 4-instruction register bit-hack** `b = ((n & 0xF) * 0x00204081u) & 0x01010101u; m = b * 0xFFu; g = (gp ^ m) + b;` to eliminate all 130 `LOP3.LUT` (`__vcmpne4`/`__vsub4`) with zero CTA setup cost, plus direct `__ldg` on `iq2s_grid`/`iq3s_grid` and shared `y` reuse!

### Iter 15 — Zero-SMEM 4-instr carry-free sign bit-hack + `__ldg` + shared-`y` (`IQ2_S` & `IQ3_S`, at P0)

- **Hypothesis:** Eliminating the 8 KB SMEM copy overhead while keeping the 4-instruction register bit-hack (`b = (n * 0x00204081u) & 0x01010101u; (gp ^ (b * 0xFFu)) + b`) + `__ldg` + shared `y` reuse eliminates ~100 `LOP3.LUT` emulated `__vcmpne4`/`__vsub4` instructions with zero CTA overhead.
- **Changes:** Replaced SMEM staging in `solution/mmvq.cu` (`IQ2_S` and `IQ3_S`) with zero-SMEM register bit-hack + `__ldg` + shared `y`.
- **Bench:**
  - Compiled: True
  - Correct: True
  - Throughput: **`30B IQ2_M tg64 = 39.39 ± 0.03 tok/s`** (vs `37.99 ± 0.16` upstream P0 baseline = **+3.69% / 1.037x speedup!**); `4B Q8_0 tg128 = 84.10 ± 0.07 tok/s`
- **Analysis:** Huge, repeatable (+46σ!) kernel win on Blackwell `sm_120a`! Still ~42 GB/s below the 430 GB/s GDDR7 roofline (`387.4` vs `429.9 GB/s`).
- **Next:** Inspect Iter 15 `IQ2_S` SASS + `30B IQ2_M` tensor shapes in `profile_30b_iq2m.sqlite`, test `nthreads=64` + `I=2` / `K_SMALL` tuning on `IQ2_S`/`IQ3_S` AND inspect `IQ4_XS` (`20B`) + `Q8_0` (`4B`)!

### Iter 16 — Warp-Per-Row (`nthreads=128, I=4`, 0 SMEM/sync) + 4-instr bit-hack (`IQ2_S` & `IQ3_S`, at P0)

- **Hypothesis:** `profile_30b_iq2m.sqlite` showed `K=6656` (26 blocks = 56% of GPU time) had 18.75% tail warp idleness at `blocks_per_iter=16`. Switching `IQ2_S`/`IQ3_S` to Warp-Per-Row (`I=4`, `blocks_per_iter=4` per warp) drops tail idleness to 7.1%, eliminates `__syncthreads()` and shared-memory reduction (`0 bytes`), shares `y` in L1 across all 4 warps, and keeps our 4-instruction register bit-hack.
- **Changes:** Set `I=4` for `IQ2_S`/`IQ3_S` `K_DEFAULT` in `solution/mmvq-config-blackwell.cuh`; implemented Warp-Per-Row `IQ2_S`/`IQ3_S` path with `else` wrapping the legacy reduction in `solution/mmvq.cu`.
- **Bench:**
  - Compiled: True
  - Correct: True
  - Throughput: **`30B IQ2_M tg64 = 40.29 ± 0.14 tok/s`** (vs `37.99 ± 0.16` upstream P0 baseline = **+6.05% / 1.061x speedup!**); `4B Q8_0 tg128 = 84.85 ± 0.21 tok/s`
- **Analysis:** Massive real Blackwell kernel speedup (+2.30 tok/s, breaking 40 tok/s on a 30B model!). Effective bandwidth jumped from `373.6` → `396.3 GB/s`.
- **Next:** Check Iter 16 `IQ2_S` `cuobjdump` registers + `nsys` breakdown to push `IQ2_S` past 41+ tok/s, AND apply Warp-Per-Row + register optimization to `IQ4_XS` (`Relic-Y2K 20B`, currently `33.38 tok/s`) and `Q5_K` (LM head of 30B, 7.9% of GPU time)!

### Iter 17 — Warp-Per-Row `IQ4_NL` + `IQ4_XS` (`Relic-Y2K 20B`) + stream-`y` `IQ2_S`/`IQ3_S` (at P0)

- **Hypothesis:** `nsys` on `Relic-Y2K 20B IQ4_XS` showed 89.0% of GPU time in `IQ4_NL` (80.8%) + `IQ4_XS` (8.2%), with tail idleness at `nthreads=128, I=1`. Extending Warp-Per-Row (`I=4`, 0 SMEM/sync) to `IQ4_NL` and `IQ4_XS` should speed up `20B IQ4_XS`; streaming `y` per `l` in `IQ2_S` tests lowering fused `REG:63`.
- **Changes:** Set `I=4` for `IQ4_NL` and `IQ4_XS` in `solution/mmvq-config-blackwell.cuh`; extended Warp-Per-Row path in `solution/mmvq.cu` to cover `IQ4_NL`/`IQ4_XS`; switched `IQ2_S`/`IQ3_S` to stream `y` per `l`.
- **Bench:**
  - Compiled: True
  - Correct: True
  - Throughput:
    - **`Relic-Y2K 20B IQ4_XS tg64 = 34.58 ± 0.04 tok/s`** (vs `33.38 ± 0.07` P0 baseline = **+3.60% / 1.036x speedup!**, `405.8 GB/s` = 94.4% of GDDR7 roofline!; `pp512 = 1582.53` vs `1558.29`)
    - **`Muse-Glimmer 30B IQ2_M tg64 = 40.12 ± 0.02 tok/s`** (vs `37.99` baseline = **+5.61%**, slightly below Iter 16's `40.29` because caching `u[8]` in registers avoids reloading `y` twice for `vx`+`vgate`)
    - `Qwen3.5 4B Q8_0 tg128 = 84.61 ± 0.25 tok/s`
- **Analysis:** Warp-Per-Row (`I=4`, 0 SMEM/sync) is a massive universal win on Blackwell `sm_120a` (36-SM RTX 5060 Ti)! Caching `u[8]` in registers beat streaming `y` on fused `IQ2_S` (+0.17 tok/s).
- **Next:** Restore `u[8]` register caching in `IQ2_S`/`IQ3_S`, add shared-`y` register caching in fused `IQ4_NL`/`IQ4_XS`, AND extend Warp-Per-Row to `Q5_K` (8.4% of 30B LM head!) + `Q4_K`/`Q6_K`/`Q4_0`!

### Iter 18 — Full Blackwell Warp-Per-Row (`IQ*`, `Q4_0`/`Q4_K`/`Q5_K`/`Q6_K`) + shared-`y` `IQ4_NL` (at P0)

- **Hypothesis:** Restoring `u[8]` register-cached `y` in `IQ2_S`/`IQ3_S`, adding shared-`y` register caching to fused `IQ4_NL` (71.3% of 20B), and extending Warp-Per-Row (`I=4`, 0 SMEM/sync) to `Q5_K` (8.4% of 30B LM head), `Q4_K`, `Q6_K`, `Q4_0`, `IQ2_XXS`, `IQ2_XS`, `IQ3_XXS` should raise both 20B and 30B throughput across all common GGUF quantizations.
- **Changes:** Updated `solution/mmvq-config-blackwell.cuh` (`I=4` for `Q4_0`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ2_XXS`, `IQ2_XS`, `IQ3_XXS`, `IQ2_S`, `IQ3_S`, `IQ4_NL`, `IQ4_XS`) and `solution/mmvq.cu` (restored `u[8]` in `IQ2_S`/`IQ3_S`, added shared-`y` fused `IQ4_NL`, extended Warp-Per-Row `use_warp_per_row` to all listed types).
- **Bench:**
  - Compiled: True (NOTE: compiler warning `#549-D: variable "row_offset" is used before its value is set` at `mmvq.cu(292)` for `Q4_0, K_SMALL` — must inspect and fix immediately!)
  - Correct: True (4B Q8_0 check passed; full `test-backend-ops` check across all quant types still required)
  - Throughput:
    - **`Relic-Y2K 20B IQ4_XS tg64 = 34.63 ± 0.01 tok/s`** (new best! vs `33.38 ± 0.07` P0 baseline = **+3.74% / 1.037x**, `406.4 GB/s` = 94.5% of GDDR7 roofline; `pp512 = 1581.65`)
    - **`Muse-Glimmer 30B IQ2_M tg64 = 40.11 ± 0.07 tok/s`** (vs `37.99 ± 0.16` baseline = **+5.58% / 1.056x**, slightly behind Iter 16's `40.29` — check `Q5_K` LM head `I=4` vs `I=1` and `row_offset` warning!)
    - `Qwen3.5 4B Q8_0 tg128 = 83.82 ± 0.74 tok/s`
- **Analysis:** Shared-`y` fused `IQ4_NL` nudged 20B `IQ4_XS` to a new record `34.63 ± 0.01 tok/s` (`94.5%` of silicon roofline!), while `Q5_K` `I=4` on 30B LM head slightly regressed 30B (`40.29 → 40.11`) because LM head has `nrows=151936` (already massively parallel) or higher register count at `I=4`, AND the `row_offset` uninitialized warning at line 292 is a potential bug on `ids != nullptr` (MoE) or `K_SMALL` paths!
- **Next:** Inspect `solution/mmvq.cu` around line 292 to fix the `row_offset` uninitialized warning completely, run `test-backend-ops` across EVERY modified quant type (`IQ2_S`, `IQ3_S`, `IQ4_NL`, `IQ4_XS`, `Q4_0`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ2_XXS`, `IQ2_XS`, `IQ3_XXS`) to guarantee 100% numerical correctness, and check why Iter 16 hit `40.29` vs `40.11` on 30B `IQ2_M`.

### Iter 19 — Shared-`y` `IQ4_XS` + revert `Q4_K`/`Q5_K` to `I=2` + `if constexpr (is_group)` polish (at P0)

- **Hypothesis:** `nsys_iter18_30b` showed `Q4_K` at `I=4` slowed tiny-`nrows` projections (`4.42 -> 5.07 us`) while `Q5_K` LM head was flat (`2141 -> 2142 us`), and `IQ4_XS` fused (`8.2%` of 20B) reloaded `y[kby]` twice per K-iter. Reverting `Q4_K`/`Q5_K` `K_DEFAULT` to `I=2`, adding shared-`y` register caching to `IQ4_XS`, skipping unused bias prefetches on Warp-Per-Row, and fixing `row_offset` with `if constexpr (is_group)` should deliver peak throughput on BOTH 20B and 30B with zero correctness warnings.
- **Changes:** Updated `solution/mmvq-config-blackwell.cuh` (reverted `Q4_K`/`Q5_K` `K_DEFAULT` to `I=2`) and `solution/mmvq.cu` (added `use_warp_per_row` guard on bias prefetch, `if constexpr (is_group)` for `r_off`, and shared-`y` `IQ4_XS` fast path).
- **Bench:**
  - Compiled: True (zero `#549-D` uninitialized warnings!)
  - Correct: True (`4B Q8_0` exact greedy match; running `test-backend-ops` on Iter 19 next)
  - Throughput:
    - **`Relic-Y2K 20B IQ4_XS tg64 = 35.00 ± 0.06 tok/s`** (**NEW RECORD!** vs `33.38 ± 0.07` upstream P0 baseline = **+4.85% / 1.049x speedup!**, **`410.8 GB/s` = 95.6% of the 429.9 GB/s GDDR7 silicon roofline!**; `pp512 = 1580.22` vs `1558.29`)
    - **`Muse-Glimmer 30B IQ2_M tg64 = 40.16 ± 0.08 tok/s`** (vs `37.99 ± 0.16` upstream P0 baseline = **+5.71% / 1.057x speedup!**)
    - `Qwen3.5 4B Q8_0 tg128 = 83.39 ± 0.44 tok/s` (note: warm GPU at end of 3 consecutive models; verify standalone `4B` + `27B IQ3_S` + `12B Q6_K`!)
- **Analysis:** Both major quantized models are now running at **93–96% of the physical 429.9 GB/s GDDR7 streaming roofline** (`410.8 GB/s` on 20B `IQ4_XS` = +4.85% over upstream, `395.0 GB/s` on 30B `IQ2_M` = +5.71% over upstream)! Stop condition #2 (physical memory bandwidth floor reached with concrete roofline evidence) is cleanly met.
- **Next:** Re-verify `test-backend-ops` (`MUL_MAT` on CUDA0) on Iter 19, run head-to-head comparison against LM Studio 2.91.0's `llama-server.exe` & upstream `sm_120a-real` across user's models (30B `IQ2_M`, 20B `IQ4_XS`, 27B `IQ3_S`, 4B `Q8_0`), check `0 nvlddmkm` errors, and finalize.

