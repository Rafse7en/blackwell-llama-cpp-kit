# Blackwell (`sm_120a`) `llama.cpp` Kernel & Inference Toolkit

![Blackwell sm_120a benchmark: custom kernels vs LM Studio 2.91.0](blackwell-kit-hero.gif)

Hardware-specific CUDA 13.5 `mmvq` decode kernel optimizations for mid-SM NVIDIA Blackwell GPUs (RTX 5060 / 5060 Ti / 5070), plus reusable Windows benchmarking, regression-guard, thermal soak-test, and Python `llama-server` management tools.

---

## Why This Exists

Upstream `llama.cpp`'s Blackwell `mmvq` decode configuration (`mmvq-config-blackwell.cuh`) was tuned for a 170-SM RTX 5090 (`I=1` row/block). On a **36-SM RTX 5060 Ti (16 GB GDDR7, 448 GB/s theoretical / 429.9 GB/s measured pure `uint4×4` read roofline at `P0`)**, that configuration leaves warps idle on tail iterations, pays unnecessary shared-memory reduction overhead, and executes software-emulated `LOP3.LUT` sign-negation on `IQ2_S` / `IQ3_S`.

![Warp per row: upstream config vs White Rabbit](blackwell-kit-kernel-diagram.png)

### What the Kernel Patch Changes (`patches/blackwell-sm120a-mmvq.patch`)
1. **Warp-Per-Row Scheduling (`nthreads=128, I=4`, `0 B` SMEM, `0 __syncthreads()`):** Each of the 4 warps in a block independently owns 1 output row across `IQ2_S`, `IQ3_S`, `IQ4_NL`, `IQ4_XS`, `IQ2_XXS`, `IQ2_XS`, `IQ3_XXS`, `Q4_0`, and `Q6_K`.
2. **4-Instruction Carry-Free Sign Bit-Hack (`IQ2_S` & `IQ3_S`):** Replaces emulated `__vcmpne4` / `__vsub4` with `b = (n * 0x00204081u) & 0x01010101u; (gp ^ (b * 0xFFu)) + b` + `__ldg` grid loads, cutting `LOP3.LUT` instructions by >50% with zero shared-memory overhead.
3. **Shared-`y` Register Caching:** Loads `block_q8_1` activations once in registers and reuses them across both `vx` (`up`) and `vgate` (`gate`) in fused SwiGLU/GeGLU FFN kernels (`IQ2_S`, `IQ3_S`, `IQ4_NL`, `IQ4_XS`).

### Verified Results (RTX 5060 Ti 16 GB, CUDA 13.5, `sm_120a-real`, Full `P0`)
- **Pure kernel speedup over upstream `llama.cpp` `sm_120a-real` (same compiler, flags, and clocks):**
- **Upstream `llama.cpp` base commit:** `4a1463166047b40dcb533ef91d66d15a485e9f75`
  - 30B `IQ2_M` (`tg64`): `37.99 → 40.16 tok/s` (**+5.7%**, fused `IQ2_S` kernel **+12.0%** faster per Nsight Systems) *(Note: Iter 16 peaked at `40.29 ± 0.14 tok/s` on 30B before adding shared-`y` `IQ4_XS` and the `is_group` fix; Iter 19 ships as the best all-around commit because it pushes 20B `IQ4_XS` to `35.00 tok/s` while staying within 0.3% / run variance on 30B.)*
  - 20B `IQ4_XS` (`tg64`): `33.38 → 35.00 tok/s` (**+4.85%**, **410.8 GB/s = 95.6%** of the `429.9 GB/s` GDDR7 roofline)
- **Head-to-head vs. LM Studio 2.91.0 (same machine, same GPU clocks, same `-ngl 99 -fa on -c 2048`, `temp=0`, `seed=42`):** the custom `llama-server.exe` wired into White Rabbit is **5.1% to 7.9% faster** than LM Studio 2.91.0 out of the box, and **1.79× to 2.37× faster** with **⚡ DFlash Speculative Decoding** on supported models:

| Model | LM Studio 2.91.0 | White Rabbit (`sm_120a` server) | Speedup |
| :--- | :---: | :---: | :---: |
| **Qwen3.8 27B `IQ3_S`** | `30.61 tok/s` | **`33.03 tok/s`** | **+7.88%** (`1.079×`) |
| **Muse-Glimmer 30B `IQ2_M`** | `36.77 tok/s` | **`39.66 tok/s`** | **+7.86%** (`1.079×`) |
| **Relic-Y2K 20B `IQ4_XS`** | `32.47 tok/s` | **`34.59 tok/s`** | **+6.52%** (`1.065×`) |
| **Qwen3.5 4B `Q8_0`** | `78.30 tok/s` | **`82.28 tok/s`** | **+5.09%** (`1.051×`) |
| **Muse-Glimmer 30B + ⚡ DFlash** | `36.77 tok/s` *(no DFlash)* | **`65.68 tok/s`** | **+78.6%** (`1.79×`) |
| **Qwen3.5 9B + ⚡ DFlash** | `46.42 tok/s` *(baseline)* | **`110.17 tok/s`** | **+137.3%** (`2.37×`) |
- **Numerical verification (`test-backend-ops` on CUDA0):**
  - `4,125 / 4,125` `MUL_MAT` tests passed
  - `358 / 358` `MUL_MAT_ID` (MoE) tests passed

---

## Before You Touch a Kernel: Check for a `P1` PowerMizer Cap (+31% Bandwidth)

Iterations 1-7 in `docs/ITERATIONS.md` chased a ghost: five completely different CUDA kernel designs all hit an identical ceiling at `69.1-69.4 tok/s` on 4B `Q8_0`. A pure `uint4x4` GDDR7 read probe revealed why: a post-reboot NVIDIA PowerMizer registry override (`PowerMizerEnable` / `PowerMizerLevel=1` / `PerfLevelSrc=0x2222`) had locked the card into degraded **`P1` (`328.1 GB/s`)** instead of **`P0` (`14,201 MHz`, `429.9 GB/s`)**.

Removing those keys and resetting clocks (`nvidia-smi -rgc -rmc -pl 180`) immediately jumped raw GDDR7 bandwidth by **+31.0%** (`328.1 → 429.9 GB/s`) and 4B `Q8_0` decode from `70.48 → 85.02 tok/s` (+20.6%) *before* any kernel edits. Always verify `nvidia-smi --query-gpu=pstate,clocks.mem --format=csv` hits `P0` under load before benchmarking kernels.

---

## Blackwell Compatibility

Compiles and runs on all Blackwell GPUs: RTX 5060, 5060 Ti, 5070, 5070 Ti, 5080, 5090. The difference is which optimizations help every card and which are tuned for mid-SM cards.

Helps all Blackwell (`sm_120a`) GPUs, 5060 through 5090:
- 4-instruction carry-free sign bit-hack on `IQ2_S` / `IQ3_S`, cuts `LOP3.LUT` instructions by over 50%
- Shared-`y` fused SwiGLU register caching (`IQ2_S`, `IQ3_S`, `IQ4_NL`, `IQ4_XS`)
- Eliminated shared-memory reduction and `__syncthreads()` overhead

Tuned for mid-SM Blackwell (RTX 5060 / 5060 Ti / 5070, roughly 30 to 48 SMs):
- Warp-Per-Row (`I=4` rows/block). On a 36-SM 5060 Ti, `nrows / 4` still saturates all 36 SMs while cutting tail-warp idleness. On a 170-SM RTX 5090, `I=4` works and passes every test, but on smaller layers (`nrows ≤ 4096`) it launches 4x fewer blocks, so 5090 owners should benchmark `I=4` against upstream `I=1` on their own card.

Datacenter Blackwell (`sm_100` / B200) and GB10 (`sm_121`): the kernel code is portable. Change `-DCMAKE_CUDA_ARCHITECTURES=120a-real` to `100a-real` or `121a-real` at build time.

In short: compatible across Blackwell, biggest guaranteed speedup on mid-range cards where upstream's 5090-tuned defaults leave the most on the table.

## Contents

| Path | Description |
| :--- | :--- |
| `patches/blackwell-sm120a-mmvq.patch` | Clean `git diff` against upstream `llama.cpp` (`mmvq.cu` + `mmvq-config-blackwell.cuh`). |
| `patches/mmvq.cu` & `mmvq-config-blackwell.cuh` | Full modified CUDA kernel files for direct inspection. |
| `docs/ITERATIONS.md` | Full 19-iteration optimization log (wins, Nsight Systems findings, and 13 failed experiments). |
| `docs/REPRODUCE.md` | Step-by-step reproduction: build, accuracy check, roofline, benchmark, soak. |
| `scripts/regression_guard.ps1` | Automated `llama-bench` gate: fails if bandwidth < 95% of your roofline, `pp512` regresses, or any `nvlddmkm` driver error occurs. |
| `scripts/soak_test.ps1` | Sustained multi-wave thermal, power, P-state, clock, and `nvlddmkm` stability soak test with CSV logging and auto-abort at 85 °C. |
| `scripts/launch_llama_server.ps1` | Interactive GGUF model picker that auto-detects matching DFlash draft models and launches `llama-server.exe`. |
| `scripts/llama_engine.py` | Zero-dependency pure-Python GGUF header metadata reader (reads native max context, layer count, MoE expert count in ~2 ms/file) + `llama-server.exe` lifecycle manager + unified ring-buffer debugger. |
| `GITHUB_DETAILS.md` | Ready-to-paste GitHub repo name, description, topics, release notes, and publish commands. |

---

## Quick Start: Applying the Patch & Building

```powershell
git clone https://github.com/ggml-org/llama.cpp.git
cd llama.cpp
git apply path\to\patches\blackwell-sm120a-mmvq.patch

cmake -B build -G Ninja `
  -DCMAKE_BUILD_TYPE=Release `
  -DGGML_CUDA=ON `
  -DCMAKE_CUDA_ARCHITECTURES=120a-real `
  -DGGML_CUDA_FA_ALL_QUANTS=ON `
  -DGGML_CUDA_F16=ON `
  -DGGML_NATIVE=ON

cmake --build build --target llama-server llama-bench test-backend-ops -j 12
```

### Verify Numerical Accuracy
```powershell
.\build\bin\test-backend-ops.exe test -b CUDA0 -o MUL_MAT
.\build\bin\test-backend-ops.exe test -b CUDA0 -o MUL_MAT_ID
```

### Run Regression Guard & Soak Test
```powershell
# Adjust -RooflineGBs to your GPU's measured GDDR bandwidth and pass your GGUF path
.\scripts\regression_guard.ps1 -Model "D:\models\your-model.gguf" -RooflineGBs 429.9

# 30-minute sustained thermal & stability soak test
.\scripts\soak_test.ps1 -Model "D:\models\your-model.gguf" -Minutes 30 -MaxTempC 85
```

---

## License

MIT License (scripts, docs, and tooling). The `llama.cpp` kernel patch follows `llama.cpp`'s upstream MIT license.
