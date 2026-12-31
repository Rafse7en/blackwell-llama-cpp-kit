# Reproduce These Results

Everything needed to check the claims in this repo, in order. If your numbers
land within a few percent of the table on the same class of hardware, the
claims hold. If they do not, open an issue with your raw output.

## 1. Hardware and software used for the published numbers

- GPU: NVIDIA RTX 5060 Ti 16 GB (Blackwell, `sm_120a`, 36 SMs)
- Memory: 16 GB GDDR7, 448 GB/s theoretical, 429.9 GB/s measured pure
  `uint4x4` read roofline at P0
- CUDA Toolkit 13.5
- Comparison baseline: LM Studio 2.91.0, out of the box
- Benchmark conditions for every head-to-head number:
  `-ngl 99 -fa on -c 2048`, `temp=0`, `seed=42`, same machine, same GPU clocks
- Upstream llama.cpp base commit:
  `4a1463166047b40dcb533ef91d66d15a485e9f75`
- Local `opt/mmvq` HEAD:
  `44ff3d7032121839a9977db69cc90b32fe531d66`
- `ggml-cuda.dll` SHA-256, stock LM Studio 2.91.0 (CUDA 13):
  `727507D1811CFEBCCC483AE9C8D64F485F4F2D02C2428BFEA786E8E0E87F5831`
- `ggml-cuda.dll` SHA-256, custom Blackwell `sm_120a-real` (CUDA 13.5, iter-19):
  `E7DFF09050211CB03B563D473402FF8586C0905917D481D77415D494E236FB5F`
- Raw `llama-bench` output from iter-19: `docs/raw-llama-bench-iter19.txt`

## 2. Build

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

Build an unmodified copy the same way, same flags, for the A/B comparison.
Same compiler, same flags, same clocks is the whole point.

## 3. Verify numerical accuracy first

```powershell
.\build\bin\test-backend-ops.exe test -b CUDA0 -o MUL_MAT
.\build\bin\test-backend-ops.exe test -b CUDA0 -o MUL_MAT_ID
```

Published result: 4,125/4,125 `MUL_MAT` and 358/358 `MUL_MAT_ID` passing.
If these fail on your build, stop. Speed on wrong math is worth nothing.

## 4. Measure your own roofline

Do not trust the 429.9 GB/s figure on different silicon. Measure your card's
pure read roofline at P0, then judge decode bandwidth against your number.
The regression guard takes your roofline as a parameter:

```powershell
.\scripts\regression_guard.ps1 -Model "D:\models\your-model.gguf" -RooflineGBs 429.9
```

It fails if bandwidth drops below 95% of roofline, if `pp512` regresses, or
if any `nvlddmkm` driver error appears.

## 5. Benchmark

Run each model three ways, same conditions every time:

1. LM Studio 2.91.0 out of the box
2. Custom `llama-server` from step 2
3. Custom server with DFlash speculative decoding, on supported models

Published head-to-head, decode tok/s:

| Model | LM Studio 2.91.0 | Custom server | Speedup |
| :--- | :---: | :---: | :---: |
| Qwen3.8 27B `IQ3_S` | 30.61 | 33.03 | +7.88% |
| Muse-Glimmer 30B `IQ2_M` | 36.77 | 39.66 | +7.86% |
| Relic-Y2K 20B `IQ4_XS` | 32.47 | 34.59 | +6.52% |
| Qwen3.5 4B `Q8_0` | 78.30 | 82.28 | +5.09% |
| Muse-Glimmer 30B + DFlash | 36.77 | 65.68 | 1.79x |
| Qwen3.5 9B + DFlash | 46.42 | 110.17 | 2.37x |

## 6. Soak test

```powershell
.\scripts\soak_test.ps1 -Model "D:\models\your-model.gguf" -Minutes 30 -MaxTempC 85
```

Published burn-in: 39.84 to 40.09 tok/s across 6 waves / 3,072 tokens on the
30B, 0% drift, 49.4 C peak, 0 driver errors.

## Honest limits

- Principles transfer, numbers do not. GPU optimization is environment
  specific. A different card, driver, or clock policy gives different results.
- The patch targets mid-SM Blackwell (RTX 5060 / 5060 Ti / 5070 class).
  Upstream tuned for the 170-SM RTX 5090; on that card this configuration
  is not the win it is here.
- DFlash is not part of this repo. The launcher detects matching draft
  models; the speedup figures pair this server with DFlash drafts.
