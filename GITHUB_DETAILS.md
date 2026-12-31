# GitHub Repository Field Details (Ready to Copy-Paste)

Use these fields when creating a new public repository on GitHub (`https://github.com/new`).

---

## 1. Repository Name
```text
blackwell-llama-cpp-kit
```
*(Alternatives: `rtx50-llama-cpp-mmvq-opt`, `llama-cpp-sm120a-toolkit`)*

---

## 2. Short Description (GitHub "About" Box — 148 chars)
```text
Blackwell (sm_120a) CUDA 13.5 mmvq kernel optimizations for llama.cpp (+5–8% decode) + regression guard, soak test, DFlash launcher & GGUF manager.
```

---

## 3. Topics / Tags (Paste into GitHub "Topics")
```text
llama-cpp
cuda
blackwell
sm-120a
rtx-5060-ti
gpu-optimization
speculative-decoding
dflash
gguf
local-llm
inference
windows
```

---

## 4. Suggested License
- **MIT License** (compatible with upstream `llama.cpp` and lets anyone freely reuse the patch, scripts, and Python GGUF reader).

---

## 5. Initial Release Details (v1.0.0)

**Tag:** `v1.0.0`  
**Release Title:** `v1.0.0 — Blackwell sm_120a Warp-Per-Row Kernel Patch & Inference Toolkit`

**Release Notes:**
```markdown
First public release of the Blackwell (`sm_120a`) `llama.cpp` kernel optimization patch and Windows inference toolkit.

### Highlights
- **CUDA 13.5 `sm_120a` `mmvq.cu` patch:** Warp-Per-Row (`nthreads=128, I=4`, 0 SMEM, 0 `__syncthreads()`), 4-instruction carry-free sign bit-hack (`IQ2_S`/`IQ3_S`), and shared-`y` fused SwiGLU register caching (`IQ2_S`, `IQ3_S`, `IQ4_NL`, `IQ4_XS`).
- **Verified accuracy:** `4,125/4,125` `MUL_MAT` and `358/358` `MUL_MAT_ID` tests passing on CUDA0 (`test-backend-ops`).
- **Measured speedups (RTX 5060 Ti 16 GB, full `P0`):**
  - `+4.85%` to `+5.7%` pure kernel gain over upstream `llama.cpp` `sm_120a-real` (`95.6%` of measured `429.9 GB/s` GDDR7 roofline).
  - `+5.1%` to `+7.9%` over LM Studio 2.91.0 CUDA 13 across 4B–30B GGUFs.
  - `1.79×`–`2.37×` past memory roofline using DFlash speculative decoding.
- **Reusable tooling:** `regression_guard.ps1`, `soak_test.ps1`, `launch_llama_server.ps1` (auto-DFlash), `llama_engine.py` (pure-Python GGUF metadata reader + `llama-server` supervisor), and the full 19-iteration `ITERATIONS.md` log.
```

---

## 6. Quick Commands to Publish This Folder to GitHub

After unzipping `blackwell-llama-cpp-kit.zip`:

```powershell
cd blackwell-llama-cpp-kit
git init
git add .
git commit -m "Initial commit: Blackwell sm_120a llama.cpp kernel patch & toolkit"
git branch -M main
git remote add origin https://github.com/<YOUR_USERNAME>/blackwell-llama-cpp-kit.git
git push -u origin main
```
