# llama.cpp for AMD MI50 / MI60 (gfx906)

This branch is upstream [llama.cpp](https://github.com/ggml-org/llama.cpp) `master` plus a short
series of patches for the AMD Instinct MI50 / MI60 (`gfx906`, GCN 5.1, wave64, no matrix cores).
It is not a separate project: it is rebased onto upstream `master` regularly, and each sync is
tagged `mi50-YYYYMMDD`. Patches that are small and general enough are meant to go upstream, so
the series should shrink over time.

Everything below is a CUDA/HIP backend change. Every feature can be switched off with an
environment variable, so a regression after a sync can be isolated without rebuilding.

## What is in the series

| Feature | Origin | Switch (default on) | Measured on MI50 |
|---|---|---|---|
| GCN Q8_0 / K-quant prefill GEMMs, dense | Castagna Veloce | `GGML_CUDA_GCN_GEMM`, `GGML_CUDA_GCN_KQ` | Qwen3.8-27B TP2 pp2048 450 → 619 t/s |
| GCN K-quant MoE GEMM, prefill | Castagna Veloce | `GGML_CUDA_GCN_KQ_MOE` | Qwen4-35B-A3B pp2048 1220 → 1365 t/s (1 GPU) |
| Row-lane MoE decode kernels (q4_K / q5_K experts, ≤ 8 tokens) | Castagna Veloce | `GGML_CUDA_MOE_ROWLANE` | Qwen4 tg +0.3–1 %, pp8 +6–9 % |
| Row-lane MUL_MAT_ID for short q6_K expert rows | this branch | `GGML_CUDA_GCN_MOE_DOWN` | expert down 25.9 → 14.4 µs, Qwen4 tg +1.8 % |
| Sparse flash attention for a quantized KV cache at decode | this branch | `GGML_CUDA_GCN_FA_QSPARSE` | Qwen4 q8_0 KV at 128k: 24 → 53 t/s |
| Skipped expert slots (id -1) in the imported kernels | this branch | – (correctness) | test-backend-ops MUL_MAT_ID 1518/1518 |

Each commit message carries its measurements and the tests it passed. The imported Castagna
Veloce sources are in one verbatim commit (`ggml-cuda: import Castagna Veloce …`), followed
by a separate commit with the adaptations, so the origin of every line can be checked.

## Build

```sh
cmake -S . -B build -DGGML_HIP=ON -DAMDGPU_TARGETS=gfx906 -DGPU_TARGETS=gfx906 \
      -DCMAKE_BUILD_TYPE=Release -DGGML_HIP_NO_VMM=ON -DGGML_HIP_GRAPHS=ON -DGGML_CUDA_FA=ON
cmake --build build -j --target llama-server llama-bench test-backend-ops
```

Tested with ROCm 7.14 (`mixa3607/rocm-gfx906:7.14-complete`). Upstream's usage documentation
applies unchanged: see [README.md](README.md).

## Checks after every sync

1. `test-backend-ops` (MUL_MAT, MUL_MAT_ID, FLASH_ATTN_EXT) on the GPU against the CPU.
2. KL divergence against stock upstream `master`, with the branch's features on and off.
3. `llama-bench` and a server run against the previous tag.

## Acknowledgements

- [llama.cpp and ggml](https://github.com/ggml-org/llama.cpp), the base of everything here.
- [Castagna Veloce](https://github.com/benpeterson40/castagna-veloce) (`benpeterson40`) for the
  GCN K-quant prefill GEMMs, the expert-grouped MoE GEMM and the row-lane MoE decode kernels,
  imported from 3483d46 (MIT, Copyright (c) 2026 Ben Peterson).
- [Unsloth](https://huggingface.co/unsloth) for the Qwen4-35B-A3B GGUFs and the MTP draft head
  used for testing.

## AI assistance

Parts of this branch (the ports, adaptations, new kernels and measurements) were made with the
help of Claude (Anthropic); those commits carry a `Co-Authored-By: Claude` trailer. All changes
were reviewed and tested on MI50 hardware before being committed.
