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

## Tested models

Measured on 2x MI50 32 GB (PCIe 4.0 x8/x8), Ryzen 9 9900X, ROCm 7.14, tag `mi50-20261215`.
"Stock" is upstream `master` at the same base commit, built the same way.

### Qwen4-35B-A3B — [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) `UD-Q4_K_XL`

Fits on one MI50 (23.3 GB of weights on the GPU). The n-gram engram table
(`per_layer_token_embd`, 11 GB) stays in host RAM, memory-mapped.

| One MI50 | Stock | This branch |
|---|---:|---:|
| Prefill, pp2048 (`-ub 1024`) | 1128 t/s | **1365 t/s** |
| Decode, tg128 | 75.6 t/s | **78.3 t/s** |
| Decode through the server with MTP (draft 2), greedy / thinking sampling | 95.7 / 87.9 t/s | **99.4 / 93.9 t/s** |

Decode against context depth (single stream, no MTP), with an f16 and a q8_0 KV cache:

| Depth | 0 | 16k | 64k | 128k | 256k |
|---|---:|---:|---:|---:|---:|
| f16 KV | 76.9 | 66.7 | 61.3 | 54.4 | 44.9 |
| q8_0 KV | 72.0 | 66.3 | 59.8 | 53.3 | 44.1 |
| q8_0 KV, stock | 71.9 | 58.4 | 37.0 | 23.8 | 13.3 |

Several agents at once (server, no MTP; MTP lowers total throughput under concurrency):

| Concurrent requests | 1 | 2 | 4 | 8 |
|---|---:|---:|---:|---:|
| Total decode, one MI50 | 74 | 120 | 169 | 186 t/s |
| Per request | 76 | 61 | 45 | 25 t/s |

- Context on one card with 8 slots: 256k in total with an f16 KV cache, 384k with q8_0.
- `-sm tensor` over both cards fits 512k (f16) but adds no throughput, neither for one
  request nor for several. Two independent servers, one per card, double the throughput
  (8 requests: 343 t/s in total, 45 t/s each); route each agent to the same server so its
  prompt cache is reused.

One user, lowest latency:

```sh
llama-server -m Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf -ngl 999 -fa on \
    -ot per_layer_token_embd=CPU --jinja -c 131072 \
    -md mtp-Qwen4-35B-A3B-Q8_0.gguf -ngld 999 --spec-type draft-mtp --spec-draft-n-max 2
```

Several agents per card (one server per GPU, `HIP_VISIBLE_DEVICES=0` / `1`):

```sh
llama-server -m Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf -ngl 999 -fa on \
    -ot per_layer_token_embd=CPU --jinja -np 8 --kv-unified -c 393216 -ctk q8_0 -ctv q8_0 \
    --cache-ram 2048   # host-RAM prompt cache per server; size it to your RAM
```

### Qwen3.8-27B — `UD-Q4_K_XL`, both cards with `-sm tensor`

| | Stock | This branch |
|---|---:|---:|
| Prefill, pp2048 | 450 t/s | **619 t/s** |
| Decode, tg128 | 41.6 t/s | 41.6 t/s |

Castagna Veloce itself still prefills about 8 % faster (676 t/s) and decodes about 5 % faster
(43.8 t/s) on this model: its P2P all-reduce and its dense decode kernels are not in this
series yet.

## Build

```sh
cmake -S . -B build -DGGML_HIP=ON -DAMDGPU_TARGETS=gfx906 -DGPU_TARGETS=gfx906 \
      -DCMAKE_BUILD_TYPE=Release -DGGML_HIP_NO_VMM=ON -DGGML_HIP_GRAPHS=ON -DGGML_CUDA_FA=ON
cmake --build build -j --target llama-server llama-bench test-backend-ops
```

Tested with ROCm 7.14 (`mixa3607/rocm-gfx906:7.14-complete`). Upstream's usage documentation
applies unchanged: see [README-org.md](README-org.md), upstream's README.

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
