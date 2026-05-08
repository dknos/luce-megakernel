# Benchmark Results

All benchmarks are **batch size 1, single-stream decode**, targeting local inference on consumer hardware. This is the llama.cpp/Ollama use case, not multi-tenant serving.

## Hardware

| Machine | GPU/Chip | Memory |
|---------|----------|--------|
| Lucebox | NVIDIA RTX 3090 | 24GB VRAM |
| MacBook Pro | Apple M5 Max | 36GB Unified |

## RTX 3090: pp520 tg128

| Method | pp520 (tok/s) | tg128 (tok/s) |
|--------|:---:|:---:|
| **Megakernel** | **37,800** | **413** |
| llama.cpp BF16 | 11,247 | 267 |
| PyTorch HF | 7,578 | 108 |

### Speedups

| | vs llama.cpp | vs PyTorch |
|---|:---:|:---:|
| **Decode (tg128)** | **1.55x** | **3.8x** |

## RTX 5080 (sm_120a): prefill ATen refactor

Consumer Blackwell (GB203, 84 SMs). Sustained-state timing, 10 warmup + 10 timed iterations. `dec.reset()` inside each iteration. All numbers bf16 prefill, S tokens.

| S    | Pre-refactor ms | Post-refactor ms | Speedup |
|------|:---:|:---:|:---:|
| 32   | 48.67 | 37.84 | 1.29x |
| 128  | 64.74 | 33.50 | **1.93x** |
| 302  | 86.86 | 46.83 | **1.85x** |
| 512  | 130.20 | 77.46 | 1.68x |

**Root cause:** cuBLAS 12.8 on sm_120a dispatches bf16 GEMM to `magma_sgemmEx_kernel` (CUDA-core path, ~154us/call at S=302×2048×1024). cuBLASLt inherits the same dispatcher — neither `CUBLAS_GEMM_DEFAULT_TENSOR_OP`, `CUBLAS_COMPUTE_32F_FAST_16BF`, nor `cublasLtMatmulAlgoGetHeuristic` unlocks a tensor-core path for these shapes.

**Fix:** `cublas_bf16_gemm` now calls `at::mm_out` from ATen, which uses CUTLASS kernels bundled in libtorch (`cutlass_80_tensorop_bf16_s16816gemm_*`, ~13us/call). Self-contained — `#include <ATen/ATen.h>`, no new link deps since `torch_bindings.cpp` already links libtorch.

GEMM share of prefill time at S=302: 23ms → 3.6ms. `pf_deltanet_recurrence` is now the dominant cost (~34ms sustained, 16 blocks on 84 SMs — recurrent, hard to parallelize further).

Correctness: `bench_pp_tg.py` token-by-token match vs reference decode — **PASS**.

## Apple M5 Max

| Method | tok/s |
|--------|:---:|
| LM Studio (llama.cpp) BF16 | 229 |

## Power Efficiency (DVFS)

| Power Limit | Clock | Draw | tok/s | tok/J | vs Stock |
|---|---|---|---|---|---|
| 420W (stock) | 1980 MHz | 314W | 433 | 1.38 | baseline |
| 300W | 1935 MHz | 299W | 432 | 1.44 | 99.8% speed, 5% less power |
| **220W** | **1635 MHz** | **220W** | **411** | **1.87** | **95% speed, 30% less power** |
| 150W | 405 MHz | 150W | 194 | 1.29 | too aggressive |

Sweet spot: 220W, 1.87 tok/J.

## Methodology

- **Precision:** BF16 weights and activations, FP32 accumulation. No quantization. All baselines (llama.cpp, PyTorch HF) also run BF16 for apples-to-apples comparison.
- **Power measurement:** Accelerator power only via NVML energy counters (NVIDIA) and `powermetrics` (Apple Silicon), consistent with [Hazy Research's Intelligence Per Watt methodology](https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles). Total system draw is higher for both platforms.
- **Correctness:** `bench_pp_tg.py` includes an end-to-end correctness check, comparing megakernel output (prefill + decode) against a token-by-token reference decode path. Both must produce identical token sequences.
- **Warm-up:** One warm-up run before timed measurements. Timing uses `torch.cuda.synchronize()` barriers with `time.perf_counter()`.
- **llama.cpp version:** Latest release at time of testing, BF16 mode, default settings.

## What this doesn't measure

- Batched throughput (batch size > 1)
- Quantized model performance (INT4/INT8)
- Models larger than 0.8B parameters
- Multi-GPU or tensor-parallel setups
- Total system power (CPU, RAM, PSU losses)
