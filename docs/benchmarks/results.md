# Measured Benchmarks

All numbers below are real empirical measurements — zero synthetic estimates.

## 1. Apple M3 (16 GiB Unified Memory, macOS arm64, Blood `0.0.30`, `--opt 3`)

### Dense FP32 MatMul Throughput

| Size | Pure Blood `4×8` SIMD (`caps: []`) | Apple M3 Metal + MPS (Host Copy) | Apple M3 Metal + MPS (Resident VRAM) | Apple Accelerate AMX (CBLAS) |
|---|---:|---:|---:|---:|
| `256 × 256` | 1.11 ms (**30.10 GFLOP/s**) | 0.34 ms (**99.06 GFLOP/s**) | **0.09 ms (354.35 GFLOP/s)** | **0.02 ms (1,404 GFLOP/s)** |
| `512 × 512` | 3.82 ms (**70.22 GFLOP/s**) | 0.79 ms (**340.37 GFLOP/s**) | **0.45 ms (601.38 GFLOP/s)** | **0.17 ms (1,620 GFLOP/s)** |
| `1024 × 1024` | — | 1.96 ms (**1,095 GFLOP/s**) | **1.26 ms (1,701 GFLOP/s)** | 1.40 ms (**1,532 GFLOP/s**) |

### Activation Memory Planner (12-Layer Transformer: `B=2, D=512, H=8, D_ff=1536, V=8192`)

| Context Length | Naive Eager (PyTorch-style) | After Operator Fusion | Marrow Checkpointed Training | Marrow Inference Arena |
|---|---:|---:|---:|---:|
| `T = 128` | 178.50 MiB | 122.50 MiB | **58.50 MiB (-67.2%)** | **8.50 MiB (-95.2%)** |
| `T = 512` | 1,002.00 MiB | 490.00 MiB | **234.00 MiB (-76.7%)** | **34.00 MiB (-96.6%)** |
| `T = 1024` | 2,772.00 MiB | 980.00 MiB | **468.00 MiB (-83.1%)** | **68.00 MiB (-97.6%)** |

### Footprint & End-to-End Workloads
- **Release Binary Size:** `604 KiB` (vs ~1.5 GiB PyTorch + LibTorch install — **~2,500× smaller**).
- **Peak Process RSS:** `6.45–15.84 MiB` across MLP, CNN, and MarrowGPT training (vs ~350–600 MiB baseline for `python3 -c "import torch"`).
- **MarrowGPT (`2L/4H/d=64`, 86.6K params):** `42,711 tok/s` (`9.23 MiB` Peak RSS), `Q8_0` post-training compression `338.25 KiB -> 102.14 KiB` (**3.31× smaller**).

## 2. NVIDIA RTX 3060 12 GB (Ubuntu 22.04 / WSL2, CUDA 13.0, Clang 18.1.8)

Community baseline reported in [Issue #1](https://github.com/SyedMuzamilM/marrow/issues/1) (at `58a2b69`, prior to PR #3's dynamic `cuBLAS`, `64×64` tiled CUDA kernel, `GpuBuffer` resident VRAM, and `4×8` SIMD upgrades):

| Size | Initial `16×16` Host-Copy CUDA (`58a2b69`) | Initial Pure SIMD (`58a2b69`) |
|---|---:|---:|
| `256 × 256` | 0.42 ms (79.9 GFLOP/s) | 5.02 ms (6.7 GFLOP/s) |
| `512 × 512` | 1.20 ms (223.7 GFLOP/s) | 39.5 ms (6.8 GFLOP/s) |
| `1024 × 1024` | 4.75 ms (452.1 GFLOP/s) | — |

PR #3 added runtime-loaded **`cuBLAS`**, **`64×64` register-tiled CUDA SGEMM**, **persistent `GpuBuffer` resident VRAM**, and **`4×8` SIMD** to close the host-transfer and kernel gap directly. Re-runs on NVIDIA hardware are welcome via GitHub issues!

## 3. LLM KV-Cache Inference (Linux x86_64, 4 vCPU Intel Xeon @ 2.00 GHz, AVX2/FMA/AVX-512, Blood `0.0.30`, `--opt 3`)

Measured with `BLOOD_CPU=native blood build marrow.main -o target/marrow --opt 3` (`1.3 MiB` standalone binary) using `./target/marrow bench-llm` (32-token batched prefill -> autoregressive KV-cache decode):

| Model Preset | Quant / KV | Weight Size | Peak RSS | Prefill (32 tok) | Decode Throughput | Latency / tok | Decode Heap Allocs |
|---|---|---:|---:|---:|---:|---:|---:|
| **Llama-15M** (`6L, D=288, FF=768, V=32K`) | `FP32` / `F32` | 57.95 MiB | 72.06 MiB | **887.71 tok/s** (36.05 ms TTFT) | **168.94 tok/s** | 5.92 ms/tok | **0** |
| **Llama-15M** (`6L, D=288, FF=768, V=32K`) | `Q8_0` / `F32` | 16.31 MiB | 104.38 MiB* | **992.06 tok/s** (32.26 ms TTFT) | **263.23 tok/s** | 3.80 ms/tok | **0** |
| **Llama-15M** (`6L, D=288, FF=768, V=32K`) | `Q4_0` / `Q8` | **9.07 MiB** | **42.39 MiB** | **978.12 tok/s** (32.72 ms TTFT) | **323.05 tok/s** | **3.10 ms/tok** | **0** |
| **Llama-42M** (`8L, D=512, FF=1408, V=32K`) | `Q8_0` / `F16` | 45.17 MiB | 81.81 MiB | **336.50 tok/s** (95.10 ms TTFT) | **116.79 tok/s** | 8.56 ms/tok | **0** |
| **Llama-42M** (`8L, D=512, FF=1408, V=32K`) | `Q4_0` / `F16` | **25.11 MiB** | **74.00 MiB** | **312.35 tok/s** (102.45 ms TTFT) | **121.02 tok/s** | **8.26 ms/tok** | **0** |
| **Llama-110M** (`12L, D=768, FF=2048, V=32K`) | `FP32` / `F16` | 417.82 MiB | 445.48 MiB | 117.87 tok/s (271.49 ms TTFT) | 31.48 tok/s | 31.77 ms/tok | **0** |
| **Llama-110M** (`12L, D=768, FF=2048, V=32K`) | `Q8_0` / `F16` | 117.57 MiB | 147.85 MiB | **146.17 tok/s** (218.93 ms TTFT) | **52.32 tok/s** | **19.11 ms/tok** | **0** |
| **Llama-110M** (`12L, D=768, FF=2048, V=32K`) | `Q4_0` / `Q8` | **65.35 MiB** | **110.05 MiB** | **158.47 tok/s** (201.93 ms TTFT) | **61.73 tok/s** | **16.20 ms/tok** | **0** |
| **TinyLlama-1.1B-Chat-v1.0** *(live HF GGUF)* | `Q4_0`+`Q6_K` / `F16` | **687.23 MiB** | 1,301.27 MiB | **17.55 tok/s** (56 tok) | **12.85 tok/s** | **77.83 ms/tok** | **0** |
| **TinyLlama-1.1B-Chat-v1.0** *(live HF GGUF)* | `Q4_0`+`Q6_K` / `Q8` | **687.23 MiB** | 1,301.34 MiB | **17.32 tok/s** (28 tok, **2.95s par load**) | **12.09 tok/s** | 82.73 ms/tok | **0** |
| **Qwen2.5-1.5B-Instruct** *(live HF GGUF)* | `Q4_0`+`Q6_K` / `F16` | **1,170.97 MiB** | 2,230.57 MiB | **11.15 tok/s** (22 tok) | **9.54 tok/s** | **104.84 ms/tok** | **0** |

*\*`Q8_0` on Llama-15M was measured inside a `--quant all` sweep process whose high-water mark included the prior `FP32` run; isolated `Q4_0` runs in `42.39 MiB` Peak RSS (`0.91 MiB` Q8 KV-cache). Live TinyLlama-1.1B runs use `23.38 MiB` Q8 KV-cache vs `44.00 MiB` F16 / `88.00 MiB` FP32 (`2.95s` parallel multi-core mmap load). Baseline `marrow doctor` startup RSS is `1.65 MiB`.*

To compare directly against PyTorch on your own CPU, Apple Silicon, or NVIDIA GPU, run:

```bash
python3 scripts/bench_vs_pytorch.py --size 1.1b --dtype fp32 --marrow-bin ./target/marrow
```

## 4. Marrow `v0.0.3` Architectural Benchmarks (Apple M3, 8 CPU threads + Metal GPU, Blood `0.0.30`, `--opt 3`)

Measured with `./target/marrow bench-v3`, `./target/marrow bench-llm --size 15m --quant all --kv-q8`, and `./target/marrow train-gpt --backend accel --optim scale --inplace`:

### Quantization, SpinQuant Hadamard Outlier Smoothing & BitNet b1.58 (`512 × 1024`, LLM outlier channels)

| Format | Weight Size | Compression | Outlier SQNR | Multi-Core CPU GEMV |
|---|---:|---:|---:|---:|
| `FP32` (baseline) | 2,048.00 KiB | 1.00× | ∞ | baseline |
| `Q4_0` (5.00 bpw) | 320.00 KiB | 6.40× | 13.41 dB | **31.52 µs** (`u8x32.usdot`) |
| **OCP `MXFP4`** (4.25 bpw) | **272.00 KiB** | **7.53×** | **18.02 dB** | 62.89 µs (Metal/CUDA JIT ready) |
| **OCP `MXFP4` + SpinQuant FWHT** | **272.00 KiB** | **7.53×** | **19.92 dB (+6.51 dB vs Q4_0)** | zero runtime weight overhead |
| **BitNet `b1.58` TL1 LUT** | **130.00 KiB** | **15.75×** | ternary `{-1, 0, +1}` | **45.76 µs** (multiply-free LUT) |

### End-to-End Llama-15M Quantized Sweep (`Apple M3`, 8 threads, `Q8` KV-cache, 0 decode heap allocs)

| Format | Weight Size | Prefill (32 tok) | Decode (32 tok) | Decode Heap Allocs |
|---|---:|---:|---:|---:|
| `FP32` | 57.95 MiB | 4,204.69 tok/s | 673.91 tok/s | **0** |
| `F16` | 28.98 MiB | 4,362.74 tok/s | 602.68 tok/s | **0** |
| `Q8_0` | 16.31 MiB | **4,534.18 tok/s** | 1,148.33 tok/s | **0** |
| `Q4_0` | 9.07 MiB | 3,893.18 tok/s | **1,224.74 tok/s** | **0** |
| **`MXFP4`** | **7.71 MiB (7.52×)** | 3,107.32 tok/s | 468.30 tok/s | **0** |
| **`BitNet b1.58`** | **3.83 MiB (15.13×)** | 1,505.64 tok/s | **891.12 tok/s** | **0** |

### Attention, KV Cache, MoE, Zero-Copy Loading & Near-SGD Training

- **Multi-Head Latent Attention (MLA) Matrix Absorption**: DeepSeek-V3 ratios cut KV cache from `40,960 B/tok` (MHA) to **`1,152 B/tok`** (`35.56×` / ~93–97% savings); absorbed decode runs in **`68.52 µs/tok`** with **0 heap allocs** and `< 1e-4` parity vs decompressed MLA.
- **Paged KV Pool + 2-bit Hadamard `TurboQuant` + Radix Prefix Reuse**: Compressing 3 cold pages to `ColdTurboQ2` cuts active 64-token KV payload from `64.00 KiB` (F16) to **`23.50 KiB`** (**2.72× smaller than F16 / 5.44× smaller than FP32**), with `> 0.90` attention cosine similarity and **0 heap allocs**.
- **Sparse MoE (`16E / top-2` + 1 shared expert, `F16` shared + `MXFP4` routed)**: **`218.04 µs/tok`**, skipping **70.55%** of layer weight bandwidth per token with **0 heap allocs**. Heterogeneous static planner places `DeepSeek-MLA-MoE-236B-A21B` (`9.80%` active) onto a 24 GiB GPU + 128 GiB RAM workstation with only **`270 MiB`** MLA KV cache at 4K context.
- **Zero-Copy 128-Byte Aligned Safetensors `mmap`**: Loads a `28.98 MiB` 15M F16 model in **`4.49 ms` (`6.30 GiB/s`)**.
- **Near-SGD Training (`4-Layer MarrowGPT` + `O(1)` Layer-Wise In-Place Backward)**:
  - `AdamW`: `1,316.50 KiB` optimizer state | `658.25 KiB` peak grad
  - `Lion`: `658.25 KiB` optimizer state (`-50.0%`)
  - **`APOLLO-Mini + In-Place`**: **`14.57 KiB` optimizer state (`-98.89%`)** | **`160.50 KiB` peak grad (`-75.62%`)**
  - **`SCALE + In-Place`**: **`8.00 KiB` optimizer state (`-99.39%`, 0 bytes on hidden blocks!)** | **`160.50 KiB` peak grad (`-75.62%`)** | Full 2L MarrowGPT converges to Shakespeare in **`8.53 MiB` Peak Process RSS** (`44,300 tok/s`)!

## 5. Honest Hardware-Floor Note

No ML framework can bypass physical silicon ceilings (peak GPU TFLOP/s, DRAM bandwidth, or PCIe transfer latency). Where Marrow achieves multi-order-of-magnitude gains over PyTorch is in **runtime footprint (~1,000×–2,500× smaller binary, `1.65 MiB` cold-start RSS vs ~350–600 MiB for `import torch`, zero Python/interpreter dispatch overhead, zero steady-state decode heap allocations, 4×–50× lower process RSS)** and **memory-bandwidth-bound LLM decode (1.96× faster quantized Q4_0/Q8-KV decode vs FP32 on Llama-110M via N-blocked `u8x32.usdot` SIMD GEMV + shared activation pre-quantization + 4×-compressed Q8 KV-cache)**, while matching hardware-peak compute through **Apple MPS**, **NVIDIA cuBLAS**, **Apple Accelerate AMX**, and **zero-copy resident GPU buffers**.
