# Marrow

[![License: MIT](https://img.shields.io/badge/License-MIT-crimson.svg)](LICENSE)
[![Built with Blood](https://img.shields.io/badge/Built%20with-Blood%200.0.30-darkred.svg)](https://github.com/anomalyco/blood/releases/tag/v0.0.30)
[![Backends](https://img.shields.io/badge/Backends-Metal%20%7C%20CUDA%20%7C%20AMX%20%7C%20SIMD-black.svg)](#workspace-packages)

**License:** [MIT](LICENSE) · **Toolchain:** [Blood `0.0.30`](https://github.com/anomalyco/blood/releases/tag/v0.0.30) · **Repository:** [`SyedMuzamilM/marrow`](https://github.com/SyedMuzamilM/marrow)

> [!NOTE]
> Marrow is an early, experimental machine learning framework written in pre-alpha Blood `0.0.30`. Core tensor, quantization, graph compiler, and neural network packages declare `caps: []` (zero OS/network/FFI access enforced at compile time), while native GPU/BLAS acceleration is isolated inside `pkg/marrow_gpu`.
>
> **Documentation:** See [`docs/`](docs/README.md) — [Installation](docs/getting-started/installation.md) · [Quickstart](docs/getting-started/quickstart.md) · **[Build Models (PyTorch → Marrow)](docs/guides/building-models.md)** · **[Frontier LLM Guide (v0.0.3)](docs/guides/frontier-llm-v003.md)** · [Architecture](docs/architecture/overview.md) · [Memory Planner](docs/architecture/memory-planner.md) · [GPU Backends](docs/backends/gpu-and-hardware.md) · [Quantization & QLoRA](docs/guides/quantization-and-lora.md) · [Examples](docs/guides/examples.md) · [Benchmarks](docs/benchmarks/results.md).

A low-memory, GPU-accelerated machine learning & deep learning framework built **from scratch in Blood `0.0.30`** — featuring a static operator-fusion & liveness arena memory planner, **MoE heterogeneous CPU-GPU scheduling**, modern Transformer & frontier open-weight inference (**Pre-RMSNorm, RoPE, QK-Norm, GQA, Multi-Head Latent Attention (MLA) with Matrix Absorption, Paged 2-bit TurboQuant KV + Radix Prefix Cache, Sparse MoE, Multi-Token Prediction (MTP) & N-gram speculative decoding**), zero-copy `mmap` **GGUF v2/v3 & 64/128-byte aligned Safetensors**, **OCP MXFP4 + SpinQuant/QuaRot Hadamard rotation + BitNet b1.58 multiply-free TL1 LUT + Q8_0/Q4_0/K-quant** quantization, QLoRA fine-tuning, **APOLLO-Mini, SCALE, Lion & AdamW** optimizers with **$O(1)$ layer-wise in-place backward**, and cross-platform **Apple Metal GPU**, **NVIDIA CUDA**, **Apple Accelerate AMX**, and **Pure-Blood SIMD** backends.

- **Compact self-contained native binary:** `~604 KiB`–`2.1 MiB` full-featured release binary including native HTTP/SSE server, GGUF + Safetensors loaders, MLA/MoE/MTP, tabular/ModSet & runtime-JIT Metal/CUDA shaders (vs ~1.5 GiB PyTorch + LibTorch install — **~750×–2,500× smaller**)
- **8.5–15 MiB Peak Process RSS** during MLP & Transformer training (vs ~350–600 MiB baseline for `python3 -c "import torch"`)
- **67%–83% less training activation memory & 95%–97.5% less inference activation memory** via SoA graph operator fusion (`@derive(std.SoA)`) + liveness-driven static arena buffer aliasing + selective activation checkpointing
- **98.9%–99.4% less optimizer memory + 75%+ less gradient RAM** via **APOLLO-Mini** (MLSys '25 rank-1 random projection), **SCALE** (ICML '26 column-normalized last-layer momentum — 0 bytes state on hidden layers!), **Lion** (-50%), and **$O(1)$ layer-wise in-place backward** (`--inplace`)
- **3.56×–15.75× smaller weights** via **Q8_0** (`i8x16.sdot`), **Q4_0** (`u8x32.usdot`), **OCP MXFP4** (4.25 bpw, 7.53× + **SpinQuant/QuaRot** offline Hadamard outlier smoothing), and **BitNet b1.58** multiply-free **TL1 LUT** (15.75× smaller, 1.60 bpw base-3 codec)
- **85%–97% smaller KV cache** via **Multi-Head Latent Attention (MLA) Matrix Absorption** + **Paged KV Pool with 2-bit Hadamard TurboQuant cold pages & Radix Prefix Reuse**
- **10.6× less fine-tuning memory** via **QLoRA (`LoraLinear`)**: frozen Q8_0 base + trainable low-rank adapters
- **Cross-platform Hardware Backends** behind Blood's algebraic effect `service marrow_core.Compute`:
  - **macOS Apple Silicon**: Native **Metal GPU** (tiled shared-memory MSL compute shaders + fused Linear+Bias+Act epilogue + FlashAttention-2 + persistent reusable `MTLResourceStorageModeShared` unified-memory pool) + **Apple Accelerate AMX** (`cblas_sgemm` up to **1.62 TFLOP/s** FP32 on Apple M3!)
  - **Linux & Windows**: Native **NVIDIA CUDA** (Driver API + NVRTC runtime PTX compilation via `dlopen`/`LoadLibrary` — zero build-time CUDA SDK requirement, persistent 5-slot pooled VRAM arena, tiled SGEMM, fused activations, RMSNorm, FlashAttention-2, AdamW & Lion)
  - **Anywhere (`caps: []`)**: Deterministic **Pure-Blood SIMD** (`std.simd.f32x4.fma` + `std.simd.i8x16.sdot`, zero FFI, zero unsafe)

---

## Workspace Packages

| Package | Capabilities | Purpose |
|---|---|---|
| `pkg/marrow_core` | `caps: []` | Inline 4D `Shape`, `DType`, contiguous `Tensor`, Kaiming/Xavier init, `service Compute` contract, and `Pure` SIMD/cache-blocked provider |
| `pkg/marrow_quant` | `caps: []` | `F16Tensor` (2.0×), `Q8Tensor` (3.56×, `i8x16.sdot` MatMul), `Q4Tensor` (6.40×, register nibble unpack MatMul), SQNR/RMSE telemetry |
| `pkg/marrow_graph` | `caps: []` | `@derive(std.SoA)` compute graph IR, operator fusion pass (`Linear+Bias+Act`, `SwiGLU`, `Softmax+CE`, `FlashAttention`), DCE, liveness interval-coloring static arena planner, checkpointing, zero-alloc `ArenaPool` |
| `pkg/marrow_nn` | `caps: []` | `Conv2d` (im2col), `MaxPool2d`, `Linear`, `LoraLinear` (Q8_0 + rank-r), `RmsNorm`, `Embedding`, `Mlp3`, `MarrowGPT` (Pre-RMSNorm + RoPE + Causal FlashAttention-2 + SwiGLU + full backprop), `QuantizedGPT`, `CharTokenizer`, `AdamW`, `Lion`, `Sgd`, `cosine_lr` |
| `pkg/marrow_io` | `caps: [.Fs]` | Compact `.mrw` (`MRW1`) binary checkpoint serializer/deserializer with 64-bit FNV-1a integrity verification |
| `pkg/marrow_gpu` | `caps: []` + `ffi` | Native Apple Metal GPU (`native/marrow_metal.m`), Apple Accelerate AMX, and Linux/Windows NVIDIA CUDA Driver API + NVRTC (`native/marrow_cuda.c`) providing `MetalGpu`, `CudaGpu`, `Accelerate`, and `AutoGpu` |
| `apps/marrow` | `.Env, .Fs, .Stdio` | Native CLI (`info`, `train-mlp`, `train-gpt`, `demo-lora`, `bench`) |
| `examples` | `.Env, .Fs, .Stdio` | 5 tested, runnable examples modeled on `pytorch/examples` (MNIST CNN digit recognition, Regression, VAE, Word LM, Sentiment QLoRA) |

---

## Measured Benchmarks (Apple M3, 16 GiB Unified Memory, Blood `0.0.30`, `--opt 3`)

### 1. Dense FP32 MatMul Throughput

| Size | Pure Blood SIMD (`4×8` `f32x4.fma`, `caps: []`) | Apple M3 Metal + MPS (Host Copy) | Apple M3 Metal + MPS (Resident VRAM) | Apple Accelerate AMX (CBLAS) |
|---|---:|---:|---:|---:|
| `256 × 256` | 1.11 ms (**30.10 GFLOP/s**) | 0.34 ms (**99.06 GFLOP/s**) | **0.09 ms (354.35 GFLOP/s)** | **0.02 ms (1,404 GFLOP/s)** |
| `512 × 512` | 3.82 ms (**70.22 GFLOP/s**) | 0.79 ms (**340.37 GFLOP/s**) | **0.45 ms (601.38 GFLOP/s)** | **0.17 ms (1,620 GFLOP/s)** |
| `1024 × 1024` | — | 1.96 ms (**1,095 GFLOP/s**) | **1.26 ms (1,701 GFLOP/s)** | 1.40 ms (**1,532 GFLOP/s**) |

### 2. Activation Memory Planner (12-Layer Transformer: `B=2, D=512, H=8, D_ff=1536, V=8192`)

| Context Length | Naive Eager (PyTorch-style) | After Operator Fusion | Marrow Checkpointed Training | Marrow Inference Arena |
|---|---:|---:|---:|---:|
| `T = 128` | 178.50 MiB | 122.50 MiB | **58.50 MiB (-67.2%)** | **8.50 MiB (-95.2%)** |
| `T = 512` | 1,002.00 MiB | 490.00 MiB | **234.00 MiB (-76.7%)** | **34.00 MiB (-96.6%)** |
| `T = 1024` | 2,772.00 MiB | 980.00 MiB | **468.00 MiB (-83.1%)** | **68.00 MiB (-97.6%)** |

### 3. Weight Quantization (`512 × 512` Weight Matrix, 262,144 Params)

| Format | Memory | Compression | SQNR | Direct Quantized MatMul (`16×512 @ 512×512`) |
|---|---:|---:|---:|---:|
| `FP32` | 1,024.00 KiB | 1.00× | ∞ | baseline |
| `F16` | 512.00 KiB | **2.00×** | 73.64 dB | — |
| `Q8_0` | 288.00 KiB | **3.56×** | 45.43 dB | **0.18 ms** (`std.simd.i8x16.sdot`) |
| `Q4_0` | 160.00 KiB | **6.40×** | 20.25 dB | **1.39 ms** (register nibble unpack) |

### 4. End-to-End Training & Footprint

- **Spiral 3-Layer MLP (`--backend metal --optim lion`, 150 epochs):** `99.17%` accuracy in **175.9 ms**, `17.76 KiB` optimizer state (50% less than AdamW), **14.70 MiB Peak RSS** (**6.45 MiB Peak RSS** on Pure SIMD).
- **MarrowGPT 2L/4H Transformer (`--backend accel --optim adamw`, 250 steps):** **42,711 tok/s** (374.6 ms total), loss `4.69 -> 0.01`, generates Shakespeare, quantizes post-training from `338.25 KiB -> 102.14 KiB` (**3.31× smaller**), **9.23 MiB Peak RSS**.
- **QLoRA Fine-Tuning (`256×256`, Q8_0 base + rank-4 adapters):** `3.11%` trainable parameters, **10.60× less memory** than full FP32 AdamW.

---

## Blood `0.0.30` Compatibility Notes

Built cleanly for **Blood `0.0.30`** (`toolchain: "0.0.30"` in `workspace.blood`), incorporating all `v0.0.20`–`v0.0.30` breaking changes:
- **Apple Clang 17+ / Clang 18+ on AArch64 (`v0.0.30`):** Verified with Apple Clang 21.0.0 on macOS arm64.
- **Strict FFI root wiring (`v0.0.27`–`v0.0.30`):** Only `main()` / tests provide FFI-backed `marrow_gpu.*` layers; all core ML packages (`marrow_core`, `marrow_quant`, `marrow_graph`, `marrow_nn`) declare `caps: []`.
- **Ownership & inline slot borrows (`v0.0.30`):** Disjoint block methods (`TransformerBlock.forward_block` / `backward_block`) satisfy strict sibling-argument borrow checking.
- **`@derive(std.SoA)` & `impl` visibility (`v0.0.29`):** Uses `NodeRow.SoA` with zero `pub`/`priv` modifiers on `layer` operations.
- **View conventions (`v0.0.26`–`v0.0.30`):** `std.text.from_utf8` and `std.sys.Fs.write` take read borrows directly (no `move`).

---

## Build, Test & Run

Requires [Blood `0.0.30`](https://github.com/anomalyco/blood/releases/tag/v0.0.30) (`blood toolchain install 0.0.30`).

```sh
# Typecheck, lint, and run all 23 unit + gradient + Metal GPU + example tests
blood check
blood test

# Run classic ML & deep learning examples (see examples/README.md)
blood run --release marrow_examples.mnist.main          # Classic MNIST CNN digit recognition (99.0% acc)
blood run --release marrow_examples.regression.main     # Cubic polynomial & sine curve regression (R²=0.995)
blood run --release marrow_examples.vae.main            # Variational Autoencoder (ELBO + latent sampling)
blood run --release marrow_examples.word_lm.main        # Word-level Transformer LM + Q8_0 quantization
blood run --release marrow_examples.sentiment_lora.main # Sentiment classifier (Lion) + Q8_0 QLoRA

# Build optimized native binary (~604 KiB)
blood build marrow.main -o target/marrow --opt 3

# Inspect hardware (Metal / CUDA / Accelerate / SIMD) & RSS
./target/marrow info

# Run full benchmark suite (MatMul GFLOP/s, Arena Memory Planner, Quantization, RSS)
./target/marrow bench

# Train 3-layer MLP with Lion (50% less optimizer RAM) on Metal / CUDA / Accelerate / Pure
./target/marrow train-mlp --backend auto --optim lion --epochs 150

# Run v0.0.3 architecture benchmarks (MXFP4, SpinQuant, BitNet b1.58, MLA, TurboQ2, MoE, APOLLO-Mini, SCALE, Safetensors)
./target/marrow bench-v3

# Run LLM inference sweep across FP32, F16, Q8_0, Q4_0, MXFP4, and BitNet b1.58
./target/marrow bench-llm --size 15m --quant all --kv-q8

# Train MarrowGPT Transformer with SCALE + O(1) layer-wise in-place backward (~8.5 MiB Peak RSS!)
./target/marrow train-gpt --backend accel --optim scale --inplace --steps 250 --save model.mrw

# Run QLoRA (Q8_0 frozen base + Rank-4 adapters) low-memory fine-tuning demo
./target/marrow demo-lora
```

---

## Contributing

Contributions, benchmarks (especially on Linux/Windows NVIDIA CUDA GPUs), and custom kernels are welcome:
1. Fork the repository and create a feature branch.
2. Ensure `blood check` and `blood test` pass across all workspace members (`pkg/*` and `apps/marrow`).
3. Keep core packages (`marrow_core`, `marrow_quant`, `marrow_graph`, `marrow_nn`) strictly `caps: []` with zero FFI.

## License

Licensed under the [MIT License](LICENSE) — Copyright (c) 2027 Syed Muzamil.

