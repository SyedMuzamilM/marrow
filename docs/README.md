# Marrow Documentation

Welcome to the official documentation for **Marrow** — a low-memory, GPU-accelerated machine learning and deep learning framework written from scratch in [Blood `0.0.30`](https://github.com/anomalyco/blood/releases/tag/v0.0.30).

## Table of Contents

### Getting Started
- [Installation](getting-started/installation.md) — Installing Blood `0.0.30`, Apple Metal/Accelerate, NVIDIA CUDA (Linux/Windows), and building `target/marrow`.
- [Quickstart](getting-started/quickstart.md) — Train your first MLP, MNIST CNN, MarrowGPT Transformer, QLoRA adapter, and save `.mrw` checkpoints in 5 minutes.

### Architecture
- [Architecture Overview](architecture/overview.md) — Capability-sandboxed (`caps: []`) package graph, algebraic effect `service Compute`, and zero-GC value semantics.
- [Static Graph Compiler & Memory Planner](architecture/memory-planner.md) — `@derive(std.SoA)` IR, operator fusion, liveness interval coloring, selective activation checkpointing, FlashAttention-2, and Lion optimizer savings.

### Hardware & Backends
- [GPU & Hardware Backends](backends/gpu-and-hardware.md) — Apple Metal + `MPSMatrixMultiplication`, NVIDIA CUDA Driver API + NVRTC + dynamic `cuBLAS`, persistent `GpuBuffer` resident VRAM, Apple Accelerate AMX, and Pure-Blood `4×8` SIMD.

### Guides
- [Building & Training Models (PyTorch → Marrow Guide)](guides/building-models.md) — Side-by-side PyTorch cheat sheet, project setup, custom neural nets from scratch, `MarrowGPT` with `APOLLO-Mini` / `SCALE` + $O(1)$ in-place backprop, Vision CNNs, QLoRA, tabular ModSet, and model export/serving.
- [Frontier Open-Weight LLM Guide (v0.0.3)](guides/frontier-llm-v003.md) — Code recipes for OCP `MXFP4` + SpinQuant Hadamard, BitNet `b1.58` multiply-free TL1 LUT, zero-copy Safetensors `mmap`, MLA Matrix Absorption, Paged 2-bit `TurboQuant` KV + Radix Prefix Cache, Sparse MoE + Heterogeneous Planner, and MTP speculative decoding.
- [LLM Inference & GGUF Models](guides/llm-inference.md) — Zero-alloc KV-cache inference, GGUF v2/v3 zero-copy mmap loading, SentencePiece/GPT-2 BPE tokenizers, `marrow run`, `marrow serve`, `marrow ppl`, and PyTorch comparison harness.
- [Quantization & QLoRA](guides/quantization-and-lora.md) — `F16`, `Q8_0` (`std.simd.i8x16.sdot`), `Q4_0`, `QuantizedGPT`, and `LoraLinear` low-memory fine-tuning.
- [Working Examples](guides/examples.md) — End-to-end walkthrough of all classic examples (MNIST CNN, Regression, VAE, Word LM, Sentiment QLoRA, Live GGUF LLM).

### Benchmarks
- [Measured Benchmarks](benchmarks/results.md) — Verified Apple M3, Linux x86_64 LLM inference, and NVIDIA RTX 3060 measurements plus honest physical hardware-floor analysis.
