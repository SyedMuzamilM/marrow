# Installation

## Prerequisites

Marrow requires **Blood `0.0.30`** and a supported C/Objective-C toolchain:

| Platform | Compiler Requirement | GPU / Accelerator Support |
|---|---|---|
| **macOS (Apple Silicon `arm64`)** | Apple Clang 17+ (Xcode Command Line Tools) | Apple **Metal GPU + MPS**, **Apple Accelerate AMX**, Pure SIMD |
| **Linux (`x86_64` / `arm64`)** | Clang 18+ (`arm64`) or Clang 16+ (`x86_64`), glibc 2.27+ | **NVIDIA CUDA** (runtime `libcuda` + `libnvrtc` + optional `libcublas`), Pure SIMD |
| **Windows (`x86_64`)** | Clang 16+, `lld-link`, Windows SDK | **NVIDIA CUDA** (runtime `nvcuda.dll` + `nvrtc` + optional `cublas`), Pure SIMD |

> **Zero build-time CUDA SDK required:** On Linux and Windows, Marrow dynamically loads `libcuda.so.1` / `nvcuda.dll`, `libnvrtc.so` / `nvrtc64_*.dll`, and `libcublas.so` / `cublas64_*.dll` at runtime. You can compile Marrow on any CPU-only machine and run the exact same binary on an NVIDIA GPU host.

## 1. Install Blood `0.0.30`

If you already have `blood` installed:

```sh
blood toolchain install 0.0.30
```

Or install Blood fresh via the [Blood `v0.0.30` release](https://github.com/anomalyco/blood/releases/tag/v0.0.30), then add it to your `PATH`:

```sh
export PATH="$HOME/.blood/bin:$PATH"
blood --version
```

Marrow's [workspace.blood](../../workspace.blood) pins `toolchain: "0.0.30"`, so `blood` automatically selects `0.0.30` inside the repository.

## 2. Clone, Test, and Build Marrow

```sh
git clone https://github.com/SyedMuzamilM/marrow.git
cd marrow

# Typecheck all 8 workspace members and run all 27 unit + GPU + example tests
blood check
blood test

# Build the optimized ~604 KiB native CLI binary
mkdir -p target
blood build marrow.main -o target/marrow --opt 3

# Verify detected hardware (Metal / CUDA / Accelerate AMX / SIMD) & RSS
./target/marrow info
```

## 3. Verifying NVIDIA CUDA on Linux / WSL2

Ensure the NVIDIA driver (`libcuda.so.1`) and CUDA runtime libraries (`libnvrtc.so`, optionally `libcublas.so` for maximum Tensor Core / FP32 GEMM throughput) are on your library search path:

```sh
export LD_LIBRARY_PATH="/usr/local/cuda/lib64:$LD_LIBRARY_PATH"
./target/marrow info
./target/marrow bench
```
