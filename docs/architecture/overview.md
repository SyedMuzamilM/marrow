# Architecture Overview

Marrow is organized as an 8-member Blood `0.0.30` workspace engineered around **compile-time capability sandboxing**, **zero-GC value semantics**, and **algebraic effect backend dispatch**.

## Package Dependency Graph

```text
apps/marrow  &  examples  (authorized roots: provide Host, marrow_gpu.Sys, Compute layer)
   ├── pkg/marrow_gpu     (ffi: Metal+MPS & Accelerate on macOS, CUDA+NVRTC+cuBLAS on Linux/Win)
   ├── pkg/marrow_io      (caps: [.Fs] — .mrw binary checkpoints + FNV-1a checksums)
   └── pkg/marrow_nn      (caps: [] — Conv2d, MaxPool2d, Linear, QLoRA, RMSNorm, MarrowGPT, Lion/AdamW)
          ├── pkg/marrow_graph  (caps: [] — @derive(std.SoA) IR, operator fusion, liveness arena)
          ├── pkg/marrow_quant  (caps: [] — F16, Q8_0 NEON SDOT, Q4_0 nibble-packed)
          └── pkg/marrow_core   (caps: [] — Shape, Tensor, service Compute, 4x8 SIMD Pure layer)
```

## Design Principles

1. **Compile-Time Capability Sandboxing (`caps: []`):**
   All four core ML packages (`marrow_core`, `marrow_quant`, `marrow_graph`, `marrow_nn`) declare `caps: []` with zero FFI and zero `unsafe`. The Blood compiler mathematically guarantees they cannot touch the filesystem, network, clock, or OS processes.
2. **Swappable Hardware via `service Compute`:**
   Layers and optimizers request `needs { marrow_core.Compute }`. Only `main()` or tests wire a concrete backend via `provide { marrow_core.Pure }`, `provide { marrow_gpu.Accelerate }`, `provide { marrow_gpu.MetalGpu }`, `provide { marrow_gpu.CudaGpu }`, or `provide { marrow_gpu.AutoGpu }`.
3. **Zero-GC Flat Buffers & Pre-Allocated Scratch:**
   Blood has no garbage collector and no Python interpreter overhead. Training loops (`Mlp3.train_step`, `MarrowGPT.train_step`, `DigitCNN.train_step`) reuse pre-allocated activation and gradient buffers across steps, keeping process Peak RSS in the **6–16 MiB** range.
4. **Lazy Optimizer State Allocation:**
   `Param.v` (second moment) is allocated *only* when using `OptimKind.AdamW`. Using `OptimKind.Lion` or `OptimKind.Sgd` leaves `Param.v` at 0 bytes, cutting optimizer state memory by **50%**.
