# GPU & Hardware Backends

Marrow ships four hardware backends behind one unified `marrow_core.Compute` interface:

## 1. Apple Metal GPU + MPS (`marrow_gpu.MetalGpu`, macOS arm64)

Implemented in [pkg/marrow_gpu/native/marrow_metal.m](../../pkg/marrow_gpu/native/marrow_metal.m):
- **Dense MatMul:** Uses Apple's hardware-tuned **`MPSMatrixMultiplication`** (`MetalPerformanceShaders`), reaching **1,701 GFLOP/s** (resident) and **1,095 GFLOP/s** (host-copy) on Apple M3 at `1024×1024`.
- **Fused MSL Shaders:** Single-dispatch tiled `Linear + Bias + Act` (with fast-math-safe clamped `tanh`/`exp`), `RMSNorm`, online-softmax `FlashAttention-2`, `AdamW`, and `Lion`.
- **Unified Memory Pool:** Reuses 5 page-aligned `MTLResourceStorageModeShared` staging buffers plus up to 64 persistent resident `GpuBuffer` handles.

## 2. NVIDIA CUDA (`marrow_gpu.CudaGpu`, Linux & Windows)

Implemented in [pkg/marrow_gpu/native/marrow_cuda.c](../../pkg/marrow_gpu/native/marrow_cuda.c):
- **Runtime Dynamic Loading (`dlopen` / `LoadLibrary`):** Loads `libcuda.so.1`/`nvcuda.dll`, `libnvrtc.so.{13,12}`, and optionally `libcublas.so.{13,12}` at runtime with zero build-time CUDA SDK requirement.
- **Dynamic `cuBLAS` + 64×64 Register-Tiled Fallback:** Uses `cublasSgemm_v2` when available for hardware-peak FP32/TF32 throughput, falling back to a `64×64` (`TM=4, TN=4, BK=16`) shared-memory register-tiled NVRTC kernel.
- **Strict Error Checking & Status Probing:** Every CUDA Driver API call checks `CUresult` and returns a negative error code on failure, triggering automatic CPU fallback. `marrow_gpu.cuda_status()` distinguishes missing hardware (`0`), ready (`1`), and NVRTC/kernel init error (`-1`).
- **PCIe-Aware Dispatch:** Host-copy CUDA dispatch uses a `2,097,152` FLOP threshold so tiny layers stay on zero-latency CPU while large matrices and resident VRAM buffers run on CUDA.

## 3. Persistent GPU-Resident Buffers (`GpuBuffer`)

To eliminate per-op Host ↔ GPU copies (especially over PCIe on discrete NVIDIA GPUs), keep weights and activations resident in GPU memory:

```blood
let da = marrow_gpu.GpuBuffer.alloc(marrow_gpu.BACKEND_METAL, m * k)?
let db = marrow_gpu.GpuBuffer.alloc(marrow_gpu.BACKEND_METAL, k * n)?
let dc = marrow_gpu.GpuBuffer.alloc(marrow_gpu.BACKEND_METAL, m * n)?
da.upload(a_host)?
db.upload(b_host)?
for _step in 0u64..100u64 {
    marrow_gpu.resident_sgemm(m, n, k, da, db, dc, false, false, 0.0f32)?
}
marrow_gpu.gpu_sync(marrow_gpu.BACKEND_METAL)?
dc.download(mut c_host)?
da.free()
db.free()
dc.free()
```

## 4. Apple Accelerate AMX (`marrow_gpu.Accelerate`) & Pure-Blood SIMD (`marrow_core.Pure`)

- **Apple Accelerate AMX:** Calls `cblas_sgemm` directly on Apple Silicon's hardware matrix coprocessor (up to **1,620 GFLOP/s** FP32 on Apple M3).
- **Pure-Blood `4×8` SIMD (`caps: []`, zero FFI):** Uses an 8-accumulator `std.simd.f32x4.fma` register-blocked microkernel reaching **70.2 GFLOP/s** single-threaded pure Blood on Apple M3 (`512×512`), plus hardware ARM64 `std.simd.i8x16.sdot` for `Q8_0` quantized MatMul.
