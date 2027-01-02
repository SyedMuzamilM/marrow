// NVIDIA CUDA Driver API + NVRTC + Fallback PTX + Dynamic cuBLAS backend for Marrow (Linux & Windows).
//
// Features:
// 1. Strict error checking on every CUDA Driver API call — nonzero error codes cleanly fall back to CPU.
// 2. Distinguishes missing CUDA hardware/driver (`0`), ready (`1`), and init failure (`-1`).
// 3. NixOS driver discovery fallback (`/run/opengl-driver/lib/libcuda.so.1`) when not on `LD_LIBRARY_PATH`.
// 4. Primary context retention (`cuDevicePrimaryCtxRetain`) for safe sharing with cuBLAS & threads.
// 5. Decoupled NVRTC + ahead-of-time fallback PTX (`marrow_cuda_ptx.h`) so driver-only machines work.
// 6. Dynamic `cuBLAS` with strict FP32 default (`CUBLAS_DEFAULT_MATH`) and opt-in `MARROW_CUDA_TF32=1`.
// 7. Dedicated non-blocking `CUstream` + reusable pinned host staging (`cuMemHostAlloc`) + async DMA.
// 8. Dynamically growing resident VRAM buffer table (no hard 64-buffer cap).
// 9. Warp-reduced RMSNorm fwd/bwd, fused Softmax+CE, and warp-tiled FlashAttention-2 fwd/bwd.
#include "marrow_native.h"
#include "marrow_cuda_ptx.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
  #define WIN32_LEAN_AND_MEAN
  #include <windows.h>
  typedef HMODULE dyn_lib_t;
  static dyn_lib_t dyn_open(const char *name) { return LoadLibraryA(name); }
  static void *dyn_sym(dyn_lib_t h, const char *s) { return (void *)GetProcAddress(h, s); }
  static CRITICAL_SECTION g_cu_cs;
  static int g_cu_cs_init = 0;
  static void cu_lock(void) {
      if (!g_cu_cs_init) { InitializeCriticalSection(&g_cu_cs); g_cu_cs_init = 1; }
      EnterCriticalSection(&g_cu_cs);
  }
  static void cu_unlock(void) { LeaveCriticalSection(&g_cu_cs); }
#else
  #include <dlfcn.h>
  #include <pthread.h>
  typedef void *dyn_lib_t;
  static dyn_lib_t dyn_open(const char *name) { return dlopen(name, RTLD_LAZY | RTLD_LOCAL); }
  static void *dyn_sym(dyn_lib_t h, const char *s) { return dlsym(h, s); }
  static pthread_mutex_t g_cu_mu = PTHREAD_MUTEX_INITIALIZER;
  static void cu_lock(void) { pthread_mutex_lock(&g_cu_mu); }
  static void cu_unlock(void) { pthread_mutex_unlock(&g_cu_mu); }
#endif

typedef int CUresult;
typedef int CUdevice;
typedef void *CUcontext;
typedef void *CUmodule;
typedef void *CUfunction;
typedef void *CUstream;
typedef uint64_t CUdeviceptr;
typedef void *nvrtcProgram;
typedef int nvrtcResult;
typedef void *cublasHandle_t;
typedef int cublasStatus_t;

#define CUDA_SUCCESS 0
#define NVRTC_SUCCESS 0
#define CUBLAS_STATUS_SUCCESS 0
#define CUBLAS_OP_N 0
#define CUBLAS_OP_T 1
#define CUBLAS_DEFAULT_MATH 0
#define CUBLAS_TF32_TENSOR_OP_MATH 3
#define CU_STREAM_NON_BLOCKING 1u
#define CU_MEMHOSTALLOC_PORTABLE 1u
#define MARROW_CUDA_POOL_SLOTS 9

typedef CUresult (*fn_cuInit)(unsigned int);
typedef CUresult (*fn_cuDeviceGetCount)(int *);
typedef CUresult (*fn_cuDeviceGet)(CUdevice *, int);
typedef CUresult (*fn_cuDeviceGetName)(char *, int, CUdevice);
typedef CUresult (*fn_cuDevicePrimaryCtxRetain)(CUcontext *, CUdevice);
typedef CUresult (*fn_cuCtxCreate_v2)(CUcontext *, unsigned int, CUdevice);
typedef CUresult (*fn_cuCtxSetCurrent)(CUcontext);
typedef CUresult (*fn_cuStreamCreate)(CUstream *, unsigned int);
typedef CUresult (*fn_cuStreamSynchronize)(CUstream);
typedef CUresult (*fn_cuModuleLoadData)(CUmodule *, const void *);
typedef CUresult (*fn_cuModuleGetFunction)(CUfunction *, CUmodule, const char *);
typedef CUresult (*fn_cuMemAlloc_v2)(CUdeviceptr *, size_t);
typedef CUresult (*fn_cuMemFree_v2)(CUdeviceptr);
typedef CUresult (*fn_cuMemsetD32_v2)(CUdeviceptr, unsigned int, size_t);
typedef CUresult (*fn_cuMemHostAlloc)(void **, size_t, unsigned int);
typedef CUresult (*fn_cuMemFreeHost)(void *);
typedef CUresult (*fn_cuMemcpyHtoD_v2)(CUdeviceptr, const void *, size_t);
typedef CUresult (*fn_cuMemcpyDtoH_v2)(void *, CUdeviceptr, size_t);
typedef CUresult (*fn_cuMemcpyHtoDAsync_v2)(CUdeviceptr, const void *, size_t, CUstream);
typedef CUresult (*fn_cuMemcpyDtoHAsync_v2)(void *, CUdeviceptr, size_t, CUstream);
typedef CUresult (*fn_cuMemGetInfo_v2)(size_t *, size_t *);
typedef CUresult (*fn_cuLaunchKernel)(
    CUfunction, unsigned int, unsigned int, unsigned int,
    unsigned int, unsigned int, unsigned int,
    unsigned int, CUstream, void **, void **);
typedef CUresult (*fn_cuCtxSynchronize)(void);

typedef nvrtcResult (*fn_nvrtcCreateProgram)(nvrtcProgram *, const char *, const char *, int, const char **, const char **);
typedef nvrtcResult (*fn_nvrtcCompileProgram)(nvrtcProgram, int, const char **);
typedef nvrtcResult (*fn_nvrtcGetPTXSize)(nvrtcProgram, size_t *);
typedef nvrtcResult (*fn_nvrtcGetPTX)(nvrtcProgram, char *);
typedef nvrtcResult (*fn_nvrtcDestroyProgram)(nvrtcProgram *);

typedef cublasStatus_t (*fn_cublasCreate_v2)(cublasHandle_t *);
typedef cublasStatus_t (*fn_cublasSetMathMode)(cublasHandle_t, int);
typedef cublasStatus_t (*fn_cublasSetStream_v2)(cublasHandle_t, CUstream);
typedef cublasStatus_t (*fn_cublasSgemm_v2)(
    cublasHandle_t, int, int, int, int, int,
    const float *, const float *, int,
    const float *, int,
    const float *, float *, int);

typedef struct {
    int initialized;
    int status; // 0 = no NVIDIA GPU/driver, 1 = ready, -1 = init error
    int has_cublas;
    int tf32_enabled;
    int used_fallback_ptx;
    char dev_name[128];
    CUdevice device;
    CUcontext ctx;
    CUstream stream;
    CUmodule mod;
    CUfunction fn_sgemm, fn_bias_act;
    CUfunction fn_rmsnorm, fn_rmsnorm_bwd;
    CUfunction fn_softmax_ce;
    CUfunction fn_flash_attn, fn_flash_attn_bwd;
    CUfunction fn_adamw, fn_lion;
    // Optional LLM decode kernels (compiled live via NVRTC; NULL if absent from fallback PTX)
    CUfunction fn_q8_gemv, fn_q4_gemv, fn_mxfp4_gemv;
    CUfunction fn_swiglu, fn_rope_pos;
    // Reusable VRAM & pinned host staging pools
    CUdeviceptr pool[MARROW_CUDA_POOL_SLOTS];
    size_t pool_cap[MARROW_CUDA_POOL_SLOTS];
    void *host_stage[MARROW_CUDA_POOL_SLOTS];
    size_t host_stage_cap[MARROW_CUDA_POOL_SLOTS];
    int host_stage_pinned[MARROW_CUDA_POOL_SLOTS];
    // Dynamically growing persistent GPU-resident buffer table
    CUdeviceptr *res_ptr;
    size_t *res_bytes;
    size_t res_cap;
    // Optional cuBLAS
    cublasHandle_t cublas;
    fn_cublasSgemm_v2 cublasSgemm_v2;
    // Driver symbols
    fn_cuInit cuInit;
    fn_cuDeviceGetCount cuDeviceGetCount;
    fn_cuDeviceGet cuDeviceGet;
    fn_cuDeviceGetName cuDeviceGetName;
    fn_cuDevicePrimaryCtxRetain cuDevicePrimaryCtxRetain;
    fn_cuCtxCreate_v2 cuCtxCreate_v2;
    fn_cuCtxSetCurrent cuCtxSetCurrent;
    fn_cuStreamCreate cuStreamCreate;
    fn_cuStreamSynchronize cuStreamSynchronize;
    fn_cuModuleLoadData cuModuleLoadData;
    fn_cuModuleGetFunction cuModuleGetFunction;
    fn_cuMemAlloc_v2 cuMemAlloc_v2;
    fn_cuMemFree_v2 cuMemFree_v2;
    fn_cuMemsetD32_v2 cuMemsetD32_v2;
    fn_cuMemHostAlloc cuMemHostAlloc;
    fn_cuMemFreeHost cuMemFreeHost;
    fn_cuMemcpyHtoD_v2 cuMemcpyHtoD_v2;
    fn_cuMemcpyDtoH_v2 cuMemcpyDtoH_v2;
    fn_cuMemcpyHtoDAsync_v2 cuMemcpyHtoDAsync_v2;
    fn_cuMemcpyDtoHAsync_v2 cuMemcpyDtoHAsync_v2;
    fn_cuMemGetInfo_v2 cuMemGetInfo_v2;
    fn_cuLaunchKernel cuLaunchKernel;
    fn_cuCtxSynchronize cuCtxSynchronize;
} MarrowCudaCtx;

static MarrowCudaCtx g_cu;

static int marrow_cu_try_load_nvrtc_ptx(dyn_lib_t libnv) {
    if (!libnv) return 0;
    fn_nvrtcCreateProgram  nvCreate  = (fn_nvrtcCreateProgram)dyn_sym(libnv, "nvrtcCreateProgram");
    fn_nvrtcCompileProgram nvCompile = (fn_nvrtcCompileProgram)dyn_sym(libnv, "nvrtcCompileProgram");
    fn_nvrtcGetPTXSize     nvPtxSz   = (fn_nvrtcGetPTXSize)dyn_sym(libnv, "nvrtcGetPTXSize");
    fn_nvrtcGetPTX         nvPtx     = (fn_nvrtcGetPTX)dyn_sym(libnv, "nvrtcGetPTX");
    fn_nvrtcDestroyProgram nvDestroy = (fn_nvrtcDestroyProgram)dyn_sym(libnv, "nvrtcDestroyProgram");
    if (!nvCreate || !nvCompile || !nvPtxSz || !nvPtx || !nvDestroy) return 0;

    nvrtcProgram prog = NULL;
    if (nvCreate(&prog, kMarrowCudaSource, "marrow_kernels.cu", 0, NULL, NULL) != NVRTC_SUCCESS) return 0;
    const char *opts[] = { "--use_fast_math" };
    if (nvCompile(prog, 1, opts) != NVRTC_SUCCESS) {
        nvDestroy(&prog);
        return 0;
    }
    size_t ptx_size = 0;
    if (nvPtxSz(prog, &ptx_size) != NVRTC_SUCCESS || ptx_size == 0) {
        nvDestroy(&prog);
        return 0;
    }
    char *ptx = (char *)malloc(ptx_size + 1);
    if (!ptx) { nvDestroy(&prog); return 0; }
    nvPtx(prog, ptx);
    ptx[ptx_size] = 0;
    nvDestroy(&prog);

    CUresult mr = g_cu.cuModuleLoadData(&g_cu.mod, ptx);
    free(ptx);
    return (mr == CUDA_SUCCESS) ? 1 : 0;
}

static int marrow_cu_init_locked(void) {
    if (g_cu.initialized) return g_cu.status;
    g_cu.initialized = 1;
    g_cu.status = 0;

#ifdef _WIN32
    dyn_lib_t libcu = dyn_open("nvcuda.dll");
    dyn_lib_t libnv = dyn_open("nvrtc64_130_0.dll");
    if (!libnv) libnv = dyn_open("nvrtc64_120_0.dll");
    if (!libnv) libnv = dyn_open("nvrtc64_112_0.dll");
    dyn_lib_t libblas = dyn_open("cublas64_13.dll");
    if (!libblas) libblas = dyn_open("cublas64_12.dll");
#else
    dyn_lib_t libcu = dyn_open("libcuda.so.1");
    if (!libcu) libcu = dyn_open("libcuda.so");
    if (!libcu) libcu = dyn_open("/run/opengl-driver/lib/libcuda.so.1");
    dyn_lib_t libnv = dyn_open("libnvrtc.so.13");
    if (!libnv) libnv = dyn_open("libnvrtc.so.12");
    if (!libnv) libnv = dyn_open("libnvrtc.so");
    dyn_lib_t libblas = dyn_open("libcublas.so.13");
    if (!libblas) libblas = dyn_open("libcublas.so.12");
    if (!libblas) libblas = dyn_open("libcublas.so");
#endif
    if (!libcu) return 0;

    g_cu.cuInit                   = (fn_cuInit)dyn_sym(libcu, "cuInit");
    g_cu.cuDeviceGetCount         = (fn_cuDeviceGetCount)dyn_sym(libcu, "cuDeviceGetCount");
    g_cu.cuDeviceGet              = (fn_cuDeviceGet)dyn_sym(libcu, "cuDeviceGet");
    g_cu.cuDeviceGetName          = (fn_cuDeviceGetName)dyn_sym(libcu, "cuDeviceGetName");
    g_cu.cuDevicePrimaryCtxRetain = (fn_cuDevicePrimaryCtxRetain)dyn_sym(libcu, "cuDevicePrimaryCtxRetain");
    g_cu.cuCtxCreate_v2           = (fn_cuCtxCreate_v2)dyn_sym(libcu, "cuCtxCreate_v2");
    g_cu.cuCtxSetCurrent          = (fn_cuCtxSetCurrent)dyn_sym(libcu, "cuCtxSetCurrent");
    g_cu.cuStreamCreate           = (fn_cuStreamCreate)dyn_sym(libcu, "cuStreamCreate");
    g_cu.cuStreamSynchronize      = (fn_cuStreamSynchronize)dyn_sym(libcu, "cuStreamSynchronize");
    g_cu.cuModuleLoadData         = (fn_cuModuleLoadData)dyn_sym(libcu, "cuModuleLoadData");
    g_cu.cuModuleGetFunction      = (fn_cuModuleGetFunction)dyn_sym(libcu, "cuModuleGetFunction");
    g_cu.cuMemAlloc_v2            = (fn_cuMemAlloc_v2)dyn_sym(libcu, "cuMemAlloc_v2");
    g_cu.cuMemFree_v2             = (fn_cuMemFree_v2)dyn_sym(libcu, "cuMemFree_v2");
    g_cu.cuMemsetD32_v2           = (fn_cuMemsetD32_v2)dyn_sym(libcu, "cuMemsetD32_v2");
    g_cu.cuMemHostAlloc           = (fn_cuMemHostAlloc)dyn_sym(libcu, "cuMemHostAlloc");
    g_cu.cuMemFreeHost            = (fn_cuMemFreeHost)dyn_sym(libcu, "cuMemFreeHost");
    g_cu.cuMemcpyHtoD_v2          = (fn_cuMemcpyHtoD_v2)dyn_sym(libcu, "cuMemcpyHtoD_v2");
    g_cu.cuMemcpyDtoH_v2          = (fn_cuMemcpyDtoH_v2)dyn_sym(libcu, "cuMemcpyDtoH_v2");
    g_cu.cuMemcpyHtoDAsync_v2     = (fn_cuMemcpyHtoDAsync_v2)dyn_sym(libcu, "cuMemcpyHtoDAsync_v2");
    g_cu.cuMemcpyDtoHAsync_v2     = (fn_cuMemcpyDtoHAsync_v2)dyn_sym(libcu, "cuMemcpyDtoHAsync_v2");
    g_cu.cuMemGetInfo_v2          = (fn_cuMemGetInfo_v2)dyn_sym(libcu, "cuMemGetInfo_v2");
    g_cu.cuLaunchKernel           = (fn_cuLaunchKernel)dyn_sym(libcu, "cuLaunchKernel");
    g_cu.cuCtxSynchronize         = (fn_cuCtxSynchronize)dyn_sym(libcu, "cuCtxSynchronize");

    if (!g_cu.cuInit || !g_cu.cuDeviceGetCount || !g_cu.cuDeviceGet ||
        (!g_cu.cuDevicePrimaryCtxRetain && !g_cu.cuCtxCreate_v2) ||
        !g_cu.cuCtxSetCurrent || !g_cu.cuModuleLoadData || !g_cu.cuModuleGetFunction ||
        !g_cu.cuMemAlloc_v2 || !g_cu.cuMemcpyHtoD_v2 || !g_cu.cuMemcpyDtoH_v2 ||
        !g_cu.cuLaunchKernel || !g_cu.cuCtxSynchronize) {
        return 0;
    }

    if (g_cu.cuInit(0) != CUDA_SUCCESS) return 0;
    int count = 0;
    if (g_cu.cuDeviceGetCount(&count) != CUDA_SUCCESS || count <= 0) return 0;

    if (g_cu.cuDeviceGet(&g_cu.device, 0) != CUDA_SUCCESS) { g_cu.status = -1; return -1; }
    if (g_cu.cuDeviceGetName) {
        g_cu.cuDeviceGetName(g_cu.dev_name, (int)sizeof(g_cu.dev_name) - 1, g_cu.device);
    }

    CUresult ctx_rc = g_cu.cuDevicePrimaryCtxRetain
        ? g_cu.cuDevicePrimaryCtxRetain(&g_cu.ctx, g_cu.device)
        : g_cu.cuCtxCreate_v2(&g_cu.ctx, 0, g_cu.device);
    if (ctx_rc != CUDA_SUCCESS || g_cu.cuCtxSetCurrent(g_cu.ctx) != CUDA_SUCCESS) {
        g_cu.status = -1;
        return -1;
    }

    if (g_cu.cuStreamCreate) {
        if (g_cu.cuStreamCreate(&g_cu.stream, CU_STREAM_NON_BLOCKING) != CUDA_SUCCESS) {
            g_cu.stream = NULL;
        }
    }

    // Prefer NVRTC JIT for exact GPU arch; fall back to bundled precompiled PTX if unavailable.
    int loaded = marrow_cu_try_load_nvrtc_ptx(libnv);
    if (!loaded) {
        if (g_cu.cuModuleLoadData(&g_cu.mod, kMarrowCudaFallbackPtx) != CUDA_SUCCESS) {
            g_cu.status = -1;
            return -1;
        }
        g_cu.used_fallback_ptx = 1;
    }

    if (g_cu.cuModuleGetFunction(&g_cu.fn_sgemm,          g_cu.mod, "marrow_cuda_sgemm") != CUDA_SUCCESS ||
        g_cu.cuModuleGetFunction(&g_cu.fn_bias_act,       g_cu.mod, "marrow_cuda_bias_act") != CUDA_SUCCESS ||
        g_cu.cuModuleGetFunction(&g_cu.fn_rmsnorm,        g_cu.mod, "marrow_cuda_rmsnorm") != CUDA_SUCCESS ||
        g_cu.cuModuleGetFunction(&g_cu.fn_rmsnorm_bwd,    g_cu.mod, "marrow_cuda_rmsnorm_bwd") != CUDA_SUCCESS ||
        g_cu.cuModuleGetFunction(&g_cu.fn_softmax_ce,     g_cu.mod, "marrow_cuda_softmax_ce") != CUDA_SUCCESS ||
        g_cu.cuModuleGetFunction(&g_cu.fn_flash_attn,     g_cu.mod, "marrow_cuda_flash_attn") != CUDA_SUCCESS ||
        g_cu.cuModuleGetFunction(&g_cu.fn_flash_attn_bwd, g_cu.mod, "marrow_cuda_flash_attn_bwd") != CUDA_SUCCESS ||
        g_cu.cuModuleGetFunction(&g_cu.fn_adamw,          g_cu.mod, "marrow_cuda_adamw") != CUDA_SUCCESS ||
        g_cu.cuModuleGetFunction(&g_cu.fn_lion,           g_cu.mod, "marrow_cuda_lion") != CUDA_SUCCESS) {
        g_cu.status = -1;
        return -1;
    }

    // Optional LLM decode kernels (available whenever NVRTC compiles marrow_kernels.cu;
    // loaded non-fatally so driver-only fallback PTX keeps cuda_status() == 1).
    if (g_cu.cuModuleGetFunction(&g_cu.fn_q8_gemv,  g_cu.mod, "marrow_cuda_q8_gemv") != CUDA_SUCCESS) g_cu.fn_q8_gemv = NULL;
    if (g_cu.cuModuleGetFunction(&g_cu.fn_q4_gemv,    g_cu.mod, "marrow_cuda_q4_gemv") != CUDA_SUCCESS) g_cu.fn_q4_gemv = NULL;
    if (g_cu.cuModuleGetFunction(&g_cu.fn_mxfp4_gemv, g_cu.mod, "marrow_cuda_mxfp4_gemv") != CUDA_SUCCESS) g_cu.fn_mxfp4_gemv = NULL;
    if (g_cu.cuModuleGetFunction(&g_cu.fn_swiglu,   g_cu.mod, "marrow_cuda_swiglu") != CUDA_SUCCESS) g_cu.fn_swiglu = NULL;
    if (g_cu.cuModuleGetFunction(&g_cu.fn_rope_pos, g_cu.mod, "marrow_cuda_rope_pos") != CUDA_SUCCESS) g_cu.fn_rope_pos = NULL;

    // Optional runtime cuBLAS acceleration (independent of NVRTC).
    if (libblas) {
        fn_cublasCreate_v2 cCreate = (fn_cublasCreate_v2)dyn_sym(libblas, "cublasCreate_v2");
        fn_cublasSetMathMode cMath = (fn_cublasSetMathMode)dyn_sym(libblas, "cublasSetMathMode");
        fn_cublasSetStream_v2 cStream = (fn_cublasSetStream_v2)dyn_sym(libblas, "cublasSetStream_v2");
        g_cu.cublasSgemm_v2 = (fn_cublasSgemm_v2)dyn_sym(libblas, "cublasSgemm_v2");
        if (cCreate && g_cu.cublasSgemm_v2 && cCreate(&g_cu.cublas) == CUBLAS_STATUS_SUCCESS) {
            const char *tf32_env = getenv("MARROW_CUDA_TF32");
            int want_tf32 = (tf32_env && tf32_env[0] == '1');
            if (cMath) {
                cMath(g_cu.cublas, want_tf32 ? CUBLAS_TF32_TENSOR_OP_MATH : CUBLAS_DEFAULT_MATH);
            }
            g_cu.tf32_enabled = want_tf32;
            if (cStream && g_cu.stream) {
                cStream(g_cu.cublas, g_cu.stream);
            }
            g_cu.has_cublas = 1;
        }
    }

    g_cu.status = 1;
    return 1;
}

static CUdeviceptr marrow_cu_buf_locked(int slot, size_t bytes) {
    if (bytes < 64) bytes = 64;
    if (g_cu.pool[slot] && g_cu.pool_cap[slot] >= bytes) return g_cu.pool[slot];
    if (g_cu.pool[slot] && g_cu.cuMemFree_v2) {
        g_cu.cuMemFree_v2(g_cu.pool[slot]);
        g_cu.pool[slot] = 0;
        g_cu.pool_cap[slot] = 0;
    }
    size_t alloc_bytes = (bytes + 4095u) & ~((size_t)4095u);
    CUdeviceptr ptr = 0;
    if (g_cu.cuMemAlloc_v2(&ptr, alloc_bytes) == CUDA_SUCCESS) {
        g_cu.pool[slot] = ptr;
        g_cu.pool_cap[slot] = alloc_bytes;
    }
    return ptr;
}

static void *marrow_cu_host_stage_locked(int slot, size_t bytes) {
    if (bytes < 64) bytes = 64;
    if (g_cu.host_stage[slot] && g_cu.host_stage_cap[slot] >= bytes) return g_cu.host_stage[slot];
    if (g_cu.host_stage[slot]) {
        if (g_cu.host_stage_pinned[slot] && g_cu.cuMemFreeHost) {
            g_cu.cuMemFreeHost(g_cu.host_stage[slot]);
        } else {
            free(g_cu.host_stage[slot]);
        }
        g_cu.host_stage[slot] = NULL;
        g_cu.host_stage_cap[slot] = 0;
        g_cu.host_stage_pinned[slot] = 0;
    }
    size_t alloc_bytes = (bytes + 4095u) & ~((size_t)4095u);
    void *ptr = NULL;
    if (g_cu.cuMemHostAlloc && g_cu.cuMemHostAlloc(&ptr, alloc_bytes, CU_MEMHOSTALLOC_PORTABLE) == CUDA_SUCCESS && ptr) {
        g_cu.host_stage[slot] = ptr;
        g_cu.host_stage_cap[slot] = alloc_bytes;
        g_cu.host_stage_pinned[slot] = 1;
        return ptr;
    }
    ptr = malloc(alloc_bytes);
    if (ptr) {
        g_cu.host_stage[slot] = ptr;
        g_cu.host_stage_cap[slot] = alloc_bytes;
        g_cu.host_stage_pinned[slot] = 0;
    }
    return ptr;
}

static int marrow_cu_sync_stream_locked(void) {
    if (g_cu.stream && g_cu.cuStreamSynchronize) {
        return (g_cu.cuStreamSynchronize(g_cu.stream) == CUDA_SUCCESS) ? 0 : -15;
    }
    return (g_cu.cuCtxSynchronize() == CUDA_SUCCESS) ? 0 : -15;
}

static int marrow_cu_htod_locked(int slot, CUdeviceptr dst, const void *src, size_t bytes) {
    if (g_cu.stream && g_cu.cuMemcpyHtoDAsync_v2) {
        void *stage = marrow_cu_host_stage_locked(slot, bytes);
        if (stage && g_cu.host_stage_pinned[slot]) {
            memcpy(stage, src, bytes);
            return (g_cu.cuMemcpyHtoDAsync_v2(dst, stage, bytes, g_cu.stream) == CUDA_SUCCESS) ? 0 : -11;
        }
    }
    if (g_cu.stream && marrow_cu_sync_stream_locked() != 0) return -15;
    if (g_cu.cuMemcpyHtoD_v2(dst, src, bytes) != CUDA_SUCCESS) return -11;
    if (g_cu.stream && g_cu.cuCtxSynchronize() != CUDA_SUCCESS) return -15;
    return 0;
}

static int marrow_cu_dtoh_locked(int slot, void *dst, CUdeviceptr src, size_t bytes) {
    if (g_cu.stream && g_cu.cuMemcpyDtoHAsync_v2) {
        void *stage = marrow_cu_host_stage_locked(slot, bytes);
        if (stage && g_cu.host_stage_pinned[slot]) {
            if (g_cu.cuMemcpyDtoHAsync_v2(stage, src, bytes, g_cu.stream) != CUDA_SUCCESS) {
                marrow_cu_sync_stream_locked();
                return -12;
            }
            if (marrow_cu_sync_stream_locked() != 0) return -15;
            memcpy(dst, stage, bytes);
            return 0;
        }
    }
    if (marrow_cu_sync_stream_locked() != 0) return -15;
    return (g_cu.cuMemcpyDtoH_v2(dst, src, bytes) == CUDA_SUCCESS) ? 0 : -12;
}

static int32_t marrow_cu_dispatch_sgemm_locked(
    uint64_t m, uint64_t n, uint64_t k,
    CUdeviceptr da, CUdeviceptr db, CUdeviceptr dc,
    int32_t trans_a, int32_t trans_b, float beta)
{
    if (g_cu.has_cublas && g_cu.cublasSgemm_v2) {
        int op_b = trans_b ? CUBLAS_OP_T : CUBLAS_OP_N;
        int op_a = trans_a ? CUBLAS_OP_T : CUBLAS_OP_N;
        int ldb = trans_b ? (int)k : (int)n;
        int lda = trans_a ? (int)m : (int)k;
        int ldc = (int)n;
        float alpha = 1.0f;
        cublasStatus_t st = g_cu.cublasSgemm_v2(
            g_cu.cublas, op_b, op_a,
            (int)n, (int)m, (int)k,
            &alpha,
            (const float *)(uintptr_t)db, ldb,
            (const float *)(uintptr_t)da, lda,
            &beta,
            (float *)(uintptr_t)dc, ldc);
        if (st == CUBLAS_STATUS_SUCCESS) return 0;
    }

    unsigned int um = (unsigned int)m, un = (unsigned int)n, uk = (unsigned int)k;
    void *args[] = { &da, &db, &dc, &um, &un, &uk, &trans_a, &trans_b, &beta };
    CUresult lr = g_cu.cuLaunchKernel(
        g_cu.fn_sgemm,
        (un + 63u) / 64u, (um + 63u) / 64u, 1u,
        16u, 16u, 1u,
        0u, g_cu.stream, args, NULL);
    return (lr == CUDA_SUCCESS) ? 0 : -14;
}

static int marrow_cu_res_grow_locked(void) {
    size_t new_cap = (g_cu.res_cap == 0) ? 128u : g_cu.res_cap * 2u;
    CUdeviceptr *np = (CUdeviceptr *)realloc(g_cu.res_ptr, new_cap * sizeof(CUdeviceptr));
    if (!np) return 0;
    g_cu.res_ptr = np;
    size_t *nb = (size_t *)realloc(g_cu.res_bytes, new_cap * sizeof(size_t));
    if (!nb) return 0;
    g_cu.res_bytes = nb;
    memset(g_cu.res_ptr + g_cu.res_cap, 0, (new_cap - g_cu.res_cap) * sizeof(CUdeviceptr));
    memset(g_cu.res_bytes + g_cu.res_cap, 0, (new_cap - g_cu.res_cap) * sizeof(size_t));
    g_cu.res_cap = new_cap;
    return 1;
}

int32_t marrow_native_probe_metal(void) { return 0; }
int32_t marrow_native_probe_accel(void) { return 0; }

int32_t marrow_native_probe_cuda(void) {
    cu_lock();
    int st = marrow_cu_init_locked();
    cu_unlock();
    return (st == 1) ? 1 : 0;
}

int32_t marrow_native_probe_cuda_status(void) {
    cu_lock();
    int st = marrow_cu_init_locked();
    cu_unlock();
    return (int32_t)st;
}

uint64_t marrow_native_device_name(int32_t backend, uint8_t *buf, uint64_t cap) {
    if (!buf || cap == 0) return 0;
    const char *name = "Pure Blood SIMD";
    char tmp[224];
    if (backend == 3) {
        cu_lock();
        int st = marrow_cu_init_locked();
        if (st == 1) {
            const char *gemm = g_cu.has_cublas
                ? (g_cu.tf32_enabled ? "cuBLAS TF32" : "cuBLAS FP32")
                : "64x64 Tiled";
            const char *ptx = g_cu.used_fallback_ptx ? ", fallback PTX" : ", NVRTC";
            snprintf(tmp, sizeof(tmp), "CUDA GPU (%s + %s%s)",
                     g_cu.dev_name[0] ? g_cu.dev_name : "NVIDIA", gemm, ptx);
            name = tmp;
        } else if (st == -1) {
            name = "CUDA (NVIDIA GPU detected, init failed)";
        } else {
            name = "CUDA (no NVIDIA GPU detected)";
        }
        cu_unlock();
    }
    size_t len = strlen(name);
    if (len >= cap) len = (size_t)cap - 1;
    memcpy(buf, name, len);
    buf[len] = 0;
    return (uint64_t)len;
}

uint64_t marrow_native_gpu_allocated_bytes(int32_t backend) {
    if (backend != 3) return 0;
    cu_lock();
    uint64_t total_pool = 0;
    if (marrow_cu_init_locked() == 1) {
        for (int i = 0; i < MARROW_CUDA_POOL_SLOTS; ++i) total_pool += (uint64_t)g_cu.pool_cap[i];
        for (size_t i = 0; i < g_cu.res_cap; ++i) total_pool += (uint64_t)g_cu.res_bytes[i];
    }
    cu_unlock();
    return total_pool;
}

uint64_t marrow_native_gpu_working_set_bytes(int32_t backend) {
    if (backend != 3) return 0;
    cu_lock();
    uint64_t total_mem = 0;
    if (marrow_cu_init_locked() == 1 && g_cu.cuMemGetInfo_v2) {
        size_t free_b = 0, total_b = 0;
        if (g_cu.cuMemGetInfo_v2(&free_b, &total_b) == CUDA_SUCCESS) total_mem = (uint64_t)total_b;
    }
    cu_unlock();
    return total_mem;
}

uint64_t marrow_native_gpu_buf_alloc_bytes(int32_t backend, uint64_t num_bytes) {
    if (backend != 3 || num_bytes == 0) return 0;
    cu_lock();
    if (marrow_cu_init_locked() != 1 || g_cu.cuCtxSetCurrent(g_cu.ctx) != CUDA_SUCCESS) {
        cu_unlock();
        return 0;
    }
    size_t slot = g_cu.res_cap;
    for (size_t i = 0; i < g_cu.res_cap; ++i) {
        if (g_cu.res_ptr[i] == 0) { slot = i; break; }
    }
    if (slot == g_cu.res_cap) {
        if (!marrow_cu_res_grow_locked()) { cu_unlock(); return 0; }
    }
    size_t bytes = (size_t)num_bytes;
    CUdeviceptr ptr = 0;
    if (g_cu.cuMemAlloc_v2(&ptr, bytes) != CUDA_SUCCESS || ptr == 0) {
        cu_unlock();
        return 0;
    }
    g_cu.res_ptr[slot] = ptr;
    g_cu.res_bytes[slot] = bytes;
    cu_unlock();
    return (uint64_t)(slot + 1u);
}

uint64_t marrow_native_gpu_buf_alloc(int32_t backend, uint64_t num_floats) {
    if (num_floats == 0 || num_floats > (UINT64_MAX / sizeof(float))) return 0;
    return marrow_native_gpu_buf_alloc_bytes(backend, num_floats * sizeof(float));
}

int32_t marrow_native_gpu_buf_upload_bytes(int32_t backend, uint64_t handle, const uint8_t *src, uint64_t num_bytes) {
    if (backend != 3 || handle == 0 || !src) return -1;
    if (num_bytes == 0) return 0;
    cu_lock();
    size_t slot = (size_t)(handle - 1u);
    size_t bytes = (size_t)num_bytes;
    if (marrow_cu_init_locked() != 1 || slot >= g_cu.res_cap ||
        g_cu.res_ptr[slot] == 0 || bytes > g_cu.res_bytes[slot]) {
        cu_unlock();
        return -2;
    }
    if (g_cu.cuCtxSetCurrent(g_cu.ctx) != CUDA_SUCCESS) { cu_unlock(); return -10; }
    int rc = marrow_cu_htod_locked(0, g_cu.res_ptr[slot], src, bytes);
    int sync_rc = marrow_cu_sync_stream_locked();
    if (rc == 0) rc = sync_rc;
    cu_unlock();
    return rc;
}

int32_t marrow_native_gpu_buf_upload_i8(int32_t backend, uint64_t handle, const int8_t *src, uint64_t num_bytes) {
    return marrow_native_gpu_buf_upload_bytes(backend, handle, (const uint8_t *)src, num_bytes);
}

int32_t marrow_native_gpu_buf_upload(int32_t backend, uint64_t handle, const float *src, uint64_t num_floats) {
    if (num_floats > (UINT64_MAX / sizeof(float))) return -2;
    return marrow_native_gpu_buf_upload_bytes(backend, handle, (const uint8_t *)src, num_floats * sizeof(float));
}

int32_t marrow_native_gpu_buf_download(int32_t backend, uint64_t handle, float *dst, uint64_t num_floats) {
    if (backend != 3 || handle == 0 || !dst) return -1;
    cu_lock();
    size_t slot = (size_t)(handle - 1u);
    size_t bytes = (size_t)num_floats * sizeof(float);
    if (marrow_cu_init_locked() != 1 || slot >= g_cu.res_cap ||
        g_cu.res_ptr[slot] == 0 || bytes > g_cu.res_bytes[slot]) {
        cu_unlock();
        return -2;
    }
    if (g_cu.cuCtxSetCurrent(g_cu.ctx) != CUDA_SUCCESS) { cu_unlock(); return -10; }
    int rc = marrow_cu_dtoh_locked(0, dst, g_cu.res_ptr[slot], bytes);
    cu_unlock();
    return rc;
}

void marrow_native_gpu_buf_free(int32_t backend, uint64_t handle) {
    if (backend != 3 || handle == 0) return;
    cu_lock();
    size_t slot = (size_t)(handle - 1u);
    if (slot < g_cu.res_cap && g_cu.res_ptr[slot] && g_cu.cuMemFree_v2) {
        if (g_cu.cuCtxSetCurrent(g_cu.ctx) == CUDA_SUCCESS) {
            marrow_cu_sync_stream_locked();
        }
        g_cu.cuMemFree_v2(g_cu.res_ptr[slot]);
        g_cu.res_ptr[slot] = 0;
        g_cu.res_bytes[slot] = 0;
    }
    cu_unlock();
}

int32_t marrow_native_gpu_sgemm_resident(
    int32_t backend,
    uint64_t m, uint64_t n, uint64_t k,
    uint64_t h_a, uint64_t h_b, uint64_t h_c,
    int32_t trans_a, int32_t trans_b, float beta)
{
    if (backend != 3 || h_a == 0 || h_b == 0 || h_c == 0) return -2;
    cu_lock();
    if (marrow_cu_init_locked() != 1) { cu_unlock(); return -1; }
    if (h_a > g_cu.res_cap || h_b > g_cu.res_cap || h_c > g_cu.res_cap) { cu_unlock(); return -2; }
    if (g_cu.cuCtxSetCurrent(g_cu.ctx) != CUDA_SUCCESS) { cu_unlock(); return -10; }
    CUdeviceptr da = g_cu.res_ptr[h_a - 1u];
    CUdeviceptr db = g_cu.res_ptr[h_b - 1u];
    CUdeviceptr dc = g_cu.res_ptr[h_c - 1u];
    if (!da || !db || !dc) { cu_unlock(); return -2; }
    int32_t rc = marrow_cu_dispatch_sgemm_locked(m, n, k, da, db, dc, trans_a, trans_b, beta);
    cu_unlock();
    return rc;
}

int32_t marrow_native_gpu_sync(int32_t backend) {
    if (backend != 3) return 0;
    cu_lock();
    if (marrow_cu_init_locked() != 1) { cu_unlock(); return -1; }
    if (g_cu.cuCtxSetCurrent(g_cu.ctx) != CUDA_SUCCESS) { cu_unlock(); return -10; }
    int rc = marrow_cu_sync_stream_locked();
    cu_unlock();
    return rc;
}

int32_t marrow_native_accel_sgemm(
    uint64_t m, uint64_t n, uint64_t k,
    const float *a, const float *b, float *c,
    int32_t trans_a, int32_t trans_b, float beta)
{
    (void)m; (void)n; (void)k; (void)a; (void)b; (void)c; (void)trans_a; (void)trans_b; (void)beta;
    return -1;
}

int32_t marrow_native_gpu_sgemm(
    int32_t backend,
    uint64_t m, uint64_t n, uint64_t k,
    const float *a, const float *b, float *c,
    int32_t trans_a, int32_t trans_b, float beta)
{
    if (backend != 3) return -1;
    if (m == 0 || n == 0 || k == 0) return 0;
    cu_lock();
    if (marrow_cu_init_locked() != 1) { cu_unlock(); return -1; }
    if (g_cu.cuCtxSetCurrent(g_cu.ctx) != CUDA_SUCCESS) { cu_unlock(); return -10; }

    size_t ba = (size_t)(m * k) * sizeof(float);
    size_t bb = (size_t)(k * n) * sizeof(float);
    size_t bc = (size_t)(m * n) * sizeof(float);
    CUdeviceptr da = marrow_cu_buf_locked(0, ba);
    CUdeviceptr db = marrow_cu_buf_locked(1, bb);
    CUdeviceptr dc = marrow_cu_buf_locked(2, bc);
    if (!da || !db || !dc) { cu_unlock(); return -2; }

    if (marrow_cu_htod_locked(0, da, a, ba) != 0 ||
        marrow_cu_htod_locked(1, db, b, bb) != 0 ||
        (beta != 0.0f && marrow_cu_htod_locked(2, dc, c, bc) != 0)) {
        marrow_cu_sync_stream_locked();
        cu_unlock();
        return -11;
    }

    int32_t rc = marrow_cu_dispatch_sgemm_locked(m, n, k, da, db, dc, trans_a, trans_b, beta);
    if (rc != 0) {
        marrow_cu_sync_stream_locked();
        cu_unlock();
        return rc;
    }
    rc = marrow_cu_dtoh_locked(2, c, dc, bc);
    cu_unlock();
    return rc;
}

int32_t marrow_native_gpu_fused_linear_bias_act(
    int32_t backend,
    uint64_t m, uint64_t n, uint64_t k,
    const float *x, const float *w, const float *bias,
    int32_t has_bias, int32_t trans_b, int32_t act,
    float *out)
{
    if (backend != 3) return -1;
    if (m == 0 || n == 0 || k == 0) return 0;
    cu_lock();
    if (marrow_cu_init_locked() != 1) { cu_unlock(); return -1; }
    if (g_cu.cuCtxSetCurrent(g_cu.ctx) != CUDA_SUCCESS) { cu_unlock(); return -10; }

    size_t bx = (size_t)(m * k) * sizeof(float);
    size_t bw = (size_t)(k * n) * sizeof(float);
    size_t bo = (size_t)(m * n) * sizeof(float);
    size_t bb = has_bias ? (size_t)n * sizeof(float) : 64u;
    CUdeviceptr dx = marrow_cu_buf_locked(0, bx);
    CUdeviceptr dw = marrow_cu_buf_locked(1, bw);
    CUdeviceptr dout = marrow_cu_buf_locked(2, bo);
    CUdeviceptr db = marrow_cu_buf_locked(3, bb);
    if (!dx || !dw || !dout || !db) { cu_unlock(); return -2; }

    if (marrow_cu_htod_locked(0, dx, x, bx) != 0 ||
        marrow_cu_htod_locked(1, dw, w, bw) != 0 ||
        (has_bias && bias && marrow_cu_htod_locked(3, db, bias, (size_t)n * sizeof(float)) != 0)) {
        marrow_cu_sync_stream_locked();
        cu_unlock();
        return -11;
    }

    int32_t rc = marrow_cu_dispatch_sgemm_locked(m, n, k, dx, dw, dout, 0, trans_b, 0.0f);
    if (rc != 0) {
        marrow_cu_sync_stream_locked();
        cu_unlock();
        return rc;
    }

    if (has_bias || act != 0) {
        unsigned long long um = (unsigned long long)m;
        unsigned long long un = (unsigned long long)n;
        unsigned long long total = um * un;
        unsigned int grid = (unsigned int)((total + 255ull) / 256ull);
        void *b_args[] = { &dout, &db, &um, &un, &has_bias, &act };
        if (g_cu.cuLaunchKernel(g_cu.fn_bias_act, grid, 1u, 1u, 256u, 1u, 1u, 0u, g_cu.stream, b_args, NULL) != CUDA_SUCCESS) {
            marrow_cu_sync_stream_locked();
            cu_unlock();
            return -14;
        }
    }
    rc = marrow_cu_dtoh_locked(2, out, dout, bo);
    cu_unlock();
    return rc;
}

int32_t marrow_native_gpu_rmsnorm_fwd(
    int32_t backend,
    uint64_t rows, uint64_t cols, float eps,
    const float *x, const float *gamma,
    float *out, float *rstd)
{
    if (backend != 3) return -1;
    if (rows == 0 || cols == 0) return 0;
    cu_lock();
    if (marrow_cu_init_locked() != 1) { cu_unlock(); return -1; }
    if (g_cu.cuCtxSetCurrent(g_cu.ctx) != CUDA_SUCCESS) { cu_unlock(); return -10; }

    size_t bx = (size_t)(rows * cols) * sizeof(float);
    size_t bg = (size_t)cols * sizeof(float);
    size_t br = (size_t)rows * sizeof(float);
    CUdeviceptr dx = marrow_cu_buf_locked(0, bx);
    CUdeviceptr dg = marrow_cu_buf_locked(1, bg);
    CUdeviceptr dout = marrow_cu_buf_locked(2, bx);
    CUdeviceptr dr = marrow_cu_buf_locked(3, br);
    if (!dx || !dg || !dout || !dr) { cu_unlock(); return -2; }

    if (marrow_cu_htod_locked(0, dx, x, bx) != 0 ||
        marrow_cu_htod_locked(1, dg, gamma, bg) != 0) {
        marrow_cu_sync_stream_locked();
        cu_unlock();
        return -11;
    }

    unsigned int ur = (unsigned int)rows, uc = (unsigned int)cols;
    void *args[] = { &dx, &dg, &dout, &dr, &ur, &uc, &eps };
    if (g_cu.cuLaunchKernel(g_cu.fn_rmsnorm, ur, 1u, 1u, 128u, 1u, 1u, 0u, g_cu.stream, args, NULL) != CUDA_SUCCESS) {
        marrow_cu_sync_stream_locked();
        cu_unlock();
        return -14;
    }
    int rc = marrow_cu_dtoh_locked(2, out, dout, bx);
    if (rc == 0) rc = marrow_cu_dtoh_locked(3, rstd, dr, br);
    cu_unlock();
    return rc;
}

int32_t marrow_native_gpu_rmsnorm_bwd(
    int32_t backend,
    uint64_t rows, uint64_t cols,
    const float *x, const float *gamma, const float *rstd, const float *dout,
    float *dx, float *dgamma)
{
    if (backend != 3) return -1;
    if (rows == 0 || cols == 0) return 0;
    cu_lock();
    if (marrow_cu_init_locked() != 1) { cu_unlock(); return -1; }
    if (g_cu.cuCtxSetCurrent(g_cu.ctx) != CUDA_SUCCESS) { cu_unlock(); return -10; }

    size_t bx = (size_t)(rows * cols) * sizeof(float);
    size_t bg = (size_t)cols * sizeof(float);
    size_t br = (size_t)rows * sizeof(float);
    CUdeviceptr d_x = marrow_cu_buf_locked(0, bx);
    CUdeviceptr d_g = marrow_cu_buf_locked(1, bg);
    CUdeviceptr d_r = marrow_cu_buf_locked(2, br);
    CUdeviceptr d_dy = marrow_cu_buf_locked(3, bx);
    CUdeviceptr d_dx = marrow_cu_buf_locked(4, bx);
    CUdeviceptr d_dg = marrow_cu_buf_locked(5, bg);
    if (!d_x || !d_g || !d_r || !d_dy || !d_dx || !d_dg) { cu_unlock(); return -2; }

    if (marrow_cu_htod_locked(0, d_x, x, bx) != 0 ||
        marrow_cu_htod_locked(1, d_g, gamma, bg) != 0 ||
        marrow_cu_htod_locked(2, d_r, rstd, br) != 0 ||
        marrow_cu_htod_locked(3, d_dy, dout, bx) != 0 ||
        marrow_cu_htod_locked(4, d_dx, dx, bx) != 0 ||
        marrow_cu_htod_locked(5, d_dg, dgamma, bg) != 0) {
        marrow_cu_sync_stream_locked();
        cu_unlock();
        return -11;
    }

    unsigned int ur = (unsigned int)rows, uc = (unsigned int)cols;
    void *args[] = { &d_x, &d_g, &d_r, &d_dy, &d_dx, &d_dg, &ur, &uc };
    if (g_cu.cuLaunchKernel(g_cu.fn_rmsnorm_bwd, ur, 1u, 1u, 128u, 1u, 1u, 0u, g_cu.stream, args, NULL) != CUDA_SUCCESS) {
        marrow_cu_sync_stream_locked();
        cu_unlock();
        return -14;
    }
    int rc = marrow_cu_dtoh_locked(4, dx, d_dx, bx);
    if (rc == 0) rc = marrow_cu_dtoh_locked(5, dgamma, d_dg, bg);
    cu_unlock();
    return rc;
}

int32_t marrow_native_gpu_softmax_ce(
    int32_t backend,
    uint64_t rows, uint64_t cols,
    const float *logits, const uint32_t *targets,
    float *dlogits, int32_t compute_grad, float *loss_out)
{
    if (backend != 3 || !loss_out) return -1;
    if (rows == 0 || cols == 0) { *loss_out = 0.0f; return 0; }
    if (!logits || !targets || (compute_grad && !dlogits)) return -22;
    for (uint64_t r = 0; r < rows; ++r) {
        if ((uint64_t)targets[r] >= cols) return -22;
    }
    cu_lock();
    if (marrow_cu_init_locked() != 1) { cu_unlock(); return -1; }
    if (g_cu.cuCtxSetCurrent(g_cu.ctx) != CUDA_SUCCESS) { cu_unlock(); return -10; }

    size_t bl = (size_t)(rows * cols) * sizeof(float);
    size_t bt = (size_t)rows * sizeof(uint32_t);
    CUdeviceptr d_l = marrow_cu_buf_locked(0, bl);
    CUdeviceptr d_t = marrow_cu_buf_locked(1, bt);
    CUdeviceptr d_dl = marrow_cu_buf_locked(2, compute_grad ? bl : 64u);
    CUdeviceptr d_loss = marrow_cu_buf_locked(3, 64u);
    if (!d_l || !d_t || !d_dl || !d_loss) { cu_unlock(); return -2; }

    float zero = 0.0f;
    if (marrow_cu_htod_locked(0, d_l, logits, bl) != 0 ||
        marrow_cu_htod_locked(1, d_t, targets, bt) != 0 ||
        marrow_cu_htod_locked(3, d_loss, &zero, sizeof(float)) != 0) {
        marrow_cu_sync_stream_locked();
        cu_unlock();
        return -11;
    }

    unsigned int ur = (unsigned int)rows, uc = (unsigned int)cols;
    void *args[] = { &d_l, &d_t, &d_dl, &d_loss, &ur, &uc, &compute_grad };
    if (g_cu.cuLaunchKernel(g_cu.fn_softmax_ce, ur, 1u, 1u, 128u, 1u, 1u, 0u, g_cu.stream, args, NULL) != CUDA_SUCCESS) {
        marrow_cu_sync_stream_locked();
        cu_unlock();
        return -14;
    }
    int rc = marrow_cu_dtoh_locked(3, loss_out, d_loss, sizeof(float));
    if (rc == 0 && compute_grad) rc = marrow_cu_dtoh_locked(2, dlogits, d_dl, bl);
    cu_unlock();
    return rc;
}

int32_t marrow_native_gpu_flash_attn_fwd(
    int32_t backend,
    uint64_t batch_heads, uint64_t seq_len, uint64_t head_dim,
    int32_t causal,
    const float *q, const float *k, const float *v,
    float *out, float *lse)
{
    if (backend != 3) return -1;
    if (batch_heads == 0 || seq_len == 0 || head_dim == 0) return 0;
    cu_lock();
    if (marrow_cu_init_locked() != 1) { cu_unlock(); return -1; }
    if (g_cu.cuCtxSetCurrent(g_cu.ctx) != CUDA_SUCCESS) { cu_unlock(); return -10; }

    size_t bqkv = (size_t)(batch_heads * seq_len * head_dim) * sizeof(float);
    size_t blse = (size_t)(batch_heads * seq_len) * sizeof(float);
    CUdeviceptr dq = marrow_cu_buf_locked(0, bqkv);
    CUdeviceptr dk = marrow_cu_buf_locked(1, bqkv);
    CUdeviceptr dv = marrow_cu_buf_locked(2, bqkv);
    CUdeviceptr dout = marrow_cu_buf_locked(3, bqkv);
    CUdeviceptr dl = marrow_cu_buf_locked(4, blse);
    if (!dq || !dk || !dv || !dout || !dl) { cu_unlock(); return -2; }

    if (marrow_cu_htod_locked(0, dq, q, bqkv) != 0 ||
        marrow_cu_htod_locked(1, dk, k, bqkv) != 0 ||
        marrow_cu_htod_locked(2, dv, v, bqkv) != 0) {
        marrow_cu_sync_stream_locked();
        cu_unlock();
        return -11;
    }

    unsigned int ubh = (unsigned int)batch_heads, useq = (unsigned int)seq_len, uhd = (unsigned int)head_dim;
    float scale = 1.0f / sqrtf((float)head_dim);
    void *args[] = { &dq, &dk, &dv, &dout, &dl, &ubh, &useq, &uhd, &causal, &scale };
    // 4 warps (128 threads) per block, 1 warp per query row
    if (g_cu.cuLaunchKernel(g_cu.fn_flash_attn, (useq + 3u) / 4u, ubh, 1u, 128u, 1u, 1u, 0u, g_cu.stream, args, NULL) != CUDA_SUCCESS) {
        marrow_cu_sync_stream_locked();
        cu_unlock();
        return -14;
    }
    int rc = marrow_cu_dtoh_locked(3, out, dout, bqkv);
    if (rc == 0) rc = marrow_cu_dtoh_locked(4, lse, dl, blse);
    cu_unlock();
    return rc;
}

int32_t marrow_native_gpu_flash_attn_bwd(
    int32_t backend,
    uint64_t batch_heads, uint64_t seq_len, uint64_t head_dim,
    int32_t causal,
    const float *q, const float *k, const float *v,
    const float *out, const float *lse, const float *dout,
    float *dq, float *dk, float *dv)
{
    if (backend != 3) return -1;
    if (batch_heads == 0 || seq_len == 0 || head_dim == 0) return 0;
    cu_lock();
    if (marrow_cu_init_locked() != 1) { cu_unlock(); return -1; }
    if (g_cu.cuCtxSetCurrent(g_cu.ctx) != CUDA_SUCCESS) { cu_unlock(); return -10; }

    size_t bqkv = (size_t)(batch_heads * seq_len * head_dim) * sizeof(float);
    size_t blse = (size_t)(batch_heads * seq_len) * sizeof(float);
    CUdeviceptr d_q   = marrow_cu_buf_locked(0, bqkv);
    CUdeviceptr d_k   = marrow_cu_buf_locked(1, bqkv);
    CUdeviceptr d_v   = marrow_cu_buf_locked(2, bqkv);
    CUdeviceptr d_o   = marrow_cu_buf_locked(3, bqkv);
    CUdeviceptr d_lse = marrow_cu_buf_locked(4, blse);
    CUdeviceptr d_do  = marrow_cu_buf_locked(5, bqkv);
    CUdeviceptr d_dq  = marrow_cu_buf_locked(6, bqkv);
    CUdeviceptr d_dk  = marrow_cu_buf_locked(7, bqkv);
    CUdeviceptr d_dv  = marrow_cu_buf_locked(8, bqkv);
    if (!d_q || !d_k || !d_v || !d_o || !d_lse || !d_do || !d_dq || !d_dk || !d_dv) {
        cu_unlock();
        return -2;
    }

    if (marrow_cu_htod_locked(0, d_q, q, bqkv) != 0 ||
        marrow_cu_htod_locked(1, d_k, k, bqkv) != 0 ||
        marrow_cu_htod_locked(2, d_v, v, bqkv) != 0 ||
        marrow_cu_htod_locked(3, d_o, out, bqkv) != 0 ||
        marrow_cu_htod_locked(4, d_lse, lse, blse) != 0 ||
        marrow_cu_htod_locked(5, d_do, dout, bqkv) != 0 ||
        marrow_cu_htod_locked(6, d_dq, dq, bqkv) != 0 ||
        marrow_cu_htod_locked(7, d_dk, dk, bqkv) != 0 ||
        marrow_cu_htod_locked(8, d_dv, dv, bqkv) != 0) {
        marrow_cu_sync_stream_locked();
        cu_unlock();
        return -11;
    }

    unsigned int ubh = (unsigned int)batch_heads, useq = (unsigned int)seq_len, uhd = (unsigned int)head_dim;
    float scale = 1.0f / sqrtf((float)head_dim);
    void *args[] = { &d_q, &d_k, &d_v, &d_o, &d_lse, &d_do, &d_dq, &d_dk, &d_dv, &ubh, &useq, &uhd, &causal, &scale };
    if (g_cu.cuLaunchKernel(g_cu.fn_flash_attn_bwd, (useq + 3u) / 4u, ubh, 1u, 128u, 1u, 1u, 0u, g_cu.stream, args, NULL) != CUDA_SUCCESS) {
        marrow_cu_sync_stream_locked();
        cu_unlock();
        return -14;
    }
    int rc = marrow_cu_dtoh_locked(6, dq, d_dq, bqkv);
    if (rc == 0) rc = marrow_cu_dtoh_locked(7, dk, d_dk, bqkv);
    if (rc == 0) rc = marrow_cu_dtoh_locked(8, dv, d_dv, bqkv);
    cu_unlock();
    return rc;
}

int32_t marrow_native_gpu_adamw_step(
    int32_t backend,
    uint64_t n,
    float *param, const float *grad, float *m_buf, float *v_buf,
    float lr, float beta1, float beta2, float eps,
    float weight_decay, float bc1, float bc2)
{
    if (backend != 3) return -1;
    if (n == 0) return 0;
    cu_lock();
    if (marrow_cu_init_locked() != 1) { cu_unlock(); return -1; }
    if (g_cu.cuCtxSetCurrent(g_cu.ctx) != CUDA_SUCCESS) { cu_unlock(); return -10; }

    size_t b = (size_t)n * sizeof(float);
    CUdeviceptr dp = marrow_cu_buf_locked(0, b);
    CUdeviceptr dg = marrow_cu_buf_locked(1, b);
    CUdeviceptr dm = marrow_cu_buf_locked(2, b);
    CUdeviceptr dv = marrow_cu_buf_locked(3, b);
    if (!dp || !dg || !dm || !dv) { cu_unlock(); return -2; }

    if (marrow_cu_htod_locked(0, dp, param, b) != 0 ||
        marrow_cu_htod_locked(1, dg, grad, b) != 0 ||
        marrow_cu_htod_locked(2, dm, m_buf, b) != 0 ||
        marrow_cu_htod_locked(3, dv, v_buf, b) != 0) {
        marrow_cu_sync_stream_locked();
        cu_unlock();
        return -11;
    }

    unsigned long long un = (unsigned long long)n;
    unsigned int grid = (unsigned int)((un + 255ull) / 256ull);
    float ibc1 = 1.0f / bc1, ibc2 = 1.0f / bc2;
    void *args[] = { &dp, &dg, &dm, &dv, &un, &lr, &beta1, &beta2, &eps, &weight_decay, &ibc1, &ibc2 };
    if (g_cu.cuLaunchKernel(g_cu.fn_adamw, grid, 1u, 1u, 256u, 1u, 1u, 0u, g_cu.stream, args, NULL) != CUDA_SUCCESS) {
        marrow_cu_sync_stream_locked();
        cu_unlock();
        return -14;
    }
    int rc = marrow_cu_dtoh_locked(0, param, dp, b);
    if (rc == 0) rc = marrow_cu_dtoh_locked(2, m_buf, dm, b);
    if (rc == 0) rc = marrow_cu_dtoh_locked(3, v_buf, dv, b);
    cu_unlock();
    return rc;
}

int32_t marrow_native_gpu_lion_step(
    int32_t backend,
    uint64_t n,
    float *param, const float *grad, float *m_buf,
    float lr, float beta1, float beta2, float weight_decay)
{
    if (backend != 3) return -1;
    if (n == 0) return 0;
    cu_lock();
    if (marrow_cu_init_locked() != 1) { cu_unlock(); return -1; }
    if (g_cu.cuCtxSetCurrent(g_cu.ctx) != CUDA_SUCCESS) { cu_unlock(); return -10; }

    size_t b = (size_t)n * sizeof(float);
    CUdeviceptr dp = marrow_cu_buf_locked(0, b);
    CUdeviceptr dg = marrow_cu_buf_locked(1, b);
    CUdeviceptr dm = marrow_cu_buf_locked(2, b);
    if (!dp || !dg || !dm) { cu_unlock(); return -2; }

    if (marrow_cu_htod_locked(0, dp, param, b) != 0 ||
        marrow_cu_htod_locked(1, dg, grad, b) != 0 ||
        marrow_cu_htod_locked(2, dm, m_buf, b) != 0) {
        marrow_cu_sync_stream_locked();
        cu_unlock();
        return -11;
    }

    unsigned long long un = (unsigned long long)n;
    unsigned int grid = (unsigned int)((un + 255ull) / 256ull);
    void *args[] = { &dp, &dg, &dm, &un, &lr, &beta1, &beta2, &weight_decay };
    if (g_cu.cuLaunchKernel(g_cu.fn_lion, grid, 1u, 1u, 256u, 1u, 1u, 0u, g_cu.stream, args, NULL) != CUDA_SUCCESS) {
        marrow_cu_sync_stream_locked();
        cu_unlock();
        return -14;
    }
    int rc = marrow_cu_dtoh_locked(0, param, dp, b);
    if (rc == 0) rc = marrow_cu_dtoh_locked(2, m_buf, dm, b);
    cu_unlock();
    return rc;
}

int32_t marrow_native_gpu_q8_gemv(
    int32_t backend,
    uint64_t n, uint64_t k,
    const float *x, const float *scales, const int8_t *quants,
    float *out)
{
    if (backend != 3) return -1;
    if (n == 0 || k == 0) return 0;
    if ((k & 31u) != 0 || !x || !scales || !quants || !out) return -2;

    cu_lock();
    if (marrow_cu_init_locked() != 1 || !g_cu.fn_q8_gemv) { cu_unlock(); return -1; }
    if (g_cu.cuCtxSetCurrent(g_cu.ctx) != CUDA_SUCCESS) { cu_unlock(); return -10; }

    size_t bx = (size_t)k * sizeof(float);
    size_t bs = (size_t)(n * (k >> 5)) * sizeof(float);
    size_t bq = (size_t)(n * k) * sizeof(int8_t);
    size_t bo = (size_t)n * sizeof(float);

    CUdeviceptr dx = marrow_cu_buf_locked(0, bx);
    CUdeviceptr ds = marrow_cu_buf_locked(1, bs);
    CUdeviceptr dq = marrow_cu_buf_locked(2, bq);
    CUdeviceptr dout = marrow_cu_buf_locked(3, bo);
    if (!dx || !ds || !dq || !dout) { cu_unlock(); return -3; }

    if (marrow_cu_htod_locked(0, dx, x, bx) != 0 ||
        marrow_cu_htod_locked(1, ds, scales, bs) != 0 ||
        marrow_cu_htod_locked(2, dq, quants, bq) != 0) {
        marrow_cu_sync_stream_locked();
        cu_unlock();
        return -4;
    }

    unsigned int N = (unsigned int)n;
    unsigned int K = (unsigned int)k;
    void *params[] = { &dx, &ds, &dq, &dout, &N, &K };
    unsigned int warps_per_block = 8u; // 256 threads = 8 warps = 8 output rows per block
    unsigned int grid = (N + warps_per_block - 1u) / warps_per_block;
    CUresult r = g_cu.cuLaunchKernel(g_cu.fn_q8_gemv, grid, 1, 1, warps_per_block * 32u, 1, 1, 0, g_cu.stream, params, NULL);
    if (r != CUDA_SUCCESS) { marrow_cu_sync_stream_locked(); cu_unlock(); return -5; }
    int rc = marrow_cu_dtoh_locked(3, out, dout, bo);
    cu_unlock();
    return rc;
}

int32_t marrow_native_gpu_q4_gemv(
    int32_t backend,
    uint64_t n, uint64_t k,
    const float *x, const float *scales, const uint8_t *packed,
    float *out)
{
    if (backend != 3) return -1;
    if (n == 0 || k == 0) return 0;
    if ((k & 31u) != 0 || !x || !scales || !packed || !out) return -2;

    cu_lock();
    if (marrow_cu_init_locked() != 1 || !g_cu.fn_q4_gemv) { cu_unlock(); return -1; }
    if (g_cu.cuCtxSetCurrent(g_cu.ctx) != CUDA_SUCCESS) { cu_unlock(); return -10; }

    size_t bx = (size_t)k * sizeof(float);
    size_t bs = (size_t)(n * (k >> 5)) * sizeof(float);
    size_t bp = (size_t)(n * (k >> 1)) * sizeof(uint8_t);
    size_t bo = (size_t)n * sizeof(float);

    CUdeviceptr dx = marrow_cu_buf_locked(0, bx);
    CUdeviceptr ds = marrow_cu_buf_locked(1, bs);
    CUdeviceptr dp = marrow_cu_buf_locked(2, bp);
    CUdeviceptr dout = marrow_cu_buf_locked(3, bo);
    if (!dx || !ds || !dp || !dout) { cu_unlock(); return -3; }

    if (marrow_cu_htod_locked(0, dx, x, bx) != 0 ||
        marrow_cu_htod_locked(1, ds, scales, bs) != 0 ||
        marrow_cu_htod_locked(2, dp, packed, bp) != 0) {
        marrow_cu_sync_stream_locked();
        cu_unlock();
        return -4;
    }

    unsigned int N = (unsigned int)n;
    unsigned int K = (unsigned int)k;
    void *params[] = { &dx, &ds, &dp, &dout, &N, &K };
    unsigned int warps_per_block = 8u;
    unsigned int grid = (N + warps_per_block - 1u) / warps_per_block;
    CUresult r = g_cu.cuLaunchKernel(g_cu.fn_q4_gemv, grid, 1, 1, warps_per_block * 32u, 1, 1, 0, g_cu.stream, params, NULL);
    if (r != CUDA_SUCCESS) { marrow_cu_sync_stream_locked(); cu_unlock(); return -5; }
    int rc = marrow_cu_dtoh_locked(3, out, dout, bo);
    cu_unlock();
    return rc;
}

int32_t marrow_native_gpu_q8_gemv_resident(
    int32_t backend,
    uint64_t n, uint64_t k,
    const float *x, uint64_t h_scales, uint64_t h_quants,
    float *out)
{
    if (backend != 3) return -1;
    if (n == 0 || k == 0) return 0;
    if ((k & 31u) != 0 || !x || !out || h_scales == 0 || h_quants == 0) return -2;

    cu_lock();
    if (marrow_cu_init_locked() != 1 || !g_cu.fn_q8_gemv) { cu_unlock(); return -1; }
    size_t ss = (size_t)(h_scales - 1u);
    size_t sq = (size_t)(h_quants - 1u);
    size_t bs = (size_t)(n * (k >> 5)) * sizeof(float);
    size_t bq = (size_t)(n * k) * sizeof(int8_t);
    if (ss >= g_cu.res_cap || sq >= g_cu.res_cap ||
        g_cu.res_ptr[ss] == 0 || g_cu.res_ptr[sq] == 0 ||
        g_cu.res_bytes[ss] < bs || g_cu.res_bytes[sq] < bq) {
        cu_unlock();
        return -2;
    }
    if (g_cu.cuCtxSetCurrent(g_cu.ctx) != CUDA_SUCCESS) { cu_unlock(); return -10; }

    size_t bx = (size_t)k * sizeof(float);
    size_t bo = (size_t)n * sizeof(float);
    CUdeviceptr dx = marrow_cu_buf_locked(0, bx);
    CUdeviceptr dout = marrow_cu_buf_locked(3, bo);
    if (!dx || !dout) { cu_unlock(); return -3; }

    if (marrow_cu_htod_locked(0, dx, x, bx) != 0) {
        marrow_cu_sync_stream_locked();
        cu_unlock();
        return -4;
    }

    CUdeviceptr ds = g_cu.res_ptr[ss];
    CUdeviceptr dq = g_cu.res_ptr[sq];
    unsigned int N = (unsigned int)n;
    unsigned int K = (unsigned int)k;
    void *params[] = { &dx, &ds, &dq, &dout, &N, &K };
    unsigned int warps_per_block = 8u;
    unsigned int grid = (N + warps_per_block - 1u) / warps_per_block;
    CUresult r = g_cu.cuLaunchKernel(g_cu.fn_q8_gemv, grid, 1, 1, warps_per_block * 32u, 1, 1, 0, g_cu.stream, params, NULL);
    if (r != CUDA_SUCCESS) { marrow_cu_sync_stream_locked(); cu_unlock(); return -5; }
    int rc = marrow_cu_dtoh_locked(3, out, dout, bo);
    cu_unlock();
    return rc;
}

int32_t marrow_native_gpu_q4_gemv_resident(
    int32_t backend,
    uint64_t n, uint64_t k,
    const float *x, uint64_t h_scales, uint64_t h_packed,
    float *out)
{
    if (backend != 3) return -1;
    if (n == 0 || k == 0) return 0;
    if ((k & 31u) != 0 || !x || !out || h_scales == 0 || h_packed == 0) return -2;

    cu_lock();
    if (marrow_cu_init_locked() != 1 || !g_cu.fn_q4_gemv) { cu_unlock(); return -1; }
    size_t ss = (size_t)(h_scales - 1u);
    size_t sp = (size_t)(h_packed - 1u);
    size_t bs = (size_t)(n * (k >> 5)) * sizeof(float);
    size_t bp = (size_t)(n * (k >> 1)) * sizeof(uint8_t);
    if (ss >= g_cu.res_cap || sp >= g_cu.res_cap ||
        g_cu.res_ptr[ss] == 0 || g_cu.res_ptr[sp] == 0 ||
        g_cu.res_bytes[ss] < bs || g_cu.res_bytes[sp] < bp) {
        cu_unlock();
        return -2;
    }
    if (g_cu.cuCtxSetCurrent(g_cu.ctx) != CUDA_SUCCESS) { cu_unlock(); return -10; }

    size_t bx = (size_t)k * sizeof(float);
    size_t bo = (size_t)n * sizeof(float);
    CUdeviceptr dx = marrow_cu_buf_locked(0, bx);
    CUdeviceptr dout = marrow_cu_buf_locked(3, bo);
    if (!dx || !dout) { cu_unlock(); return -3; }

    if (marrow_cu_htod_locked(0, dx, x, bx) != 0) {
        marrow_cu_sync_stream_locked();
        cu_unlock();
        return -4;
    }

    CUdeviceptr ds = g_cu.res_ptr[ss];
    CUdeviceptr dp = g_cu.res_ptr[sp];
    unsigned int N = (unsigned int)n;
    unsigned int K = (unsigned int)k;
    void *params[] = { &dx, &ds, &dp, &dout, &N, &K };
    unsigned int warps_per_block = 8u;
    unsigned int grid = (N + warps_per_block - 1u) / warps_per_block;
    CUresult r = g_cu.cuLaunchKernel(g_cu.fn_q4_gemv, grid, 1, 1, warps_per_block * 32u, 1, 1, 0, g_cu.stream, params, NULL);
    if (r != CUDA_SUCCESS) { marrow_cu_sync_stream_locked(); cu_unlock(); return -5; }
    int rc = marrow_cu_dtoh_locked(3, out, dout, bo);
    cu_unlock();
    return rc;
}

int32_t marrow_native_gpu_mxfp4_gemv(
    int32_t backend,
    uint64_t n, uint64_t k,
    const float *x, const uint8_t *scales_e8m0, const uint8_t *packed,
    float *out)
{
    if (backend != 3) return -1;
    if (n == 0 || k == 0) return 0;
    if ((k & 31u) != 0 || !x || !scales_e8m0 || !packed || !out) return -2;

    cu_lock();
    if (marrow_cu_init_locked() != 1 || !g_cu.fn_mxfp4_gemv) { cu_unlock(); return -1; }
    if (g_cu.cuCtxSetCurrent(g_cu.ctx) != CUDA_SUCCESS) { cu_unlock(); return -10; }

    size_t bx = (size_t)k * sizeof(float);
    size_t bs = (size_t)(n * (k >> 5)) * sizeof(uint8_t);
    size_t bp = (size_t)(n * (k >> 1)) * sizeof(uint8_t);
    size_t bo = (size_t)n * sizeof(float);
    CUdeviceptr dx = marrow_cu_buf_locked(0, bx);
    CUdeviceptr ds = marrow_cu_buf_locked(1, bs);
    CUdeviceptr dp = marrow_cu_buf_locked(2, bp);
    CUdeviceptr dout = marrow_cu_buf_locked(3, bo);
    if (!dx || !ds || !dp || !dout) { cu_unlock(); return -3; }

    if (marrow_cu_htod_locked(0, dx, x, bx) != 0 ||
        marrow_cu_htod_locked(1, ds, scales_e8m0, bs) != 0 ||
        marrow_cu_htod_locked(2, dp, packed, bp) != 0) {
        marrow_cu_sync_stream_locked();
        cu_unlock();
        return -4;
    }

    unsigned int N = (unsigned int)n;
    unsigned int K = (unsigned int)k;
    void *params[] = { &dx, &ds, &dp, &dout, &N, &K };
    unsigned int warps_per_block = 8u;
    unsigned int grid = (N + warps_per_block - 1u) / warps_per_block;
    CUresult r = g_cu.cuLaunchKernel(g_cu.fn_mxfp4_gemv, grid, 1, 1, warps_per_block * 32u, 1, 1, 0, g_cu.stream, params, NULL);
    if (r != CUDA_SUCCESS) { marrow_cu_sync_stream_locked(); cu_unlock(); return -5; }
    int rc = marrow_cu_dtoh_locked(3, out, dout, bo);
    cu_unlock();
    return rc;
}

int32_t marrow_native_gpu_mxfp4_gemv_resident(
    int32_t backend,
    uint64_t n, uint64_t k,
    const float *x, uint64_t h_scales_e8m0, uint64_t h_packed,
    float *out)
{
    if (backend != 3) return -1;
    if (n == 0 || k == 0) return 0;
    if ((k & 31u) != 0 || !x || !out || h_scales_e8m0 == 0 || h_packed == 0) return -2;

    cu_lock();
    if (marrow_cu_init_locked() != 1 || !g_cu.fn_mxfp4_gemv) { cu_unlock(); return -1; }
    size_t ss = (size_t)(h_scales_e8m0 - 1u);
    size_t sp = (size_t)(h_packed - 1u);
    size_t bs = (size_t)(n * (k >> 5)) * sizeof(uint8_t);
    size_t bp = (size_t)(n * (k >> 1)) * sizeof(uint8_t);
    if (ss >= g_cu.res_cap || sp >= g_cu.res_cap ||
        g_cu.res_ptr[ss] == 0 || g_cu.res_ptr[sp] == 0 ||
        g_cu.res_bytes[ss] < bs || g_cu.res_bytes[sp] < bp) {
        cu_unlock();
        return -2;
    }
    if (g_cu.cuCtxSetCurrent(g_cu.ctx) != CUDA_SUCCESS) { cu_unlock(); return -10; }

    size_t bx = (size_t)k * sizeof(float);
    size_t bo = (size_t)n * sizeof(float);
    CUdeviceptr dx = marrow_cu_buf_locked(0, bx);
    CUdeviceptr dout = marrow_cu_buf_locked(3, bo);
    if (!dx || !dout) { cu_unlock(); return -3; }

    if (marrow_cu_htod_locked(0, dx, x, bx) != 0) {
        marrow_cu_sync_stream_locked();
        cu_unlock();
        return -4;
    }

    CUdeviceptr ds = g_cu.res_ptr[ss];
    CUdeviceptr dp = g_cu.res_ptr[sp];
    unsigned int N = (unsigned int)n;
    unsigned int K = (unsigned int)k;
    void *params[] = { &dx, &ds, &dp, &dout, &N, &K };
    unsigned int warps_per_block = 8u;
    unsigned int grid = (N + warps_per_block - 1u) / warps_per_block;
    CUresult r = g_cu.cuLaunchKernel(g_cu.fn_mxfp4_gemv, grid, 1, 1, warps_per_block * 32u, 1, 1, 0, g_cu.stream, params, NULL);
    if (r != CUDA_SUCCESS) { marrow_cu_sync_stream_locked(); cu_unlock(); return -5; }
    int rc = marrow_cu_dtoh_locked(3, out, dout, bo);
    cu_unlock();
    return rc;
}

int32_t marrow_native_gpu_swiglu_inplace(
    int32_t backend,
    uint64_t n,
    float *gate, const float *up)
{
    if (backend != 3) return -1;
    if (n == 0) return 0;
    if (!gate || !up) return -2;

    cu_lock();
    if (marrow_cu_init_locked() != 1 || !g_cu.fn_swiglu) { cu_unlock(); return -1; }
    if (g_cu.cuCtxSetCurrent(g_cu.ctx) != CUDA_SUCCESS) { cu_unlock(); return -10; }

    size_t b = (size_t)n * sizeof(float);
    CUdeviceptr dg = marrow_cu_buf_locked(0, b);
    CUdeviceptr du = marrow_cu_buf_locked(1, b);
    if (!dg || !du) { cu_unlock(); return -3; }
    if (marrow_cu_htod_locked(0, dg, gate, b) != 0 ||
        marrow_cu_htod_locked(1, du, up, b) != 0) {
        marrow_cu_sync_stream_locked();
        cu_unlock();
        return -4;
    }
    unsigned long long nn = (unsigned long long)n;
    void *params[] = { &dg, &du, &nn };
    unsigned int grid = (unsigned int)((n + 255u) / 256u);
    CUresult r = g_cu.cuLaunchKernel(g_cu.fn_swiglu, grid, 1, 1, 256, 1, 1, 0, g_cu.stream, params, NULL);
    if (r != CUDA_SUCCESS) { marrow_cu_sync_stream_locked(); cu_unlock(); return -5; }
    int rc = marrow_cu_dtoh_locked(0, gate, dg, b);
    cu_unlock();
    return rc;
}

int32_t marrow_native_gpu_rope_pos(
    int32_t backend,
    uint64_t n_heads, uint64_t head_dim, uint64_t pos,
    float theta_base, int32_t neox,
    float *x)
{
    if (backend != 3) return -1;
    if (n_heads == 0 || head_dim < 2) return 0;
    if (!x) return -2;

    cu_lock();
    if (marrow_cu_init_locked() != 1 || !g_cu.fn_rope_pos) { cu_unlock(); return -1; }
    if (g_cu.cuCtxSetCurrent(g_cu.ctx) != CUDA_SUCCESS) { cu_unlock(); return -10; }

    size_t b = (size_t)(n_heads * head_dim) * sizeof(float);
    CUdeviceptr dx = marrow_cu_buf_locked(0, b);
    if (!dx) { cu_unlock(); return -3; }
    if (marrow_cu_htod_locked(0, dx, x, b) != 0) { marrow_cu_sync_stream_locked(); cu_unlock(); return -4; }

    unsigned int nh = (unsigned int)n_heads;
    unsigned int hd = (unsigned int)head_dim;
    unsigned int p = (unsigned int)pos;
    int nx = (int)neox;
    void *params[] = { &dx, &nh, &hd, &p, &theta_base, &nx };
    unsigned int total = nh * (hd >> 1);
    unsigned int grid = (total + 255u) / 256u;
    CUresult r = g_cu.cuLaunchKernel(g_cu.fn_rope_pos, grid, 1, 1, 256, 1, 1, 0, g_cu.stream, params, NULL);
    if (r != CUDA_SUCCESS) { marrow_cu_sync_stream_locked(); cu_unlock(); return -5; }
    int rc = marrow_cu_dtoh_locked(0, x, dx, b);
    cu_unlock();
    return rc;
}
