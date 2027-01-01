// NVIDIA CUDA Driver API + NVRTC runtime-compiled GPU backend for Marrow (Linux & Windows).
// Dynamically loads `libcuda.so.1` / `nvcuda.dll` + `libnvrtc.so` / `nvrtc64_*.dll` so binaries
// build cleanly with ZERO compile-time CUDA SDK dependency and activate NVIDIA GPU acceleration
// automatically whenever an NVIDIA driver + GPU is present at runtime!
//
// Features:
// - Persistent reusable 5-slot CUDA device memory pool (zero per-op cudaMalloc/cudaFree fragmentation!)
// - NVRTC JIT-compiled CUDA C compute kernels (tiled shared-mem SGEMM, fused Linear+Bias+Act,
//   fused RMSNorm, online-softmax FlashAttention-2 with O(T) VRAM, fused AdamW & Lion!)
// - Live VRAM telemetry via `cuMemGetInfo_v2` & `cuDeviceGetName`
#include "marrow_native.h"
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
  static void cu_lock(void) { if (!g_cu_cs_init) { InitializeCriticalSection(&g_cu_cs); g_cu_cs_init = 1; } EnterCriticalSection(&g_cu_cs); }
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

// Minimal CUDA Driver API & NVRTC types (no cuda.h / nvrtc.h required at build time!)
typedef int CUresult;
typedef int CUdevice;
typedef void *CUcontext;
typedef void *CUmodule;
typedef void *CUfunction;
typedef void *CUstream;
typedef uint64_t CUdeviceptr;
typedef void *nvrtcProgram;
typedef int nvrtcResult;

#define CUDA_SUCCESS 0
#define NVRTC_SUCCESS 0

typedef CUresult (*fn_cuInit)(unsigned int);
typedef CUresult (*fn_cuDeviceGetCount)(int *);
typedef CUresult (*fn_cuDeviceGet)(CUdevice *, int);
typedef CUresult (*fn_cuDeviceGetName)(char *, int, CUdevice);
typedef CUresult (*fn_cuCtxCreate_v2)(CUcontext *, unsigned int, CUdevice);
typedef CUresult (*fn_cuCtxSetCurrent)(CUcontext);
typedef CUresult (*fn_cuModuleLoadData)(CUmodule *, const void *);
typedef CUresult (*fn_cuModuleGetFunction)(CUfunction *, CUmodule, const char *);
typedef CUresult (*fn_cuMemAlloc_v2)(CUdeviceptr *, size_t);
typedef CUresult (*fn_cuMemFree_v2)(CUdeviceptr);
typedef CUresult (*fn_cuMemcpyHtoD_v2)(CUdeviceptr, const void *, size_t);
typedef CUresult (*fn_cuMemcpyDtoH_v2)(void *, CUdeviceptr, size_t);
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

// Embedded CUDA C compute kernels compiled to PTX via NVRTC on first use.
static const char *kMarrowCudaSource =
"extern \"C\" {\n"
"__global__ void marrow_cuda_sgemm(\n"
"    const float* A, const float* B, float* C,\n"
"    unsigned int M, unsigned int N, unsigned int K,\n"
"    int trans_a, int trans_b, float beta)\n"
"{\n"
"    __shared__ float As[16][16];\n"
"    __shared__ float Bs[16][16];\n"
"    unsigned int row = blockIdx.y * 16 + threadIdx.y;\n"
"    unsigned int col = blockIdx.x * 16 + threadIdx.x;\n"
"    float acc = 0.0f;\n"
"    unsigned int tiles = (K + 15) / 16;\n"
"    for (unsigned int t = 0; t < tiles; ++t) {\n"
"        unsigned int ka = t * 16 + threadIdx.x;\n"
"        unsigned int kb = t * 16 + threadIdx.y;\n"
"        As[threadIdx.y][threadIdx.x] = (row < M && ka < K) ? (trans_a ? A[ka * M + row] : A[row * K + ka]) : 0.0f;\n"
"        Bs[threadIdx.y][threadIdx.x] = (kb < K && col < N) ? (trans_b ? B[col * K + kb] : B[kb * N + col]) : 0.0f;\n"
"        __syncthreads();\n"
"        #pragma unroll\n"
"        for (int k = 0; k < 16; ++k) acc = fmaf(As[threadIdx.y][k], Bs[k][threadIdx.x], acc);\n"
"        __syncthreads();\n"
"    }\n"
"    if (row < M && col < N) {\n"
"        unsigned int idx = row * N + col;\n"
"        C[idx] = (beta == 0.0f) ? acc : (beta * C[idx] + acc);\n"
"    }\n"
"}\n"
"__global__ void marrow_cuda_bias_act(float* C, const float* bias, unsigned int M, unsigned int N, int has_bias, int act) {\n"
"    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;\n"
"    if (i >= M * N) return;\n"
"    float v = C[i] + (has_bias ? bias[i % N] : 0.0f);\n"
"    if (act == 1) v = v > 0.0f ? v : 0.0f;\n"
"    else if (act == 2) { float inner = 0.7978845608f * (v + 0.044715f * v * v * v); inner = inner > 10.0f ? 10.0f : (inner < -10.0f ? -10.0f : inner); v = 0.5f * v * (1.0f + tanhf(inner)); }\n"
"    else if (act == 3) { float nv = -v; nv = nv > 80.0f ? 80.0f : (nv < -80.0f ? -80.0f : nv); v = v / (1.0f + expf(nv)); }\n"
"    else if (act == 4) { float cv = v > 10.0f ? 10.0f : (v < -10.0f ? -10.0f : v); v = tanhf(cv); }\n"
"    C[i] = v;\n"
"}\n"
"__global__ void marrow_cuda_rmsnorm(const float* X, const float* gamma, float* out, float* rstd, unsigned int rows, unsigned int cols, float eps) {\n"
"    unsigned int r = blockIdx.x * blockDim.x + threadIdx.x;\n"
"    if (r >= rows) return;\n"
"    unsigned int off = r * cols;\n"
"    float ss = 0.0f;\n"
"    for (unsigned int c = 0; c < cols; ++c) { float v = X[off + c]; ss = fmaf(v, v, ss); }\n"
"    float inv = rsqrtf(ss / (float)cols + eps);\n"
"    rstd[r] = inv;\n"
"    for (unsigned int c = 0; c < cols; ++c) out[off + c] = X[off + c] * inv * gamma[c];\n"
"}\n"
"__global__ void marrow_cuda_flash_attn(const float* Q, const float* K, const float* V, float* O, float* LSE, unsigned int bh_n, unsigned int seq, unsigned int hd, int causal, float scale) {\n"
"    unsigned int qi = blockIdx.x * blockDim.x + threadIdx.x;\n"
"    unsigned int bh = blockIdx.y;\n"
"    if (qi >= seq || bh >= bh_n) return;\n"
"    unsigned int base = bh * seq * hd;\n"
"    unsigned int q_off = base + qi * hd;\n"
"    for (unsigned int d = 0; d < hd; ++d) O[q_off + d] = 0.0f;\n"
"    float m_i = -1.0e30f, l_i = 0.0f;\n"
"    unsigned int k_end = causal ? (qi + 1) : seq;\n"
"    for (unsigned int kj = 0; kj < k_end; ++kj) {\n"
"        unsigned int k_off = base + kj * hd;\n"
"        float score = 0.0f;\n"
"        for (unsigned int d = 0; d < hd; ++d) score = fmaf(Q[q_off + d], K[k_off + d], score);\n"
"        score *= scale;\n"
"        float m_new = score > m_i ? score : m_i;\n"
"        float alpha = expf(m_i - m_new);\n"
"        float prob = expf(score - m_new);\n"
"        if (l_i > 0.0f) { for (unsigned int d = 0; d < hd; ++d) O[q_off + d] = fmaf(prob, V[k_off + d], O[q_off + d] * alpha); }\n"
"        else { for (unsigned int d = 0; d < hd; ++d) O[q_off + d] = prob * V[k_off + d]; }\n"
"        l_i = l_i * alpha + prob;\n"
"        m_i = m_new;\n"
"    }\n"
"    float inv_l = l_i > 0.0f ? (1.0f / l_i) : 0.0f;\n"
"    for (unsigned int d = 0; d < hd; ++d) O[q_off + d] *= inv_l;\n"
"    LSE[bh * seq + qi] = m_i + logf(l_i);\n"
"}\n"
"__global__ void marrow_cuda_adamw(float* param, const float* grad, float* m, float* v, unsigned int n, float lr, float b1, float b2, float eps, float wd, float ibc1, float ibc2) {\n"
"    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;\n"
"    if (i >= n) return;\n"
"    float g = grad[i];\n"
"    float mi = b1 * m[i] + (1.0f - b1) * g;\n"
"    float vi = b2 * v[i] + (1.0f - b2) * g * g;\n"
"    m[i] = mi; v[i] = vi;\n"
"    param[i] = param[i] * (1.0f - lr * wd) - lr * (mi * ibc1) / (sqrtf(vi * ibc2) + eps);\n"
"}\n"
"__global__ void marrow_cuda_lion(float* param, const float* grad, float* m, unsigned int n, float lr, float b1, float b2, float wd) {\n"
"    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;\n"
"    if (i >= n) return;\n"
"    float g = grad[i];\n"
"    float mi = m[i];\n"
"    float interp = b1 * mi + (1.0f - b1) * g;\n"
"    float sgn = interp > 0.0f ? 1.0f : (interp < 0.0f ? -1.0f : 0.0f);\n"
"    param[i] = param[i] * (1.0f - lr * wd) - lr * sgn;\n"
"    m[i] = b2 * mi + (1.0f - b2) * g;\n"
"}\n"
"}\n";

typedef struct {
    int initialized;
    int available;
    char dev_name[128];
    CUdevice device;
    CUcontext ctx;
    CUmodule mod;
    CUfunction fn_sgemm, fn_bias_act, fn_rmsnorm, fn_flash_attn, fn_adamw, fn_lion;
    CUdeviceptr pool[5];
    size_t pool_cap[5];
    // Dynamically loaded driver symbols
    fn_cuInit cuInit;
    fn_cuDeviceGetCount cuDeviceGetCount;
    fn_cuDeviceGet cuDeviceGet;
    fn_cuDeviceGetName cuDeviceGetName;
    fn_cuCtxCreate_v2 cuCtxCreate_v2;
    fn_cuCtxSetCurrent cuCtxSetCurrent;
    fn_cuModuleLoadData cuModuleLoadData;
    fn_cuModuleGetFunction cuModuleGetFunction;
    fn_cuMemAlloc_v2 cuMemAlloc_v2;
    fn_cuMemFree_v2 cuMemFree_v2;
    fn_cuMemcpyHtoD_v2 cuMemcpyHtoD_v2;
    fn_cuMemcpyDtoH_v2 cuMemcpyDtoH_v2;
    fn_cuMemGetInfo_v2 cuMemGetInfo_v2;
    fn_cuLaunchKernel cuLaunchKernel;
    fn_cuCtxSynchronize cuCtxSynchronize;
} MarrowCudaCtx;

static MarrowCudaCtx g_cu;

static int marrow_cu_init_locked(void) {
    if (g_cu.initialized) return g_cu.available;
    g_cu.initialized = 1;
    g_cu.available = 0;

#ifdef _WIN32
    dyn_lib_t libcu = dyn_open("nvcuda.dll");
    dyn_lib_t libnv = dyn_open("nvrtc64_120_0.dll");
    if (!libnv) libnv = dyn_open("nvrtc64_112_0.dll");
#else
    dyn_lib_t libcu = dyn_open("libcuda.so.1");
    if (!libcu) libcu = dyn_open("libcuda.so");
    dyn_lib_t libnv = dyn_open("libnvrtc.so.12");
    if (!libnv) libnv = dyn_open("libnvrtc.so");
#endif
    if (!libcu || !libnv) return 0;

    g_cu.cuInit               = (fn_cuInit)dyn_sym(libcu, "cuInit");
    g_cu.cuDeviceGetCount     = (fn_cuDeviceGetCount)dyn_sym(libcu, "cuDeviceGetCount");
    g_cu.cuDeviceGet          = (fn_cuDeviceGet)dyn_sym(libcu, "cuDeviceGet");
    g_cu.cuDeviceGetName      = (fn_cuDeviceGetName)dyn_sym(libcu, "cuDeviceGetName");
    g_cu.cuCtxCreate_v2       = (fn_cuCtxCreate_v2)dyn_sym(libcu, "cuCtxCreate_v2");
    g_cu.cuCtxSetCurrent      = (fn_cuCtxSetCurrent)dyn_sym(libcu, "cuCtxSetCurrent");
    g_cu.cuModuleLoadData     = (fn_cuModuleLoadData)dyn_sym(libcu, "cuModuleLoadData");
    g_cu.cuModuleGetFunction  = (fn_cuModuleGetFunction)dyn_sym(libcu, "cuModuleGetFunction");
    g_cu.cuMemAlloc_v2        = (fn_cuMemAlloc_v2)dyn_sym(libcu, "cuMemAlloc_v2");
    g_cu.cuMemFree_v2         = (fn_cuMemFree_v2)dyn_sym(libcu, "cuMemFree_v2");
    g_cu.cuMemcpyHtoD_v2      = (fn_cuMemcpyHtoD_v2)dyn_sym(libcu, "cuMemcpyHtoD_v2");
    g_cu.cuMemcpyDtoH_v2      = (fn_cuMemcpyDtoH_v2)dyn_sym(libcu, "cuMemcpyDtoH_v2");
    g_cu.cuMemGetInfo_v2      = (fn_cuMemGetInfo_v2)dyn_sym(libcu, "cuMemGetInfo_v2");
    g_cu.cuLaunchKernel       = (fn_cuLaunchKernel)dyn_sym(libcu, "cuLaunchKernel");
    g_cu.cuCtxSynchronize     = (fn_cuCtxSynchronize)dyn_sym(libcu, "cuCtxSynchronize");

    fn_nvrtcCreateProgram  nvCreate  = (fn_nvrtcCreateProgram)dyn_sym(libnv, "nvrtcCreateProgram");
    fn_nvrtcCompileProgram nvCompile = (fn_nvrtcCompileProgram)dyn_sym(libnv, "nvrtcCompileProgram");
    fn_nvrtcGetPTXSize     nvPtxSz   = (fn_nvrtcGetPTXSize)dyn_sym(libnv, "nvrtcGetPTXSize");
    fn_nvrtcGetPTX         nvPtx     = (fn_nvrtcGetPTX)dyn_sym(libnv, "nvrtcGetPTX");
    fn_nvrtcDestroyProgram nvDestroy = (fn_nvrtcDestroyProgram)dyn_sym(libnv, "nvrtcDestroyProgram");

    if (!g_cu.cuInit || !g_cu.cuDeviceGetCount || !g_cu.cuDeviceGet || !g_cu.cuCtxCreate_v2 ||
        !g_cu.cuModuleLoadData || !g_cu.cuModuleGetFunction || !g_cu.cuMemAlloc_v2 ||
        !g_cu.cuMemcpyHtoD_v2 || !g_cu.cuMemcpyDtoH_v2 || !g_cu.cuLaunchKernel ||
        !nvCreate || !nvCompile || !nvPtxSz || !nvPtx || !nvDestroy) {
        return 0;
    }

    if (g_cu.cuInit(0) != CUDA_SUCCESS) return 0;
    int count = 0;
    if (g_cu.cuDeviceGetCount(&count) != CUDA_SUCCESS || count <= 0) return 0;
    if (g_cu.cuDeviceGet(&g_cu.device, 0) != CUDA_SUCCESS) return 0;
    if (g_cu.cuDeviceGetName) {
        g_cu.cuDeviceGetName(g_cu.dev_name, (int)sizeof(g_cu.dev_name) - 1, g_cu.device);
    }
    if (g_cu.cuCtxCreate_v2(&g_cu.ctx, 0, g_cu.device) != CUDA_SUCCESS) return 0;

    // Compile CUDA C kernels to PTX via NVRTC
    nvrtcProgram prog = NULL;
    if (nvCreate(&prog, kMarrowCudaSource, "marrow_kernels.cu", 0, NULL, NULL) != NVRTC_SUCCESS) return 0;
    const char *opts[] = { "--use_fast_math" };
    if (nvCompile(prog, 1, opts) != NVRTC_SUCCESS) {
        nvDestroy(&prog);
        return 0;
    }
    size_t ptx_size = 0;
    nvPtxSz(prog, &ptx_size);
    char *ptx = (char *)malloc(ptx_size + 1);
    if (!ptx) { nvDestroy(&prog); return 0; }
    nvPtx(prog, ptx);
    ptx[ptx_size] = 0;
    nvDestroy(&prog);

    CUresult mr = g_cu.cuModuleLoadData(&g_cu.mod, ptx);
    free(ptx);
    if (mr != CUDA_SUCCESS) return 0;

    if (g_cu.cuModuleGetFunction(&g_cu.fn_sgemm,      g_cu.mod, "marrow_cuda_sgemm") != CUDA_SUCCESS ||
        g_cu.cuModuleGetFunction(&g_cu.fn_bias_act,   g_cu.mod, "marrow_cuda_bias_act") != CUDA_SUCCESS ||
        g_cu.cuModuleGetFunction(&g_cu.fn_rmsnorm,    g_cu.mod, "marrow_cuda_rmsnorm") != CUDA_SUCCESS ||
        g_cu.cuModuleGetFunction(&g_cu.fn_flash_attn, g_cu.mod, "marrow_cuda_flash_attn") != CUDA_SUCCESS ||
        g_cu.cuModuleGetFunction(&g_cu.fn_adamw,      g_cu.mod, "marrow_cuda_adamw") != CUDA_SUCCESS ||
        g_cu.cuModuleGetFunction(&g_cu.fn_lion,       g_cu.mod, "marrow_cuda_lion") != CUDA_SUCCESS) {
        return 0;
    }

    g_cu.available = 1;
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

int32_t marrow_native_probe_metal(void) { return 0; }
int32_t marrow_native_probe_accel(void) { return 0; }

int32_t marrow_native_probe_cuda(void) {
    cu_lock();
    int ok = marrow_cu_init_locked();
    cu_unlock();
    return ok ? 1 : 0;
}

uint64_t marrow_native_device_name(int32_t backend, uint8_t *buf, uint64_t cap) {
    if (!buf || cap == 0) return 0;
    const char *name = "Pure Blood SIMD";
    char tmp[160];
    if (backend == 3) {
        cu_lock();
        if (marrow_cu_init_locked()) {
            snprintf(tmp, sizeof(tmp), "CUDA GPU (%s)", g_cu.dev_name[0] ? g_cu.dev_name : "NVIDIA");
            name = tmp;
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
    if (marrow_cu_init_locked()) {
        for (int i = 0; i < 5; ++i) total_pool += (uint64_t)g_cu.pool_cap[i];
    }
    cu_unlock();
    return total_pool;
}

uint64_t marrow_native_gpu_working_set_bytes(int32_t backend) {
    if (backend != 3) return 0;
    cu_lock();
    uint64_t total_mem = 0;
    if (marrow_cu_init_locked() && g_cu.cuMemGetInfo_v2) {
        size_t free_b = 0, total_b = 0;
        if (g_cu.cuMemGetInfo_v2(&free_b, &total_b) == CUDA_SUCCESS) total_mem = (uint64_t)total_b;
    }
    cu_unlock();
    return total_mem;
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
    if (!marrow_cu_init_locked()) { cu_unlock(); return -1; }
    g_cu.cuCtxSetCurrent(g_cu.ctx);

    size_t ba = (size_t)(m * k) * sizeof(float);
    size_t bb = (size_t)(k * n) * sizeof(float);
    size_t bc = (size_t)(m * n) * sizeof(float);
    CUdeviceptr da = marrow_cu_buf_locked(0, ba);
    CUdeviceptr db = marrow_cu_buf_locked(1, bb);
    CUdeviceptr dc = marrow_cu_buf_locked(2, bc);
    if (!da || !db || !dc) { cu_unlock(); return -2; }

    g_cu.cuMemcpyHtoD_v2(da, a, ba);
    g_cu.cuMemcpyHtoD_v2(db, b, bb);
    if (beta != 0.0f) g_cu.cuMemcpyHtoD_v2(dc, c, bc);

    unsigned int um = (unsigned int)m, un = (unsigned int)n, uk = (unsigned int)k;
    void *args[] = { &da, &db, &dc, &um, &un, &uk, &trans_a, &trans_b, &beta };
    g_cu.cuLaunchKernel(g_cu.fn_sgemm, (un + 15) / 16, (um + 15) / 16, 1, 16, 16, 1, 0, NULL, args, NULL);
    g_cu.cuCtxSynchronize();
    g_cu.cuMemcpyDtoH_v2(c, dc, bc);
    cu_unlock();
    return 0;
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
    if (!marrow_cu_init_locked()) { cu_unlock(); return -1; }
    g_cu.cuCtxSetCurrent(g_cu.ctx);

    size_t bx = (size_t)(m * k) * sizeof(float);
    size_t bw = (size_t)(k * n) * sizeof(float);
    size_t bo = (size_t)(m * n) * sizeof(float);
    size_t bb = has_bias ? (size_t)n * sizeof(float) : 64u;
    CUdeviceptr dx = marrow_cu_buf_locked(0, bx);
    CUdeviceptr dw = marrow_cu_buf_locked(1, bw);
    CUdeviceptr dout = marrow_cu_buf_locked(2, bo);
    CUdeviceptr db = marrow_cu_buf_locked(3, bb);
    if (!dx || !dw || !dout || !db) { cu_unlock(); return -2; }

    g_cu.cuMemcpyHtoD_v2(dx, x, bx);
    g_cu.cuMemcpyHtoD_v2(dw, w, bw);
    if (has_bias && bias) g_cu.cuMemcpyHtoD_v2(db, bias, (size_t)n * sizeof(float));

    unsigned int um = (unsigned int)m, un = (unsigned int)n, uk = (unsigned int)k;
    int ta = 0; float beta = 0.0f;
    void *g_args[] = { &dx, &dw, &dout, &um, &un, &uk, &ta, &trans_b, &beta };
    g_cu.cuLaunchKernel(g_cu.fn_sgemm, (un + 15) / 16, (um + 15) / 16, 1, 16, 16, 1, 0, NULL, g_args, NULL);
    if (has_bias || act != 0) {
        unsigned int total = um * un;
        void *b_args[] = { &dout, &db, &um, &un, &has_bias, &act };
        g_cu.cuLaunchKernel(g_cu.fn_bias_act, (total + 255) / 256, 1, 1, 256, 1, 1, 0, NULL, b_args, NULL);
    }
    g_cu.cuCtxSynchronize();
    g_cu.cuMemcpyDtoH_v2(out, dout, bo);
    cu_unlock();
    return 0;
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
    if (!marrow_cu_init_locked()) { cu_unlock(); return -1; }
    g_cu.cuCtxSetCurrent(g_cu.ctx);

    size_t bx = (size_t)(rows * cols) * sizeof(float);
    size_t bg = (size_t)cols * sizeof(float);
    size_t br = (size_t)rows * sizeof(float);
    CUdeviceptr dx = marrow_cu_buf_locked(0, bx);
    CUdeviceptr dg = marrow_cu_buf_locked(1, bg);
    CUdeviceptr dout = marrow_cu_buf_locked(2, bx);
    CUdeviceptr dr = marrow_cu_buf_locked(3, br);
    g_cu.cuMemcpyHtoD_v2(dx, x, bx);
    g_cu.cuMemcpyHtoD_v2(dg, gamma, bg);

    unsigned int ur = (unsigned int)rows, uc = (unsigned int)cols;
    void *args[] = { &dx, &dg, &dout, &dr, &ur, &uc, &eps };
    g_cu.cuLaunchKernel(g_cu.fn_rmsnorm, (ur + 63) / 64, 1, 1, 64, 1, 1, 0, NULL, args, NULL);
    g_cu.cuCtxSynchronize();
    g_cu.cuMemcpyDtoH_v2(out, dout, bx);
    g_cu.cuMemcpyDtoH_v2(rstd, dr, br);
    cu_unlock();
    return 0;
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
    if (!marrow_cu_init_locked()) { cu_unlock(); return -1; }
    g_cu.cuCtxSetCurrent(g_cu.ctx);

    size_t bqkv = (size_t)(batch_heads * seq_len * head_dim) * sizeof(float);
    size_t blse = (size_t)(batch_heads * seq_len) * sizeof(float);
    CUdeviceptr dq = marrow_cu_buf_locked(0, bqkv);
    CUdeviceptr dk = marrow_cu_buf_locked(1, bqkv);
    CUdeviceptr dv = marrow_cu_buf_locked(2, bqkv);
    CUdeviceptr dout = marrow_cu_buf_locked(3, bqkv);
    CUdeviceptr dl = marrow_cu_buf_locked(4, blse);
    g_cu.cuMemcpyHtoD_v2(dq, q, bqkv);
    g_cu.cuMemcpyHtoD_v2(dk, k, bqkv);
    g_cu.cuMemcpyHtoD_v2(dv, v, bqkv);

    unsigned int ubh = (unsigned int)batch_heads, useq = (unsigned int)seq_len, uhd = (unsigned int)head_dim;
    float scale = 1.0f / sqrtf((float)head_dim);
    void *args[] = { &dq, &dk, &dv, &dout, &dl, &ubh, &useq, &uhd, &causal, &scale };
    g_cu.cuLaunchKernel(g_cu.fn_flash_attn, (useq + 31) / 32, ubh, 1, 32, 1, 1, 0, NULL, args, NULL);
    g_cu.cuCtxSynchronize();
    g_cu.cuMemcpyDtoH_v2(out, dout, bqkv);
    g_cu.cuMemcpyDtoH_v2(lse, dl, blse);
    cu_unlock();
    return 0;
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
    if (!marrow_cu_init_locked()) { cu_unlock(); return -1; }
    g_cu.cuCtxSetCurrent(g_cu.ctx);

    size_t b = (size_t)n * sizeof(float);
    CUdeviceptr dp = marrow_cu_buf_locked(0, b);
    CUdeviceptr dg = marrow_cu_buf_locked(1, b);
    CUdeviceptr dm = marrow_cu_buf_locked(2, b);
    CUdeviceptr dv = marrow_cu_buf_locked(3, b);
    g_cu.cuMemcpyHtoD_v2(dp, param, b);
    g_cu.cuMemcpyHtoD_v2(dg, grad, b);
    g_cu.cuMemcpyHtoD_v2(dm, m_buf, b);
    g_cu.cuMemcpyHtoD_v2(dv, v_buf, b);

    unsigned int un = (unsigned int)n;
    float ibc1 = 1.0f / bc1, ibc2 = 1.0f / bc2;
    void *args[] = { &dp, &dg, &dm, &dv, &un, &lr, &beta1, &beta2, &eps, &weight_decay, &ibc1, &ibc2 };
    g_cu.cuLaunchKernel(g_cu.fn_adamw, (un + 255) / 256, 1, 1, 256, 1, 1, 0, NULL, args, NULL);
    g_cu.cuCtxSynchronize();
    g_cu.cuMemcpyDtoH_v2(param, dp, b);
    g_cu.cuMemcpyDtoH_v2(m_buf, dm, b);
    g_cu.cuMemcpyDtoH_v2(v_buf, dv, b);
    cu_unlock();
    return 0;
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
    if (!marrow_cu_init_locked()) { cu_unlock(); return -1; }
    g_cu.cuCtxSetCurrent(g_cu.ctx);

    size_t b = (size_t)n * sizeof(float);
    CUdeviceptr dp = marrow_cu_buf_locked(0, b);
    CUdeviceptr dg = marrow_cu_buf_locked(1, b);
    CUdeviceptr dm = marrow_cu_buf_locked(2, b);
    g_cu.cuMemcpyHtoD_v2(dp, param, b);
    g_cu.cuMemcpyHtoD_v2(dg, grad, b);
    g_cu.cuMemcpyHtoD_v2(dm, m_buf, b);

    unsigned int un = (unsigned int)n;
    void *args[] = { &dp, &dg, &dm, &un, &lr, &beta1, &beta2, &weight_decay };
    g_cu.cuLaunchKernel(g_cu.fn_lion, (un + 255) / 256, 1, 1, 256, 1, 1, 0, NULL, args, NULL);
    g_cu.cuCtxSynchronize();
    g_cu.cuMemcpyDtoH_v2(param, dp, b);
    g_cu.cuMemcpyDtoH_v2(m_buf, dm, b);
    cu_unlock();
    return 0;
}
