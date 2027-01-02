// Apple Silicon Metal GPU + Apple Accelerate AMX native backend for Marrow.
// Uses MTLResourceStorageModeShared persistent reusable buffer pool for zero-fragmentation
// Apple Silicon unified memory execution + tiled shared-memory Metal compute shaders!
#if !__has_feature(objc_arc)
#error "marrow_metal.m requires -fobjc-arc"
#endif

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <Accelerate/Accelerate.h>
#include <math.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>
#include "marrow_native.h"

// Embedded Metal Shading Language (MSL) compute kernels compiled once per process.
static NSString *const kMarrowMetalSource = @R"MSL(
#include <metal_stdlib>
using namespace metal;

struct GemmParams {
    uint M;
    uint N;
    uint K;
    uint trans_a;
    uint trans_b;
    float beta;
    uint has_bias;
    uint act; // 0=None, 1=Relu, 2=Gelu, 3=Silu, 4=Tanh
};

// 16x16 threadgroup shared-memory tiled SGEMM with fused epilogue (bias + ReLU/GELU/SiLU/Tanh)
// Single kernel dispatch — zero intermediate global memory traffic and zero barrier hazard!
kernel void marrow_sgemm_tiled(
    device const float* A [[buffer(0)]],
    device const float* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    device const float* bias [[buffer(3)]],
    constant GemmParams& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]],
    uint2 tg_id [[threadgroup_position_in_grid]])
{
    constexpr uint TILE = 16;
    threadgroup float As[TILE][TILE];
    threadgroup float Bs[TILE][TILE];

    uint row = tg_id.y * TILE + tid.y;
    uint col = tg_id.x * TILE + tid.x;
    float acc = 0.0f;

    uint num_tiles = (p.K + TILE - 1) / TILE;
    for (uint t = 0; t < num_tiles; ++t) {
        uint k_a = t * TILE + tid.x;
        uint k_b = t * TILE + tid.y;

        if (row < p.M && k_a < p.K) {
            As[tid.y][tid.x] = p.trans_a ? A[k_a * p.M + row] : A[row * p.K + k_a];
        } else {
            As[tid.y][tid.x] = 0.0f;
        }

        if (k_b < p.K && col < p.N) {
            Bs[tid.y][tid.x] = p.trans_b ? B[col * p.K + k_b] : B[k_b * p.N + col];
        } else {
            Bs[tid.y][tid.x] = 0.0f;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint k = 0; k < TILE; ++k) {
            acc = fma(As[tid.y][k], Bs[k][tid.x], acc);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (row < p.M && col < p.N) {
        uint idx = row * p.N + col;
        float v = (p.beta == 0.0f) ? acc : (p.beta * C[idx] + acc);
        if (p.has_bias) {
            v += bias[col];
        }
        if (p.act == 1) {
            v = v > 0.0f ? v : 0.0f;
        } else if (p.act == 2) {
            float inner = clamp(0.7978845608f * (v + 0.044715f * v * v * v), -10.0f, 10.0f);
            v = 0.5f * v * (1.0f + tanh(inner));
        } else if (p.act == 3) {
            v = v / (1.0f + exp(clamp(-v, -80.0f, 80.0f)));
        } else if (p.act == 4) {
            v = tanh(clamp(v, -10.0f, 10.0f));
        }
        C[idx] = v;
    }
}

struct BiasActParams {
    uint M;
    uint N;
    uint has_bias;
    uint act; // 0=None, 1=Relu, 2=Gelu, 3=Silu, 4=Tanh
};

kernel void marrow_bias_act_inplace(
    device float* C [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    constant BiasActParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    uint total = p.M * p.N;
    if (gid >= total) return;
    float v = C[gid];
    if (p.has_bias) {
        v += bias[gid % p.N];
    }
    if (p.act == 1) {
        v = v > 0.0f ? v : 0.0f;
    } else if (p.act == 2) {
        float inner = clamp(0.7978845608f * (v + 0.044715f * v * v * v), -10.0f, 10.0f);
        v = 0.5f * v * (1.0f + tanh(inner));
    } else if (p.act == 3) {
        v = v / (1.0f + exp(clamp(-v, -80.0f, 80.0f)));
    } else if (p.act == 4) {
        v = tanh(clamp(v, -10.0f, 10.0f));
    }
    C[gid] = v;
}

struct RmsParams {
    uint rows;
    uint cols;
    float eps;
};

kernel void marrow_rmsnorm_fwd(
    device const float* X [[buffer(0)]],
    device const float* gamma [[buffer(1)]],
    device float* out [[buffer(2)]],
    device float* rstd [[buffer(3)]],
    constant RmsParams& p [[buffer(4)]],
    uint row [[thread_position_in_grid]])
{
    if (row >= p.rows) return;
    uint off = row * p.cols;
    float ss = 0.0f;
    for (uint c = 0; c < p.cols; ++c) {
        float v = X[off + c];
        ss = fma(v, v, ss);
    }
    float inv = rsqrt(ss / float(p.cols) + p.eps);
    rstd[row] = inv;
    for (uint c = 0; c < p.cols; ++c) {
        out[off + c] = X[off + c] * inv * gamma[c];
    }
}

struct FlashParams {
    uint batch_heads;
    uint seq_len;
    uint head_dim;
    uint causal;
    float scale;
};

// Metal GPU Online-Softmax FlashAttention-2: O(T) VRAM, zero [B*H, T, T] matrix allocation!
kernel void marrow_flash_attn_fwd(
    device const float* Q [[buffer(0)]],
    device const float* K [[buffer(1)]],
    device const float* V [[buffer(2)]],
    device float* O [[buffer(3)]],
    device float* LSE [[buffer(4)]],
    constant FlashParams& p [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint qi = gid.x;
    uint bh = gid.y;
    if (qi >= p.seq_len || bh >= p.batch_heads) return;

    uint base = bh * p.seq_len * p.head_dim;
    uint q_off = base + qi * p.head_dim;
    uint o_off = q_off;

    for (uint d = 0; d < p.head_dim; ++d) {
        O[o_off + d] = 0.0f;
    }

    float m_i = -1.0e30f;
    float l_i = 0.0f;
    uint k_end = p.causal ? (qi + 1) : p.seq_len;

    for (uint kj = 0; kj < k_end; ++kj) {
        uint k_off = base + kj * p.head_dim;
        float score = 0.0f;
        for (uint d = 0; d < p.head_dim; ++d) {
            score = fma(Q[q_off + d], K[k_off + d], score);
        }
        score *= p.scale;
        float m_new = max(m_i, score);
        float alpha = exp(m_i - m_new);
        float prob = exp(score - m_new);

        if (l_i > 0.0f) {
            for (uint d = 0; d < p.head_dim; ++d) {
                O[o_off + d] = fma(prob, V[k_off + d], O[o_off + d] * alpha);
            }
        } else {
            for (uint d = 0; d < p.head_dim; ++d) {
                O[o_off + d] = prob * V[k_off + d];
            }
        }
        l_i = l_i * alpha + prob;
        m_i = m_new;
    }

    float inv_l = l_i > 0.0f ? (1.0f / l_i) : 0.0f;
    for (uint d = 0; d < p.head_dim; ++d) {
        O[o_off + d] *= inv_l;
    }
    LSE[bh * p.seq_len + qi] = m_i + log(l_i);
}

struct AdamWParams {
    uint n;
    float lr;
    float beta1;
    float beta2;
    float eps;
    float wd;
    float inv_bc1;
    float inv_bc2;
};

kernel void marrow_adamw_step(
    device float* param [[buffer(0)]],
    device const float* grad [[buffer(1)]],
    device float* m [[buffer(2)]],
    device float* v [[buffer(3)]],
    constant AdamWParams& p [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.n) return;
    float g = grad[gid];
    float mi = p.beta1 * m[gid] + (1.0f - p.beta1) * g;
    float vi = p.beta2 * v[gid] + (1.0f - p.beta2) * g * g;
    m[gid] = mi;
    v[gid] = vi;
    float m_hat = mi * p.inv_bc1;
    float v_hat = vi * p.inv_bc2;
    param[gid] = param[gid] * (1.0f - p.lr * p.wd) - p.lr * m_hat / (sqrt(v_hat) + p.eps);
}

struct LionParams {
    uint n;
    float lr;
    float beta1;
    float beta2;
    float wd;
};

kernel void marrow_lion_step(
    device float* param [[buffer(0)]],
    device const float* grad [[buffer(1)]],
    device float* m [[buffer(2)]],
    constant LionParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.n) return;
    float g = grad[gid];
    float mi = m[gid];
    float interp = p.beta1 * mi + (1.0f - p.beta1) * g;
    float sgn = interp > 0.0f ? 1.0f : (interp < 0.0f ? -1.0f : 0.0f);
    param[gid] = param[gid] * (1.0f - p.lr * p.wd) - p.lr * sgn;
    m[gid] = p.beta2 * mi + (1.0f - p.beta2) * g;
}

struct QuantGemvParams {
    uint N;
    uint K;
};

// Simdgroup-reduced Q8_0 GEMV: 1 simdgroup (32 lanes) per output row.
kernel void marrow_q8_gemv(
    device const float* X [[buffer(0)]],
    device const float* scales [[buffer(1)]],
    device const char* quants [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant QuantGemvParams& p [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (row >= p.N) return;
    uint blocks_per_row = p.K >> 5;
    ulong s_base = (ulong)row * blocks_per_row;
    ulong q_base = (ulong)row * p.K;
    float acc = 0.0f;
    for (uint bk = 0; bk < blocks_per_row; ++bk) {
        uint col = (bk << 5) + lane;
        float wv = float(quants[q_base + col]) * scales[s_base + bk];
        acc = fma(X[col], wv, acc);
    }
    acc = simd_sum(acc);
    if (lane == 0) out[row] = acc;
}

// Simdgroup-reduced Q4_0 GEMV: 1 simdgroup (32 lanes) per output row (Marrow interleaved nibbles).
kernel void marrow_q4_gemv(
    device const float* X [[buffer(0)]],
    device const float* scales [[buffer(1)]],
    device const uchar* packed [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant QuantGemvParams& p [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (row >= p.N) return;
    uint blocks_per_row = p.K >> 5;
    ulong s_base = (ulong)row * blocks_per_row;
    ulong p_base = s_base << 4;
    uint pair = lane >> 1;
    uint is_hi = lane & 1u;
    float acc = 0.0f;
    for (uint bk = 0; bk < blocks_per_row; ++bk) {
        uchar pb = packed[p_base + ((ulong)bk << 4) + pair];
        int nib = is_hi ? int((pb >> 4) & 0x0Fu) : int(pb & 0x0Fu);
        float wv = float(nib - 8) * scales[s_base + bk];
        acc = fma(X[(bk << 5) + lane], wv, acc);
    }
    acc = simd_sum(acc);
    if (lane == 0) out[row] = acc;
}

// Simdgroup-reduced OCP MXFP4 GEMV (E2M1 4-bit float + 1-byte E8M0 shared exponent per 32 weights).
// Runtime-compiled MSL kernel (~22 lines) — zero precompiled fatbin bloat!
constant float kMxfp4E2M1[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
   -0.0f,-0.5f,-1.0f,-1.5f,-2.0f,-3.0f,-4.0f,-6.0f
};

kernel void marrow_mxfp4_gemv(
    device const float* X [[buffer(0)]],
    device const uchar* scales_e8m0 [[buffer(1)]],
    device const uchar* packed [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant QuantGemvParams& p [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (row >= p.N) return;
    uint blocks_per_row = p.K >> 5;
    ulong s_base = (ulong)row * blocks_per_row;
    ulong p_base = s_base << 4;
    uint pair = lane >> 1;
    uint is_hi = lane & 1u;
    float acc = 0.0f;
    for (uint bk = 0; bk < blocks_per_row; ++bk) {
        uchar e = scales_e8m0[s_base + bk];
        float sc = (e == 0u) ? 0.0f : as_type<float>((uint(e == 255u ? 254u : e)) << 23u);
        uchar pb = packed[p_base + ((ulong)bk << 4) + pair];
        uint nib = is_hi ? uint((pb >> 4) & 0x0Fu) : uint(pb & 0x0Fu);
        acc = fma(X[(bk << 5) + lane], kMxfp4E2M1[nib] * sc, acc);
    }
    acc = simd_sum(acc);
    if (lane == 0) out[row] = acc;
}

struct SwiGluParams {
    uint n;
};

kernel void marrow_swiglu_inplace(
    device float* gate [[buffer(0)]],
    device const float* up [[buffer(1)]],
    constant SwiGluParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.n) return;
    float g = gate[gid];
    float sig = 1.0f / (1.0f + exp(clamp(-g, -80.0f, 80.0f)));
    gate[gid] = (g * sig) * up[gid];
}

struct RopePosParams {
    uint n_heads;
    uint head_dim;
    uint pos;
    float theta_base;
    uint neox;
};

kernel void marrow_rope_pos(
    device float* x [[buffer(0)]],
    constant RopePosParams& p [[buffer(1)]],
    uint gid [[thread_position_in_grid]])
{
    uint half_d = p.head_dim >> 1;
    uint total = p.n_heads * half_d;
    if (gid >= total) return;
    uint h = gid / half_d;
    uint pair = gid % half_d;
    float exponent = (2.0f * float(pair)) / float(p.head_dim);
    float angle = float(p.pos) / pow(p.theta_base, exponent);
    float c = cos(angle);
    float s = sin(angle);
    uint base = h * p.head_dim;
    uint i0 = p.neox ? (base + pair) : (base + 2u * pair);
    uint i1 = p.neox ? (base + half_d + pair) : (base + 2u * pair + 1u);
    float v0 = x[i0];
    float v1 = x[i1];
    x[i0] = v0 * c - v1 * s;
    x[i1] = v0 * s + v1 * c;
}
)MSL";

// Persistent singleton Metal context + reusable unified-memory scratch buffer pool (5 slots).
typedef struct {
    int initialized;
    int available;
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLComputePipelineState> pso_sgemm;
    id<MTLComputePipelineState> pso_bias_act;
    id<MTLComputePipelineState> pso_rmsnorm;
    id<MTLComputePipelineState> pso_flash_attn;
    id<MTLComputePipelineState> pso_adamw;
    id<MTLComputePipelineState> pso_lion;
    id<MTLComputePipelineState> pso_q8_gemv;
    id<MTLComputePipelineState> pso_q4_gemv;
    id<MTLComputePipelineState> pso_mxfp4_gemv;
    id<MTLComputePipelineState> pso_swiglu;
    id<MTLComputePipelineState> pso_rope_pos;
    // Reusable MTLResourceStorageModeShared pool (avoids per-op Metal allocations & fragmentation!)
    id<MTLBuffer> pool[5];
    size_t pool_cap[5];
    // Dynamically growing persistent GPU-Resident unified memory buffer table (no 64-handle cap)
    NSMutableArray *res_bufs;
    size_t *res_bytes;
    size_t res_cap;
    id<MTLCommandBuffer> pending_cb;
} MarrowMetalCtx;

static MarrowMetalCtx g_mtl;
static pthread_mutex_t g_mtl_lock = PTHREAD_MUTEX_INITIALIZER;

static int marrow_mtl_init_locked(void) {
    if (g_mtl.initialized) return g_mtl.available;
    g_mtl.initialized = 1;
    g_mtl.available = 0;

    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) return 0;
        id<MTLCommandQueue> q = [dev newCommandQueue];
        if (!q) return 0;

        NSError *err = nil;
        MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
        id<MTLLibrary> lib = [dev newLibraryWithSource:kMarrowMetalSource options:opts error:&err];
        if (!lib) return 0;

        id<MTLFunction> f_sgemm  = [lib newFunctionWithName:@"marrow_sgemm_tiled"];
        id<MTLFunction> f_ba     = [lib newFunctionWithName:@"marrow_bias_act_inplace"];
        id<MTLFunction> f_rms    = [lib newFunctionWithName:@"marrow_rmsnorm_fwd"];
        id<MTLFunction> f_fa     = [lib newFunctionWithName:@"marrow_flash_attn_fwd"];
        id<MTLFunction> f_adamw  = [lib newFunctionWithName:@"marrow_adamw_step"];
        id<MTLFunction> f_lion   = [lib newFunctionWithName:@"marrow_lion_step"];
        id<MTLFunction> f_q8     = [lib newFunctionWithName:@"marrow_q8_gemv"];
        id<MTLFunction> f_q4     = [lib newFunctionWithName:@"marrow_q4_gemv"];
        id<MTLFunction> f_mxfp4  = [lib newFunctionWithName:@"marrow_mxfp4_gemv"];
        id<MTLFunction> f_swiglu = [lib newFunctionWithName:@"marrow_swiglu_inplace"];
        id<MTLFunction> f_rope   = [lib newFunctionWithName:@"marrow_rope_pos"];
        if (!f_sgemm || !f_ba || !f_rms || !f_fa || !f_adamw || !f_lion ||
            !f_q8 || !f_q4 || !f_mxfp4 || !f_swiglu || !f_rope) return 0;

        g_mtl.pso_sgemm      = [dev newComputePipelineStateWithFunction:f_sgemm error:&err];
        g_mtl.pso_bias_act   = [dev newComputePipelineStateWithFunction:f_ba error:&err];
        g_mtl.pso_rmsnorm    = [dev newComputePipelineStateWithFunction:f_rms error:&err];
        g_mtl.pso_flash_attn = [dev newComputePipelineStateWithFunction:f_fa error:&err];
        g_mtl.pso_adamw      = [dev newComputePipelineStateWithFunction:f_adamw error:&err];
        g_mtl.pso_lion       = [dev newComputePipelineStateWithFunction:f_lion error:&err];
        g_mtl.pso_q8_gemv    = [dev newComputePipelineStateWithFunction:f_q8 error:&err];
        g_mtl.pso_q4_gemv    = [dev newComputePipelineStateWithFunction:f_q4 error:&err];
        g_mtl.pso_mxfp4_gemv = [dev newComputePipelineStateWithFunction:f_mxfp4 error:&err];
        g_mtl.pso_swiglu     = [dev newComputePipelineStateWithFunction:f_swiglu error:&err];
        g_mtl.pso_rope_pos   = [dev newComputePipelineStateWithFunction:f_rope error:&err];
        if (!g_mtl.pso_sgemm || !g_mtl.pso_bias_act || !g_mtl.pso_rmsnorm ||
            !g_mtl.pso_flash_attn || !g_mtl.pso_adamw || !g_mtl.pso_lion ||
            !g_mtl.pso_q8_gemv || !g_mtl.pso_q4_gemv || !g_mtl.pso_mxfp4_gemv || !g_mtl.pso_swiglu || !g_mtl.pso_rope_pos) {
            return 0;
        }

        g_mtl.res_bufs = [[NSMutableArray alloc] init];
        g_mtl.res_bytes = NULL;
        g_mtl.res_cap = 0;
        g_mtl.device = dev;
        g_mtl.queue = q;
        g_mtl.available = 1;
        return 1;
    }
}

// Acquire a pooled shared-memory Metal buffer >= `bytes`, growing geometrically only when needed.
static id<MTLBuffer> marrow_mtl_buf_locked(int slot, size_t bytes) {
    if (bytes < 64) bytes = 64;
    if (g_mtl.pool[slot] && g_mtl.pool_cap[slot] >= bytes) {
        return g_mtl.pool[slot];
    }
    size_t alloc_bytes = bytes;
    // Align to 4096-byte Apple Silicon page boundary
    alloc_bytes = (alloc_bytes + 4095u) & ~((size_t)4095u);
    id<MTLBuffer> b = [g_mtl.device newBufferWithLength:alloc_bytes options:MTLResourceStorageModeShared];
    if (b) {
        g_mtl.pool[slot] = b;
        g_mtl.pool_cap[slot] = alloc_bytes;
    }
    return b;
}

int32_t marrow_native_probe_metal(void) {
    pthread_mutex_lock(&g_mtl_lock);
    int ok = marrow_mtl_init_locked();
    pthread_mutex_unlock(&g_mtl_lock);
    return ok ? 1 : 0;
}

int32_t marrow_native_probe_cuda(void) {
    return 0; // CUDA is not available on macOS arm64
}

int32_t marrow_native_probe_cuda_status(void) {
    return 0; // No NVIDIA driver on macOS arm64
}

int32_t marrow_native_probe_accel(void) {
    return 1; // Apple Accelerate AMX is always available on macOS
}

uint64_t marrow_native_device_name(int32_t backend, uint8_t *buf, uint64_t cap) {
    if (!buf || cap == 0) return 0;
    const char *name = "Pure Blood SIMD";
    char tmp[128];
    if (backend == 1) {
        pthread_mutex_lock(&g_mtl_lock);
        if (marrow_mtl_init_locked()) {
            const char *mtl_name = [[g_mtl.device name] UTF8String];
            if (mtl_name) {
                snprintf(tmp, sizeof(tmp), "Metal GPU (%s + MPS)", mtl_name);
                name = tmp;
            } else {
                name = "Metal GPU + MPS";
            }
        }
        pthread_mutex_unlock(&g_mtl_lock);
    } else if (backend == 2) {
        name = "Apple Accelerate AMX (CBLAS)";
    } else if (backend == 3) {
        name = "CUDA (unavailable on macOS)";
    }
    size_t len = strlen(name);
    if (len >= cap) len = (size_t)cap - 1;
    memcpy(buf, name, len);
    buf[len] = 0;
    return (uint64_t)len;
}

uint64_t marrow_native_gpu_allocated_bytes(int32_t backend) {
    if (backend != 1) return 0;
    pthread_mutex_lock(&g_mtl_lock);
    uint64_t bytes = 0;
    if (marrow_mtl_init_locked()) {
        bytes = (uint64_t)[g_mtl.device currentAllocatedSize];
    }
    pthread_mutex_unlock(&g_mtl_lock);
    return bytes;
}

uint64_t marrow_native_gpu_working_set_bytes(int32_t backend) {
    if (backend != 1) return 0;
    pthread_mutex_lock(&g_mtl_lock);
    uint64_t bytes = 0;
    if (marrow_mtl_init_locked()) {
        bytes = (uint64_t)[g_mtl.device recommendedMaxWorkingSetSize];
    }
    pthread_mutex_unlock(&g_mtl_lock);
    return bytes;
}

int32_t marrow_native_accel_sgemm(
    uint64_t m, uint64_t n, uint64_t k,
    const float *a, const float *b, float *c,
    int32_t trans_a, int32_t trans_b, float beta)
{
    if (m == 0 || n == 0 || k == 0) {
        if (beta == 0.0f && c) memset(c, 0, (size_t)(m * n) * sizeof(float));
        return 0;
    }
    enum CBLAS_TRANSPOSE ta = trans_a ? CblasTrans : CblasNoTrans;
    enum CBLAS_TRANSPOSE tb = trans_b ? CblasTrans : CblasNoTrans;
    int lda = trans_a ? (int)m : (int)k;
    int ldb = trans_b ? (int)k : (int)n;
    int ldc = (int)n;
    cblas_sgemm(CblasRowMajor, ta, tb, (int)m, (int)n, (int)k,
                1.0f, a, lda, b, ldb, beta, c, ldc);
    return 0;
}

typedef struct {
    uint32_t M, N, K, trans_a, trans_b;
    float beta;
    uint32_t has_bias, act;
} HostGemmParams;

typedef struct {
    uint32_t M, N, has_bias, act;
} HostBiasActParams;

typedef struct {
    uint32_t rows, cols;
    float eps;
} HostRmsParams;

typedef struct {
    uint32_t batch_heads, seq_len, head_dim, causal;
    float scale;
} HostFlashParams;

typedef struct {
    uint32_t n;
    float lr, beta1, beta2, eps, wd, inv_bc1, inv_bc2;
} HostAdamWParams;

typedef struct {
    uint32_t n;
    float lr, beta1, beta2, wd;
} HostLionParams;

// Hardware-accelerated Apple MetalPerformanceShaders SGEMM helper
static int32_t marrow_mtl_mps_sgemm_locked(
    id<MTLCommandBuffer> cb,
    uint64_t m, uint64_t n, uint64_t k,
    id<MTLBuffer> ba, id<MTLBuffer> bb, id<MTLBuffer> bc,
    int32_t trans_a, int32_t trans_b, float beta)
{
    NSUInteger rowsA = trans_a ? (NSUInteger)k : (NSUInteger)m;
    NSUInteger colsA = trans_a ? (NSUInteger)m : (NSUInteger)k;
    NSUInteger rowsB = trans_b ? (NSUInteger)n : (NSUInteger)k;
    NSUInteger colsB = trans_b ? (NSUInteger)k : (NSUInteger)n;

    MPSMatrixDescriptor *descA = [MPSMatrixDescriptor matrixDescriptorWithRows:rowsA columns:colsA
        rowBytes:colsA * sizeof(float) dataType:MPSDataTypeFloat32];
    MPSMatrixDescriptor *descB = [MPSMatrixDescriptor matrixDescriptorWithRows:rowsB columns:colsB
        rowBytes:colsB * sizeof(float) dataType:MPSDataTypeFloat32];
    MPSMatrixDescriptor *descC = [MPSMatrixDescriptor matrixDescriptorWithRows:(NSUInteger)m columns:(NSUInteger)n
        rowBytes:(NSUInteger)n * sizeof(float) dataType:MPSDataTypeFloat32];

    MPSMatrix *matA = [[MPSMatrix alloc] initWithBuffer:ba descriptor:descA];
    MPSMatrix *matB = [[MPSMatrix alloc] initWithBuffer:bb descriptor:descB];
    MPSMatrix *matC = [[MPSMatrix alloc] initWithBuffer:bc descriptor:descC];

    MPSMatrixMultiplication *mm = [[MPSMatrixMultiplication alloc]
        initWithDevice:g_mtl.device
        transposeLeft:(trans_a != 0)
        transposeRight:(trans_b != 0)
        resultRows:(NSUInteger)m
        resultColumns:(NSUInteger)n
        interiorColumns:(NSUInteger)k
        alpha:1.0
        beta:(double)beta];
    [mm encodeToCommandBuffer:cb leftMatrix:matA rightMatrix:matB resultMatrix:matC];
    return 0;
}

static id<MTLBuffer> marrow_mtl_res_get_locked(uint64_t handle, size_t *out_bytes) {
    if (handle == 0 || !g_mtl.res_bufs) return nil;
    size_t idx = (size_t)(handle - 1);
    if (idx >= g_mtl.res_bufs.count) return nil;
    id obj = g_mtl.res_bufs[idx];
    if (obj == [NSNull null]) return nil;
    if (out_bytes) *out_bytes = g_mtl.res_bytes[idx];
    return (id<MTLBuffer>)obj;
}

uint64_t marrow_native_gpu_buf_alloc_bytes(int32_t backend, uint64_t num_bytes) {
    if (backend != 1 || num_bytes == 0) return 0;
    pthread_mutex_lock(&g_mtl_lock);
    if (!marrow_mtl_init_locked()) { pthread_mutex_unlock(&g_mtl_lock); return 0; }

    size_t bytes = (size_t)num_bytes;
    size_t aligned = (bytes + 4095u) & ~((size_t)4095u);
    uint64_t handle = 0;

    @autoreleasepool {
        id<MTLBuffer> b = [g_mtl.device newBufferWithLength:aligned options:MTLResourceStorageModeShared];
        if (!b) { pthread_mutex_unlock(&g_mtl_lock); return 0; }

        size_t count = g_mtl.res_bufs.count;
        size_t slot = count;
        for (size_t i = 0; i < count; ++i) {
            if (g_mtl.res_bufs[i] == [NSNull null]) { slot = i; break; }
        }
        if (slot == count) {
            if (count >= g_mtl.res_cap) {
                size_t new_cap = g_mtl.res_cap ? (g_mtl.res_cap * 2) : 128;
                size_t *nb = (size_t *)realloc(g_mtl.res_bytes, new_cap * sizeof(size_t));
                if (!nb) { pthread_mutex_unlock(&g_mtl_lock); return 0; }
                g_mtl.res_bytes = nb;
                g_mtl.res_cap = new_cap;
            }
            [g_mtl.res_bufs addObject:b];
            g_mtl.res_bytes[slot] = bytes;
        } else {
            g_mtl.res_bufs[slot] = b;
            g_mtl.res_bytes[slot] = bytes;
        }
        handle = (uint64_t)(slot + 1);
    }
    pthread_mutex_unlock(&g_mtl_lock);
    return handle;
}

uint64_t marrow_native_gpu_buf_alloc(int32_t backend, uint64_t num_floats) {
    if (num_floats == 0 || num_floats > (UINT64_MAX / sizeof(float))) return 0;
    return marrow_native_gpu_buf_alloc_bytes(backend, num_floats * sizeof(float));
}

int32_t marrow_native_gpu_buf_upload_bytes(int32_t backend, uint64_t handle, const uint8_t *src, uint64_t num_bytes) {
    if (backend != 1 || handle == 0 || !src) return -1;
    if (num_bytes == 0) return 0;
    pthread_mutex_lock(&g_mtl_lock);
    size_t cap_bytes = 0;
    id<MTLBuffer> b = marrow_mtl_res_get_locked(handle, &cap_bytes);
    size_t bytes = (size_t)num_bytes;
    if (!b || bytes > cap_bytes) { pthread_mutex_unlock(&g_mtl_lock); return -2; }
    memcpy([b contents], src, bytes);
    pthread_mutex_unlock(&g_mtl_lock);
    return 0;
}

int32_t marrow_native_gpu_buf_upload_i8(int32_t backend, uint64_t handle, const int8_t *src, uint64_t num_bytes) {
    return marrow_native_gpu_buf_upload_bytes(backend, handle, (const uint8_t *)src, num_bytes);
}

int32_t marrow_native_gpu_buf_upload(int32_t backend, uint64_t handle, const float *src, uint64_t num_floats) {
    if (num_floats > (UINT64_MAX / sizeof(float))) return -2;
    return marrow_native_gpu_buf_upload_bytes(backend, handle, (const uint8_t *)src, num_floats * sizeof(float));
}

int32_t marrow_native_gpu_buf_download(int32_t backend, uint64_t handle, float *dst, uint64_t num_floats) {
    if (backend != 1 || handle == 0 || !dst) return -1;
    pthread_mutex_lock(&g_mtl_lock);
    size_t cap_bytes = 0;
    id<MTLBuffer> b = marrow_mtl_res_get_locked(handle, &cap_bytes);
    size_t bytes = (size_t)num_floats * sizeof(float);
    if (!b || bytes > cap_bytes) { pthread_mutex_unlock(&g_mtl_lock); return -2; }
    if (g_mtl.pending_cb) {
        [g_mtl.pending_cb waitUntilCompleted];
        g_mtl.pending_cb = nil;
    }
    memcpy(dst, [b contents], bytes);
    pthread_mutex_unlock(&g_mtl_lock);
    return 0;
}

void marrow_native_gpu_buf_free(int32_t backend, uint64_t handle) {
    if (backend != 1 || handle == 0) return;
    pthread_mutex_lock(&g_mtl_lock);
    if (g_mtl.res_bufs && (size_t)(handle - 1) < g_mtl.res_bufs.count) {
        if (g_mtl.pending_cb) {
            [g_mtl.pending_cb waitUntilCompleted];
            g_mtl.pending_cb = nil;
        }
        size_t idx = (size_t)(handle - 1);
        g_mtl.res_bufs[idx] = [NSNull null];
        g_mtl.res_bytes[idx] = 0;
    }
    pthread_mutex_unlock(&g_mtl_lock);
}

int32_t marrow_native_gpu_sgemm_resident(
    int32_t backend,
    uint64_t m, uint64_t n, uint64_t k,
    uint64_t h_a, uint64_t h_b, uint64_t h_c,
    int32_t trans_a, int32_t trans_b, float beta)
{
    if (backend != 1) return -1;
    if (h_a == 0 || h_b == 0 || h_c == 0) return -2;
    pthread_mutex_lock(&g_mtl_lock);
    if (!marrow_mtl_init_locked()) { pthread_mutex_unlock(&g_mtl_lock); return -1; }
    id<MTLBuffer> ba = marrow_mtl_res_get_locked(h_a, NULL);
    id<MTLBuffer> bb = marrow_mtl_res_get_locked(h_b, NULL);
    id<MTLBuffer> bc = marrow_mtl_res_get_locked(h_c, NULL);
    if (!ba || !bb || !bc) { pthread_mutex_unlock(&g_mtl_lock); return -2; }

    @autoreleasepool {
        id<MTLCommandBuffer> cb = [g_mtl.queue commandBuffer];
        marrow_mtl_mps_sgemm_locked(cb, m, n, k, ba, bb, bc, trans_a, trans_b, beta);
        [cb commit];
        g_mtl.pending_cb = cb;
    }
    pthread_mutex_unlock(&g_mtl_lock);
    return 0;
}

int32_t marrow_native_gpu_sync(int32_t backend) {
    if (backend != 1) return 0;
    pthread_mutex_lock(&g_mtl_lock);
    if (g_mtl.pending_cb) {
        [g_mtl.pending_cb waitUntilCompleted];
        g_mtl.pending_cb = nil;
    }
    pthread_mutex_unlock(&g_mtl_lock);
    return 0;
}

int32_t marrow_native_gpu_sgemm(
    int32_t backend,
    uint64_t m, uint64_t n, uint64_t k,
    const float *a, const float *b, float *c,
    int32_t trans_a, int32_t trans_b, float beta)
{
    if (backend != 1) return -1;
    if (m == 0 || n == 0 || k == 0) return 0;

    pthread_mutex_lock(&g_mtl_lock);
    if (!marrow_mtl_init_locked()) {
        pthread_mutex_unlock(&g_mtl_lock);
        return -1;
    }

    @autoreleasepool {
        size_t bytes_a = (size_t)(m * k) * sizeof(float);
        size_t bytes_b = (size_t)(k * n) * sizeof(float);
        size_t bytes_c = (size_t)(m * n) * sizeof(float);
        id<MTLBuffer> ba = marrow_mtl_buf_locked(0, bytes_a);
        id<MTLBuffer> bb = marrow_mtl_buf_locked(1, bytes_b);
        id<MTLBuffer> bc = marrow_mtl_buf_locked(2, bytes_c);
        if (!ba || !bb || !bc) {
            pthread_mutex_unlock(&g_mtl_lock);
            return -2;
        }

        memcpy([ba contents], a, bytes_a);
        memcpy([bb contents], b, bytes_b);
        if (beta != 0.0f) memcpy([bc contents], c, bytes_c);

        id<MTLCommandBuffer> cb = [g_mtl.queue commandBuffer];
        marrow_mtl_mps_sgemm_locked(cb, m, n, k, ba, bb, bc, trans_a, trans_b, beta);
        [cb commit];
        [cb waitUntilCompleted];

        memcpy(c, [bc contents], bytes_c);
    }

    pthread_mutex_unlock(&g_mtl_lock);
    return 0;
}

int32_t marrow_native_gpu_fused_linear_bias_act(
    int32_t backend,
    uint64_t m, uint64_t n, uint64_t k,
    const float *x, const float *w, const float *bias,
    int32_t has_bias, int32_t trans_b, int32_t act,
    float *out)
{
    if (backend != 1) return -1;
    if (m == 0 || n == 0 || k == 0) return 0;

    pthread_mutex_lock(&g_mtl_lock);
    if (!marrow_mtl_init_locked()) {
        pthread_mutex_unlock(&g_mtl_lock);
        return -1;
    }

    // Batched in ONE single MTLCommandBuffer: SGEMM + Fused Bias+Activation!
    @autoreleasepool {
        size_t bytes_x = (size_t)(m * k) * sizeof(float);
        size_t bytes_w = (size_t)(k * n) * sizeof(float);
        size_t bytes_o = (size_t)(m * n) * sizeof(float);
        size_t bytes_b = has_bias ? (size_t)n * sizeof(float) : 64u;
        id<MTLBuffer> bx = marrow_mtl_buf_locked(0, bytes_x);
        id<MTLBuffer> bw = marrow_mtl_buf_locked(1, bytes_w);
        id<MTLBuffer> bo = marrow_mtl_buf_locked(2, bytes_o);
        id<MTLBuffer> bb = marrow_mtl_buf_locked(3, bytes_b);
        if (!bx || !bw || !bo || !bb) {
            pthread_mutex_unlock(&g_mtl_lock);
            return -2;
        }

        memcpy([bx contents], x, bytes_x);
        memcpy([bw contents], w, bytes_w);
        if (has_bias && bias) memcpy([bb contents], bias, (size_t)n * sizeof(float));

        HostGemmParams gp = { (uint32_t)m, (uint32_t)n, (uint32_t)k, 0u, (uint32_t)trans_b, 0.0f, (uint32_t)has_bias, (uint32_t)act };

        id<MTLCommandBuffer> cb = [g_mtl.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        // Single fused kernel dispatch: Tiled SGEMM + Bias + Activation epilogue!
        [enc setComputePipelineState:g_mtl.pso_sgemm];
        [enc setBuffer:bx offset:0 atIndex:0];
        [enc setBuffer:bw offset:0 atIndex:1];
        [enc setBuffer:bo offset:0 atIndex:2];
        [enc setBuffer:bb offset:0 atIndex:3];
        [enc setBytes:&gp length:sizeof(gp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((n + 15) / 16), (NSUInteger)((m + 15) / 16), 1)
            threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        memcpy(out, [bo contents], bytes_o);
    }

    pthread_mutex_unlock(&g_mtl_lock);
    return 0;
}

int32_t marrow_native_gpu_rmsnorm_fwd(
    int32_t backend,
    uint64_t rows, uint64_t cols, float eps,
    const float *x, const float *gamma,
    float *out, float *rstd)
{
    if (backend != 1) return -1;
    if (rows == 0 || cols == 0) return 0;

    pthread_mutex_lock(&g_mtl_lock);
    if (!marrow_mtl_init_locked()) {
        pthread_mutex_unlock(&g_mtl_lock);
        return -1;
    }

    @autoreleasepool {
        size_t bytes_x = (size_t)(rows * cols) * sizeof(float);
        size_t bytes_g = (size_t)cols * sizeof(float);
        size_t bytes_r = (size_t)rows * sizeof(float);
        id<MTLBuffer> bx = marrow_mtl_buf_locked(0, bytes_x);
        id<MTLBuffer> bg = marrow_mtl_buf_locked(1, bytes_g);
        id<MTLBuffer> bo = marrow_mtl_buf_locked(2, bytes_x);
        id<MTLBuffer> br = marrow_mtl_buf_locked(3, bytes_r);
        memcpy([bx contents], x, bytes_x);
        memcpy([bg contents], gamma, bytes_g);

        HostRmsParams rp = { (uint32_t)rows, (uint32_t)cols, eps };
        id<MTLCommandBuffer> cb = [g_mtl.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:g_mtl.pso_rmsnorm];
        [enc setBuffer:bx offset:0 atIndex:0];
        [enc setBuffer:bg offset:0 atIndex:1];
        [enc setBuffer:bo offset:0 atIndex:2];
        [enc setBuffer:br offset:0 atIndex:3];
        [enc setBytes:&rp length:sizeof(rp) atIndex:4];
        NSUInteger tgs = rows < 64 ? (NSUInteger)rows : 64;
        [enc dispatchThreads:MTLSizeMake((NSUInteger)rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(tgs, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];

        memcpy(out, [bo contents], bytes_x);
        memcpy(rstd, [br contents], bytes_r);
    }

    pthread_mutex_unlock(&g_mtl_lock);
    return 0;
}

int32_t marrow_native_gpu_flash_attn_fwd(
    int32_t backend,
    uint64_t batch_heads, uint64_t seq_len, uint64_t head_dim,
    int32_t causal,
    const float *q, const float *k, const float *v,
    float *out, float *lse)
{
    if (backend != 1) return -1;
    if (batch_heads == 0 || seq_len == 0 || head_dim == 0) return 0;

    pthread_mutex_lock(&g_mtl_lock);
    if (!marrow_mtl_init_locked()) {
        pthread_mutex_unlock(&g_mtl_lock);
        return -1;
    }

    @autoreleasepool {
        size_t bytes_qkv = (size_t)(batch_heads * seq_len * head_dim) * sizeof(float);
        size_t bytes_lse = (size_t)(batch_heads * seq_len) * sizeof(float);
        id<MTLBuffer> bq = marrow_mtl_buf_locked(0, bytes_qkv);
        id<MTLBuffer> bk = marrow_mtl_buf_locked(1, bytes_qkv);
        id<MTLBuffer> bv = marrow_mtl_buf_locked(2, bytes_qkv);
        id<MTLBuffer> bo = marrow_mtl_buf_locked(3, bytes_qkv);
        id<MTLBuffer> bl = marrow_mtl_buf_locked(4, bytes_lse);

        memcpy([bq contents], q, bytes_qkv);
        memcpy([bk contents], k, bytes_qkv);
        memcpy([bv contents], v, bytes_qkv);

        HostFlashParams fp = {
            (uint32_t)batch_heads, (uint32_t)seq_len, (uint32_t)head_dim,
            (uint32_t)causal, 1.0f / sqrtf((float)head_dim)
        };
        id<MTLCommandBuffer> cb = [g_mtl.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:g_mtl.pso_flash_attn];
        [enc setBuffer:bq offset:0 atIndex:0];
        [enc setBuffer:bk offset:0 atIndex:1];
        [enc setBuffer:bv offset:0 atIndex:2];
        [enc setBuffer:bo offset:0 atIndex:3];
        [enc setBuffer:bl offset:0 atIndex:4];
        [enc setBytes:&fp length:sizeof(fp) atIndex:5];

        NSUInteger tx = seq_len < 32 ? (NSUInteger)seq_len : 32;
        [enc dispatchThreads:MTLSizeMake((NSUInteger)seq_len, (NSUInteger)batch_heads, 1)
       threadsPerThreadgroup:MTLSizeMake(tx, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];

        memcpy(out, [bo contents], bytes_qkv);
        memcpy(lse, [bl contents], bytes_lse);
    }

    pthread_mutex_unlock(&g_mtl_lock);
    return 0;
}

int32_t marrow_native_gpu_adamw_step(
    int32_t backend,
    uint64_t n,
    float *param, const float *grad, float *m_buf, float *v_buf,
    float lr, float beta1, float beta2, float eps,
    float weight_decay, float bc1, float bc2)
{
    if (backend != 1) return -1;
    if (n == 0) return 0;

    pthread_mutex_lock(&g_mtl_lock);
    if (!marrow_mtl_init_locked()) {
        pthread_mutex_unlock(&g_mtl_lock);
        return -1;
    }

    @autoreleasepool {
        size_t bytes = (size_t)n * sizeof(float);
        id<MTLBuffer> bp = marrow_mtl_buf_locked(0, bytes);
        id<MTLBuffer> bg = marrow_mtl_buf_locked(1, bytes);
        id<MTLBuffer> bm = marrow_mtl_buf_locked(2, bytes);
        id<MTLBuffer> bv = marrow_mtl_buf_locked(3, bytes);
        memcpy([bp contents], param, bytes);
        memcpy([bg contents], grad, bytes);
        memcpy([bm contents], m_buf, bytes);
        memcpy([bv contents], v_buf, bytes);

        HostAdamWParams ap = { (uint32_t)n, lr, beta1, beta2, eps, weight_decay, 1.0f / bc1, 1.0f / bc2 };
        id<MTLCommandBuffer> cb = [g_mtl.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:g_mtl.pso_adamw];
        [enc setBuffer:bp offset:0 atIndex:0];
        [enc setBuffer:bg offset:0 atIndex:1];
        [enc setBuffer:bm offset:0 atIndex:2];
        [enc setBuffer:bv offset:0 atIndex:3];
        [enc setBytes:&ap length:sizeof(ap) atIndex:4];
        NSUInteger tgs = n < 256 ? (NSUInteger)n : 256;
        [enc dispatchThreads:MTLSizeMake((NSUInteger)n, 1, 1) threadsPerThreadgroup:MTLSizeMake(tgs, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];

        memcpy(param, [bp contents], bytes);
        memcpy(m_buf, [bm contents], bytes);
        memcpy(v_buf, [bv contents], bytes);
    }

    pthread_mutex_unlock(&g_mtl_lock);
    return 0;
}

int32_t marrow_native_gpu_lion_step(
    int32_t backend,
    uint64_t n,
    float *param, const float *grad, float *m_buf,
    float lr, float beta1, float beta2, float weight_decay)
{
    if (backend != 1) return -1;
    if (n == 0) return 0;

    pthread_mutex_lock(&g_mtl_lock);
    if (!marrow_mtl_init_locked()) {
        pthread_mutex_unlock(&g_mtl_lock);
        return -1;
    }

    @autoreleasepool {
        size_t bytes = (size_t)n * sizeof(float);
        id<MTLBuffer> bp = marrow_mtl_buf_locked(0, bytes);
        id<MTLBuffer> bg = marrow_mtl_buf_locked(1, bytes);
        id<MTLBuffer> bm = marrow_mtl_buf_locked(2, bytes);
        memcpy([bp contents], param, bytes);
        memcpy([bg contents], grad, bytes);
        memcpy([bm contents], m_buf, bytes);

        HostLionParams lp = { (uint32_t)n, lr, beta1, beta2, weight_decay };
        id<MTLCommandBuffer> cb = [g_mtl.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:g_mtl.pso_lion];
        [enc setBuffer:bp offset:0 atIndex:0];
        [enc setBuffer:bg offset:0 atIndex:1];
        [enc setBuffer:bm offset:0 atIndex:2];
        [enc setBytes:&lp length:sizeof(lp) atIndex:3];
        NSUInteger tgs = n < 256 ? (NSUInteger)n : 256;
        [enc dispatchThreads:MTLSizeMake((NSUInteger)n, 1, 1) threadsPerThreadgroup:MTLSizeMake(tgs, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];

        memcpy(param, [bp contents], bytes);
        memcpy(m_buf, [bm contents], bytes);
    }

    pthread_mutex_unlock(&g_mtl_lock);
    return 0;
}

// Fallback stubs for macOS link parity until Metal backward/loss MSL shaders are added.
int32_t marrow_native_gpu_rmsnorm_bwd(
    int32_t backend, uint64_t rows, uint64_t cols,
    const float *x, const float *gamma, const float *rstd, const float *dout,
    float *dx, float *dgamma)
{
    (void)backend; (void)rows; (void)cols; (void)x; (void)gamma; (void)rstd; (void)dout; (void)dx; (void)dgamma;
    return -1;
}

int32_t marrow_native_gpu_softmax_ce(
    int32_t backend, uint64_t rows, uint64_t cols,
    const float *logits, const uint32_t *targets,
    float *dlogits, int32_t compute_grad, float *loss_out)
{
    (void)backend; (void)rows; (void)cols; (void)logits; (void)targets; (void)dlogits; (void)compute_grad; (void)loss_out;
    return -1;
}

int32_t marrow_native_gpu_flash_attn_bwd(
    int32_t backend, uint64_t batch_heads, uint64_t seq_len, uint64_t head_dim,
    int32_t causal, const float *q, const float *k, const float *v,
    const float *out, const float *lse, const float *dout,
    float *dq, float *dk, float *dv)
{
    (void)backend; (void)batch_heads; (void)seq_len; (void)head_dim; (void)causal;
    (void)q; (void)k; (void)v; (void)out; (void)lse; (void)dout; (void)dq; (void)dk; (void)dv;
    return -1;
}

typedef struct {
    uint32_t N;
    uint32_t K;
} HostQuantGemvParams;

typedef struct {
    uint32_t n;
} HostSwiGluParams;

typedef struct {
    uint32_t n_heads;
    uint32_t head_dim;
    uint32_t pos;
    float theta_base;
    uint32_t neox;
} HostRopePosParams;

int32_t marrow_native_gpu_q8_gemv(
    int32_t backend,
    uint64_t n, uint64_t k,
    const float *x, const float *scales, const int8_t *quants,
    float *out)
{
    if (backend != 1) return -1;
    if (n == 0 || k == 0) return 0;
    if ((k & 31u) != 0 || !x || !scales || !quants || !out) return -2;

    pthread_mutex_lock(&g_mtl_lock);
    if (!marrow_mtl_init_locked()) { pthread_mutex_unlock(&g_mtl_lock); return -1; }

    @autoreleasepool {
        size_t bx = (size_t)k * sizeof(float);
        size_t bs = (size_t)(n * (k >> 5)) * sizeof(float);
        size_t bq = (size_t)(n * k) * sizeof(int8_t);
        size_t bo = (size_t)n * sizeof(float);

        id<MTLBuffer> mx = marrow_mtl_buf_locked(0, bx);
        id<MTLBuffer> ms = marrow_mtl_buf_locked(1, bs);
        id<MTLBuffer> mq = marrow_mtl_buf_locked(2, bq);
        id<MTLBuffer> mo = marrow_mtl_buf_locked(3, bo);
        if (!mx || !ms || !mq || !mo) { pthread_mutex_unlock(&g_mtl_lock); return -3; }

        memcpy([mx contents], x, bx);
        memcpy([ms contents], scales, bs);
        memcpy([mq contents], quants, bq);

        HostQuantGemvParams qp = { (uint32_t)n, (uint32_t)k };
        id<MTLCommandBuffer> cb = [g_mtl.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:g_mtl.pso_q8_gemv];
        [enc setBuffer:mx offset:0 atIndex:0];
        [enc setBuffer:ms offset:0 atIndex:1];
        [enc setBuffer:mq offset:0 atIndex:2];
        [enc setBuffer:mo offset:0 atIndex:3];
        [enc setBytes:&qp length:sizeof(qp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)n, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        memcpy(out, [mo contents], bo);
    }

    pthread_mutex_unlock(&g_mtl_lock);
    return 0;
}

int32_t marrow_native_gpu_q4_gemv(
    int32_t backend,
    uint64_t n, uint64_t k,
    const float *x, const float *scales, const uint8_t *packed,
    float *out)
{
    if (backend != 1) return -1;
    if (n == 0 || k == 0) return 0;
    if ((k & 31u) != 0 || !x || !scales || !packed || !out) return -2;

    pthread_mutex_lock(&g_mtl_lock);
    if (!marrow_mtl_init_locked()) { pthread_mutex_unlock(&g_mtl_lock); return -1; }

    @autoreleasepool {
        size_t bx = (size_t)k * sizeof(float);
        size_t bs = (size_t)(n * (k >> 5)) * sizeof(float);
        size_t bp = (size_t)(n * (k >> 1)) * sizeof(uint8_t);
        size_t bo = (size_t)n * sizeof(float);

        id<MTLBuffer> mx = marrow_mtl_buf_locked(0, bx);
        id<MTLBuffer> ms = marrow_mtl_buf_locked(1, bs);
        id<MTLBuffer> mp = marrow_mtl_buf_locked(2, bp);
        id<MTLBuffer> mo = marrow_mtl_buf_locked(3, bo);
        if (!mx || !ms || !mp || !mo) { pthread_mutex_unlock(&g_mtl_lock); return -3; }

        memcpy([mx contents], x, bx);
        memcpy([ms contents], scales, bs);
        memcpy([mp contents], packed, bp);

        HostQuantGemvParams qp = { (uint32_t)n, (uint32_t)k };
        id<MTLCommandBuffer> cb = [g_mtl.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:g_mtl.pso_q4_gemv];
        [enc setBuffer:mx offset:0 atIndex:0];
        [enc setBuffer:ms offset:0 atIndex:1];
        [enc setBuffer:mp offset:0 atIndex:2];
        [enc setBuffer:mo offset:0 atIndex:3];
        [enc setBytes:&qp length:sizeof(qp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)n, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        memcpy(out, [mo contents], bo);
    }

    pthread_mutex_unlock(&g_mtl_lock);
    return 0;
}

int32_t marrow_native_gpu_q8_gemv_resident(
    int32_t backend,
    uint64_t n, uint64_t k,
    const float *x, uint64_t h_scales, uint64_t h_quants,
    float *out)
{
    if (backend != 1) return -1;
    if (n == 0 || k == 0) return 0;
    if ((k & 31u) != 0 || !x || !out || h_scales == 0 || h_quants == 0) return -2;

    pthread_mutex_lock(&g_mtl_lock);
    if (!marrow_mtl_init_locked()) { pthread_mutex_unlock(&g_mtl_lock); return -1; }

    size_t cs = 0, cq = 0;
    id<MTLBuffer> ms = marrow_mtl_res_get_locked(h_scales, &cs);
    id<MTLBuffer> mq = marrow_mtl_res_get_locked(h_quants, &cq);
    size_t bs = (size_t)(n * (k >> 5)) * sizeof(float);
    size_t bq = (size_t)(n * k) * sizeof(int8_t);
    if (!ms || !mq || cs < bs || cq < bq) { pthread_mutex_unlock(&g_mtl_lock); return -2; }

    @autoreleasepool {
        size_t bx = (size_t)k * sizeof(float);
        size_t bo = (size_t)n * sizeof(float);
        id<MTLBuffer> mx = marrow_mtl_buf_locked(0, bx);
        id<MTLBuffer> mo = marrow_mtl_buf_locked(3, bo);
        if (!mx || !mo) { pthread_mutex_unlock(&g_mtl_lock); return -3; }

        memcpy([mx contents], x, bx);

        HostQuantGemvParams qp = { (uint32_t)n, (uint32_t)k };
        id<MTLCommandBuffer> cb = [g_mtl.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:g_mtl.pso_q8_gemv];
        [enc setBuffer:mx offset:0 atIndex:0];
        [enc setBuffer:ms offset:0 atIndex:1];
        [enc setBuffer:mq offset:0 atIndex:2];
        [enc setBuffer:mo offset:0 atIndex:3];
        [enc setBytes:&qp length:sizeof(qp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)n, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        memcpy(out, [mo contents], bo);
    }

    pthread_mutex_unlock(&g_mtl_lock);
    return 0;
}

int32_t marrow_native_gpu_q4_gemv_resident(
    int32_t backend,
    uint64_t n, uint64_t k,
    const float *x, uint64_t h_scales, uint64_t h_packed,
    float *out)
{
    if (backend != 1) return -1;
    if (n == 0 || k == 0) return 0;
    if ((k & 31u) != 0 || !x || !out || h_scales == 0 || h_packed == 0) return -2;

    pthread_mutex_lock(&g_mtl_lock);
    if (!marrow_mtl_init_locked()) { pthread_mutex_unlock(&g_mtl_lock); return -1; }

    size_t cs = 0, cp = 0;
    id<MTLBuffer> ms = marrow_mtl_res_get_locked(h_scales, &cs);
    id<MTLBuffer> mp = marrow_mtl_res_get_locked(h_packed, &cp);
    size_t bs = (size_t)(n * (k >> 5)) * sizeof(float);
    size_t bp = (size_t)(n * (k >> 1)) * sizeof(uint8_t);
    if (!ms || !mp || cs < bs || cp < bp) { pthread_mutex_unlock(&g_mtl_lock); return -2; }

    @autoreleasepool {
        size_t bx = (size_t)k * sizeof(float);
        size_t bo = (size_t)n * sizeof(float);
        id<MTLBuffer> mx = marrow_mtl_buf_locked(0, bx);
        id<MTLBuffer> mo = marrow_mtl_buf_locked(3, bo);
        if (!mx || !mo) { pthread_mutex_unlock(&g_mtl_lock); return -3; }

        memcpy([mx contents], x, bx);

        HostQuantGemvParams qp = { (uint32_t)n, (uint32_t)k };
        id<MTLCommandBuffer> cb = [g_mtl.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:g_mtl.pso_q4_gemv];
        [enc setBuffer:mx offset:0 atIndex:0];
        [enc setBuffer:ms offset:0 atIndex:1];
        [enc setBuffer:mp offset:0 atIndex:2];
        [enc setBuffer:mo offset:0 atIndex:3];
        [enc setBytes:&qp length:sizeof(qp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)n, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        memcpy(out, [mo contents], bo);
    }

    pthread_mutex_unlock(&g_mtl_lock);
    return 0;
}

int32_t marrow_native_gpu_mxfp4_gemv(
    int32_t backend,
    uint64_t n, uint64_t k,
    const float *x, const uint8_t *scales_e8m0, const uint8_t *packed,
    float *out)
{
    if (backend != 1) return -1;
    if (n == 0 || k == 0) return 0;
    if ((k & 31u) != 0 || !x || !scales_e8m0 || !packed || !out) return -2;

    pthread_mutex_lock(&g_mtl_lock);
    if (!marrow_mtl_init_locked()) { pthread_mutex_unlock(&g_mtl_lock); return -1; }

    @autoreleasepool {
        size_t bx = (size_t)k * sizeof(float);
        size_t bs = (size_t)(n * (k >> 5)) * sizeof(uint8_t);
        size_t bp = (size_t)(n * (k >> 1)) * sizeof(uint8_t);
        size_t bo = (size_t)n * sizeof(float);
        id<MTLBuffer> mx = marrow_mtl_buf_locked(0, bx);
        id<MTLBuffer> ms = marrow_mtl_buf_locked(1, bs);
        id<MTLBuffer> mp = marrow_mtl_buf_locked(2, bp);
        id<MTLBuffer> mo = marrow_mtl_buf_locked(3, bo);
        if (!mx || !ms || !mp || !mo) { pthread_mutex_unlock(&g_mtl_lock); return -3; }

        memcpy([mx contents], x, bx);
        memcpy([ms contents], scales_e8m0, bs);
        memcpy([mp contents], packed, bp);

        HostQuantGemvParams qp = { (uint32_t)n, (uint32_t)k };
        id<MTLCommandBuffer> cb = [g_mtl.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:g_mtl.pso_mxfp4_gemv];
        [enc setBuffer:mx offset:0 atIndex:0];
        [enc setBuffer:ms offset:0 atIndex:1];
        [enc setBuffer:mp offset:0 atIndex:2];
        [enc setBuffer:mo offset:0 atIndex:3];
        [enc setBytes:&qp length:sizeof(qp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)n, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        memcpy(out, [mo contents], bo);
    }

    pthread_mutex_unlock(&g_mtl_lock);
    return 0;
}

int32_t marrow_native_gpu_mxfp4_gemv_resident(
    int32_t backend,
    uint64_t n, uint64_t k,
    const float *x, uint64_t h_scales_e8m0, uint64_t h_packed,
    float *out)
{
    if (backend != 1) return -1;
    if (n == 0 || k == 0) return 0;
    if ((k & 31u) != 0 || !x || !out || h_scales_e8m0 == 0 || h_packed == 0) return -2;

    pthread_mutex_lock(&g_mtl_lock);
    if (!marrow_mtl_init_locked()) { pthread_mutex_unlock(&g_mtl_lock); return -1; }

    size_t cs = 0, cp = 0;
    id<MTLBuffer> ms = marrow_mtl_res_get_locked(h_scales_e8m0, &cs);
    id<MTLBuffer> mp = marrow_mtl_res_get_locked(h_packed, &cp);
    size_t bs = (size_t)(n * (k >> 5)) * sizeof(uint8_t);
    size_t bp = (size_t)(n * (k >> 1)) * sizeof(uint8_t);
    if (!ms || !mp || cs < bs || cp < bp) { pthread_mutex_unlock(&g_mtl_lock); return -2; }

    @autoreleasepool {
        size_t bx = (size_t)k * sizeof(float);
        size_t bo = (size_t)n * sizeof(float);
        id<MTLBuffer> mx = marrow_mtl_buf_locked(0, bx);
        id<MTLBuffer> mo = marrow_mtl_buf_locked(3, bo);
        if (!mx || !mo) { pthread_mutex_unlock(&g_mtl_lock); return -3; }

        memcpy([mx contents], x, bx);

        HostQuantGemvParams qp = { (uint32_t)n, (uint32_t)k };
        id<MTLCommandBuffer> cb = [g_mtl.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:g_mtl.pso_mxfp4_gemv];
        [enc setBuffer:mx offset:0 atIndex:0];
        [enc setBuffer:ms offset:0 atIndex:1];
        [enc setBuffer:mp offset:0 atIndex:2];
        [enc setBuffer:mo offset:0 atIndex:3];
        [enc setBytes:&qp length:sizeof(qp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)n, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        memcpy(out, [mo contents], bo);
    }

    pthread_mutex_unlock(&g_mtl_lock);
    return 0;
}

int32_t marrow_native_gpu_swiglu_inplace(
    int32_t backend,
    uint64_t n,
    float *gate, const float *up)
{
    if (backend != 1) return -1;
    if (n == 0) return 0;
    if (!gate || !up) return -2;

    pthread_mutex_lock(&g_mtl_lock);
    if (!marrow_mtl_init_locked()) { pthread_mutex_unlock(&g_mtl_lock); return -1; }

    @autoreleasepool {
        size_t bytes = (size_t)n * sizeof(float);
        id<MTLBuffer> bg = marrow_mtl_buf_locked(0, bytes);
        id<MTLBuffer> bu = marrow_mtl_buf_locked(1, bytes);
        if (!bg || !bu) { pthread_mutex_unlock(&g_mtl_lock); return -3; }
        memcpy([bg contents], gate, bytes);
        memcpy([bu contents], up, bytes);

        HostSwiGluParams sp = { (uint32_t)n };
        id<MTLCommandBuffer> cb = [g_mtl.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:g_mtl.pso_swiglu];
        [enc setBuffer:bg offset:0 atIndex:0];
        [enc setBuffer:bu offset:0 atIndex:1];
        [enc setBytes:&sp length:sizeof(sp) atIndex:2];
        NSUInteger tgs = n < 256 ? (NSUInteger)n : 256;
        [enc dispatchThreads:MTLSizeMake((NSUInteger)n, 1, 1) threadsPerThreadgroup:MTLSizeMake(tgs, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        memcpy(gate, [bg contents], bytes);
    }

    pthread_mutex_unlock(&g_mtl_lock);
    return 0;
}

int32_t marrow_native_gpu_rope_pos(
    int32_t backend,
    uint64_t n_heads, uint64_t head_dim, uint64_t pos,
    float theta_base, int32_t neox,
    float *x)
{
    if (backend != 1) return -1;
    if (n_heads == 0 || head_dim < 2) return 0;
    if (!x) return -2;

    pthread_mutex_lock(&g_mtl_lock);
    if (!marrow_mtl_init_locked()) { pthread_mutex_unlock(&g_mtl_lock); return -1; }

    @autoreleasepool {
        size_t bytes = (size_t)(n_heads * head_dim) * sizeof(float);
        id<MTLBuffer> bx = marrow_mtl_buf_locked(0, bytes);
        if (!bx) { pthread_mutex_unlock(&g_mtl_lock); return -3; }
        memcpy([bx contents], x, bytes);

        HostRopePosParams rp = { (uint32_t)n_heads, (uint32_t)head_dim, (uint32_t)pos, theta_base, (uint32_t)(neox != 0) };
        NSUInteger total = (NSUInteger)(n_heads * (head_dim >> 1));
        id<MTLCommandBuffer> cb = [g_mtl.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:g_mtl.pso_rope_pos];
        [enc setBuffer:bx offset:0 atIndex:0];
        [enc setBytes:&rp length:sizeof(rp) atIndex:1];
        NSUInteger tgs = total < 256 ? total : 256;
        [enc dispatchThreads:MTLSizeMake(total, 1, 1) threadsPerThreadgroup:MTLSizeMake(tgs, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        memcpy(x, [bx contents], bytes);
    }

    pthread_mutex_unlock(&g_mtl_lock);
    return 0;
}
