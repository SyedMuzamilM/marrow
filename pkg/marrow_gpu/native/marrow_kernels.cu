// Single-source CUDA kernels for Marrow (`marrow_gpu`).
// Compiled both via NVRTC at runtime (`kMarrowCudaSource`) and ahead-of-time via
// `scripts/gen_cuda_ptx.sh` into `kMarrowCudaFallbackPtx` for driver-only systems.
extern "C" {

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        float other = __shfl_down_sync(0xffffffffu, v, offset);
        v = other > v ? other : v;
    }
    return v;
}

__device__ __forceinline__ float block_reduce_sum(float v, float* smem) {
    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31u;
    unsigned int wid = tid >> 5;
    unsigned int nwarps = (blockDim.x + 31u) >> 5;
    v = warp_reduce_sum(v);
    if (lane == 0u) smem[wid] = v;
    __syncthreads();
    float out = (tid < nwarps) ? smem[tid] : 0.0f;
    if (wid == 0u) out = warp_reduce_sum(out);
    if (tid == 0u) smem[0] = out;
    __syncthreads();
    return smem[0];
}

__device__ __forceinline__ float block_reduce_max(float v, float* smem) {
    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31u;
    unsigned int wid = tid >> 5;
    unsigned int nwarps = (blockDim.x + 31u) >> 5;
    v = warp_reduce_max(v);
    if (lane == 0u) smem[wid] = v;
    __syncthreads();
    float out = (tid < nwarps) ? smem[tid] : -3.402823466e+38f;
    if (wid == 0u) out = warp_reduce_max(out);
    if (tid == 0u) smem[0] = out;
    __syncthreads();
    return smem[0];
}

// 64x64 register-tiled SGEMM fallback (used when cuBLAS is unavailable).
__global__ void marrow_cuda_sgemm(
    const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ C,
    unsigned int M, unsigned int N, unsigned int K,
    int trans_a, int trans_b, float beta)
{
    __shared__ float As[64][16];
    __shared__ float Bs[16][64];
    unsigned int tx = threadIdx.x; // 0..15
    unsigned int ty = threadIdx.y; // 0..15
    unsigned int row0 = blockIdx.y * 64u + ty * 4u;
    unsigned int col0 = blockIdx.x * 64u + tx * 4u;
    float acc[4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;
    }
    unsigned int tiles = (K + 15u) / 16u;
    for (unsigned int t = 0u; t < tiles; ++t) {
        unsigned int kbase = t * 16u;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            unsigned int r = row0 + (unsigned int)i;
            unsigned int ka = kbase + tx;
            As[ty * 4u + (unsigned int)i][tx] = (r < M && ka < K)
                ? (trans_a ? A[(unsigned long long)ka * M + r] : A[(unsigned long long)r * K + ka])
                : 0.0f;
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            unsigned int c = col0 + (unsigned int)j;
            unsigned int kb = kbase + ty;
            Bs[ty][tx * 4u + (unsigned int)j] = (kb < K && c < N)
                ? (trans_b ? B[(unsigned long long)c * K + kb] : B[(unsigned long long)kb * N + c])
                : 0.0f;
        }
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            float a0 = As[ty * 4u + 0u][k], a1 = As[ty * 4u + 1u][k];
            float a2 = As[ty * 4u + 2u][k], a3 = As[ty * 4u + 3u][k];
            float b0 = Bs[k][tx * 4u + 0u], b1 = Bs[k][tx * 4u + 1u];
            float b2 = Bs[k][tx * 4u + 2u], b3 = Bs[k][tx * 4u + 3u];
            acc[0][0] = fmaf(a0, b0, acc[0][0]); acc[0][1] = fmaf(a0, b1, acc[0][1]);
            acc[0][2] = fmaf(a0, b2, acc[0][2]); acc[0][3] = fmaf(a0, b3, acc[0][3]);
            acc[1][0] = fmaf(a1, b0, acc[1][0]); acc[1][1] = fmaf(a1, b1, acc[1][1]);
            acc[1][2] = fmaf(a1, b2, acc[1][2]); acc[1][3] = fmaf(a1, b3, acc[1][3]);
            acc[2][0] = fmaf(a2, b0, acc[2][0]); acc[2][1] = fmaf(a2, b1, acc[2][1]);
            acc[2][2] = fmaf(a2, b2, acc[2][2]); acc[2][3] = fmaf(a2, b3, acc[2][3]);
            acc[3][0] = fmaf(a3, b0, acc[3][0]); acc[3][1] = fmaf(a3, b1, acc[3][1]);
            acc[3][2] = fmaf(a3, b2, acc[3][2]); acc[3][3] = fmaf(a3, b3, acc[3][3]);
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        unsigned int r = row0 + (unsigned int)i;
        if (r < M) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                unsigned int c = col0 + (unsigned int)j;
                if (c < N) {
                    unsigned long long idx = (unsigned long long)r * N + c;
                    C[idx] = (beta == 0.0f) ? acc[i][j] : (beta * C[idx] + acc[i][j]);
                }
            }
        }
    }
}

__global__ void marrow_cuda_bias_act(
    float* C, const float* bias,
    unsigned long long M, unsigned long long N, int has_bias, int act)
{
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = M * N;
    if (i >= total) return;
    float v = C[i] + (has_bias ? bias[i % N] : 0.0f);
    if (act == 1) {
        v = v > 0.0f ? v : 0.0f;
    } else if (act == 2) {
        if (v >= 10.0f) { /* keep v */ }
        else if (v <= -10.0f) { v = 0.0f; }
        else {
            float inner = 0.7978845608f * (v + 0.044715f * v * v * v);
            inner = inner > 10.0f ? 10.0f : (inner < -10.0f ? -10.0f : inner);
            v = 0.5f * v * (1.0f + tanhf(inner));
        }
    } else if (act == 3) {
        if (v <= -104.0f) { v = 0.0f; }
        else if (v >= 88.0f) { /* keep v */ }
        else if (v >= 0.0f) { v = v / (1.0f + expf(-v)); }
        else { float e = expf(v); v = (v * e) / (1.0f + e); }
    } else if (act == 4) {
        float cv = v > 10.0f ? 10.0f : (v < -10.0f ? -10.0f : v);
        v = tanhf(cv);
    }
    C[i] = v;
}

// 1 block per row (128 threads), coalesced loads + warp-shuffle reduction.
__global__ void marrow_cuda_rmsnorm(
    const float* __restrict__ X, const float* __restrict__ gamma,
    float* __restrict__ out, float* __restrict__ rstd,
    unsigned int rows, unsigned int cols, float eps)
{
    unsigned int r = blockIdx.x;
    if (r >= rows) return;
    __shared__ float smem[32];
    unsigned long long off = (unsigned long long)r * cols;
    float ss = 0.0f;
    for (unsigned int c = threadIdx.x; c < cols; c += blockDim.x) {
        float v = X[off + c];
        ss = fmaf(v, v, ss);
    }
    float total_ss = block_reduce_sum(ss, smem);
    float inv = rsqrtf(total_ss / (float)cols + eps);
    if (threadIdx.x == 0u) rstd[r] = inv;
    for (unsigned int c = threadIdx.x; c < cols; c += blockDim.x) {
        out[off + c] = X[off + c] * inv * gamma[c];
    }
}

// 1 block per row (128 threads), coalesced dx + atomicAdd into dgamma (accumulating).
__global__ void marrow_cuda_rmsnorm_bwd(
    const float* __restrict__ X, const float* __restrict__ gamma,
    const float* __restrict__ rstd, const float* __restrict__ dout,
    float* __restrict__ dx, float* __restrict__ dgamma,
    unsigned int rows, unsigned int cols)
{
    unsigned int r = blockIdx.x;
    if (r >= rows) return;
    __shared__ float smem[32];
    unsigned long long off = (unsigned long long)r * cols;
    float inv = rstd[r];
    float dot_local = 0.0f;
    for (unsigned int c = threadIdx.x; c < cols; c += blockDim.x) {
        float xv = X[off + c];
        float dy = dout[off + c];
        dot_local = fmaf(gamma[c] * dy, xv, dot_local);
        atomicAdd(&dgamma[c], dy * xv * inv);
    }
    float dot_sum = block_reduce_sum(dot_local, smem);
    float coeff = dot_sum * inv * inv * inv / (float)cols;
    for (unsigned int c = threadIdx.x; c < cols; c += blockDim.x) {
        float xv = X[off + c];
        float dy = dout[off + c];
        dx[off + c] += gamma[c] * dy * inv - xv * coeff;
    }
}

// 1 block per row (128 threads): fused softmax + cross-entropy loss + gradient in O(1) extra VRAM.
__global__ void marrow_cuda_softmax_ce(
    const float* __restrict__ logits, const unsigned int* __restrict__ targets,
    float* __restrict__ dlogits, float* __restrict__ loss_out,
    unsigned int rows, unsigned int cols, int compute_grad)
{
    unsigned int r = blockIdx.x;
    if (r >= rows) return;
    __shared__ float smem[32];
    unsigned long long off = (unsigned long long)r * cols;

    float max_local = -3.402823466e+38f;
    for (unsigned int c = threadIdx.x; c < cols; c += blockDim.x) {
        float v = logits[off + c];
        if (v > max_local) max_local = v;
    }
    float max_v = block_reduce_max(max_local, smem);

    float sum_local = 0.0f;
    for (unsigned int c = threadIdx.x; c < cols; c += blockDim.x) {
        sum_local += expf(logits[off + c] - max_v);
    }
    float sum_exp = block_reduce_sum(sum_local, smem);

    unsigned int target = targets[r];
    if (target >= cols) return;
    if (threadIdx.x == 0u) {
        float row_loss = (max_v + logf(sum_exp)) - logits[off + target];
        atomicAdd(loss_out, row_loss / (float)rows);
    }
    if (compute_grad) {
        float inv_sum = 1.0f / sum_exp;
        float inv_rows = 1.0f / (float)rows;
        for (unsigned int c = threadIdx.x; c < cols; c += blockDim.x) {
            float p = expf(logits[off + c] - max_v) * inv_sum;
            dlogits[off + c] = (c == target ? (p - 1.0f) : p) * inv_rows;
        }
    }
}

// 1 warp (32 threads) per query row; blockDim.x = 128 (4 warps/block).
// Coalesced Q/K/V loads across warp lanes, warp-shuffle dot product, O(T) VRAM.
__global__ void marrow_cuda_flash_attn(
    const float* __restrict__ Q, const float* __restrict__ K, const float* __restrict__ V,
    float* __restrict__ O, float* __restrict__ LSE,
    unsigned int bh_n, unsigned int seq, unsigned int hd, int causal, float scale)
{
    unsigned int lane = threadIdx.x & 31u;
    unsigned int warp_in_block = threadIdx.x >> 5;
    unsigned int qi = blockIdx.x * (blockDim.x >> 5) + warp_in_block;
    unsigned int bh = blockIdx.y;
    if (qi >= seq || bh >= bh_n) return;

    unsigned long long base = (unsigned long long)bh * seq * hd;
    unsigned long long q_off = base + (unsigned long long)qi * hd;

    // Cache up to 8 floats/lane (hd <= 256) in registers; fall back to global O for larger hd.
    float o_reg[8];
    float q_reg[8];
    int in_regs = (hd <= 256u);
    if (in_regs) {
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            unsigned int d = lane + (unsigned int)s * 32u;
            q_reg[s] = (d < hd) ? Q[q_off + d] : 0.0f;
            o_reg[s] = 0.0f;
        }
    } else {
        for (unsigned int d = lane; d < hd; d += 32u) O[q_off + d] = 0.0f;
    }

    float m_i = -1.0e30f;
    float l_i = 0.0f;
    unsigned int k_end = causal ? (qi + 1u) : seq;

    for (unsigned int kj = 0u; kj < k_end; ++kj) {
        unsigned long long k_off = base + (unsigned long long)kj * hd;
        float dot = 0.0f;
        if (in_regs) {
            #pragma unroll
            for (int s = 0; s < 8; ++s) {
                unsigned int d = lane + (unsigned int)s * 32u;
                if (d < hd) dot = fmaf(q_reg[s], K[k_off + d], dot);
            }
        } else {
            for (unsigned int d = lane; d < hd; d += 32u) {
                dot = fmaf(Q[q_off + d], K[k_off + d], dot);
            }
        }
        dot = warp_reduce_sum(dot);
        float score = __shfl_sync(0xffffffffu, dot, 0) * scale;
        float m_new = score > m_i ? score : m_i;
        float alpha = (l_i > 0.0f) ? expf(m_i - m_new) : 0.0f;
        float prob = expf(score - m_new);

        if (in_regs) {
            #pragma unroll
            for (int s = 0; s < 8; ++s) {
                unsigned int d = lane + (unsigned int)s * 32u;
                if (d < hd) o_reg[s] = fmaf(prob, V[k_off + d], o_reg[s] * alpha);
            }
        } else {
            for (unsigned int d = lane; d < hd; d += 32u) {
                O[q_off + d] = fmaf(prob, V[k_off + d], O[q_off + d] * alpha);
            }
        }
        l_i = l_i * alpha + prob;
        m_i = m_new;
    }

    float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    if (in_regs) {
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            unsigned int d = lane + (unsigned int)s * 32u;
            if (d < hd) O[q_off + d] = o_reg[s] * inv_l;
        }
    } else {
        for (unsigned int d = lane; d < hd; d += 32u) {
            O[q_off + d] *= inv_l;
        }
    }
    if (lane == 0u) {
        LSE[(unsigned long long)bh * seq + qi] = (l_i > 0.0f) ? (m_i + logf(l_i)) : -1.0e30f;
    }
}

// 1 warp (32 threads) per query row; recomputes p = exp(score - lse_i) in O(T) VRAM.
// Accumulates dQ in lanes/output and atomically accumulates dK/dV.
__global__ void marrow_cuda_flash_attn_bwd(
    const float* __restrict__ Q, const float* __restrict__ K, const float* __restrict__ V,
    const float* __restrict__ O, const float* __restrict__ LSE, const float* __restrict__ dO,
    float* __restrict__ dQ, float* __restrict__ dK, float* __restrict__ dV,
    unsigned int bh_n, unsigned int seq, unsigned int hd, int causal, float scale)
{
    unsigned int lane = threadIdx.x & 31u;
    unsigned int warp_in_block = threadIdx.x >> 5;
    unsigned int qi = blockIdx.x * (blockDim.x >> 5) + warp_in_block;
    unsigned int bh = blockIdx.y;
    if (qi >= seq || bh >= bh_n) return;

    unsigned long long base = (unsigned long long)bh * seq * hd;
    unsigned long long q_off = base + (unsigned long long)qi * hd;
    float lse_i = LSE[(unsigned long long)bh * seq + qi];

    float d_local = 0.0f;
    for (unsigned int d = lane; d < hd; d += 32u) {
        d_local = fmaf(dO[q_off + d], O[q_off + d], d_local);
    }
    d_local = warp_reduce_sum(d_local);
    float d_i = __shfl_sync(0xffffffffu, d_local, 0);

    unsigned int k_end = causal ? (qi + 1u) : seq;
    for (unsigned int kj = 0u; kj < k_end; ++kj) {
        unsigned long long k_off = base + (unsigned long long)kj * hd;
        float dot_qk = 0.0f;
        float dot_dov = 0.0f;
        for (unsigned int d = lane; d < hd; d += 32u) {
            dot_qk = fmaf(Q[q_off + d], K[k_off + d], dot_qk);
            dot_dov = fmaf(dO[q_off + d], V[k_off + d], dot_dov);
        }
        dot_qk = warp_reduce_sum(dot_qk);
        dot_dov = warp_reduce_sum(dot_dov);
        float score = __shfl_sync(0xffffffffu, dot_qk, 0) * scale;
        float dp = __shfl_sync(0xffffffffu, dot_dov, 0);
        float p = expf(score - lse_i);
        float ds = p * (dp - d_i) * scale;

        for (unsigned int d = lane; d < hd; d += 32u) {
            float qv = Q[q_off + d];
            float kv = K[k_off + d];
            float dov = dO[q_off + d];
            dQ[q_off + d] += ds * kv;
            atomicAdd(&dV[k_off + d], p * dov);
            atomicAdd(&dK[k_off + d], ds * qv);
        }
    }
}

__global__ void marrow_cuda_adamw(
    float* param, const float* grad, float* m, float* v,
    unsigned long long n, float lr, float b1, float b2, float eps, float wd, float ibc1, float ibc2)
{
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float g = grad[i];
    float mi = b1 * m[i] + (1.0f - b1) * g;
    float vi = b2 * v[i] + (1.0f - b2) * g * g;
    m[i] = mi;
    v[i] = vi;
    param[i] = param[i] * (1.0f - lr * wd) - lr * (mi * ibc1) / (sqrtf(vi * ibc2) + eps);
}

__global__ void marrow_cuda_lion(
    float* param, const float* grad, float* m,
    unsigned long long n, float lr, float b1, float b2, float wd)
{
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float g = grad[i];
    float mi = m[i];
    float interp = b1 * mi + (1.0f - b1) * g;
    float sgn = interp > 0.0f ? 1.0f : (interp < 0.0f ? -1.0f : 0.0f);
    param[i] = param[i] * (1.0f - lr * wd) - lr * sgn;
    m[i] = b2 * mi + (1.0f - b2) * g;
}

// Warp-reduced Q8_0 GEMV: 1 warp (32 threads) per output row.
// Coalesced 32-byte loads across lanes; `k` must be a multiple of 32.
__global__ void marrow_cuda_q8_gemv(
    const float* __restrict__ X,
    const float* __restrict__ scales,
    const signed char* __restrict__ quants,
    float* __restrict__ out,
    unsigned int N, unsigned int K)
{
    unsigned int lane = threadIdx.x & 31u;
    unsigned int warp_in_block = threadIdx.x >> 5;
    unsigned int row = blockIdx.x * (blockDim.x >> 5) + warp_in_block;
    if (row >= N) return;

    unsigned int blocks_per_row = K >> 5;
    unsigned long long s_base = (unsigned long long)row * blocks_per_row;
    unsigned long long q_base = (unsigned long long)row * K;
    float acc = 0.0f;
    for (unsigned int bk = 0u; bk < blocks_per_row; ++bk) {
        unsigned int col = (bk << 5) + lane;
        float wv = (float)quants[q_base + col] * scales[s_base + bk];
        acc = fmaf(X[col], wv, acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0u) out[row] = acc;
}

// Warp-reduced Q4_0 GEMV: 1 warp (32 threads) per output row (Marrow interleaved nibbles).
// Each lane loads 1 nibble (signed = nib - 8) per 32-element block; `k` must be a multiple of 32.
__global__ void marrow_cuda_q4_gemv(
    const float* __restrict__ X,
    const float* __restrict__ scales,
    const unsigned char* __restrict__ packed,
    float* __restrict__ out,
    unsigned int N, unsigned int K)
{
    unsigned int lane = threadIdx.x & 31u;
    unsigned int warp_in_block = threadIdx.x >> 5;
    unsigned int row = blockIdx.x * (blockDim.x >> 5) + warp_in_block;
    if (row >= N) return;

    unsigned int blocks_per_row = K >> 5;
    unsigned long long s_base = (unsigned long long)row * blocks_per_row;
    unsigned long long p_base = s_base << 4;
    unsigned int pair = lane >> 1;
    unsigned int is_hi = lane & 1u;
    float acc = 0.0f;
    for (unsigned int bk = 0u; bk < blocks_per_row; ++bk) {
        unsigned char pb = packed[p_base + ((unsigned long long)bk << 4) + pair];
        int nib = is_hi ? (int)((pb >> 4) & 0x0Fu) : (int)(pb & 0x0Fu);
        float wv = (float)(nib - 8) * scales[s_base + bk];
        acc = fmaf(X[(bk << 5) + lane], wv, acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0u) out[row] = acc;
}

// Warp-reduced OCP MXFP4 GEMV (E2M1 4-bit float + 1-byte E8M0 shared exponent per 32 weights).
__global__ void marrow_cuda_mxfp4_gemv(
    const float* __restrict__ X,
    const unsigned char* __restrict__ scales_e8m0,
    const unsigned char* __restrict__ packed,
    float* __restrict__ out,
    unsigned int N, unsigned int K)
{
    static const float kE2M1[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
       -0.0f,-0.5f,-1.0f,-1.5f,-2.0f,-3.0f,-4.0f,-6.0f
    };
    unsigned int lane = threadIdx.x & 31u;
    unsigned int warp_in_block = threadIdx.x >> 5;
    unsigned int row = blockIdx.x * (blockDim.x >> 5) + warp_in_block;
    if (row >= N) return;

    unsigned int blocks_per_row = K >> 5;
    unsigned long long s_base = (unsigned long long)row * blocks_per_row;
    unsigned long long p_base = s_base << 4;
    unsigned int pair = lane >> 1;
    unsigned int is_hi = lane & 1u;
    float acc = 0.0f;
    for (unsigned int bk = 0u; bk < blocks_per_row; ++bk) {
        unsigned char e = scales_e8m0[s_base + bk];
        float sc = (e == 0u) ? 0.0f : __uint_as_float(((unsigned int)(e == 255u ? 254u : e)) << 23u);
        unsigned char pb = packed[p_base + ((unsigned long long)bk << 4) + pair];
        unsigned int nib = is_hi ? (unsigned int)((pb >> 4) & 0x0Fu) : (unsigned int)(pb & 0x0Fu);
        acc = fmaf(X[(bk << 5) + lane], kE2M1[nib] * sc, acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0u) out[row] = acc;
}

// Fused SwiGLU in-place: gate[i] = silu(gate[i]) * up[i]
__global__ void marrow_cuda_swiglu(
    float* __restrict__ gate,
    const float* __restrict__ up,
    unsigned long long n)
{
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float g = gate[i];
    float sig = 1.0f / (1.0f + expf(fminf(fmaxf(-g, -80.0f), 80.0f)));
    gate[i] = (g * sig) * up[i];
}

// Fused single-position RoPE in-place on [n_heads, head_dim] (neox: 0=interleaved, 1=half-split)
__global__ void marrow_cuda_rope_pos(
    float* __restrict__ x,
    unsigned int n_heads, unsigned int head_dim, unsigned int pos,
    float theta_base, int neox)
{
    unsigned int half = head_dim >> 1;
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int total = n_heads * half;
    if (idx >= total) return;
    unsigned int h = idx / half;
    unsigned int p = idx % half;
    float exponent = (2.0f * (float)p) / (float)head_dim;
    float angle = (float)pos / powf(theta_base, exponent);
    float c = cosf(angle);
    float s = sinf(angle);
    unsigned int base = h * head_dim;
    unsigned int i0 = neox ? (base + p) : (base + 2u * p);
    unsigned int i1 = neox ? (base + half + p) : (base + 2u * p + 1u);
    float v0 = x[i0];
    float v1 = x[i1];
    x[i0] = v0 * c - v1 * s;
    x[i1] = v0 * s + v1 * c;
}

} // extern "C"
