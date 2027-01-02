#ifndef MARROW_NATIVE_H
#define MARROW_NATIVE_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

// Backend kind codes:
// 0 = None/Pure, 1 = Apple Metal, 2 = Apple Accelerate AMX, 3 = NVIDIA CUDA
int32_t marrow_native_probe_metal(void);
int32_t marrow_native_probe_cuda(void);
// Distinguishes missing CUDA hardware/driver (0), ready (1), and NVRTC/kernel init error (-1).
int32_t marrow_native_probe_cuda_status(void);
int32_t marrow_native_probe_accel(void);

// Copy NUL-terminated device name into `buf[0..cap]`; returns byte length written.
uint64_t marrow_native_device_name(int32_t backend, uint8_t *buf, uint64_t cap);

// Query live GPU memory telemetry in bytes (0 if unavailable).
uint64_t marrow_native_gpu_allocated_bytes(int32_t backend);
uint64_t marrow_native_gpu_working_set_bytes(int32_t backend);

// Persistent GPU-Resident Buffer API (eliminates per-op Host <-> GPU transfer overhead!)
// Returns non-zero opaque handle on success, 0 on failure (table grows dynamically).
uint64_t marrow_native_gpu_buf_alloc(int32_t backend, uint64_t num_floats);
uint64_t marrow_native_gpu_buf_alloc_bytes(int32_t backend, uint64_t num_bytes);
int32_t  marrow_native_gpu_buf_upload(int32_t backend, uint64_t handle, const float *src, uint64_t num_floats);
int32_t  marrow_native_gpu_buf_upload_bytes(int32_t backend, uint64_t handle, const uint8_t *src, uint64_t num_bytes);
int32_t  marrow_native_gpu_buf_upload_i8(int32_t backend, uint64_t handle, const int8_t *src, uint64_t num_bytes);
int32_t  marrow_native_gpu_buf_download(int32_t backend, uint64_t handle, float *dst, uint64_t num_floats);
void     marrow_native_gpu_buf_free(int32_t backend, uint64_t handle);

// Zero-transfer resident GPU SGEMM: C = beta * C + op(A) @ op(B) entirely in GPU VRAM / Unified Memory!
int32_t marrow_native_gpu_sgemm_resident(
    int32_t backend,
    uint64_t m, uint64_t n, uint64_t k,
    uint64_t h_a, uint64_t h_b, uint64_t h_c,
    int32_t trans_a, int32_t trans_b, float beta);

// Zero-copy resident weight Q8_0 / Q4_0 GEMV (weights stay in VRAM/Unified Memory across tokens!)
int32_t marrow_native_gpu_q8_gemv_resident(
    int32_t backend,
    uint64_t n, uint64_t k,
    const float *x, uint64_t h_scales, uint64_t h_quants,
    float *out);

int32_t marrow_native_gpu_q4_gemv_resident(
    int32_t backend,
    uint64_t n, uint64_t k,
    const float *x, uint64_t h_scales, uint64_t h_packed,
    float *out);

// Synchronize pending GPU work on `backend`.
int32_t marrow_native_gpu_sync(int32_t backend);

// Apple Accelerate AMX / CBLAS SGEMM
int32_t marrow_native_accel_sgemm(
    uint64_t m, uint64_t n, uint64_t k,
    const float *a, const float *b, float *c,
    int32_t trans_a, int32_t trans_b, float beta);

// Host-slice GPU SGEMM (backend: 1=Metal, 3=CUDA)
int32_t marrow_native_gpu_sgemm(
    int32_t backend,
    uint64_t m, uint64_t n, uint64_t k,
    const float *a, const float *b, float *c,
    int32_t trans_a, int32_t trans_b, float beta);

// GPU Fused Linear + Bias + Activation (act: 0=None,1=Relu,2=Gelu,3=Silu,4=Tanh)
int32_t marrow_native_gpu_fused_linear_bias_act(
    int32_t backend,
    uint64_t m, uint64_t n, uint64_t k,
    const float *x, const float *w, const float *bias,
    int32_t has_bias, int32_t trans_b, int32_t act,
    float *out);

// GPU Fused RMSNorm forward
int32_t marrow_native_gpu_rmsnorm_fwd(
    int32_t backend,
    uint64_t rows, uint64_t cols, float eps,
    const float *x, const float *gamma,
    float *out, float *rstd);

// GPU Fused RMSNorm backward (accumulates into `dx` and `dgamma`)
int32_t marrow_native_gpu_rmsnorm_bwd(
    int32_t backend,
    uint64_t rows, uint64_t cols,
    const float *x, const float *gamma, const float *rstd, const float *dout,
    float *dx, float *dgamma);

// GPU Fused online softmax + cross-entropy loss & gradient (O(1) extra VRAM)
int32_t marrow_native_gpu_softmax_ce(
    int32_t backend,
    uint64_t rows, uint64_t cols,
    const float *logits, const uint32_t *targets,
    float *dlogits, int32_t compute_grad, float *loss_out);

// GPU Fused FlashAttention-2 forward (O(T) memory — zero O(T^2) VRAM allocation!)
int32_t marrow_native_gpu_flash_attn_fwd(
    int32_t backend,
    uint64_t batch_heads, uint64_t seq_len, uint64_t head_dim,
    int32_t causal,
    const float *q, const float *k, const float *v,
    float *out, float *lse);

// GPU Fused FlashAttention backward (O(T) memory — recomputes probabilities on the fly)
int32_t marrow_native_gpu_flash_attn_bwd(
    int32_t backend,
    uint64_t batch_heads, uint64_t seq_len, uint64_t head_dim,
    int32_t causal,
    const float *q, const float *k, const float *v,
    const float *out, const float *lse, const float *dout,
    float *dq, float *dk, float *dv);

// GPU Fused in-place AdamW step
int32_t marrow_native_gpu_adamw_step(
    int32_t backend,
    uint64_t n,
    float *param, const float *grad, float *m_buf, float *v_buf,
    float lr, float beta1, float beta2, float eps,
    float weight_decay, float bc1, float bc2);

// GPU Fused in-place Lion step (50% less VRAM/RAM than AdamW!)
int32_t marrow_native_gpu_lion_step(
    int32_t backend,
    uint64_t n,
    float *param, const float *grad, float *m_buf,
    float lr, float beta1, float beta2, float weight_decay);

// GPU Fused LLM Decode Kernels (warp/simdgroup-reduced quantized GEMV + SwiGLU + RoPE)
// Q8_0 GEMV: out[n] = x[k] @ W_q8[n, k]^T (block size 32, k % 32 == 0)
int32_t marrow_native_gpu_q8_gemv(
    int32_t backend,
    uint64_t n, uint64_t k,
    const float *x, const float *scales, const int8_t *quants,
    float *out);

// Q4_0 GEMV: out[n] = x[k] @ W_q4[n, k]^T (Marrow interleaved nibbles, block size 32, k % 32 == 0)
int32_t marrow_native_gpu_q4_gemv(
    int32_t backend,
    uint64_t n, uint64_t k,
    const float *x, const float *scales, const uint8_t *packed,
    float *out);

// OCP MXFP4 GEMV (E2M1 nibbles + 1-byte E8M0 shared exponent per 32 weights, k % 32 == 0)
int32_t marrow_native_gpu_mxfp4_gemv(
    int32_t backend,
    uint64_t n, uint64_t k,
    const float *x, const uint8_t *scales_e8m0, const uint8_t *packed,
    float *out);

int32_t marrow_native_gpu_mxfp4_gemv_resident(
    int32_t backend,
    uint64_t n, uint64_t k,
    const float *x, uint64_t h_scales_e8m0, uint64_t h_packed,
    float *out);

// Fused SwiGLU in-place: gate[i] = silu(gate[i]) * up[i]
int32_t marrow_native_gpu_swiglu_inplace(
    int32_t backend,
    uint64_t n,
    float *gate, const float *up);

// Fused single-position RoPE in-place on [n_heads, head_dim] (neox: 0=interleaved, 1=half-split)
int32_t marrow_native_gpu_rope_pos(
    int32_t backend,
    uint64_t n_heads, uint64_t head_dim, uint64_t pos,
    float theta_base, int32_t neox,
    float *x);

#ifdef __cplusplus
}
#endif

#endif // MARROW_NATIVE_H
