# Frontier Open-Weight LLM Guide (`v0.0.3`)

Marrow `v0.0.3` implements the core 2025–2026 inference and memory-efficiency breakthroughs used by modern open-weight frontier models (DeepSeek-V3/V4, Qwen3/4, Kimi K2, GLM-5, Llama 4, BitNet) — all strictly `caps: []` with zero steady-state heap allocations.

---

## 1. OCP MXFP4 + Offline SpinQuant / QuaRot Hadamard Rotation

Standard `Q4_0` uses a single linear scale per 32 weights, which collapses when LLM channels contain large outlier spikes. **OCP MXFP4** pairs 4-bit floating-point `E2M1` nibbles (`{±0, ±0.5, ±1, ±1.5, ±2, ±3, ±4, ±6}`) with a 1-byte power-of-2 `E8M0` shared exponent (**4.25 bits/weight = 7.53× smaller than FP32**). Pairing it with offline **SpinQuant / QuaRot** orthogonal Hadamard rotation spreads outliers uniformly across blocks with **zero runtime weight overhead**:

```blood
// 1. Offline SpinQuant / QuaRot row-wise Hadamard rotation (fold R^T into upstream projection!)
let w_rot = weights_f32.clone()
marrow_quant.rotate_weight_rows_hadamard(mut w_rot, out_rows, in_cols, 256u64, 777u64)?

// 2. Quantize into OCP MXFP4 (17 bytes per 32 weights = 4.25 bpw)
let w_mxfp4 = marrow_quant.Mxfp4Tensor.quantize(marrow_core.Shape.d2(out_rows, in_cols), w_rot)?

// 3. Multi-core CPU dequant-fused GEMV / GEMM (0 heap allocs)
marrow_quant.par_mxfp4_matmul_t_into(1u64, out_rows, in_cols, x, w_mxfp4, mut out)?

// 4. Or run on Apple Metal / NVIDIA CUDA via Marrow's ~22-line runtime-JIT MXFP4 kernel:
let d_sc = marrow_gpu.GpuByteBuffer.alloc(backend, w_mxfp4.scales.len())?
let d_pk = marrow_gpu.GpuByteBuffer.alloc(backend, w_mxfp4.packed.len())?
d_sc.upload_u8(w_mxfp4.scales)?
d_pk.upload_u8(w_mxfp4.packed)?
let _ = marrow_gpu.try_gpu_mxfp4_gemv_resident(backend, out_rows, in_cols, x, d_sc, d_pk, mut out)?
```

---

## 2. BitNet `b1.58` Ternary (`{-1, 0, +1}`) & Multiply-Free TL1 LUT

`TernaryTensor` applies BitNet b1.58 absmean quantization (**~15.75× smaller than FP32**) and executes matrix-vector products using a `BitNet.cpp` TL1-style lookup table with **zero floating-point multiplications in the inner loop**:

```blood
let w_tern = marrow_quant.TernaryTensor.quantize(out_rows, in_cols, weights_f32)?
let lut_scratch = marrow_quant.TernaryLutScratch.new(in_cols)

// Zero-alloc multi-core multiply-free GEMV (~891 tok/s on Llama-15M on Apple M3!)
marrow_quant.par_ternary_matmul_t_into(1u64, out_rows, in_cols, x, w_tern, mut lut_scratch, mut out)?

// Optional: ultra-compact 5-trits-per-byte base-3 packing (1.60 bpw) for storage/transport
let packed_b3 = marrow_quant.pack_trits_base3(trits_i8)
let unpacked = marrow_quant.unpack_trits_base3(packed_b3, trits_i8.len())
```

---

## 3. Zero-Copy 64/128-Byte Aligned Safetensors (`mmap_ro_os`)

Load HuggingFace `.safetensors` checkpoints directly via OS `mmap` without GGUF conversion — converting `F32`, `F16`, or `BF16` weights on-the-fly into any Marrow `WeightKind` (`Fp32`, `F16`, `Q8`, `Q4`, `Mxfp4`, `Ternary`):

```blood
// 1. Parse HuggingFace config.json -> marrow_nn.LlmConfig
let cfg_raw = std.sys.Fs.read("model/config.json")?
let cfg = marrow_io.parse_hf_config_json(cfg_raw)?

// 2. Multi-core zero-copy mmap load directly into MXFP4 (or F16 / Q4 / Ternary)
let model = marrow_io.par_load_safetensors_llm("model/model.safetensors", cfg, .Mxfp4)?

// 3. Export any Marrow LlmModel as 128-byte aligned .safetensors (Metal/SIMD zero-copy ready!)
marrow_io.save_safetensors_llm("out_aligned.safetensors", model, marrow_io.SAFETENSORS_ALIGN_128)?
```

---

## 4. Multi-Head Latent Attention (MLA) with Matrix Absorption

Used in DeepSeek-V2/V3/V4, Kimi K2, and GLM-5: stores **only** the compressed KV latent vector $c_{KV}$ (`kv_lora_rank`) and shared decoupled RoPE key $k_{pe}$ (`qk_rope_head_dim`) — cutting KV cache memory by **93%–97%**. During decode, `forward_decode_absorbed` absorbs $W_{UK}$ into $Q_{nope}$ and $W_{UV}$ into the attended latent output so full-size $K$/$V$ matrices are **never materialized**:

```blood
let cfg = marrow_nn.MlaConfig.deepseek_v3_ratio(4096u64) // 1,152 B/tok vs 40,960 B/tok MHA!
let mla = marrow_nn.MlaLayer.random(cfg, .Mxfp4, 42u64)?
let kv_cache = marrow_nn.MlaKvCache.new(cfg, true) // F16 latent storage
let scratch = marrow_nn.MlaScratch.new(cfg)

// Exact matrix-absorbed decode in compressed latent space (0 heap allocs/token!)
mla.forward_decode_absorbed(x_hidden, pos, mut kv_cache, mut scratch, mut out)?
```

---

## 5. Paged KV Pool + Radix Prefix Sharing + 2-Bit `TurboQuant` Cold Pages

Manage long-context / multi-request KV caches with zero fragmentation:
- **Hot recent pages** stay in `HotF16`.
- **Shared system prompts** attach instantly via FNV-1a chained **Radix Prefix Hashing** (`ref_count` shared physical pages).
- **Cold prefix pages** compress in-place to **2-bit Hadamard-rotated Gaussian Lloyd-Max (`ColdTurboQ2`)**, scoring queries directly in the rotated basis ($\langle R q, R k \rangle = \langle q, k \rangle$):

```blood
let pool = marrow_nn.PagedKvPool.new(256u64, n_kv_heads, head_dim)?
let tbl_a = marrow_nn.KvPageTable.new()

// Append tokens and index full 16-token blocks for Radix Prefix reuse
pool.append_token(mut tbl_a, k_vec, v_vec)?
pool.register_prefix_blocks(tbl_a, prompt_tokens)

// New request attaches cached prefix pages in O(pages) with 0 prefill recompute
let tbl_b = marrow_nn.KvPageTable.new()
let hit_tokens = pool.attach_cached_prefix(mut tbl_b, new_prompt_tokens)

// Compress cold pages to 2-bit TurboQuant in-place
pool.compress_page_to_turbo2(tbl_a.phys_pages[0u64])?

// Online-softmax GQA seamlessly mixes HotF16 + ColdTurboQ2 pages (0 heap allocs!)
pool.decode_paged_gqa(tbl_a, q_vec, n_heads, mut att_out)?
```

---

## 6. Sparse MoE Execution & Heterogeneous CPU-GPU Static Planner

Plan placement for 30B–236B+ MoE models on consumer hardware (`KTransformers` / `KT-FT` co-compute pattern) and execute sparse layers touching **only** `shared + top_k` experts:

```blood
// Static heterogeneous placement for DeepSeek-236B-A21B on 24 GiB GPU + 128 GiB Host RAM
let spec = marrow_graph.ModelSpec.deepseek_moe_mla()
let plan = marrow_graph.plan_moe_heterogeneous(
    spec, 4.25f32, 16.0f32,
    24u64 * 1024u64 * 1024u64 * 1024u64,
    128u64 * 1024u64 * 1024u64 * 1024u64,
    1u64, 4096u64,
)

// Live sparse MoE layer: F16 always-active shared expert + MXFP4 sparse routed experts
let moe_cfg = marrow_nn.MoeConfig {
    d_model: 256u64, d_ff_expert: 512u64, n_routed_experts: 16u64, top_k: 2u64,
    n_shared_experts: 1u64, d_ff_shared: 512u64, use_sigmoid_router: true,
}
let moe = marrow_nn.MoeLayer.random(moe_cfg, .F16, .Mxfp4, 99u64)?
let moe_sc = marrow_nn.MoeScratch.new(moe_cfg)
let stats = moe.par_forward_token(x, mut moe_sc, mut out)? // skips >70% of weight bytes!
```

---

## 7. Multi-Token Prediction (MTP) Speculative Decoding

Draft `K` future tokens with lightweight DeepSeek-V3-style `MtpHead` projections and verify `[cur_tok, draft_0 .. draft_{K-1}]` in ONE batched forward pass (`par_forward_batch_logits`) with automatic KV rollback and **exact bit-for-bit greedy parity**:

```blood
let mtp = marrow_nn.MtpModule.random(3u64, model.cfg.d_model, model.cfg.rms_eps, .Mxfp4, 77u64)?
let (tokens, stats) = model.par_generate_mtp(
    mtp, mut state, mut sampler, scfg, prompt, 128u64, eos_tok, mut rng,
)?
```

Run the live end-to-end benchmark of every feature above on your own hardware:

```sh
./target/marrow bench-v3
./target/marrow bench-llm --size 15m --quant all --kv-q8
```
