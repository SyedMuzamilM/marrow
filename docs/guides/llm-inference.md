# LLM Inference & GGUF Models

Marrow includes a complete, zero-allocation autoregressive LLM inference stack built across `marrow_core`, `marrow_quant`, `marrow_nn`, `marrow_io`, and `marrow_gpu`.

## Why Marrow Is Fast for LLM Inference

1. **Zero-Allocation Steady-State Decode (`0` heap allocs/token)**:
   - Pre-allocated head-major KV-cache (`[n_layers, n_kv_heads, max_seq, head_dim]`) in **FP32** or **F16** (2× memory reduction).
   - Precomputed `RopeCache` (interleaved Llama & half-split NeoX layouts, arbitrary `rope_theta`).
   - Reusable `Q8ActScratch` / `Q4ActScratch` buffers with **shared activation quantization**: `x_norm` is quantized **once** before `Q/K/V` and **once** before `Gate/Up`, avoiding 3 redundant quantizations per layer per token.
   - Reusable `Sampler` candidate buffer with greedy fast path and $O(V \log K)$ min-heap top-k selection.
2. **Multi-Core N-Blocked Quantized GEMV Kernels (`m == 1`)**:
   - Column-sharded `std.tasks.par_for_chunks_mut` across all CPU cores for `FP32`, `F16` (hardware cast intrinsics), `Q8_0` (`u8x32.usdot` -> AVX-512 VNNI / AVX2 / NEON), and `Q4_0` (4-row N-blocked nibble unpacking).
   - Multi-core head-parallel `par_decode_gqa_f32` / `par_decode_gqa_f16` online-softmax Grouped-Query Attention (GQA).
3. **Zero-Copy GGUF v2/v3 Loading (`mmap_ro_os`) & Pure BPE Tokenizers**:
   - Loads standard `.gguf` files (Llama 1/2/3, Mistral, TinyLlama, SmolLM, Qwen2, Stories) preserving native mixed-precision tensors (`F32`, `F16`, `Q8_0`, `Q4_0`) with automatic GGUF split-half <-> Marrow interleaved nibble conversion.
   - Pure `caps: []` `BpeTokenizer` supporting both SentencePiece (`▁`, score merges, `<0xNN>` byte fallback) and GPT-2 / Llama-3 / Qwen2 byte-level BPE (`merges`, `Ġ`/`Ċ` bijection).
4. **Native Metal & CUDA LLM Kernels**:
   - Dynamically growing GPU-resident buffer table (no 64-buffer limit) plus simdgroup/warp-reduced `Q8_0` GEMV, `Q4_0` GEMV, fused SwiGLU, and decode-position RoPE shaders on Apple Metal and NVIDIA CUDA.

## Running a `.gguf` Model

Build an optimized native binary:

```bash
BLOOD_CPU=native blood build marrow.main -o target/marrow --opt 3
```

Stream text generation directly from any GGUF v2/v3 model (`F32`, `F16`, `Q8_0`, or `Q4_0`):

```bash
./target/marrow run \
  --model path/to/model-q4_0.gguf \
  --prompt "Once upon a time" \
  --max-tokens 128 \
  --temp 0.8 \
  --top-k 40 \
  --top-p 0.9 \
  --min-p 0.05 \
  --rep-penalty 1.1 \
  --kv-f16
```

## Benchmarking Against PyTorch

Run Marrow's built-in multi-precision LLM benchmark (`15m`, `42m`, or `110m`):

```bash
./target/marrow bench-llm --size 15m --quant all --prompt-len 32 --tokens 64
./target/marrow bench-llm --size 42m --quant q4 --prompt-len 32 --tokens 64 --kv-f16
./target/marrow bench-llm --size 110m --quant q4 --prompt-len 32 --tokens 32 --kv-f16
```

Compare side-by-side against PyTorch on your own CPU, Apple Silicon MPS, or NVIDIA CUDA machine using the included harness:

```bash
python3 scripts/bench_vs_pytorch.py \
  --size 110m \
  --dtype fp32 \
  --device cpu \
  --threads 4 \
  --marrow-bin ./target/marrow
```
