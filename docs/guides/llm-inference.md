# LLM Inference & GGUF Models

Marrow includes a complete, zero-allocation autoregressive LLM inference stack built across `marrow_core`, `marrow_quant`, `marrow_nn`, `marrow_io`, and `marrow_gpu`.

## Why Marrow Is Fast for LLM Inference

1. **Zero-Allocation Steady-State Decode (`0` heap allocs/token)**:
   - Pre-allocated head-major KV-cache (`[n_layers, n_kv_heads, max_seq, head_dim]`) in **FP32**, **F16** (`--kv-f16`, 2× smaller), or **symmetric INT8** (`--kv-q8`, **~4× smaller** than FP32).
   - Precomputed `RopeCache` (interleaved Llama & half-split NeoX layouts, arbitrary `rope_theta`).
   - Reusable `Q8ActScratch` / `Q4ActScratch` buffers with **shared activation quantization** during both decode AND batched prefill: `x_norm` is quantized **once** before `Q/K/V` and **once** before `Gate/Up`, avoiding 3 redundant quantizations per layer per token.
   - Reusable `Sampler` candidate buffer with greedy fast path and $O(V \log K)$ min-heap top-k selection.
2. **Multi-Core N-Blocked Quantized GEMV Kernels (`m == 1`)**:
   - Column-sharded `std.tasks.par_for_chunks_mut` across all CPU cores for `FP32`, `F16` (hardware cast intrinsics), `Q8_0` (`u8x32.usdot` -> AVX-512 VNNI / AVX2 / NEON), and `Q4_0` (4-row N-blocked nibble unpacking).
   - Multi-core head-parallel `par_decode_gqa_f32` / `par_decode_gqa_f16` / `par_decode_gqa_q8` online-softmax Grouped-Query Attention (GQA).
3. **Parallel Multi-Core Zero-Copy GGUF v2/v3 Loading (`mmap_ro_os`) & Pure BPE Tokenizers**:
   - Loads real HuggingFace `.gguf` files (TinyLlama-1.1B, Qwen2.5-1.5B, SmolLM2-1.7B, Llama 1/2/3, Mistral, Stories) across all CPU cores (`par_load_gguf_llm`) supporting `F32`, `F16`, `BF16`, `Q8_0`, `Q4_0`, `Q4_K`, and `Q6_K` tensors.
   - Pure `caps: []` `BpeTokenizer` supporting SentencePiece (`▁`, score merges, `<0xNN>` byte fallback), GPT-2 / Llama-3 / Qwen2 byte-level BPE (`merges`, `Ġ`/`Ċ` bijection), and exact special-token splitting (`<|im_start|>`, `<|im_end|>`, `<s>`, `</s>`).
4. **Native Metal & CUDA LLM Kernels with Zero-Copy Resident Weights**:
   - Dynamically growing GPU-resident float (`GpuBuffer`) and byte (`GpuByteBuffer`) tables (no 64-buffer limit) plus zero-copy resident weight `Q8_0` / `Q4_0` GEMV (`try_gpu_q8_gemv_resident` / `try_gpu_q4_gemv_resident`), fused SwiGLU, and decode-position RoPE shaders on Apple Metal and NVIDIA CUDA.

## System Diagnostics (`marrow doctor`)

Inspect CPU threads, SIMD/GPU backends, supported GGUF quantization formats, and baseline RSS:

```bash
./target/marrow doctor
./target/marrow doctor --json
```

## Running Real 1B–2B Open-Weight `.gguf` Models

Build an optimized native binary:

```bash
BLOOD_CPU=native blood build marrow.main -o target/marrow --opt 3
```

Run **TinyLlama-1.1B-Chat-v1.0** (`Q4_0` + `Q6_K`, 609 MiB, 23.38 MiB Q8 KV-cache):

```bash
curl -LO https://huggingface.co/TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF/resolve/main/tinyllama-1.1b-chat-v1.0.Q4_0.gguf
./target/marrow run \
  --model tinyllama-1.1b-chat-v1.0.Q4_0.gguf \
  --prompt "<|user|>\nExplain why compiled languages are fast for LLMs.</s>\n<|assistant|>\n" \
  --max-tokens 128 --kv-q8 --ctx 2048
```

Run **Qwen2.5-1.5B-Instruct** (`Q4_0` + `Q6_K`, 1.54B params, 152K vocab):

```bash
curl -LO https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/qwen2.5-1.5b-instruct-q4_0.gguf
./target/marrow run \
  --model qwen2.5-1.5b-instruct-q4_0.gguf \
  --prompt "<|im_start|>user\nWhat is 2 + 2?<|im_end|>\n<|im_start|>assistant\n" \
  --max-tokens 64 --kv-q8 --ctx 2048
```

## Benchmarking Against PyTorch

Run Marrow's built-in multi-precision LLM benchmark (`15m`, `42m`, `110m`, `1.1b`, or `1.5b`):

```bash
./target/marrow bench-llm --size 15m --quant q4 --prompt-len 32 --tokens 64 --kv-q8
./target/marrow bench-llm --size 42m --quant q4 --prompt-len 32 --tokens 64 --kv-q8
./target/marrow bench-llm --size 110m --quant q4 --prompt-len 32 --tokens 64 --kv-q8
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
