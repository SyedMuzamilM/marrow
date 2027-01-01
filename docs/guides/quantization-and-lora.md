# Quantization & QLoRA Fine-Tuning

Marrow includes first-class weight quantization in [pkg/marrow_quant/quant.blood](../../pkg/marrow_quant/quant.blood) and QLoRA fine-tuning in [pkg/marrow_nn/layers.blood](../../pkg/marrow_nn/layers.blood) — both strictly `caps: []`.

## Weight Quantization Formats

| Format | Layout (per 32 elems) | Bytes / 1M Params | Compression | Typical SQNR | Direct Kernel |
|---|---|---:|---:|---:|---|
| `F32` | 32 × `f32` | 4.00 MB | 1.00× | ∞ | `Compute.matmul` |
| `F16` | 32 × IEEE-754 `binary16` | 2.00 MB | **2.00×** | ~73.6 dB | `F16Tensor` |
| `Q8_0` | 1 × `f32` scale + 32 × `i8` | 1.12 MB | **3.56×** | ~45.4 dB | `q8_matmul_t` (`std.simd.i8x16.sdot`) |
| `Q4_0` | 1 × `f32` scale + 16 × packed nibbles | 0.62 MB | **6.40×** | ~20.3 dB | `q4_matmul_t` (register nibble unpack) |

Neither `q8_matmul_t` nor `q4_matmul_t` ever materializes a full FP32 weight matrix. `q8_matmul_t` quantizes activations on-the-fly per row and uses ARM64 NEON's hardware `SDOT` instruction (`std.simd.i8x16.sdot`).

## Post-Training Quantization (`QuantizedGPT`)

Convert any trained `MarrowGPT` to `Q8_0` for low-memory inference in one call:

```blood
let qgpt = marrow_nn.QuantizedGPT.from_gpt(gpt)?
let logits = qgpt.forward_last_logits(prompt_tokens)?
```

## QLoRA Low-Memory Fine-Tuning (`LoraLinear`)

`LoraLinear.from_linear(base, rank, alpha, mut rng)` freezes and quantizes `base.w` into `Q8_0` (zero gradient or optimizer memory for the base weight!) and attaches trainable low-rank adapters `A [rank, in]` and `B [out, rank]`:

- `forward`: computes `x @ W_q8^T + bias + (alpha / rank) * (x @ A^T) @ B^T`
- `backward`: updates **only** `A.grad` and `B.grad`
- On a `256×256` projection with `rank = 4`, trainable parameters drop to **3.11%** and total memory drops by **10.60×** compared to full FP32 AdamW.
