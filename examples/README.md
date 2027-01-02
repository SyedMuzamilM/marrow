# Marrow Examples

Runnable, end-to-end tested machine learning & deep learning examples modeled on [`pytorch/examples`](https://github.com/pytorch/examples), built cleanly in Blood `0.0.30`.

| # | Example | Entrypoint | What it demonstrates |
|---|---|---|---|
| 01 | [mnist_digits.blood](mnist_digits.blood) | `marrow_examples.mnist.main` | Classic **Handwritten Digit Recognition (0–9)** with a 2D CNN (`Conv2d` via im2col + `MaxPool2d` + `Linear` + Fused Softmax-CE), official MNIST IDX3/IDX1 binary parser, ASCII digit predictions, **99.0% held-out accuracy** in ~280 ms on Apple Metal GPU |
| 02 | [regression.blood](regression.blood) | `marrow_examples.regression.main` | **Polynomial & Nonlinear Curve Regression** — recovers exact cubic coefficients (`0.5x³ - 1.2x² + 0.8x + 0.3`) and fits `sin(2x) + 0.3cos(4x)` with a GELU MLP (`R² > 0.99`) |
| 03 | [vae.blood](vae.blood) | `marrow_examples.vae.main` | **Variational Autoencoder (VAE, Kingma & Welling 2013)** — Encoder (`mu`, `logvar`), reparameterization trick, Decoder, exact BCE + KL ELBO loss & backprop, plus novel digit generation from `z ~ N(0, I)` |
| 04 | [word_lm.blood](word_lm.blood) | `marrow_examples.word_lm.main` | **Word-Level Transformer Language Model** — `WordTokenizer` + `MarrowGPT` (Pre-RMSNorm, RoPE, Causal FlashAttention-2, SwiGLU), perplexity tracking, word generation, and post-training Q8_0 quantization |
| 05 | [sentiment_lora.blood](sentiment_lora.blood) | `marrow_examples.sentiment_lora.main` | **Sentiment Classifier + Q8_0 QLoRA Fine-Tuning** — trains base classifier with Lion (50% less optimizer RAM), freezes & quantizes weights to Q8_0, and fine-tunes a Rank-2 QLoRA adapter with 12% trainable params |
| 06 | [llm_gguf.blood](llm_gguf.blood) | `marrow_examples.llm_gguf.main` | **Zero-Alloc 1B–2B GGUF LLM Inference** — loads real HuggingFace `.gguf` models (`TinyLlama-1.1B`, `Qwen2.5-1.5B`, `SmolLM2-1.7B`) via zero-copy `mmap_ro_os`, supporting `F32`/`F16`/`Q8_0`/`Q4_0`/`Q4_K`/`Q6_K`/`BF16`, SentencePiece & GPT-2 BPE, F16 KV-cache, and `0` steady-state decode heap allocations |

## Running & Testing

```sh
# Run all workspace unit + example end-to-end tests
blood test

# Run any example directly (auto-selects CUDA on NVIDIA, Metal on macOS, or Pure SIMD)
blood run --release marrow_examples.mnist.main
blood run --release marrow_examples.regression.main
blood run --release marrow_examples.vae.main
blood run --release marrow_examples.word_lm.main
blood run --release marrow_examples.sentiment_lora.main
blood run --release marrow_examples.llm_gguf.main
# Or stream a real 1.1B / 1.5B open-weight GGUF model:
./target/marrow run --model tinyllama-1.1b-chat-v1.0.Q4_0.gguf --prompt "Once upon a time" --kv-f16
```
