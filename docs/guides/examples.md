# Working Examples Guide

All 5 examples live in [`examples/`](../../examples/) and are continuously verified by `blood test` (`examples/examples_tests.blood`). They are modeled directly on canonical [`pytorch/examples`](https://github.com/pytorch/examples) workloads.

## 01 — Handwritten Digit Recognition (MNIST CNN)
- **File:** [`examples/mnist_digits.blood`](../../examples/mnist_digits.blood)
- **Run:** `blood run --release marrow_examples.mnist.main`
- **Architecture:** `Conv2d(1 -> 8, 3×3, pad=1) -> ReLU -> MaxPool2d(2×2) -> Linear(128 -> 32) -> GELU -> Linear(32 -> 10)` + Fused Softmax-CE.
- **Extras:** Includes full Yann LeCun MNIST binary `IDX3` image & `IDX1` label parsers (`parse_idx3_images`, `parse_idx1_labels`) plus a built-in zero-download 10-class (`0–9`) handwritten digit generator with random translation, slant, and noise, and ASCII visualization.
- **Result:** **99.0% held-out accuracy** in **281 ms** on Apple M3 Metal GPU (`15.84 MiB` Peak RSS).

## 02 — Polynomial & Nonlinear Curve Regression
- **File:** [`examples/regression.blood`](../../examples/regression.blood)
- **Run:** `blood run --release marrow_examples.regression.main`
- **Task:** Recovers the exact hidden cubic $y = 0.5x^3 - 1.2x^2 + 0.8x + 0.3$ (`MSE = 3.07e-13`) and fits $y = \sin(2x) + 0.3\cos(4x)$ using a 3-layer GELU MLP (**$R^2 = 0.9953$**).

## 03 — Variational Autoencoder (VAE)
- **File:** [`examples/vae.blood`](../../examples/vae.blood)
- **Run:** `blood run --release marrow_examples.vae.main`
- **Architecture:** Kingma & Welling (2013) VAE with Encoder (`64 -> 32 -> (mu[4], logvar[4])`), reparameterization trick ($z = \mu + \sigma \odot \epsilon$), Decoder (`4 -> 32 -> 64 -> Sigmoid`), and exact analytical gradients for Binary Cross-Entropy + KL Divergence ELBO.
- **Result:** ELBO drops `56.39 -> 32.8`, and decodes novel handwritten digits sampled from `z ~ N(0, I)`.

## 04 — Word-Level Transformer Language Model
- **File:** [`examples/word_lm.blood`](../../examples/word_lm.blood)
- **Run:** `blood run --release marrow_examples.word_lm.main`
- **Architecture:** `WordTokenizer` + 2-layer `MarrowGPT` (Pre-RMSNorm, RoPE, Causal FlashAttention-2, SwiGLU) + post-training `Q8_0` quantization.
- **Result:** Perplexity drops **`61.72 -> 1.0`**, generates exact prose continuations, and compresses weights **90.2 KB -> 28.6 KB** (`3.15×` smaller).

## 05 — Sentiment Classifier + Q8_0 QLoRA Domain Adaptation
- **File:** [`examples/sentiment_lora.blood`](../../examples/sentiment_lora.blood)
- **Run:** `blood run --release marrow_examples.sentiment_lora.main`
- **Workflow:** Trains a neural sentiment classifier using **Lion** (**100% accuracy**, 50% less optimizer RAM), freezes & quantizes its hidden layer to `Q8_0`, and adapts to a new target distribution with a Rank-2 `LoraLinear` adapter (**12.1% trainable parameters**).
