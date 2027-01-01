# Quickstart

Once [installed](installation.md), you can train models immediately from the CLI or write your own models in Blood.

## 1. Run Built-In CLI Workflows

```sh
# Hardware & memory telemetry
./target/marrow info

# Full benchmark suite (SIMD, Metal MPS / CUDA Resident VRAM, Arena Planner, Quantization)
./target/marrow bench

# Train a 3-layer spiral MLP with Lion (50% less optimizer RAM than AdamW)
./target/marrow train-mlp --backend auto --optim lion --epochs 150

# Train MarrowGPT (Pre-RMSNorm + RoPE + FlashAttention-2 + SwiGLU), generate text,
# quantize to Q8_0, and save a verified .mrw binary checkpoint
./target/marrow train-gpt --backend accel --optim adamw --steps 250 --save model.mrw

# Fine-tune a Q8_0 frozen layer with Rank-4 QLoRA (10.6x less training memory)
./target/marrow demo-lora
```

## 2. Run the 5 Classic ML Examples

```sh
blood run --release marrow_examples.mnist.main          # 01: Handwritten Digit CNN (99.0% acc)
blood run --release marrow_examples.regression.main     # 02: Cubic & Sine Regression (R²=0.995)
blood run --release marrow_examples.vae.main            # 03: Variational Autoencoder (ELBO + sampling)
blood run --release marrow_examples.word_lm.main        # 04: Word-Level Transformer LM + Q8_0
blood run --release marrow_examples.sentiment_lora.main # 05: Sentiment Classifier + QLoRA
```

## 3. Build a Custom Model in Blood

Every model in Marrow depends only on Blood's `marrow_core.Compute` service effect. You write your model once and swap hardware at `main()` with a single `provide { ... }` block:

```blood
namespace my_model

pub fn train_xor() needs { marrow_core.Compute } fails { marrow_core.Error } {
    let rng = std.rand.seeded(42u64)
    let x: [f32; 8] = [-1.0f32, -1.0f32, -1.0f32, 1.0f32, 1.0f32, -1.0f32, 1.0f32, 1.0f32]
    let y: [u32; 4] = [0u32, 1u32, 1u32, 0u32]

    let mlp = marrow_nn.Mlp3.new(2u64, 16u64, 16u64, 2u64, 4u64, mut rng)
    let opt = marrow_nn.OptimConfig.lion(0.03f32, 0.01f32)

    for step in 1u64..100u64 {
        let _loss = mlp.train_step(x, y, 4u64, opt, opt.lr, step)?
    }
    let acc = mlp.eval_accuracy(x, y, 4u64)?
    assert acc >= 0.99f32
}

pub fn main() -> u8 {
    // Switch seamlessly between Pure SIMD, MetalGpu, CudaGpu, Accelerate, or AutoGpu:
    provide { marrow_gpu.Sys, marrow_gpu.AutoGpu } {
        let _ = try train_xor()
    }
    0u8
}
```

## 4. Save & Reload Checkpoints (`.mrw`)

Marrow checkpoints (`MRW1` format in `pkg/marrow_io`) store model hyperparameters, tokenizer vocabulary, and weights with a trailing **64-bit FNV-1a integrity checksum** that catches truncated or bit-flipped files on load:

```blood
let bytes_written = marrow_io.save_gpt("checkpoint.mrw", gpt, tok)?
let (loaded_gpt, loaded_tok) = marrow_io.load_gpt("checkpoint.mrw")?
```
