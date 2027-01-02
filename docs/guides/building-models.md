# Building & Training Models in Marrow (PyTorch-to-Marrow Guide)

If you know PyTorch, you already understand Marrow. The biggest difference is **how Marrow eliminates memory bloat and runtime overhead**:
- Instead of allocating temporary tensors on every eager op, you **pre-allocate scratch buffers once** on your model struct -> **0 heap allocations per training/inference step**.
- Instead of `.to("cuda")` / `.to("mps")` scattered across your model code, your model declares `needs { marrow_core.Compute }` and stays **100% hardware-agnostic and `caps: []`** (zero OS/FFI access). You pick **Metal GPU**, **NVIDIA CUDA**, **Apple Accelerate AMX**, or **Pure-Blood SIMD** once at `main()` via `provide { ... }`.
- Instead of storing 8 bytes/param of AdamW state + $O(N_{\text{layers}})$ gradients, Marrow gives you **SCALE (-99.4% optim RAM)**, **APOLLO-Mini (-98.9% optim RAM)**, **Lion (-50%)**, and **$O(1)$ layer-wise in-place backprop (`train_step_inplace`)**.

---

## 1. PyTorch → Marrow Cheat Sheet

| PyTorch | Marrow (`Blood 0.0.30`) | Notes |
|---|---|---|
| `torch.zeros((m, n))` | `marrow_core.Tensor.zeros(marrow_core.Shape.d2(m, n))` | Contiguous flat `Vec<f32>`, inline 4D `Shape` |
| `torch.randn((m, n))` | `marrow_core.Tensor.randn(Shape.d2(m, n), 0.0f32, 1.0f32, mut rng)` | Deterministic SplitMix PRNG |
| `nn.init.kaiming_normal_` | `marrow_core.Tensor.kaiming_normal(shape, fan_in, mut rng)` | Built into `marrow_core.Tensor` |
| `nn.Parameter(t)` | `marrow_nn.Param.from_tensor(move t)` | Lazy optimizer buffers (`m`/`v` stay `0 B` until used) |
| `nn.Linear(in_f, out_f)` | `marrow_nn.Linear.new(in_f, out_f, true, mut rng)` | Fused `Linear + Bias + Act` in one pass |
| `nn.RMSNorm(d)` | `marrow_nn.RmsNorm.new(d, 1.0e-5f32)` | Fused `Compute.fused_rmsnorm_fwd/bwd` |
| `nn.Embedding(v, d)` | `marrow_nn.Embedding.new(v, d, mut rng)` | Zero-alloc row lookup & grad scatter |
| `nn.Conv2d(...)` / `nn.MaxPool2d` | `marrow_nn.Conv2d.new(...)` / `marrow_nn.MaxPool2d` | `im2col` + GEMM (auto GPU/AMX/SIMD) |
| `F.cross_entropy(logits, y)` | `marrow_core.Compute.fused_softmax_ce(...)` | Fused online softmax+CE (no `[T, V]` probs buffer!) |
| `F.scaled_dot_product_attention` | `marrow_core.Compute.fused_flash_attn_fwd/bwd(...)` | Causal FlashAttention-2 ($O(T)$ memory) |
| `torch.optim.AdamW` | `marrow_nn.OptimConfig.adamw(lr, wd)` | Fused decoupled AdamW |
| `Lion` optimizer | `marrow_nn.OptimConfig.lion(lr, wd)` | 50% less optimizer RAM (`Param.v` unallocated) |
| `APOLLO-Mini` (MLSys '25) | `marrow_nn.OptimConfig.apollo_mini(lr, wd)` | **-98.9% optimizer RAM** (rank-1 random proj) |
| `SCALE` (ICML '26) | `marrow_nn.OptimConfig.scale(lr, wd)` | **-99.4% optimizer RAM** (`0 B` on hidden layers) |
| `peft` / `bitsandbytes` QLoRA | `marrow_nn.LoraLinear.from_linear(base, rank, alpha, mut rng)` | Frozen `Q8_0` base + trainable rank-`r` adapters |
| `model.to("cuda")` / `"mps"` | `provide { marrow_gpu.AutoGpu } { ... }` | Swap Metal / CUDA / AMX / Pure SIMD at `main()` |
| `torch.save` / `safetensors` | `marrow_io.save_gpt`, `save_safetensors_llm`, `save_gguf_llm` | `.mrw`, `.mrwt`, GGUF v3, 128B-aligned Safetensors |

---

## 2. Creating Your Own Marrow Project

Create a Blood workspace that imports Marrow packages. Notice that your **model library stays strictly `caps: []`** (zero filesystem, network, or FFI access), and only your executable entry point opts into `marrow_gpu` and `std.sys.Stdio`:

```blood
// workspace.blood
Workspace {
    toolchain: "0.0.30"
    members: [
        "path/to/marrow/pkg/marrow_core",
        "path/to/marrow/pkg/marrow_quant",
        "path/to/marrow/pkg/marrow_graph",
        "path/to/marrow/pkg/marrow_nn",
        "path/to/marrow/pkg/marrow_io",
        "path/to/marrow/pkg/marrow_gpu",
        "my_app",
    ]
}
```

```blood
// my_app/package.blood
Package {
    name: "my_app"
    src: "."
    entry: "my_app.main"
    caps: [.Fs, .Stdio, .Scheduler]
    deps: [
        Dep { name: "marrow_core" },
        Dep { name: "marrow_quant" },
        Dep { name: "marrow_graph" },
        Dep { name: "marrow_nn" },
        Dep { name: "marrow_io", caps: [.Fs] },
        Dep { name: "marrow_gpu", allow_ffi: true },
    ]
}
```

Build and run with LLVM `-O3` native optimization:

```sh
blood check
blood build my_app.main --opt 3 -o target/my_app
./target/my_app
```

---

## 3. Tutorial 1 — Build a Custom Neural Network From Scratch

Just like subclassing `torch.nn.Module`, define a `struct` holding your layers and pre-allocated activation/gradient scratch buffers. Here is a complete, zero-allocation **2-layer Residual Classifier with Pre-RMSNorm and SiLU** (`Linear -> RmsNorm -> SiLU -> Linear -> Fused Softmax-CE`):

```blood
namespace my_app

pub struct CustomClassifier {
    pub in_dim: u64
    pub hidden: u64
    pub num_classes: u64
    pub max_batch: u64
    // Trainable layers
    pub fc1: marrow_nn.Linear
    pub norm: marrow_nn.RmsNorm
    pub fc2: marrow_nn.Linear
    // Pre-allocated scratch buffers (reused every step -> 0 heap allocs!)
    pub h1_pre: Vec<f32>
    pub h1_norm: Vec<f32>
    pub rstd: Vec<f32>
    pub h1_act: Vec<f32>
    pub logits: Vec<f32>
    pub dlogits: Vec<f32>
    pub dh1_act: Vec<f32>
    pub dh1_norm: Vec<f32>
    pub dh1_pre: Vec<f32>
    pub dx_dummy: Vec<f32>
}

pub fn CustomClassifier.new(
    in_dim: u64,
    hidden: u64,
    num_classes: u64,
    max_batch: u64,
    mut rng: std.rand.Rng,
) -> CustomClassifier {
    CustomClassifier {
        in_dim: in_dim,
        hidden: hidden,
        num_classes: num_classes,
        max_batch: max_batch,
        fc1: marrow_nn.Linear.new(in_dim, hidden, true, mut rng),
        norm: marrow_nn.RmsNorm.new(hidden, 1.0e-5f32),
        fc2: marrow_nn.Linear.new(hidden, num_classes, true, mut rng),
        h1_pre: Vec.filled<f32>(max_batch * hidden, 0.0f32),
        h1_norm: Vec.filled<f32>(max_batch * hidden, 0.0f32),
        rstd: Vec.filled<f32>(max_batch, 0.0f32),
        h1_act: Vec.filled<f32>(max_batch * hidden, 0.0f32),
        logits: Vec.filled<f32>(max_batch * num_classes, 0.0f32),
        dlogits: Vec.filled<f32>(max_batch * num_classes, 0.0f32),
        dh1_act: Vec.filled<f32>(max_batch * hidden, 0.0f32),
        dh1_norm: Vec.filled<f32>(max_batch * hidden, 0.0f32),
        dh1_pre: Vec.filled<f32>(max_batch * hidden, 0.0f32),
        dx_dummy: Vec.filled<f32>(max_batch * in_dim, 0.0f32),
    }
}

pub fn CustomClassifier.train_step(
    mut m: CustomClassifier,
    x: [f32],
    targets: [u32],
    batch: u64,
    opt: marrow_nn.OptimConfig,
    lr: f32,
    step_num: u64,
) -> f32 needs { marrow_core.Compute } fails { marrow_core.Error } {
    let bh = batch * m.hidden

    // 1. Forward pass (runs on Metal / CUDA / AMX / SIMD automatically!)
    m.fc1.forward(x, batch, .None, mut m.h1_pre)?
    m.norm.forward(m.h1_pre, batch, mut m.h1_norm, mut m.rstd)?
    for i in 0u64..bh {
        m.h1_act[i] = marrow_core.eval_activation(.Silu, m.h1_norm[i])
    }
    m.fc2.forward(m.h1_act, batch, .None, mut m.logits)?

    // 2. Fused Softmax + Cross-Entropy loss + dlogits (zero [B, C] probs buffer!)
    let loss = marrow_core.Compute.fused_softmax_ce(
        batch, m.num_classes, m.logits, targets, mut m.dlogits, true,
    )?

    // 3. Zero gradients & backpropagate in reverse order
    m.fc1.zero_grad()
    m.norm.zero_grad()
    m.fc2.zero_grad()
    for i in 0u64..bh { m.dh1_act[i] = 0.0f32; m.dh1_pre[i] = 0.0f32 }

    // Output layer backward -> accumulates dW, db, and dh1_act
    m.fc2.backward(m.h1_act, m.dlogits, batch, mut m.dh1_act, true)?

    // SiLU derivative: d/dx silu(x) = sig(x) * (1 + x * (1 - sig(x)))
    for i in 0u64..bh {
        let z = m.h1_norm[i]
        let sig = 1.0f32 / (1.0f32 + std.f32.exp(std.f32.clamp(-z, -80.0f32, 80.0f32)))
        let dsilu = sig * (1.0f32 + z * (1.0f32 - sig))
        m.dh1_norm[i] = m.dh1_act[i] * dsilu
    }

    // RMSNorm + input layer backward
    m.norm.backward(m.h1_pre, m.rstd, m.dh1_norm, batch, mut m.dh1_pre)?
    m.fc1.backward(x, m.dh1_pre, batch, mut m.dx_dummy, false)?

    // 4. Optimizer step (use `step_as_output` on the last layer for SCALE!)
    m.fc1.step(opt, lr, step_num)?
    m.norm.step(opt, lr, step_num)?
    m.fc2.step_as_output(opt, lr, step_num)?
    loss
}
```

### Choosing Your Optimizer

```blood
// Standard AdamW (2 state buffers: m, v)
let opt = marrow_nn.OptimConfig.adamw(0.01f32, 0.01f32)

// Lion (1 state buffer: -50% optimizer RAM)
let opt = marrow_nn.OptimConfig.lion(0.005f32, 0.02f32)

// APOLLO-Mini (MLSys '25 rank-1 random projection: -98.9% optimizer RAM!)
let opt = marrow_nn.OptimConfig.apollo_mini(0.01f32, 0.01f32)

// SCALE (ICML '26 column-normalized last-layer momentum: -99.4% optimizer RAM, 0 B on hidden layers!)
let opt = marrow_nn.OptimConfig.scale(0.01f32, 0.01f32)
```

Use `marrow_nn.cosine_lr(step, warmup, total_steps, max_lr, min_lr)` for standard cosine decay with linear warmup.

---

## 4. Tutorial 2 — Train a Custom Transformer (`MarrowGPT`) with $O(1)$ In-Place Backprop

`MarrowGPT` gives you a complete modern LLaMA-style decoder-only Transformer (Pre-RMSNorm + RoPE + Causal FlashAttention-2 + SwiGLU + full reverse-mode backprop).

In `v0.0.3`, pair `OptimConfig.scale` or `OptimConfig.apollo_mini` with **`train_step_inplace`** — which updates each Transformer layer immediately as gradients flow backward from layer $L-1 \to 0$ and frees that layer's gradient buffers right away (**$O(1)$ peak gradient memory instead of $O(N_{\text{layers}})$**):

```blood
pub fn train_my_lm(corpus: str) needs { marrow_core.Compute, std.sys.Fs } fails { marrow_core.Error } {
    let tok = marrow_nn.CharTokenizer.from_text(corpus)
    let ids = tok.encode(corpus)

    let cfg = marrow_nn.GptConfig {
        vocab_size: tok.vocab_size(),
        max_seq: 64u64,
        n_layers: 4u64,
        n_heads: 4u64,
        d_model: 128u64,
        d_ff: 256u64,
    }
    let gpt = marrow_nn.MarrowGPT.new(cfg, 42u64)
    let opt = marrow_nn.OptimConfig.scale(0.01f32, 0.01f32) // or .apollo_mini(...) / .lion(...)
    let rng = std.rand.seeded(1337u64)

    for step in 1u64..251u64 {
        let off = rng.below(ids.len() - 65u64)
        let inp = ids.slice(off, off + 64u64)
        let tgt = ids.slice(off + 1u64, off + 65u64)
        let lr = marrow_nn.cosine_lr(step - 1u64, 15u64, 250u64, opt.lr, opt.lr * 0.1f32)

        // O(1) layer-wise in-place backward: frees each layer's grad immediately after stepping!
        let (loss, peak_grad_bytes) = gpt.train_step_inplace(inp, tgt, opt, lr, step)?
    }

    // Generate text directly from the trained Transformer
    let prompt = tok.encode("To be, or not ")
    let gen = gpt.generate(prompt, 64u64, 0.0f32, mut rng)?
    let text = tok.decode(gen)

    // Convert directly into Marrow's zero-alloc KV-cache LLM engine in MXFP4, Q4_0, Q8_0, or BitNet b1.58!
    let llm_mxfp4 = marrow_nn.LlmModel.from_gpt(gpt, .Mxfp4)?
    let _ = marrow_io.save_safetensors_llm("my_lm.safetensors", llm_mxfp4, marrow_io.SAFETENSORS_ALIGN_128)
}
```

Or try it immediately from the CLI:

```sh
./target/marrow train-gpt --backend accel --optim scale --inplace --steps 200 --save model.mrw
./target/marrow train-gpt --backend metal --optim apollo-mini --inplace --steps 200
```

---

## 5. Tutorial 3 — Vision CNNs, QLoRA Fine-Tuning & Tabular Models

### Vision CNN (`Conv2d` + `MaxPool2d`)
`marrow_nn.Conv2d` lowers spatial patches via `im2col_nchw` into dense GEMMs that automatically run on Metal, CUDA, Accelerate AMX, or Pure SIMD. See the full runnable MNIST CNN (99.0% held-out accuracy) in [examples/mnist_digits.blood](../../examples/mnist_digits.blood).

### QLoRA Low-Memory Fine-Tuning (`LoraLinear`)
Freeze any trained `Linear` layer into **Q8_0 (3.56× smaller)** and attach tiny trainable low-rank adapters `A [rank, in]` and `B [out, rank]` (10.6× less fine-tuning memory):

```blood
let lora = marrow_nn.LoraLinear.from_linear(base_linear, 8u64, 16.0f32, mut rng)?
let scratch = marrow_nn.LoraScratch.new(batch, in_dim, out_dim, 8u64)

lora.forward_with_scratch(x, batch, mut scratch, mut out)?
lora.zero_grad()
lora.backward_with_scratch(x, dout, batch, mut scratch, mut dx, true)?
lora.step(marrow_nn.OptimConfig.lion(0.01f32, 0.0f32), 0.01f32, step)?
```

See the full Sentiment QLoRA example in [examples/sentiment_lora.blood](../../examples/sentiment_lora.blood).

### Tabular & Set-Attention Quantile Regression (`TabM`, `ModSet`, `CQR-r`)
For structured/tabular data with calibrated prediction intervals (`P20 / P50 / P80`), Marrow includes `PLE-T` numeric encoding, `TabMQuantileNet`, bidirectional `ModSetQuantileNet` (with FiLM conditioning, EMA, and batched Leave-One-Out attribution), Conformalized Quantile Regression (`CqrCalibrator`), and compact `.mrwt` checkpoints:

```sh
./target/marrow train-modset --data dataset.jsonl --optim lion --epochs 40 --save-q8 model_q8.mrwt
```

---

## 6. Switching Hardware Backends (Zero Model Changes)

Your training/inference functions only declare `needs { marrow_core.Compute }`. Swap devices at the root of `main()`:

```blood
pub fn main() -> u8 {
    provide { std.sys.Host, marrow_gpu.Sys } {
        // Automatic best accelerator: CUDA (Linux/Win) -> Metal (macOS) -> AMX -> Pure SIMD
        provide { marrow_gpu.AutoGpu } {
            let _ = try run_training()
        }

        // Or pin a specific backend explicitly:
        // provide { marrow_gpu.MetalGpu } { ... }
        // provide { marrow_gpu.CudaGpu } { ... }
        // provide { marrow_gpu.Accelerate } { ... }
        // provide { std.tasks.PoolTasks, marrow_core.ParallelPure } { ... }
        // provide { marrow_core.Pure } { ... } // deterministic single-core SIMD, caps: []
    }
    0u8
}
```

---

## 7. Exporting, Quantizing & Serving Your Model

| Format | Save / Load API | Best For |
|---|---|---|
| **`.mrw`** (`MRW1`) | `marrow_io.save_gpt` / `load_gpt` | Fast native `MarrowGPT` training checkpoints with FNV-1a checksum |
| **`.mrwt`** (`MRWT`) | `marrow_io.save_modset_q8` / `load_modset` | Compact FP32 / hybrid Q8_0+F16 tabular & ModSet checkpoints |
| **`.safetensors`** | `marrow_io.save_safetensors_llm` / `par_load_safetensors_llm` | Interop with PyTorch / HuggingFace, zero-copy `mmap`, 64/128-byte aligned |
| **`.gguf`** (`v2`/`v3`) | `marrow_io.save_gguf_llm` / `par_load_gguf_llm` | Interop with `llama.cpp`, mixed-precision quantized LLM deployment |

Serve any `.gguf` model over an OpenAI-compatible HTTP/1.1 + SSE endpoint with automatic prefix KV-cache reuse:

```sh
./target/marrow serve --model model.gguf --port 8080 --kv-q8 --spec
```

Next up: read the [Frontier Open-Weight LLM Guide (v0.0.3)](frontier-llm-v003.md) to use **MXFP4**, **SpinQuant Hadamard**, **BitNet b1.58**, **MLA Matrix Absorption**, **Paged 2-bit TurboQuant KV**, **Sparse MoE**, and **Multi-Token Prediction** directly in your models.
