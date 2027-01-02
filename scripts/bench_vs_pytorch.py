#!/usr/bin/env python3
"""
Apples-to-apples LLM inference benchmark comparing PyTorch against Marrow (`marrow bench-llm`).

Implements the identical Llama-style decoder architecture (RMSNorm, interleaved RoPE,
pre-allocated KV-cache, SwiGLU MLP, tied embeddings) for the exact same presets
(`15m`, `42m`, `110m`) under `torch.inference_mode()`.

Usage:
    python3 scripts/bench_vs_pytorch.py --size 15m --tokens 64 --prompt-len 32 --threads 4
    python3 scripts/bench_vs_pytorch.py --size 110m --dtype fp32 --marrow-bin ./target/marrow
"""

import argparse
import math
import os
import resource
import subprocess
import sys
import time

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:
    print("PyTorch is not installed in this Python environment.")
    print("Install it with: pip install torch")
    sys.exit(1)


PRESETS = {
    "15m": dict(vocab_size=32000, max_seq=256, n_layers=6, n_heads=6, n_kv_heads=6, d_model=288, d_ff=768),
    "42m": dict(vocab_size=32000, max_seq=512, n_layers=8, n_heads=8, n_kv_heads=8, d_model=512, d_ff=1408),
    "110m": dict(vocab_size=32000, max_seq=1024, n_layers=12, n_heads=12, n_kv_heads=12, d_model=768, d_ff=2048),
    "1.1b": dict(vocab_size=32000, max_seq=2048, n_layers=22, n_heads=32, n_kv_heads=4, d_model=2048, d_ff=5632),
    "1.5b": dict(vocab_size=151936, max_seq=2048, n_layers=28, n_heads=12, n_kv_heads=2, d_model=1536, d_ff=8960),
}


def peak_rss_mib() -> float:
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # Linux reports KiB; macOS reports bytes.
    if sys.platform == "darwin":
        return ru / (1024.0 * 1024.0)
    return ru / 1024.0


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.float().pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).type_as(x) * self.weight


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # Interleaved Llama RoPE matching Marrow's `RopeCache` (neox=False)
    x_even = x[..., 0::2]
    x_odd = x[..., 1::2]
    out_even = x_even * cos - x_odd * sin
    out_odd = x_even * sin + x_odd * cos
    return torch.stack((out_even, out_odd), dim=-1).flatten(-2)


class LlamaBlock(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        d = cfg["d_model"]
        h = cfg["n_heads"]
        kv_h = cfg["n_kv_heads"]
        hd = d // h
        self.n_heads = h
        self.n_kv_heads = kv_h
        self.head_dim = hd

        self.norm1 = RMSNorm(d)
        self.wq = nn.Linear(d, h * hd, bias=False)
        self.wk = nn.Linear(d, kv_h * hd, bias=False)
        self.wv = nn.Linear(d, kv_h * hd, bias=False)
        self.wo = nn.Linear(h * hd, d, bias=False)

        self.norm2 = RMSNorm(d)
        self.w_gate = nn.Linear(d, cfg["d_ff"], bias=False)
        self.w_up = nn.Linear(d, cfg["d_ff"], bias=False)
        self.w_down = nn.Linear(cfg["d_ff"], d, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        pos: int,
        cos: torch.Tensor,
        sin: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
    ) -> torch.Tensor:
        bsz, seqlen, d = x.shape
        h_in = self.norm1(x)
        q = self.wq(h_in).view(bsz, seqlen, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.wk(h_in).view(bsz, seqlen, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.wv(h_in).view(bsz, seqlen, self.n_kv_heads, self.head_dim).transpose(1, 2)

        c = cos[pos : pos + seqlen].unsqueeze(0).unsqueeze(0)
        s = sin[pos : pos + seqlen].unsqueeze(0).unsqueeze(0)
        q = apply_rope(q, c, s)
        k = apply_rope(k, c, s)

        k_cache[:, :, pos : pos + seqlen, :] = k
        v_cache[:, :, pos : pos + seqlen, :] = v

        k_full = k_cache[:, :, : pos + seqlen, :]
        v_full = v_cache[:, :, : pos + seqlen, :]
        if self.n_kv_heads != self.n_heads:
            rep = self.n_heads // self.n_kv_heads
            k_full = k_full.repeat_interleave(rep, dim=1)
            v_full = v_full.repeat_interleave(rep, dim=1)

        attn = F.scaled_dot_product_attention(q, k_full, v_full, is_causal=(seqlen > 1))
        attn = attn.transpose(1, 2).contiguous().view(bsz, seqlen, d)
        x = x + self.wo(attn)

        h2 = self.norm2(x)
        x = x + self.w_down(F.silu(self.w_gate(h2)) * self.w_up(h2))
        return x


class LlamaModel(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["d_model"])
        self.blocks = nn.ModuleList([LlamaBlock(cfg) for _ in range(cfg["n_layers"])])
        self.final_norm = RMSNorm(cfg["d_model"])

        hd = cfg["d_model"] // cfg["n_heads"]
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, hd, 2, dtype=torch.float32) / hd))
        positions = torch.arange(cfg["max_seq"], dtype=torch.float32)
        angles = torch.outer(positions, inv_freq)
        self.register_buffer("cos", angles.cos(), persistent=False)
        self.register_buffer("sin", angles.sin(), persistent=False)

    def forward(self, ids: torch.Tensor, pos: int, k_caches: list, v_caches: list) -> torch.Tensor:
        x = self.tok_emb(ids)
        for i, blk in enumerate(self.blocks):
            x = blk(x, pos, self.cos, self.sin, k_caches[i], v_caches[i])
        x = self.final_norm(x[:, -1:, :])
        return F.linear(x, self.tok_emb.weight)


def sync_device(device: str) -> None:
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark PyTorch vs Marrow on identical Llama KV-cache inference.")
    ap.add_argument("--size", choices=list(PRESETS.keys()), default="15m")
    ap.add_argument("--dtype", choices=["fp32", "fp16", "bf16"], default="fp32")
    ap.add_argument("--device", choices=["cpu", "cuda", "mps"], default="cpu")
    ap.add_argument("--threads", type=int, default=os.cpu_count() or 4)
    ap.add_argument("--prompt-len", type=int, default=32)
    ap.add_argument("--tokens", type=int, default=64)
    ap.add_argument("--compile", action="store_true", help="Enable torch.compile")
    ap.add_argument("--marrow-bin", type=str, default="", help="Optional path to marrow binary to run side-by-side")
    args = ap.parse_args()

    if args.device == "cpu":
        torch.set_num_threads(args.threads)

    dtype_map = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}
    dtype = dtype_map[args.dtype]
    cfg = PRESETS[args.size]
    hd = cfg["d_model"] // cfg["n_heads"]

    torch.manual_seed(1337)
    model = LlamaModel(cfg).to(device=args.device, dtype=dtype).eval()
    if args.compile:
        model = torch.compile(model)

    k_caches = [
        torch.zeros((1, cfg["n_kv_heads"], cfg["max_seq"], hd), device=args.device, dtype=dtype)
        for _ in range(cfg["n_layers"])
    ]
    v_caches = [
        torch.zeros((1, cfg["n_kv_heads"], cfg["max_seq"], hd), device=args.device, dtype=dtype)
        for _ in range(cfg["n_layers"])
    ]

    prompt = torch.tensor(
        [[(i * 31 + 7) % cfg["vocab_size"] for i in range(args.prompt_len)]],
        dtype=torch.long,
        device=args.device,
    )

    with torch.inference_mode():
        # Warmup
        logits = model(prompt, 0, k_caches, v_caches)
        tok = logits[:, -1, :].argmax(dim=-1, keepdim=True)
        _ = model(tok, args.prompt_len, k_caches, v_caches)
        sync_device(args.device)

        # Prefill benchmark
        t0 = time.perf_counter()
        logits = model(prompt, 0, k_caches, v_caches)
        sync_device(args.device)
        t_pf = time.perf_counter() - t0

        # Decode benchmark
        tok = logits[:, -1, :].argmax(dim=-1, keepdim=True)
        t1 = time.perf_counter()
        for step in range(args.tokens):
            logits = model(tok, args.prompt_len + step, k_caches, v_caches)
            tok = logits[:, -1, :].argmax(dim=-1, keepdim=True)
        sync_device(args.device)
        t_dec = time.perf_counter() - t1

    pf_tps = args.prompt_len / t_pf
    dec_tps = args.tokens / t_dec
    ms_tok = (t_dec / args.tokens) * 1000.0
    print("=======================================================================")
    print(f"  PYTORCH {torch.__version__} LLM BENCHMARK ({args.device}, {args.dtype}, threads={args.threads})")
    print("=======================================================================")
    print(f"  Model Preset : Llama-{args.size} ({cfg['n_layers']}L, D={cfg['d_model']}, FF={cfg['d_ff']}, V={cfg['vocab_size']})")
    print(f"  Prefill ({args.prompt_len} tok): {pf_tps:.2f} tok/s ({t_pf * 1000.0:.2f} ms TTFT)")
    print(f"  Decode  ({args.tokens} tok): {dec_tps:.2f} tok/s ({ms_tok:.2f} ms/tok)")
    print(f"  Peak RSS     : {peak_rss_mib():.2f} MiB")

    if args.marrow_bin:
        print("")
        subprocess.run(
            [
                args.marrow_bin,
                "bench-llm",
                "--size",
                args.size,
                "--quant",
                "all",
                "--prompt-len",
                str(args.prompt_len),
                "--tokens",
                str(args.tokens),
            ],
            check=True,
        )


if __name__ == "__main__":
    main()
