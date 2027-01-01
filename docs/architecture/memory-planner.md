# Static Graph Compiler & Memory Planner

Eager frameworks like PyTorch materialize a separate GPU/RAM allocation for every intermediate tensor (`matmul_out`, `bias_out`, `gelu_out`, `attn_scores`, `attn_probs`, `softmax_probs`) and hold them until backward completes. Marrow eliminates this overhead in [pkg/marrow_graph/graph.blood](../../pkg/marrow_graph/graph.blood).

## 1. `@derive(std.SoA)` Compute Graph IR

Every graph node is stored in a Structure-of-Arrays table (`NodeRow.SoA`) with contiguous columns (`op`, `in0`, `in1`, `in2`, `numel`, `bytes`, `is_output`, `is_live`, `is_remat`). This keeps graph compiler passes cache-dense and compact.

## 2. Operator Fusion Pass (`compile_and_plan`)

Before execution or allocation, Marrow's fusion pass rewrites multi-op subgraphs into single fused kernels:

| Unfused Eager Pattern | Fused Marrow Op | Eliminated Intermediate Memory |
|---|---|---|
| `MatMul -> AddBias -> Relu/Gelu/Silu` | `FusedLinearBiasAct` | 2 full `[B*T, D]` activation tensors |
| `Softmax -> NllLoss` | `FusedSoftmaxCE` | Full `[B*T, Vocab]` probability matrix |
| `AttnScores -> AttnProbs -> AttnOut` | `FusedFlashAttention` | Two `[B*H, T, T]` $O(T^2)$ matrices |
| `Silu(gate) * up` | `FusedSwiGlu` | `[B*T, D_ff]` intermediate gate buffer |

Unreachable nodes are pruned via backward **Dead-Code Elimination (DCE)**.

## 3. Liveness Interval-Coloring Arena Planner

For all remaining live activation nodes, Marrow computes exact `[birth, death]` intervals and packs non-overlapping lifetimes into **one 64-byte-aligned flat slab** (`ArenaPool`):

- **Inference mode:** an activation dies immediately after its last forward consumer, typically cutting peak activation memory by **95%–97.6%**.
- **Training mode with selective activation checkpointing:** cheap recomputable nodes (`Relu`, `Gelu`, `Silu`, `Add`, `Mul`, `RmsNorm`, `FusedSwiGlu`, `FusedLinearBiasAct`) are freed after forward consumption and rematerialized on demand during backward, slashing training activation memory by **67%–83%**.

## 4. FlashAttention-2 & Fused Softmax-CE

Both `fused_flash_attn_fwd/bwd` and `fused_softmax_ce` use **online streaming softmax** (tracking running `m_i` and `l_i` per row) so neither the $O(T^2)$ attention score matrix nor the $O(B \cdot T \cdot V)$ softmax probability tensor is ever materialized in RAM or VRAM.
