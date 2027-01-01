# Design notes: faster Gated DeltaNet inference for Qwen3.5-0.8B

IICPC Winter AI Hackathon 2026, GPU Optimisation track. Aviraj Arora.
Code: `solution.py` (the five kernels) and `fast_backbone.py` (whole model). One-page notes per kernel are in `docs/`.

All speed numbers are from a Modal A10G (24 GB). The scoring GPU is an L4, but Modal never had one free, so L4 speed is untested.

## Main idea
Almost every step here is limited by memory reads, not maths. So each kernel tries to read its data once, do all the work in registers, and write once.

## The five kernels (Triton)
| kernel | what I did | speedup (A10G, scored sizes) |
|---|---|---|
| gated_rmsnorm | norm, weight and silu gate in one pass | 10.8x / 2.7x |
| conv1d_decode | shift state, 4-tap conv and silu in one pass | 7.1x / 3.3x |
| conv1d_prefill | 32-token tiles, causal padding as a load mask | 23.6x / 23.3x |
| gdn_decode | load each state slice once, update and read out in registers | 4.6x / 5.2x |
| gdn_prefill | chunkwise: kernel 1 does each 32-token chunk in parallel, kernel 2 carries the state across chunks | 8.1x / 15.6x |

Block sizes are picked by timing a few options on the first call for each size. Only the choice is kept, never an output.

**Jan 1 update, faster inverse in gdn_prefill.** Each chunk needs the inverse of I + A, where A is strictly lower triangular. It used to be built row by row (32 dependent steps). Now it uses matrix products only: inside each 8 x 8 block A^8 = 0, so (I + A)^-1 = (I - A)(I + A^2)(I + A^4) exactly, and the 8 x 8 results are merged into 16 x 16, then 32 x 32, with X - X O X (O is the part of A between two blocks). gdn_prefill 64 x 512 went from 10.0 to 8.1 ms, and whole-model prefill got 2-4% faster.

## Whole model
- CUDA graph for decode: the 24-layer step is recorded once and replayed with one launch.
- Split-K decode attention (Flash-Decoding): long KV caches are read in parallel chunks, then merged.
- Fused small steps: residual add + norm, and silu(gate) x up.
- int8 decode weights: one scale per 64 weights, rebuilt to bf16 inside the kernel. Prefill keeps exact bf16.
- int8 output layer at batch 1 only (top 16 re-scored exactly); it was slower at batch 64.
- fp32 logits, which fixed most near-tie mismatches.
- bf16 recurrent state in decode with stochastic rounding, so rounding errors average out. Batch-64 decode went from 393 to 321 ms.

| scenario | baseline | ours | speedup |
|---|---|---|---|
| prefill 1 x 4096 | 449 ms | 112 ms | 4.00x |
| prefill 8 x 512 | 385 ms | 110 ms | 3.49x |
| prefill 8 x 4096 | 2999 ms | 857 ms | 3.50x |
| decode b1, ctx 4096 | 800 ms | 118 ms | 6.76x |
| decode b64, ctx 1024 | 1252 ms | 319 ms | 3.93x |

Agreement with the original model: 99.53% top-1 (limit 98%), all five kernels pass, using the organisers' evaluate.py (Jan 1).

## What didn't work
- A blocked 16 x 16 version of chunk prep: correct but about 20x slower.
- One-kernel gdn_prefill: slower on the A10G (12.7 vs 9.3 ms; with the new inverse 7.8 vs 7.6 ms), kept only as a timed option.
- Splitting the int8 decode matmuls across more programs, and running gdn_prefill in cache-sized groups (Jan 1): never faster on the A10G, removed.
- int8 groups of 128: agreement fell to 99.36%, so I used 64.
- Searching for better int8 scales: no accuracy gain.

## Risks
- Not tested on an L4.
- The hidden test set may give lower agreement than our 99.53%.
- Batch-64 decode is still the slowest case.

## Credits
Gated DeltaNet and its chunkwise form (Yang et al., 2024); Flash-Decoding (Dao et al., 2023); stochastic rounding (Gupta et al., 2015); block-wise triangular inversion (cuDNN linear attention, arXiv 2611.36424; MLSys 2026 GDN contest report, arXiv 2607.16831); the organisers' gdnbench code and conv decode example.
