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
| gdn_prefill | chunkwise: kernel 1 does each 32-token chunk in parallel, kernel 2 carries the state across chunks | 6.7x / 12.4x |

Block sizes are picked by timing a few options on the first call for each size. Only the choice is kept, never an output.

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
| prefill 1 x 4096 | 449 ms | 113 ms | 3.97x |
| prefill 8 x 512 | 385 ms | 113 ms | 3.42x |
| prefill 8 x 4096 | 2999 ms | 862 ms | 3.48x |
| decode b1, ctx 4096 | 800 ms | 118 ms | 6.77x |
| decode b64, ctx 1024 | 1252 ms | 321 ms | 3.90x |

Agreement with the original model: 99.59% top-1 (limit 98%), all five kernels pass, using the organisers' evaluate.py.

## What didn't work
- A blocked 16 x 16 version of chunk prep: correct but about 20x slower.
- One-kernel gdn_prefill: slower on the A10G (12.7 vs 9.3 ms), kept only as a timed option.
- int8 groups of 128: agreement fell to 99.36%, so I used 64.
- Searching for better int8 scales: no accuracy gain.

## Risks
- Not tested on an L4.
- The hidden test set may give lower agreement than our 99.59%.
- Batch-64 decode is still the slowest case.

## Credits
Gated DeltaNet and its chunkwise form (Yang et al., 2024); Flash-Decoding (Dao et al., 2023); stochastic rounding (Gupta et al., 2015); the organisers' gdnbench code and conv decode example. 
