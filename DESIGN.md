# Design document: fast Gated DeltaNet inference for Qwen3.5-0.8B

IICPC Winter AI Hackathon 2026, GPU Optimisation & Inference track. Aviraj Arora. Code: `solution.py` (five kernels) and `fast_backbone.py` (whole model). One-page write-ups per kernel are in `docs/`.

**GPUs used for numbers.** Laptop: RTX 3050 Ti, 4 GB, about 192 GB/s, torch 2.16 (development). Cloud: Modal NVIDIA A10G, 24 GB, about 600 GB/s, torch 2.14.0, the organisers' Modal image. The scoring GPU is an NVIDIA L4 (24 GB, about 300 GB/s). Modal never had an L4 free for us, so all speed numbers here are from the A10G.

## 1. Goal and constraints
- **Goal:** lowest time on the organisers' scored shapes, for the five kernels and the whole model, on an L4.
- **Hard constraints (from the problem statement and scoring document):**
  - Kernel outputs within the reference tolerances; any failure or out-of-memory scores zero.
  - Whole model: top-1 agreement at least 98% (tie-aware) and mean KL at most 1e-2 on a hidden test set.
  - No caching of results, no detecting particular inputs, no changing global settings (TF32 flags, allocator, environment), no edits to gdnbench.
  - Weights may be approximated (rule 2), which allows quantization.
- **Scoring:** points = weight x (best team's time / our time), so every benchmark matters in proportion to its weight. The heaviest are gdn_prefill 64 x 512 (10), gdn_decode batch 512 (10), and the three 10-point whole-model scenarios.

## 2. Guiding principle: memory traffic
For nearly every operation here the GPU finishes the arithmetic long before it finishes reading memory. So the design rule is: work out the minimum bytes each operation must move, then write kernels that move close to that minimum (read once, compute in registers, write once). Each kernel's PDF reports its achieved bandwidth against the GPU's peak, which shows how much is left.

## 3. Kernels (solution.py)
| kernel | design | A10G scored result |
|---|---|---|
| gated_rmsnorm | one program per block of whole 128-value rows; norm, weight and silu gate fused; rows per program timed per size | 10.82x / 2.65x, about 444 GB/s |
| conv1d_decode | one program per 512 channels; state shift, append, 4-tap conv and silu in one pass; state as a contiguous [512, 4] tile | 7.09x / 3.34x |
| conv1d_prefill | [32 tokens x 128 channels] tiles; the four shifted loads overlap and hit cache; causal padding as a load mask | 23.56x / 23.31x |
| gdn_decode | one program per (sequence, head, block of value columns); the state slice is loaded once, decayed, updated and read out in registers, stored once; block size timed per batch size | 4.63x / 5.19x, about 440 GB/s |
| gdn_prefill | chunkwise form; kernel 1 does all per-chunk work in parallel (norms, gates, the triangular inverse by forward substitution, u and w); kernel 2 scans the chunks with the state in registers; chunk size and block sizes timed per shape | 6.73x / 12.44x |

**Launch-setting picks.** gated_rmsnorm, gdn_decode, gdn_prefill and the int8 matrix product time a short list of candidate settings on their first call for each size class and keep the fastest. Only the setting is stored, never an output, so this is not result caching. Timing is skipped while a CUDA graph is being recorded.

## 4. Whole model (fast_backbone.py)
- **Prefill:** calls the organisers' layer code with our kernels, but writes the KV cache and recurrent states straight into buffers the backbone owns, and runs only the last position through the final norm and output layer.
- **Decode:** our own step with fixed shapes and fixed memory addresses (fixed-size KV cache, position held on the GPU). This allows the whole 24-layer step to be recorded once per batch size as a CUDA graph and replayed with one launch.
- **Decode attention:** split-K Triton kernel (Flash-Decoding idea): cache chunks read in parallel, each giving a running max, sum and weighted sum, merged by a second kernel. It reads the cache length from GPU memory, so it works inside the graph.
- **Fused elementwise:** residual add + RMSNorm, and silu(gate) x up, each one kernel, bit-exact with the reference's bf16 rounding.
- **Merged projections (GPUs with at least 12 GB):** weights sharing an input are stacked once at load time; the originals become views, so memory does not double.
- **int8 decode weights:** projection and MLP weights used in decode are stored as int8 with one fp32 scale per 64 weights. Our kernel loads int8 tiles in row order, converts to bf16 (exact for -127..127), uses tensor-core dot products with fp32 sums, and applies the scale per group. Tile shape, including batch rows per program, is timed per matrix. Prefill keeps exact bf16 weights.
- **int8 output layer with exact re-score:** in decode the 248k-row output matrix is read as int8; each row's best 16 candidates are re-scored exactly in fp32. Switched on per batch size only where it measured faster (batch 1 on the A10G).
- **fp32 logits:** our output-layer kernel keeps scores in fp32, which removed most near-tie mismatches.
- **bf16 recurrent state in decode:** between decode steps each layer's 16 x 128 x 128 state is stored in bf16 instead of fp32, which halves the largest memory traffic at batch 64. A decode kernel in fast_backbone.py does the same fp32 update as gdn_decode and writes the state back with stochastic rounding: a 16-bit pseudo-random number, hashed from the element, the step and the layer, is added before cutting to bf16, so errors average out instead of drifting. Deterministic, works inside the CUDA graph, one switch (STATE_BF16). The part-1 gdn_decode kernel keeps an fp32 state. Batch-64 decode: 393 to 321 ms in the same A10G run.

## 5. Correctness strategy
1. Each kernel tested against the reference at the handout shapes and the scored shapes, with the official tolerances (our own test scripts, not part of this repository).
2. Triton CPU interpreter used for tests without a GPU, with care for two interpreter quirks (bf16 rounding and bf16 dot products).
3. Whole-model agreement measured with the organisers' check (`evaluate.py`) and with our own low-memory check, which records the original model's outputs first so both models never sit in memory together.
4. Agreement budget: per-kernel isolation showed the misses were near-ties (each kernel alone 98.8 to 99.3%). fp32 logits raised agreement to 99.88% (laptop); int8 decode spends some of that margin.

Final code (Dec 27), organisers' evaluate.py on the A10G with all features on including the bf16 state: 99.59% top-1 (7 mismatches), KL 9.5e-4, all five kernels correct (99.65%, 6 mismatches, with the fp32 state).

## 6. Results (A10G)
Whole model, scored scenarios:

| scenario | baseline | ours | speedup |
|---|---|---|---|
| prefill 1 x 4,096 | 449.4 ms | 113.2 ms | 3.97x |
| prefill 8 x 512 | 385.3 ms | 112.5 ms | 3.42x |
| prefill 8 x 4,096 | 2,998.8 ms | 861.6 ms | 3.48x |
| decode batch 1, ctx 4,096, 32 steps | 800.0 ms | 118.1 ms | 6.77x |
| decode batch 64, ctx 1,024, 32 steps | 1,252.1 ms | 321.0 ms | 3.90x |

Ours: Dec 27, final code. Baselines: Dec 24, same GPU type.

## 7. Decisions and alternatives considered
| option | outcome | reason |
|---|---|---|
| use flash-linear-attention for gdn_prefill | not used | chose our own kernels, so the code and write-up are ours |
| blocked 16 x 16 chunk prep | removed | correct but about 20x slower (laptop) |
| one-kernel gdn_prefill | kept as a timed option, not picked on A10G | 12.7 ms vs 9.3 ms at 64 x 512; the in-chunk inverse no longer overlaps across chunks. May win on the L4's lower bandwidth |
| int8 groups of 128 vs 64 | 64 | 99.65% vs 99.36% agreement for a small speed cost (laptop sweep) |
| search for better int8 scales (clipping) | removed | no accuracy gain at 8 bits |
| int8 output layer at batch 64 | off | 6% slower than exact at batch 64, 6% faster at batch 1 (A10G) |
| bf16 recurrent state in decode | used, with stochastic rounding | batch-64 decode 18% less time (393 to 321 ms) for one extra near-tie; the rules mention approximating weights but not the state |
| merged projections on small GPUs | only at 12 GB or more | ran out of memory on the 4 GB laptop next to the baseline |

## 8. Risks and open items
- **L4 not tested.** Timing picks adapt at run time, and the A10G has the same 24 GB, but speed on the L4 is unconfirmed.
- **Hidden test set.** Our 99.59% is on the development set; the hidden set may differ. Margin over 98% is 1.59 points.
- **First-call timing.** Settings are timed on the first call; if the organisers' warm-up runs are short, the first timed call could include this. Kept the candidate lists short to limit it.
- **Remaining bottleneck:** batch-64 decode. Before the bf16 state, the gdn_decode state updates were 43% of its GPU time at about 80% of peak bandwidth (A10G profile).

## 9. Credits
- Chunkwise Gated DeltaNet algorithm: Yang, Kautz, Hatamizadeh, "Gated Delta Networks" (2024); Yang et al., "Parallelizing Linear Transformers with the Delta Rule over Sequence Length" (2024).
- Split-K decode attention: Flash-Decoding (Dao et al., 2023); online softmax (Milakov & Gimelshein, 2018).
- conv1d_decode state tile layout: organisers' triton_conv_decode example.
- Organisers' gdnbench model code for prefill layers; PyTorch SDPA and cuBLAS for prefill attention and large matrix products.
- Stochastic rounding: Gupta et al., "Deep Learning with Limited Numerical Precision" (2015).
- The code was written with help from Claude, an AI assistant.
