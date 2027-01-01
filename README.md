# Gated DeltaNet kernels and backbone for Qwen3.5-0.8B

IICPC Winter AI Hackathon 2026, GPU Optimisation & Inference track. Aviraj Arora.

## What is here
- `solution.py`: Triton versions of all five kernels (conv1d_prefill, conv1d_decode, gdn_prefill, gdn_decode, gated_rmsnorm) and the `Backbone` entry point.
- `fast_backbone.py`: the whole-model backbone (CUDA-graph decode, split-K decode attention, fused small kernels, merged projections, int8 decode weights, int8 LM head with exact re-score, bf16 decode state with stochastic rounding).
- `docs/`: one-page description of each kernel and of the backbone.

## How to run from a clean checkout
This repository is the submission folder for the organisers' handout (`gdn_kernel_challenge/`, from the problem statement). Set up the handout and its model weights as its own README says, then clone this repository into it as `my_submission`:

```
cd gdn_kernel_challenge
pip install -r requirements.txt
git clone <this repository's URL> my_submission
python evaluate.py my_submission
```

That checks all five kernels and the whole model, times them against the baseline, and writes score.json. It needs a CUDA GPU with at least 12 GB for the merged-projection path (smaller GPUs fall back automatically). No extra libraries: only torch and triton, which the handout already requires.

The design document is `DESIGN.md`.

## Switches (top of fast_backbone.py)
`USE_CUDA_GRAPH`, `MERGE_PROJ` ("auto": on with 12 GB or more), `INT8_DECODE`, `INT8_HEAD`, `STATE_BF16`. All are on in the submitted version.

## Results (Modal NVIDIA A10G, organisers' evaluate.py, Dec 27)
All five kernels correct; top-1 agreement 99.59% (limit 98%), mean KL 9.5e-4. Scored whole-model scenarios 3.4x to 6.8x faster than the baseline. The scoring GPU is an L4; no L4 was free on Modal when these were measured.

## Credits
- Chunkwise Gated DeltaNet algorithm: Yang, Kautz and Hatamizadeh, Gated Delta Networks (2024), and Yang et al. (2024).
- Split-K decode attention: Flash-Decoding (Dao et al., 2023); online softmax (Milakov and Gimelshein, 2018).
- Stochastic rounding: Gupta et al. (2015).
- The organisers' handout: gdnbench model code (prefill layers called directly) and the conv state tile layout from examples/triton_conv_decode.
- PyTorch scaled_dot_product_attention and cuBLAS matmuls in prefill.
- The code was written with help from Claude, an AI assistant.
