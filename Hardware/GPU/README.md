# GPU: baseline and FlashAttention kernel

- `../../Software/Baseline/Base.py` is the GPU baseline: standard attention written in plain PyTorch.
- `FlashAttn.py` is the same model with a fused FlashAttention kernel, through PyTorch's `scaled_dot_product_attention`.

Run both from the repository root. Energy measurement on the RTX 3090 Ti (8 nm) and RTX 5090 (4 nm class) is planned. No 130 nm GPU exists, so the tutorial reports the GPU process node next to each number.
