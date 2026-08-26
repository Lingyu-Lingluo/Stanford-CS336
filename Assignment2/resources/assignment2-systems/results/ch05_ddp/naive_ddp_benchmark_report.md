# Naïve DDP benchmark (handout §5.2)

## Setup

- Hardware: 1 node × 2× RTX 4090 (24 GB), NCCL
- Model: **xl** from Table 1 — `d_model=2560, d_ff=10240, num_layers=32, num_heads=32`, vocab 10k (~3.41B params, 291 grad tensors)
- Data: random token ids, global batch 4 (local batch 2 per GPU), context 512
- Training step: forward → backward → per-parameter `all_reduce` + average → SGD
- Timing: 5 warmup steps, then mean ± std over 10 steps; `torch.cuda.synchronize()` around both the full step and the all-reduce
- Memory: bf16 weights/grads, SGD (no Adam states), activation checkpointing (`segments=32`). Peak 12.88 GiB on rank 0. fp32 + AdamW does not fit on 24 GB

## Results

| | mean | std |
|---|---:|---:|
| Full training step | 5539.1 ms | 73.3 ms |
| Gradient all-reduce | 5171.1 ms | 6.9 ms |

Communication is **93.4%** of the step.
