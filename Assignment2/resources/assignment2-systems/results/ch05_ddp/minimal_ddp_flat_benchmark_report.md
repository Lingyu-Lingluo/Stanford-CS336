# Minimal DDP with flat gradients (handout §5.3.1)

## Setup

- Hardware: 1 node × 2× RTX 4090 (24 GB), NCCL
- Model: **xl** from Table 1 — `d_model=2560, d_ff=10240, num_layers=32, num_heads=32`, vocab 10k (~3.41B params, 291 grad tensors)
- Data: random token ids, global batch 4 (local batch 2 per GPU), context 512
- Training step: forward → backward → gradient sync → SGD (no overlap with backward)
- Gradient sync (flat): concatenate all dense grads with `_flatten_dense_tensors`, one `all_reduce`, then `_unflatten_dense_tensors` + `copy_` back
- Timing: 5 warmup steps, then mean ± std over 10 steps; `torch.cuda.synchronize()` around both the full step and the all-reduce
- Memory: bf16 + SGD + activation checkpointing (`segments=32`). Peak 19.07 GiB on rank 0 for the flat run (extra buffer for the concatenated gradient tensor)

## Results

| Implementation | Step time (ms) | Comm time (ms) | Comm share |
|---|---:|---:|---:|
| Per-parameter all-reduce (naive) | 5539.1 ± 73.3 | 5171.1 ± 6.9 | 93.4% |
| Flattened single all-reduce | 5358.9 ± 58.4 | 5005.4 ± 57.6 | 93.4% |

| Flat run | mean | std |
|---|---:|---:|
| Full training step | 5358.9 ms | 58.4 ms |
| Gradient all-reduce | 5005.4 ms | 57.6 ms |
