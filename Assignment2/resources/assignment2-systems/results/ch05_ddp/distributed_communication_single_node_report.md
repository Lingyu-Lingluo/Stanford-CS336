# Distributed Communication (Single Node) Benchmark

- GPUs available: 2
- `world_size <= 2` uses NCCL on GPU
- Warmup iterations: 5, measured iterations: 10

## Results (median latency)

| Tensor size | 2 processes |
|---|---|
| 1 MiB | 1.144 ms |
| 10 MiB | 11.435 ms |
| 100 MiB | 107.987 ms |
| ~1 GiB | 1077.488 ms |
