"""
Benchmark scaled dot-product attention (§4.1.1 pytorch_attention, §4.2 torch_compile (a)).

Single-head attention only: Q, K, V have shape (batch, seq_len, d_model).
Reports eager vs torch.compile timings for the same configurations.
"""

import argparse
import csv
import timeit
from collections.abc import Callable
from itertools import product
from pathlib import Path

from cs336_systems.paths import chapter_results, setup_torch_compile_cache

setup_torch_compile_cache()

import torch
from torch import Tensor

from cs336_basics.model import scaled_dot_product_attention

BATCH_SIZE = 8
D_MODELS = [16, 32, 64, 128]
SEQ_LENS = [256, 1024, 4096, 8192, 16384]
NUM_WARMUP = 5
NUM_WARMUP_COMPILED = 10
NUM_ITERS = 100


def causal_mask(seq_len: int, device: torch.device) -> torch.Tensor:
    iota = torch.arange(seq_len, device=device)
    return iota[:, None] >= iota[None, :]


def benchmark_one_attn(
    attn_fn: Callable[..., Tensor],
    Q: Tensor,
    K: Tensor,
    V: Tensor,
    mask: Tensor,
    num_warmup: int,
    num_iters: int,
) -> tuple[float, float]:
    """Return average forward and backward times in milliseconds."""

    def run_forward() -> Tensor:
        return attn_fn(Q=Q, K=K, V=V, mask=mask)

    for _ in range(num_warmup):
        out = run_forward()
        out.sum().backward()
        Q.grad = None
        K.grad = None
        V.grad = None
        torch.cuda.synchronize()

    forward_times = []
    for _ in range(num_iters):
        start = timeit.default_timer()
        out = run_forward()
        torch.cuda.synchronize()
        forward_times.append(timeit.default_timer() - start)

    backward_times = []
    for _ in range(num_iters):
        out = run_forward()
        start = timeit.default_timer()
        out.sum().backward()
        torch.cuda.synchronize()
        backward_times.append(timeit.default_timer() - start)
        Q.grad = None
        K.grad = None
        V.grad = None

    fwd_ms = sum(forward_times) / len(forward_times) * 1000
    bwd_ms = sum(backward_times) / len(backward_times) * 1000
    return fwd_ms, bwd_ms


def benchmark_config(
    d_model: int,
    seq_len: int,
    num_warmup: int = NUM_WARMUP,
    num_warmup_compiled: int = NUM_WARMUP_COMPILED,
    num_iters: int = NUM_ITERS,
) -> dict:
    device = torch.device("cuda")
    mask = causal_mask(seq_len, device)

    Q = torch.randn(BATCH_SIZE, seq_len, d_model, device=device, requires_grad=True)
    K = torch.randn(BATCH_SIZE, seq_len, d_model, device=device, requires_grad=True)
    V = torch.randn(BATCH_SIZE, seq_len, d_model, device=device, requires_grad=True)

    eager_fwd_ms, eager_bwd_ms = benchmark_one_attn(
        scaled_dot_product_attention, Q, K, V, mask, num_warmup, num_iters
    )

    # Memory before backward (eager path; compile does not change activation memory much)
    out = scaled_dot_product_attention(Q=Q, K=K, V=V, mask=mask)
    torch.cuda.synchronize()
    mem_before_backward_mib = torch.cuda.memory_allocated(device) / (1024**2)
    del out
    Q.grad = None
    K.grad = None
    V.grad = None

    compiled_attn = torch.compile(scaled_dot_product_attention)
    compiled_fwd_ms, compiled_bwd_ms = benchmark_one_attn(
        compiled_attn, Q, K, V, mask, num_warmup_compiled, num_iters
    )

    del Q, K, V, mask
    torch.cuda.empty_cache()

    return {
        "d_model": d_model,
        "seq_len": seq_len,
        "forward_ms": eager_fwd_ms,
        "backward_ms": eager_bwd_ms,
        "forward_ms_compiled": compiled_fwd_ms,
        "backward_ms_compiled": compiled_bwd_ms,
        "mem_before_backward_mib": mem_before_backward_mib,
        "status": "ok",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=str,
        default=str(chapter_results("ch04_kernels") / "attention_benchmark_results.csv"),
        help="CSV path for the comparison table",
    )
    parser.add_argument("--num_warmup", type=int, default=NUM_WARMUP)
    parser.add_argument(
        "--num_warmup_compiled",
        type=int,
        default=NUM_WARMUP_COMPILED,
        help="Extra warmup for torch.compile JIT (default 10)",
    )
    parser.add_argument("--num_iters", type=int, default=NUM_ITERS)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this benchmark.")

    fieldnames = [
        "d_model",
        "seq_len",
        "forward_ms",
        "backward_ms",
        "forward_ms_compiled",
        "backward_ms_compiled",
        "mem_before_backward_mib",
        "status",
    ]

    rows: list[dict] = []
    header = (
        f"{'d_model':>8} {'seq_len':>8} "
        f"{'fwd':>8} {'bwd':>8} {'fwd_cmp':>8} {'bwd_cmp':>8} "
        f"{'mem':>8} {'status':>8}"
    )
    print(header)
    print(
        f"{'':>8} {'':>8} "
        f"{'(ms)':>8} {'(ms)':>8} {'(ms)':>8} {'(ms)':>8} "
        f"{'(MiB)':>8}"
    )

    for d_model, seq_len in product(D_MODELS, SEQ_LENS):
        try:
            result = benchmark_config(
                d_model,
                seq_len,
                args.num_warmup,
                args.num_warmup_compiled,
                args.num_iters,
            )
            rows.append(result)
            print(
                f"{d_model:8d} {seq_len:8d} "
                f"{result['forward_ms']:8.3f} {result['backward_ms']:8.3f} "
                f"{result['forward_ms_compiled']:8.3f} "
                f"{result['backward_ms_compiled']:8.3f} "
                f"{result['mem_before_backward_mib']:8.1f} {result['status']:>8}"
            )
        except Exception as e:
            err = str(e).lower()
            type_name = type(e).__name__.lower()
            if "out of memory" in err:
                status = "OOM"
            elif "permission denied" in err or "backendcompilerfailed" in type_name:
                status = "compile_error"
            else:
                status = "error"
            row = {key: "" for key in fieldnames}
            row.update(
                {"d_model": d_model, "seq_len": seq_len, "status": status}
            )
            rows.append(row)
            print(
                f"{d_model:8d} {seq_len:8d} "
                f"{'—':>8} {'—':>8} {'—':>8} {'—':>8} {'—':>8} {status:>8}"
            )
            torch.cuda.empty_cache()
            if status == "error":
                raise

    out_path = Path(args.output)
    with out_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
