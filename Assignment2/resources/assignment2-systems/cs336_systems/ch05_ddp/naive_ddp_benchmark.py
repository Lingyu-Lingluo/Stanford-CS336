"""DDP benchmark (handout §5.2 / §5.3.1): 1 node × 2 GPUs, xl from Table 1.

Times a full training step and the gradient all-reduce that runs *after*
backward (no overlap). Communication share = comm_time / step_time.

`--impl naive`: one all-reduce per parameter tensor (handout §5.2).
`--impl flat`: concatenate all grads, then a single all-reduce (handout §5.3.1).
`--impl both`: run both back-to-back and write a comparison report.

Memory on 2×24GB: xl is ~3.4B params, so this script uses bf16 + SGD +
activation checkpointing. fp32 + AdamW will OOM.

"""

from __future__ import annotations

import argparse
import copy
import json
import os
import statistics
import timeit

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from cs336_basics.model import BasicsTransformerLM
from cs336_basics.nn_utils import cross_entropy
from cs336_systems.ch05_ddp.naive_ddp import DDP, DDP_flaten
from cs336_systems.paths import chapter_results

MODEL_CONFIGS = {
    "small": dict(d_model=768, d_ff=3072, num_layers=12, num_heads=12),
    "medium": dict(d_model=1024, d_ff=4096, num_layers=24, num_heads=16),
    "large": dict(d_model=1280, d_ff=5120, num_layers=36, num_heads=20),
    "xl": dict(d_model=2560, d_ff=10240, num_layers=32, num_heads=32),
}

IMPLS = {
    "naive": DDP,
    "flat": DDP_flaten,
}

REPORT_NAMES = {
    "naive": "naive_ddp_benchmark_report.md",
    "flat": "minimal_ddp_flat_benchmark_report.md",
}


def _mean_std_ms(xs: list[float]) -> tuple[float, float]:
    ms = [t * 1000.0 for t in xs]
    std = statistics.pstdev(ms) if len(ms) > 1 else 0.0
    return statistics.mean(ms), std


def _impl_label(impl: str) -> str:
    if impl == "naive":
        return "per-parameter all-reduce (naive)"
    return "single flattened all-reduce"


def worker(rank: int, world_size: int, args: argparse.Namespace) -> None:
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = str(args.port)
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=world_size)
    device = torch.device(f"cuda:{rank}")

    cfg = MODEL_CONFIGS[args.model_size]
    # checkpoint_sequential(..., segments): 32 segments = one checkpoint per layer.
    checkpoint_every = args.checkpoint_every if args.checkpoint_every >= 0 else cfg["num_layers"]

    model = BasicsTransformerLM(
        vocab_size=args.vocab_size,
        context_length=args.context_length,
        checkpoint_every=checkpoint_every,
        **cfg,
    ).to(device=device, dtype=torch.bfloat16)

    ddp_model = IMPLS[args.impl](model)
    optimizer = torch.optim.SGD(ddp_model.parameters(), lr=0.01)

    assert args.batch_size % world_size == 0, "global batch must divide world_size"

    local_bs = args.batch_size // world_size

    x = torch.randint(0, args.vocab_size, (local_bs, args.context_length), device=device)
    y = torch.randint(0, args.vocab_size, (local_bs, args.context_length), device=device)

    n_params = sum(p.numel() for p in model.parameters())
    n_tensors = sum(1 for p in model.parameters() if p.requires_grad)

    def one_step(*, time_comm: bool) -> tuple[float, float]:
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        t0 = timeit.default_timer()

        logits = ddp_model(x)
        loss = cross_entropy(logits, y)
        loss.backward()

        # Wait until backward is done, then all-reduce (per-tensor or flattened).
        torch.cuda.synchronize()
        c0 = timeit.default_timer()
        ddp_model.finish_gradient_synchronization()
        torch.cuda.synchronize()
        c1 = timeit.default_timer()

        optimizer.step()
        torch.cuda.synchronize()
        t1 = timeit.default_timer()
        if time_comm:
            return t1 - t0, c1 - c0
        return t1 - t0, 0.0

    for _ in range(args.warmup):
        one_step(time_comm=False)
    dist.barrier()

    step_times: list[float] = []
    comm_times: list[float] = []
    for _ in range(args.num_iters):
        step_s, comm_s = one_step(time_comm=True)
        step_times.append(step_s)
        comm_times.append(comm_s)

    step_ms, step_std = _mean_std_ms(step_times)
    comm_ms, comm_std = _mean_std_ms(comm_times)
    frac = comm_ms / step_ms if step_ms > 0 else 0.0

    if rank == 0:
        peak_gib = torch.cuda.max_memory_allocated() / 1024**3
        result = {
            "impl": args.impl,
            "world_size": world_size,
            "model_size": args.model_size,
            "n_params": n_params,
            "n_tensors": n_tensors,
            "batch_size": args.batch_size,
            "local_bs": local_bs,
            "context_length": args.context_length,
            "warmup": args.warmup,
            "num_iters": args.num_iters,
            "checkpoint_every": checkpoint_every,
            "peak_gib": peak_gib,
            "step_ms": step_ms,
            "step_std": step_std,
            "comm_ms": comm_ms,
            "comm_std": comm_std,
            "frac": frac,
        }
        out_dir = chapter_results("ch05_ddp")
        (out_dir / f"{args.impl}_ddp_bench.json").write_text(json.dumps(result, indent=2))
        text = _format_single_report(result)
        print(text)
        (out_dir / REPORT_NAMES[args.impl]).write_text(text)

    dist.barrier()
    dist.destroy_process_group()


def _format_single_report(result: dict) -> str:
    impl = result["impl"]
    title = "Naïve DDP benchmark" if impl == "naive" else "Minimal DDP with flat gradients"
    section = "handout §5.2" if impl == "naive" else "handout §5.3.1"
    lines = [
        f"# {title} ({section})",
        "",
        "## Setup",
        "",
        f"- Hardware: 1 node × {result['world_size']} GPU, NCCL, bf16, SGD",
        f"- Model: **{result['model_size']}** ({result['n_params'] / 1e6:.0f}M params, {result['n_tensors']} grad tensors)",
        f"- Data: random token ids, global batch {result['batch_size']} (local {result['local_bs']}), context {result['context_length']}",
        f"- Gradient sync: {_impl_label(impl)} after backward (no overlap)",
        f"- Timing: {result['warmup']} warmup steps, then mean ± std over {result['num_iters']} steps; `torch.cuda.synchronize()` around both the full step and the all-reduce",
        f"- Peak memory (rank 0): {result['peak_gib']:.2f} GiB",
        f"- Activation checkpointing segments: {result['checkpoint_every']}",
        "",
        "## Results",
        "",
        "| | mean | std |",
        "|---|---:|---:|",
        f"| Full training step | {result['step_ms']:.1f} ms | {result['step_std']:.1f} ms |",
        f"| Gradient all-reduce | {result['comm_ms']:.1f} ms | {result['comm_std']:.1f} ms |",
        "",
        f"Communication is **{result['frac']:.1%}** of the step.",
        "",
    ]
    return "\n".join(lines)


def _format_comparison_report(results: dict[str, dict]) -> str:
    naive = results["naive"]
    flat = results["flat"]
    comm_ratio = flat["comm_ms"] / naive["comm_ms"] if naive["comm_ms"] > 0 else 0.0
    step_ratio = flat["step_ms"] / naive["step_ms"] if naive["step_ms"] > 0 else 0.0
    comm_speedup = naive["comm_ms"] / flat["comm_ms"] if flat["comm_ms"] > 0 else 0.0
    commentary = (
        f"Flattening all {naive['n_tensors']} parameter gradients into one all-reduce "
        f"cuts communication from {naive['comm_ms']:.1f} ms to {flat['comm_ms']:.1f} ms "
        f"({comm_speedup:.2f}× faster; {comm_ratio:.2f}× the naive comm time) and step time from "
        f"{naive['step_ms']:.1f} ms to {flat['step_ms']:.1f} ms ({step_ratio:.2f}×). "
        "The byte volume is the same; the difference is NCCL launch / kernel overhead from many small collectives versus one large transfer."
    )
    lines = [
        "# Minimal DDP with flat gradients (handout §5.3.1)",
        "",
        "## Setup",
        "",
        f"- Hardware: 1 node × {flat['world_size']} GPU, NCCL, bf16, SGD",
        f"- Model: **{flat['model_size']}** ({flat['n_params'] / 1e6:.0f}M params, {flat['n_tensors']} grad tensors)",
        f"- Data: random token ids, global batch {flat['batch_size']} (local {flat['local_bs']}), context {flat['context_length']}",
        f"- Timing: {flat['warmup']} warmup steps, then mean ± std over {flat['num_iters']} steps",
        f"- Peak memory (rank 0, flat run): {flat['peak_gib']:.2f} GiB",
        "",
        "## Results",
        "",
        "| Implementation | Step time (ms) | Comm time (ms) | Comm share |",
        "|---|---:|---:|---:|",
        f"| Per-parameter all-reduce | {naive['step_ms']:.1f} ± {naive['step_std']:.1f} | {naive['comm_ms']:.1f} ± {naive['comm_std']:.1f} | {naive['frac']:.1%} |",
        f"| Flattened single all-reduce | {flat['step_ms']:.1f} ± {flat['step_std']:.1f} | {flat['comm_ms']:.1f} ± {flat['comm_std']:.1f} | {flat['frac']:.1%} |",
        "",
        "## Comparison",
        "",
        commentary,
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_size", default="xl", choices=list(MODEL_CONFIGS))
    parser.add_argument("--vocab_size", type=int, default=10000)
    parser.add_argument("--batch_size", type=int, default=4, help="global batch; split across ranks")
    parser.add_argument("--context_length", type=int, default=512)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--num_iters", type=int, default=10)
    parser.add_argument(
        "--checkpoint_every",
        type=int,
        default=-1,
        help="checkpoint_sequential segments; -1 = num_layers (needed for xl on 24GB)",
    )
    parser.add_argument("--world_size", type=int, default=2)
    parser.add_argument("--port", type=int, default=29511)
    parser.add_argument(
        "--impl",
        default="both",
        choices=["naive", "flat", "both"],
        help="naive = per-parameter all-reduce; flat = one flattened all-reduce; both = compare",
    )
    args = parser.parse_args()

    n = torch.cuda.device_count()
    if n < args.world_size:
        raise SystemExit(f"need {args.world_size} GPUs, found {n}")

    impls = ["naive", "flat"] if args.impl == "both" else [args.impl]
    collected: dict[str, dict] = {}
    for i, impl in enumerate(impls):
        run_args = copy.copy(args)
        run_args.impl = impl
        run_args.port = args.port + i
        print(f"=== running impl={impl} on port {run_args.port} ===", flush=True)
        mp.spawn(worker, args=(run_args.world_size, run_args), nprocs=run_args.world_size, join=True)
        result_path = chapter_results("ch05_ddp") / f"{impl}_ddp_bench.json"
        collected[impl] = json.loads(result_path.read_text())

    if "naive" in collected and "flat" in collected:
        text = _format_comparison_report(collected)
        print(text)
        out = chapter_results("ch05_ddp") / "minimal_ddp_flat_benchmark_report.md"
        out.write_text(text)


if __name__ == "__main__":
    main()
