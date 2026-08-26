import argparse
import timeit
from contextlib import nullcontext

from cs336_systems.paths import chapter_results, setup_torch_compile_cache

setup_torch_compile_cache()

import torch

from cs336_basics.model import BasicsTransformerLM
from cs336_basics.nn_utils import cross_entropy
from cs336_basics.optimizer import AdamW

parser = argparse.ArgumentParser()
parser.add_argument("--vocab_size", type=int, default=10000)
parser.add_argument("--context_length", type=int, default=512)
parser.add_argument("--d_model", type=int, default=1024)
parser.add_argument("--num_layers", type=int, default=24)
parser.add_argument("--num_heads", type=int, default=16)
parser.add_argument("--d_ff", type=int, default=4096)
parser.add_argument("--rope_theta", type=int, default=10000)
parser.add_argument("--warmup", type=int, default=5)
parser.add_argument("--batch_size", type=int, default=4)
parser.add_argument("--num_measure", type=int, default=10)
parser.add_argument(
    "--mode", type=str, default="full", choices=["forward", "forward_backward", "full"]
)
parser.add_argument("--mixed_precision", action="store_true")
parser.add_argument('--profile_memory', action='store_true')
parser.add_argument('--compile', action='store_true')
parser.add_argument('--warmup_compile', type=int, default=0)

def model_initialize(args):
    my_model = BasicsTransformerLM(
        vocab_size=args.vocab_size,
        context_length=args.context_length,
        d_model=args.d_model,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        d_ff=args.d_ff,
        rope_theta=args.rope_theta,
    )
    return my_model


def benchmark_forward(args):

    model = model_initialize(args=args)
    model = model.cuda()
    if args.compile:
        model = torch.compile(model)

    ctx = (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if args.mixed_precision
        else nullcontext()
    )
    input_x = torch.randint(
        0, args.vocab_size, (args.batch_size, args.context_length), device="cuda"
    )

    for _ in range(args.warmup + args.warmup_compile):

        with ctx:
            _ = model(input_x)

        torch.cuda.synchronize()

    if args.profile_memory:
        torch.cuda.memory._record_memory_history(max_entries=1000000)

    times = []
    for _ in range(args.num_measure):
        start_t = timeit.default_timer()

        with ctx:
            logits = model(input_x)

        torch.cuda.synchronize()
        end_t = timeit.default_timer()
        times.append(end_t - start_t)
    avg_t = sum(times) / len(times)
    print(f"Average time spent on each forward propagation:{avg_t:.4f} seconds")

    if args.profile_memory:
        torch.cuda.memory._dump_snapshot(
            str(chapter_results("ch02_profiling") / "memory_snapshot_forward.pickle")
        )
        torch.cuda.memory._record_memory_history(enabled=None)


def benchmark_forward_and_backward(args):

    model = model_initialize(args=args)
    model = model.cuda()

    if args.compile:
        model = torch.compile(model)

    ctx = (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if args.mixed_precision
        else nullcontext()
    )

    input_x = torch.randint(
        0, args.vocab_size, (args.batch_size, args.context_length), device="cuda"
    )
    label = torch.randint(
        0, args.vocab_size, (args.batch_size, args.context_length), device="cuda"
    )

    for _ in range(args.warmup + args.warmup_compile):
        model.zero_grad(set_to_none=True)

        with ctx:
            logits = model(input_x)
            loss = cross_entropy(logits, label)

        loss.backward()
        torch.cuda.synchronize()

    times = []
    for _ in range(args.num_measure):
        start_t = timeit.default_timer()
        model.zero_grad(set_to_none=True)

        with ctx:
            logits = model(input_x)
            loss = cross_entropy(logits, label)

        loss.backward()

        torch.cuda.synchronize()
        end_t = timeit.default_timer()
        times.append(end_t - start_t)
    avg_t = sum(times) / len(times)
    print(
        f"Average time spent on each forward and backward propagation:{avg_t:.4f} seconds"
    )


def benchmark_full_training_step(args):

    model = model_initialize(args=args)
    model = model.cuda()
    if args.compile:
        model = torch.compile(model)
    ctx = (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if args.mixed_precision
        else nullcontext()
    )
    optimizer = AdamW(model.parameters())

    input_x = torch.randint(
        0, args.vocab_size, (args.batch_size, args.context_length), device="cuda"
    )
    label = torch.randint(
        0, args.vocab_size, (args.batch_size, args.context_length), device="cuda"
    )

    for _ in range(args.warmup + args.warmup_compile):
        optimizer.zero_grad()

        with ctx:
            logits = model(input_x)
            loss = cross_entropy(logits, label)

        loss.backward()
        optimizer.step()
        torch.cuda.synchronize()

    if args.profile_memory:
        torch.cuda.memory._record_memory_history(max_entries=1000000)

    times = []
    for _ in range(args.num_measure):
        start_t = timeit.default_timer()
        optimizer.zero_grad()
        torch.cuda.nvtx.range_push("profile_window")

        with torch.autograd.profiler.emit_nvtx():
            with ctx:
                logits = model(input_x)
                loss = cross_entropy(logits, label)

            loss.backward()
        optimizer.step()
        torch.cuda.nvtx.range_pop()
        
        torch.cuda.synchronize()
        end_t = timeit.default_timer()
        times.append(end_t - start_t)
    avg_t = sum(times) / len(times)
    print(
        f"Average time spent on each forward and backward propagation:{avg_t:.4f} seconds"
    )

    if args.profile_memory:
        torch.cuda.memory._dump_snapshot(
            str(chapter_results("ch02_profiling") / "memory_snapshot_full.pickle")
        )
        torch.cuda.memory._record_memory_history(enabled=None)


if __name__ == "__main__":
    args = parser.parse_args()
    if args.mode == "forward":
        benchmark_forward(args)
    elif args.mode == "forward_backward":
        benchmark_forward_and_backward(args)
    else:
        benchmark_full_training_step(args)
