import argparse
import torch
from contextlib import nullcontext

from cs336_basics.model import BasicsTransformerLM
from cs336_basics.nn_utils import cross_entropy

# Table 1 from the assignment handout (num_heads for xl follows §3.2 example: 16)
MODEL_CONFIGS = {
    "small": dict(d_model=768, d_ff=3072, num_layers=12, num_heads=12),
    "medium": dict(d_model=1024, d_ff=4096, num_layers=24, num_heads=16),
    "large": dict(d_model=1280, d_ff=5120, num_layers=36, num_heads=20),
    "xl": dict(d_model=2560, d_ff=10240, num_layers=32, num_heads=16),
}


def measure_peak_mib(model, input_x, label, ctx, warmup: int = 1):
    model.train()
    for _ in range(warmup):
        model.zero_grad(set_to_none=True)
        with ctx:
            logits = model(input_x)
            loss = cross_entropy(logits, label)
        loss.backward()
        torch.cuda.synchronize()

    torch.cuda.reset_peak_memory_stats()
    model.zero_grad(set_to_none=True)
    with ctx:
        logits = model(input_x)
        loss = cross_entropy(logits, label)
    loss.backward()
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() / (1024 ** 2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model_size",
        type=str,
        default="medium",
        choices=list(MODEL_CONFIGS.keys()),
        help="xl often OOMs on 24GB even with checkpointing; try medium or large.",
    )
    parser.add_argument("--checkpoint_every", type=int, default=0)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--context_length", type=int, default=512)
    parser.add_argument("--mixed_precision", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda")
    ctx = (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if args.mixed_precision
        else nullcontext()
    )

    cfg = MODEL_CONFIGS[args.model_size]
    model = BasicsTransformerLM(
        vocab_size=10000,
        context_length=args.context_length,
        checkpoint_every=args.checkpoint_every,
        **cfg,
    ).to(device)

    input_x = torch.randint(
        0, 10000, (args.batch_size, args.context_length), device=device
    )
    label = torch.randint(
        0, 10000, (args.batch_size, args.context_length), device=device
    )

    try:
        peak = measure_peak_mib(model, input_x, label, ctx)
        print(
            f"model={args.model_size} batch={args.batch_size} "
            f"ctx={args.context_length} checkpoint_every={args.checkpoint_every} "
            f"peak={peak:.1f} MiB"
        )
    except RuntimeError as e:
        if "out of memory" in str(e).lower():
            print(
                f"model={args.model_size} batch={args.batch_size} "
                f"ctx={args.context_length} checkpoint_every={args.checkpoint_every} "
                f"peak=OOM"
            )
            torch.cuda.empty_cache()
        else:
            raise


if __name__ == "__main__":
    main()
