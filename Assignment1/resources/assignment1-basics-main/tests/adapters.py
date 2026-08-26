"""Glue code for CS336 Assignment 1 tests — invokes student implementations."""

from __future__ import annotations

import os
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import IO, Any, BinaryIO

import numpy.typing as npt
import torch
from einops import rearrange
from jaxtyping import Bool, Float, Int
from torch import Tensor

def _find_assignment1_root() -> Path:
    here = Path(__file__).resolve().parent
    for candidate in (here, *here.parents):
        if (candidate / "Function.py").exists() and (candidate / "Attention.py").exists():
            return candidate
    raise ImportError("Could not locate Assignment1 sources (Function.py / Attention.py).")


_ASSIGNMENT1 = _find_assignment1_root()
if str(_ASSIGNMENT1) not in sys.path:
    sys.path.insert(0, str(_ASSIGNMENT1))

from Attention import Scaled_Dot_Product_Attention, Multihead_Self_Attention, Transformer_Block
from BPE_multiprocess import train_BPE
from Function import Embedding, FFN, Linear, RMSNorm, RotaryPositionalEmbedding, softmax
from LM import Transformer_LM
from Tokenizer import tokenizer as Tokenizer
from TrainingFunction import (
    AdamW,
    cross_entropy,
    data_loading,
    gradient_clipping,
    learning_rate_schedule,
    load_checkpoint,
    save_checkpoint,
)


def _load_block_weights(block: Transformer_Block, weights: dict[str, Tensor]) -> None:
    block.rms1.weight.data = weights["ln1.weight"]
    block.rms2.weight.data = weights["ln2.weight"]
    block.multiheadattention.W_Q.weight.data = weights["attn.q_proj.weight"]
    block.multiheadattention.W_K.weight.data = weights["attn.k_proj.weight"]
    block.multiheadattention.W_V.weight.data = weights["attn.v_proj.weight"]
    block.multiheadattention.W_O.weight.data = weights["attn.output_proj.weight"]
    block.ffn.w1.weight.data = weights["ffn.w1.weight"]
    block.ffn.w2.weight.data = weights["ffn.w2.weight"]
    block.ffn.w3.weight.data = weights["ffn.w3.weight"]


def run_linear(
    d_in: int,
    d_out: int,
    weights: Float[Tensor, " d_out d_in"],
    in_features: Float[Tensor, " ... d_in"],
) -> Float[Tensor, " ... d_out"]:
    layer = Linear(d_in, d_out, device=in_features.device, dtype=in_features.dtype)
    layer.weight.data = weights
    return layer(in_features)


def run_embedding(
    vocab_size: int,
    d_model: int,
    weights: Float[Tensor, " vocab_size d_model"],
    token_ids: Int[Tensor, " ..."],
) -> Float[Tensor, " ... d_model"]:
    layer = Embedding(vocab_size, d_model, device=token_ids.device)
    layer.weight.data = weights
    return layer(token_ids)


def run_swiglu(
    d_model: int,
    d_ff: int,
    w1_weight: Float[Tensor, " d_ff d_model"],
    w2_weight: Float[Tensor, " d_model d_ff"],
    w3_weight: Float[Tensor, " d_ff d_model"],
    in_features: Float[Tensor, " ... d_model"],
) -> Float[Tensor, " ... d_model"]:
    ffn = FFN(d_model, d_ff, device=in_features.device, dtype=in_features.dtype)
    ffn.w1.weight.data = w1_weight
    ffn.w2.weight.data = w2_weight
    ffn.w3.weight.data = w3_weight
    return ffn(in_features)


def run_scaled_dot_product_attention(
    Q: Float[Tensor, " ... queries d_k"],
    K: Float[Tensor, " ... keys d_k"],
    V: Float[Tensor, " ... keys d_v"],
    mask: Bool[Tensor, " ... queries keys"] | None = None,
) -> Float[Tensor, " ... queries d_v"]:
    return Scaled_Dot_Product_Attention(Q, K, V, mask=mask)


def run_multihead_self_attention(
    d_model: int,
    num_heads: int,
    q_proj_weight: Float[Tensor, " d_model d_model"],
    k_proj_weight: Float[Tensor, " d_model d_model"],
    v_proj_weight: Float[Tensor, " d_model d_model"],
    o_proj_weight: Float[Tensor, " d_model d_model"],
    in_features: Float[Tensor, " ... sequence_length d_model"],
) -> Float[Tensor, " ... sequence_length d_model"]:
    Q = in_features @ q_proj_weight.T
    K = in_features @ k_proj_weight.T
    V = in_features @ v_proj_weight.T
    Q = rearrange(Q, "... s (h d) -> ... h s d", h=num_heads)
    K = rearrange(K, "... s (h d) -> ... h s d", h=num_heads)
    V = rearrange(V, "... s (h d) -> ... h s d", h=num_heads)
    seq_len = in_features.shape[-2]
    causal_mask = torch.tril(torch.ones(seq_len, seq_len, dtype=torch.bool, device=in_features.device))
    attn_out = Scaled_Dot_Product_Attention(Q, K, V, mask=causal_mask)
    attn_out = rearrange(attn_out, "... h s d -> ... s (h d)")
    return attn_out @ o_proj_weight.T


def run_multihead_self_attention_with_rope(
    d_model: int,
    num_heads: int,
    max_seq_len: int,
    theta: float,
    q_proj_weight: Float[Tensor, " d_model d_model"],
    k_proj_weight: Float[Tensor, " d_model d_model"],
    v_proj_weight: Float[Tensor, " d_model d_model"],
    o_proj_weight: Float[Tensor, " d_model d_model"],
    in_features: Float[Tensor, " ... sequence_length d_model"],
    token_positions: Int[Tensor, " ... sequence_length"] | None = None,
) -> Float[Tensor, " ... sequence_length d_model"]:
    device = in_features.device
    dtype = in_features.dtype
    mha = Multihead_Self_Attention(
        d_model, num_heads, theta, max_seq_len, device=device, dtype=dtype
    )
    mha.W_Q.weight.data = q_proj_weight
    mha.W_K.weight.data = k_proj_weight
    mha.W_V.weight.data = v_proj_weight
    mha.W_O.weight.data = o_proj_weight

    B, S, _ = in_features.shape
    if token_positions is None:
        token_positions = torch.arange(S, device=device)

    Q = mha.W_Q(in_features)
    K = mha.W_K(in_features)
    V = mha.W_V(in_features)
    Q = rearrange(Q, "b s (h d) -> b h s d", h=num_heads)
    K = rearrange(K, "b s (h d) -> b h s d", h=num_heads)
    V = rearrange(V, "b s (h d) -> b h s d", h=num_heads)
    Q = mha.rope(Q, token_positions)
    K = mha.rope(K, token_positions)
    mask = torch.tril(torch.ones(S, S, dtype=torch.bool, device=device))
    attn_out = Scaled_Dot_Product_Attention(Q, K, V, mask=mask)
    attn_out = rearrange(attn_out, "b h s d -> b s (h d)")
    return mha.W_O(attn_out)


def run_rope(
    d_k: int,
    theta: float,
    max_seq_len: int,
    in_query_or_key: Float[Tensor, " ... sequence_length d_k"],
    token_positions: Int[Tensor, " ... sequence_length"],
) -> Float[Tensor, " ... sequence_length d_k"]:
    rope = RotaryPositionalEmbedding(theta, d_k, max_seq_len, device=in_query_or_key.device)
    return rope(in_query_or_key, token_positions)


def run_transformer_block(
    d_model: int,
    num_heads: int,
    d_ff: int,
    max_seq_len: int,
    theta: float,
    weights: dict[str, Tensor],
    in_features: Float[Tensor, " batch sequence_length d_model"],
) -> Float[Tensor, " batch sequence_length d_model"]:
    block = Transformer_Block(
        d_model, d_ff, num_heads, theta, max_seq_len,
        device=in_features.device, dtype=in_features.dtype,
    )
    _load_block_weights(block, weights)
    return block(in_features)


def run_transformer_lm(
    vocab_size: int,
    context_length: int,
    d_model: int,
    num_layers: int,
    num_heads: int,
    d_ff: int,
    rope_theta: float,
    weights: dict[str, Tensor],
    in_indices: Int[Tensor, " batch_size sequence_length"],
) -> Float[Tensor, " batch_size sequence_length vocab_size"]:
    model = Transformer_LM(
        d_model=d_model,
        d_ff=d_ff,
        num_heads=num_heads,
        theta=rope_theta,
        vocab_size=vocab_size,
        context_length=context_length,
        num_layers=num_layers,
        device=in_indices.device,
    )
    model.token_embedding.weight.data = weights["token_embeddings.weight"]
    for layer_idx in range(num_layers):
        prefix = f"layers.{layer_idx}."
        layer_weights = {
            k[len(prefix):]: v for k, v in weights.items() if k.startswith(prefix)
        }
        _load_block_weights(model.transformerblock[layer_idx], layer_weights)
    model.rms.weight.data = weights["ln_final.weight"]
    model.output_embedding.weight.data = weights["lm_head.weight"]
    return model(in_indices)


def run_rmsnorm(
    d_model: int,
    eps: float,
    weights: Float[Tensor, " d_model"],
    in_features: Float[Tensor, " ... d_model"],
) -> Float[Tensor, " ... d_model"]:
    norm = RMSNorm(d_model, eps=eps, device=in_features.device, dtype=in_features.dtype)
    norm.weight.data = weights
    return norm(in_features)


def run_silu(in_features: Float[Tensor, " ..."]) -> Float[Tensor, " ..."]:
    return in_features * torch.sigmoid(in_features)


def run_softmax(in_features: Float[Tensor, " ..."], dim: int) -> Float[Tensor, " ..."]:
    return softmax(in_features, dimension_i=dim)


def run_cross_entropy(
    inputs: Float[Tensor, " batch_size vocab_size"], targets: Int[Tensor, " batch_size"]
) -> Float[Tensor, ""]:
    return cross_entropy(inputs, targets)


def run_gradient_clipping(parameters: Iterable[torch.nn.Parameter], max_l2_norm: float) -> None:
    gradient_clipping(parameters, max_l2_norm)


def get_adamw_cls() -> Any:
    return AdamW


def run_get_lr_cosine_schedule(
    it: int,
    max_learning_rate: float,
    min_learning_rate: float,
    warmup_iters: int,
    cosine_cycle_iters: int,
):
    return learning_rate_schedule(
        it, max_learning_rate, min_learning_rate, warmup_iters, cosine_cycle_iters
    )


def run_save_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    iteration: int,
    out: str | os.PathLike | BinaryIO | IO[bytes],
):
    save_checkpoint(model, optimizer, iteration, out)


def run_load_checkpoint(
    src: str | os.PathLike | BinaryIO | IO[bytes],
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
) -> int:
    return load_checkpoint(src, model, optimizer)


def run_get_batch(
    dataset: npt.NDArray, batch_size: int, context_length: int, device: str
) -> tuple[torch.Tensor, torch.Tensor]:
    return data_loading(dataset, batch_size, context_length, device)


def get_tokenizer(
    vocab: dict[int, bytes],
    merges: list[tuple[bytes, bytes]],
    special_tokens: list[str] | None = None,
) -> Any:
    return Tokenizer(vocab, merges, special_tokens)


def run_train_bpe(
    input_path: str | os.PathLike,
    vocab_size: int,
    special_tokens: list[str],
    **kwargs,
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    return train_BPE(str(input_path), vocab_size, special_tokens)
