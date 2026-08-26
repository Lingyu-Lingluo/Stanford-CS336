import torch
import torch.nn as nn
from einops import einsum, rearrange
import math
from Function import softmax, Linear, RotaryPositionalEmbedding, RMSNorm, FFN

def Scaled_Dot_Product_Attention(queries, keys, values, mask=None):
    d_k = queries.shape[-1]
    dot = einsum(queries, keys, '... seq_q d_k, ... seq_k d_k -> ... seq_q seq_k') / math.sqrt(d_k)
    if mask is not None:
        dot.masked_fill_(~mask, float('-inf'))
    dot_softmax = softmax(dot, dimension_i=-1)
    dot_v = einsum(dot_softmax, values, '... seq_q seq_k, ... seq_k d_v -> ... seq_q d_v')
    return dot_v

class Multihead_Self_Attention(nn.Module):
    def __init__(self, d_model, num_heads, theta, max_seq_len, device=None, dtype=None):
        super().__init__()
        assert d_model % num_heads == 0
        d_k = d_model // num_heads
        d_v = d_model // num_heads
        self.num_heads = num_heads
        self.W_O = Linear(num_heads*d_v, d_model, device=device, dtype=dtype)
        self.W_Q = Linear(d_model, num_heads*d_k, device=device, dtype=dtype)
        self.W_K = Linear(d_model, num_heads*d_k, device=device, dtype=dtype)
        self.W_V = Linear(d_model, num_heads*d_v, device=device, dtype=dtype)
        self.rope = RotaryPositionalEmbedding(theta, d_k, max_seq_len, device=device)

    def forward(self, x):
        B, S, _ = x.shape
        Q = self.W_Q(x)
        K = self.W_K(x)
        V = self.W_V(x)
        Q = rearrange(Q, 'b s (h d) -> b h s d', h=self.num_heads)
        K = rearrange(K, 'b s (h d) -> b h s d', h=self.num_heads)
        V = rearrange(V, 'b s (h d) -> b h s d', h=self.num_heads)
        positions = torch.arange(S, device=x.device)
        Q = self.rope(Q, positions)
        K = self.rope(K, positions)
        mask = torch.tril(torch.ones(S, S, dtype=torch.bool, device=x.device))
        multihead_attn_out = Scaled_Dot_Product_Attention(Q, K, V, mask=mask)
        attn_out = rearrange(multihead_attn_out, 'b h s d -> b s (h d)')
        return self.W_O(attn_out)
    
class Transformer_Block(nn.Module):
    def __init__(self, d_model, d_ff, num_heads, theta, max_seq_len, device=None, dtype=None):
        super().__init__()
        self.rms1 = RMSNorm(d_model, device=device, dtype=dtype)
        self.rms2 = RMSNorm(d_model, device=device, dtype=dtype)
        self.multiheadattention = Multihead_Self_Attention(d_model, num_heads, theta, max_seq_len, device=device, dtype=dtype)
        self.ffn = FFN(d_model, d_ff, device=device, dtype=dtype)
    def forward(self, x):
        x = x + self.multiheadattention(self.rms1(x))
        x = x + self.ffn(self.rms2(x))
        return x

class Transformer_Block_with_post_norm(nn.Module):
    def __init__(self, d_model, d_ff, num_heads, theta, max_seq_len, device=None, dtype=None):
        super().__init__()
        self.rms1 = RMSNorm(d_model, device=device, dtype=dtype)
        self.rms2 = RMSNorm(d_model, device=device, dtype=dtype)
        self.multiheadattention = Multihead_Self_Attention(d_model, num_heads, theta, max_seq_len, device=device, dtype=dtype)
        self.ffn = FFN(d_model, d_ff, device=device, dtype=dtype)
    def forward(self, x):
        x = self.rms1(x + self.multiheadattention(x))
        x = self.rms2(x + self.ffn(x))
        return x

