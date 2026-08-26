import torch.nn as nn
from Attention import Transformer_Block, Transformer_Block_with_post_norm
from Function import Embedding, Linear, RMSNorm

class Transformer_LM(nn.Module):
    def __init__(self, d_model, d_ff, num_heads, theta, vocab_size, context_length, num_layers, device=None, dtype=None):
        super().__init__()
        self.token_embedding = Embedding(vocab_size, d_model, device=device, dtype=dtype)
        self.transformerblock = nn.ModuleList([
            Transformer_Block(d_model, d_ff, num_heads, theta, context_length, device=device, dtype=dtype)
            for _ in range(num_layers)
        ])
        #self.transformerblock = nn.ModuleList([
        #    Transformer_Block_with_post_norm(d_model, d_ff, num_heads, theta, context_length, device=device, dtype=dtype)
        #    for _ in range(num_layers)
        #])
        self.rms = RMSNorm(d_model, device=device, dtype=dtype)
        self.output_embedding = Linear(d_model, vocab_size, device=device, dtype=dtype)

    def forward(self, x):
        x = self.token_embedding(x)
        for block in self.transformerblock:
            x = block(x)
        x = self.rms(x)
        x = self.output_embedding(x)
        return x