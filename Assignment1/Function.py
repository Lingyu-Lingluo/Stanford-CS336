import torch
import torch.nn as nn
import math

class Linear(nn.Module):
    def __init__(self, in_features, out_features, device=None, dtype=None):
        super().__init__()
        weight_tensor = torch.empty((out_features, in_features), device=device, dtype=dtype)
        sigma = math.sqrt(2.0 / (in_features + out_features))
        torch.nn.init.trunc_normal_(weight_tensor, mean=0.0, std=sigma, a=-3*sigma, b=3*sigma)
        self.weight = nn.Parameter(weight_tensor)
    
    def forward(self, x):
        return x @ self.weight.T
    
class Embedding(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, device=None, dtype=None):
        super().__init__()
        weight_tensor = torch.empty((num_embeddings, embedding_dim), device=device, dtype=dtype)
        torch.nn.init.trunc_normal_(weight_tensor, mean=0.0, std=1, a=-3, b=3)
        self.weight = nn.Parameter(weight_tensor)

    def forward(self, x):
        return self.weight[x] #Pytorch is good enough to autonomously select a tensor for each token input.

class RMSNorm(nn.Module):
    def __init__(self, d_model, eps = 1e-5, device=None, dtype=None):
        super().__init__()
        weight_tensor = torch.ones((d_model, ), device=device, dtype=dtype)
        self.weight = nn.Parameter(weight_tensor) #g is just an embedding layer, not linear layer.
        self.d_model = d_model
        self.eps = eps

    def forward(self, x):
        in_dtype = x.dtype
        x = x.to(torch.float32)
        RMS = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps) #remember to use torch.sqrt
        normalized_x = x / RMS
        output = normalized_x * self.weight
        return output.to(in_dtype)
        #return x
    
class FFN(nn.Module):
    def __init__(self, d_model, d_ff=None, device=None, dtype=None):
        super().__init__()
        self.d_model = d_model
        if d_ff is not None:
            self.d_ff = d_ff
        else: 
            self.d_ff = int((d_model * 8 / 3) / 64) * 64 # A bit different from the asked funtion 'FFN' which not have input hyperparameter 'd_ff'. 
            #I change this because the TransformerBlock in Attention.py have a 'd_ff' input which can be used in 'FFN' funcion to specify the d_ff. 
        self.w1 = Linear(in_features=self.d_model, out_features=self.d_ff, device=device, dtype=dtype)
        self.w2 = Linear(in_features=self.d_ff, out_features=self.d_model, device=device, dtype=dtype)
        self.w3 = Linear(in_features=self.d_model, out_features=self.d_ff, device=device, dtype=dtype)

    def forward(self, x):
        x1 = self.w1(x)
        x3 = self.w3(x)
        silu_x = x1 * torch.sigmoid(x1)
        #return self.w2(silu_x)
        gated_x = silu_x * x3
        return self.w2(gated_x)
    
class RotaryPositionalEmbedding(nn.Module):
    def __init__(self, theta: float, d_k: int, max_seq_len: int, device=None):
        super().__init__()
        m = torch.arange(0, d_k // 2, device=device)
        freqs = torch.pow(theta, -2.0 * m / d_k)
        i = torch.arange(0, max_seq_len, 1, device=device)
        angles = torch.outer(i, freqs)
        cos = torch.cos(angles)
        sin = torch.sin(angles)
        self.register_buffer('cos', cos, persistent=False)
        self.register_buffer('sin', sin, persistent=False)

    def forward(self, x, token_positions):
        x_even = x[..., 0::2]
        x_odd = x[..., 1::2]
        cos_sel = self.cos[token_positions]
        sin_sel = self.sin[token_positions]
        x_even_rot = x_even*cos_sel - x_odd*sin_sel
        x_odd_rot = x_even*sin_sel + x_odd*cos_sel
        output = torch.stack([x_even_rot, x_odd_rot], dim=-1)
        output = output.flatten(-2)
        return output
        #return x

def softmax(x_tensor, dimension_i: int):
    x_max = torch.max(x_tensor, dim=dimension_i, keepdim=True).values
    x_shifted = x_tensor - x_max
    exp_x = torch.exp(x_shifted)
    return exp_x / torch.sum(exp_x, dim=dimension_i, keepdim=True)

def softmax_temp(x_tensor, dimension_i, temperature):
    x_tensor = x_tensor/temperature
    x_max = torch.max(x_tensor, dim=dimension_i, keepdim=True).values
    x_shifted = x_tensor - x_max
    exp_x = torch.exp(x_shifted)
    return exp_x / torch.sum(exp_x, dim=dimension_i, keepdim=True)
