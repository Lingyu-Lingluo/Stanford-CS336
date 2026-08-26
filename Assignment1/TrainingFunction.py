import torch
import torch.nn as nn
import torch.nn.functional as F 
from collections.abc import Callable, Iterable
from typing import Optional
import math
import numpy as np

def cross_entropy(logits, targets):
    logits_max = torch.max(logits, dim=-1, keepdim=True).values
    logits_shifted = logits - logits_max
    exp_logits = torch.exp(logits_shifted)
    target_logits = logits_shifted[torch.arange(exp_logits.shape[0]), targets]
    #logits:(batch_size, vocab_size); torch.arange(logits.shape[0]): [0, 1, 2, ..., batch_size-1]; targets:(batch_size, )
    #exp_logits[torch.arange(exp_logits.shape[0]), targets] -> (batch_size, )
    loss = torch.logsumexp(logits_shifted, dim=-1) - target_logits
    #torch.logsumexp(x, dim=-1) = log(sum(exp(x), dim=-1))
    return loss.mean()

class SGD(torch.optim.Optimizer):
    def __init__(self, params, lr=1e-3):
        if lr < 0:
            raise ValueError(f"Invalid learning rate: {lr}")
        defaults = {"lr": lr}
        super().__init__(params, defaults)

    def step(self, closure: Optional[Callable] = None):
        loss = None if closure is None else closure()
        for group in self.param_groups:
            lr = group["lr"] # Get the learning rate.
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p] # Get state associated with p.
                t = state.get("t", 0) # Get iteration number from the state, or 0.
                grad = p.grad.data # Get the gradient of loss with respect to p.
                p.data -= lr / math.sqrt(t + 1) * grad # Update weight tensor in-place.
                state["t"] = t + 1 # Increment iteration number.
        return loss
    
class AdamW(torch.optim.Optimizer):#This code is not implemented by myself. Thank you Cursor.
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.01):
        if lr < 0:
            raise ValueError(f"Invalid learning rate: {lr}")
        defaults = {
            'lr': lr,
            'betas': betas,
            'eps': eps,
            'weight_decay': weight_decay
            }
        super().__init__(params, defaults)
    
    def step(self, closure: Optional[Callable] = None):
        loss = None if closure is None else closure()
        for group in self.param_groups:
            for p in group['params']:
                if p.grad is None:
                    continue
                lr = group['lr']
                beta1, beta2 = group['betas']
                eps = group['eps']
                weight_decay = group['weight_decay']
                state = self.state[p]
                if len(state) == 0:
                    state['t'] = 0
                    state['m'] = torch.zeros_like(p.data)
                    state['v'] = torch.zeros_like(p.data)
                state['t'] += 1
                t = state['t']

                g = p.grad.data
                m, v = state['m'], state['v']

                alpha_t = lr * math.sqrt(1 - beta2**t) / (1 - beta1**t)
                p.data.mul_(1 - lr * weight_decay)
                m.mul_(beta1).add_(g, alpha=1 - beta1)
                v.mul_(beta2).addcmul_(g, g, value=1 - beta2)
                p.data.addcdiv_(m, v.sqrt() + eps, value=-alpha_t)
        return loss

def learning_rate_schedule(t, alpha_max, alpha_min, T_w, T_c):
    if t < T_w:
        return (t/T_w) * alpha_max
    if t >= T_w and t <= T_c:
        return alpha_min + 0.5 * (1 + math.cos((t - T_w)*math.pi / (T_c - T_w))) * (alpha_max - alpha_min)
    else: 
        return alpha_min
    
def gradient_clipping(params, M, eps=1e-6):
    total_norm_sq = 0.0
    for p in params:
        if p.grad is not None:
            total_norm_sq += p.grad.data.norm(2).item() ** 2
    total_norm = math.sqrt(total_norm_sq)
    if total_norm > M: 
        scale = M / (total_norm + eps)
        for p in params:
            if p.grad is not None:  #Necessary.
                p.grad.mul_(scale)
#It's a good code to learn the 'params' data in PyTorch.

def data_loading(x, batch_size, context_length, device):
    n = len(x)
    starts = np.random.randint(0, n-context_length, size=batch_size)

    input_seq = torch.stack([
        torch.tensor(x[s:s+context_length], dtype=torch.long) for s in starts
    ])

    targets = torch.stack([
        torch.tensor(x[s+1:s+1+context_length], dtype=torch.long) for s in starts
    ])

    return input_seq.to(device), targets.to(device)

def save_checkpoint(model, optimizer, iteration, out):
    saved_dict = {
        'model': model.state_dict(),
        'optimizer': optimizer.state_dict(),
        'iteration': iteration
    }
    torch.save(saved_dict, out)

def load_checkpoint(src, model, optimizer):
    load_dict = torch.load(src)
    model.load_state_dict(load_dict['model'])
    optimizer.load_state_dict(load_dict['optimizer'])
    iteration = load_dict['iteration']
    return iteration    
