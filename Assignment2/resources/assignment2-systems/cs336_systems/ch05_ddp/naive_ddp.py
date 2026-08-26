import torch
import torch.distributed as dist
from torch import nn


class DDP(nn.Module):
    def __init__(self, module: nn.Module):
        super().__init__()
        self.module = module
        for param in self.module.parameters():
            dist.broadcast(param.data, src=0)
            
    def finish_gradient_synchronization(self):
        world_size = dist.get_world_size()
        seen = set()
        for param in self.module.parameters():
            if param.grad is None:
                continue
            if id(param) in seen:
                continue
            seen.add(id(param))
            dist.all_reduce(param.grad, op=dist.ReduceOp.SUM, async_op=False)
            param.grad.div_(world_size)

    def forward(self, *args, **kwargs):
        return self.module(*args, **kwargs)

class DDP_flaten(nn.Module):
    def __init__(self, module: nn.Module):
        super().__init__()
        self.module = module
        for param in self.module.parameters():
            dist.broadcast(param.data, src=0)
            
    def finish_gradient_synchronization(self):
        flatten_list = []
        world_size = dist.get_world_size()
        seen = set()
        for param in self.module.parameters():
            if param.grad is None:
                continue
            if id(param) in seen:
                continue
            seen.add(id(param))
            flatten_list.append(param.grad)
        flatten_params = torch._utils._flatten_dense_tensors(flatten_list)
        dist.all_reduce(flatten_params, op=dist.ReduceOp.SUM, async_op=False)
        flatten_params.div_(world_size)
        unflatten_params = torch._utils._unflatten_dense_tensors(flatten_params, flatten_list)
        for orig_grad, synced_grad in zip(flatten_list, unflatten_params):
            orig_grad.copy_(synced_grad)

    def forward(self, *args, **kwargs):
        return self.module(*args, **kwargs)


