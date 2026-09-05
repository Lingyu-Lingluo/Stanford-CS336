from typing import Callable, Literal
import torch
import einops

def compute_rollout_rewards(
    reward_fn: Callable[[str, str], dict[str, float]], 
    rollout_responses: list[str], repeated_ground_truths: list[str], ) -> tuple[torch.Tensor, dict[str, float]]:

    rollout_batch_size = len(rollout_responses)

    raw_rewards = torch.zeros(rollout_batch_size)
    rewards = []
    for i in range(rollout_batch_size):
        rewards.append(reward_fn(rollout_responses[i], repeated_ground_truths[i]))
        raw_rewards[i] = rewards[-1]['reward']

    metadata = {
        'mean_total': raw_rewards.sum(-1) / rollout_batch_size,
        'mean_format': sum(reward['format_reward'] for reward in rewards) / rollout_batch_size,
        'mean_answer': sum(reward['answer_reward'] for reward in rewards) / rollout_batch_size
    }

    return raw_rewards, metadata

def compute_group_normalized_rewards(
    raw_rewards: torch.Tensor, 
    group_size: int, 
    baseline: Literal["mean", "none"] = "mean", 
    advantage_eps: float = 1e-6, 
    advantage_normalizer: Literal["std", "none", "mean"] = "std", ):
    metadata = dict()
    rewards = einops.rearrange(raw_rewards, '(roll_num group_size) -> roll_num group_size', group_size=group_size)

    if baseline == 'mean':
        group_mean = torch.mean(rewards, dim=-1).unsqueeze(-1)
    else: 
        group_mean = torch.zeros_like(rewards)

    metadata['group_mean'] = group_mean
    
    if advantage_normalizer == 'std':
        group_std = torch.std(rewards, dim=-1).unsqueeze(-1) + advantage_eps
    elif advantage_normalizer == 'mean':
        group_std = torch.mean(rewards, dim=-1).unsqueeze(-1) + advantage_eps
    else: 
        group_std = torch.ones_like(rewards)

    normalized_rewards = (rewards - group_mean) / group_std
    metadata['group_std'] = group_std

    advantages = einops.rearrange(normalized_rewards, 'roll_num group_size -> (roll_num group_size)', group_size=group_size)

    return advantages, metadata

def compute_policy_gradient_loss(
    raw_rewards_or_advantages: torch.Tensor, 
    policy_log_probs: torch.Tensor, 
    importance_reweighting_method: Literal["none", "noclip", "grpo", "gspo"] = "none", 
    old_log_probs: torch.Tensor | None = None, 
    cliprange: float | None = None, 
    response_mask: torch.Tensor | None = None, ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:

    metadata = dict()

    if importance_reweighting_method == 'none':
        per_token_advantages = raw_rewards_or_advantages if raw_rewards_or_advantages.ndim == 2 else raw_rewards_or_advantages.unsqueeze(-1)
        per_token_policy_gradient_loss = -per_token_advantages * policy_log_probs
    else: 
        raise NotImplementedError

    return per_token_policy_gradient_loss, metadata

def aggregate_loss_across_microbatch( 
    per_token_policy_gradient_loss: torch.Tensor, 
    mask: torch.Tensor, 
    loss_normalization: Literal["sequence", "constant"] = "sequence", 
    normalization_constant: int | None = None, ) -> torch.Tensor:

    if loss_normalization == 'sequence':
        total = (per_token_policy_gradient_loss * mask).sum(dim=-1)
        num = mask.sum(dim=-1)
        avg = total / num
        avg = torch.where(num == 0, torch.zeros_like(avg), avg)
        normalized_loss = avg.mean()
    else:
        normalized_loss = (per_token_policy_gradient_loss * mask).sum() / normalization_constant

    return normalized_loss