import torch
from torch.optim import Optimizer
from typing import Callable, Literal
from transformers import PreTrainedModel, PreTrainedTokenizer

from cs336_alignment.scripts.utils import get_response_log_probs, tokenize_prompt_and_output
from cs336_alignment.scripts.grpo_utils import (
    aggregate_loss_across_microbatch,
    compute_group_normalized_rewards,
    compute_policy_gradient_loss,
    compute_rollout_rewards,
)

def grpo_train_step( 
    model: PreTrainedModel, 
    tokenizer: PreTrainedTokenizer, 
    optimizer: Optimizer, 
    gradient_accumulation_steps: int, 
    max_grad_norm: float | None, 
    reward_fn: Callable[[str, str], dict[str, float]], 
    repeated_prompts: list[str], 
    rollout_responses: list[str], 
    repeated_ground_truths: list[str], 
    group_size: int, # Reward normalization 
    baseline: Literal["mean", "none"] = "mean", 
    advantage_eps: float = 1e-6, 
    advantage_normalizer: Literal["std", "none", "mean"] = "std", 
    # Importance reweighting and clipping 
    importance_reweighting_method: Literal["none", "noclip", "grpo", "gspo"] = "none", 
    old_log_probs: torch.Tensor | None = None, 
    cliprange: float | None = None, 
    # Loss normalization 
    loss_normalization: Literal["sequence", "constant"] = "sequence", 
    normalization_constant: int | None = None, ) -> tuple[torch.Tensor, dict[str, torch.Tensor | float]]:

    metadata = dict()

    microbatch_size = len(repeated_prompts) // gradient_accumulation_steps

    tokenized_result = tokenize_prompt_and_output(repeated_prompts, rollout_responses, tokenizer)

    total_loss = 0.0
    entropy_sum = 0.0
    entropy_count = 0.0

    rollout_rewards, reward_metadata = compute_rollout_rewards(reward_fn, rollout_responses, repeated_ground_truths)
    group_normalized_rewards, _ = compute_group_normalized_rewards(rollout_rewards, group_size, baseline, advantage_eps, advantage_normalizer)

    for i in range(0, len(repeated_prompts), microbatch_size):
        input_microbatch = tokenized_result['input_ids'][i:i+microbatch_size]
        label_microbatch = tokenized_result['labels'][i:i+microbatch_size]
        response_mask = tokenized_result['response_mask'][i:i+microbatch_size]

        log_prob_out = get_response_log_probs(model, input_microbatch, label_microbatch, True)
        log_probs = log_prob_out['log_probs']
        token_entropy = log_prob_out['token_entropy']
        entropy_sum = entropy_sum + (token_entropy * response_mask).sum()
        entropy_count = entropy_count + response_mask.sum()
        group_normalized_rewards_microbatch = group_normalized_rewards[i:i+microbatch_size]
        per_token_policy_gradient_loss, _ = compute_policy_gradient_loss(group_normalized_rewards_microbatch, log_probs, importance_reweighting_method, old_log_probs, cliprange, response_mask)

        aggregated_loss = aggregate_loss_across_microbatch(per_token_policy_gradient_loss, response_mask, loss_normalization, normalization_constant)
        aggregated_loss = aggregated_loss / gradient_accumulation_steps
        total_loss += aggregated_loss
        aggregated_loss.backward()

    metadata['loss'] = total_loss.detach()
    metadata['grad_norm'] = torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm) if max_grad_norm is not None else torch.nn.utils.clip_grad_norm_(model.parameters(), float('inf'))
    metadata['token_entropy'] = entropy_sum / entropy_count if entropy_count > 0 else torch.tensor(0.0)
    metadata['reward'] = reward_metadata['mean_total']
    metadata['format_reward'] = reward_metadata['mean_format']
    optimizer.step()
    optimizer.zero_grad()

    return total_loss, metadata