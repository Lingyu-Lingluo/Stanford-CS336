import torch
from torch.nn.utils.rnn import pad_sequence
import torch.nn.functional as F 
from transformers import PreTrainedTokenizer, PreTrainedModel

from pathlib import Path
SCRIPT_DIR = Path(__file__).resolve().parent 
PROJECT_ROOT = SCRIPT_DIR.parent.parent

from cs336_alignment.checkpoint import get_model_and_tokenizer

def tokenize_prompt_and_output(
    prompt_strs: list[str], 
    output_strs: list[str], 
    tokenizer: PreTrainedTokenizer,) -> dict[str, torch.Tensor]:

    batch_size = len(prompt_strs)

    tokenized_prompt = [torch.tensor(tokenizer(prompt)['input_ids'], dtype=torch.long) for prompt in prompt_strs]
    tokenized_output = [torch.tensor(tokenizer(output)['input_ids'], dtype=torch.long) for output in output_strs]
    tokenized_sequence = [torch.cat([prompt, output], dim=-1) for prompt, output in zip(tokenized_prompt, tokenized_output)]

    padded_sequence = pad_sequence(tokenized_sequence, batch_first=True)
    input_ids = padded_sequence[:, :-1]
    labels = padded_sequence[:, 1:]

    response_mask = torch.zeros(batch_size, labels.shape[1])
    for i in range(batch_size):
        output_index = len(tokenized_prompt[i]) - 1
        response_mask[i, output_index:output_index+len(tokenized_output[i])] = torch.ones(len(tokenized_output[i]))
    return {
        'input_ids': input_ids,
        'labels': labels,
        'response_mask': response_mask
    }


def get_response_log_probs(
    model: PreTrainedModel,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    return_token_entropy: bool = False,) -> dict[str, torch.Tensor]:
    logits = model(input_ids).logits

    log_probs_vocab = F.log_softmax(logits, dim=-1)
    labels = labels.unsqueeze(-1)
    log_probs = (torch.gather(log_probs_vocab, -1, labels)).squeeze(-1)
    result = {'log_probs': log_probs}

    if return_token_entropy:
        token_entropy = -log_probs_vocab * torch.exp(log_probs_vocab)
        token_entropy = (torch.sum(token_entropy, dim=-1))
        result['token_entropy'] = token_entropy

    return result











if __name__ == '__main__':
    output_dir = PROJECT_ROOT/'models'
    model, tokenizer = get_model_and_tokenizer(
        model_id_or_dir=output_dir if output_dir.exists() else 'allenai/OLMo-2-0425-1B',
        device=torch.device('cuda:0')
        )
    model.save_pretrained(save_directory=output_dir)
    tokenizer.save_pretrained(save_directory=output_dir)

