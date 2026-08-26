import torch
from Tokenizer import tokenizer
from LM import Transformer_LM
from Function import softmax_temp

def top_p_filter(probs, top_p):
    if top_p >= 1:
        return probs

    sorted_probs, sorted_indices = torch.sort(probs, descending=True)
    cumsum = torch.cumsum(sorted_probs, dim=-1)# a useful function
    cutoff = torch.searchsorted(cumsum, top_p).item()# another useful function

    filtered = torch.zeros_like(sorted_probs)
    nucleus = sorted_probs[:cutoff+1]
    filtered[:cutoff+1] = nucleus / nucleus.sum()

    out = torch.zeros_like(probs)
    out.scatter_(0, sorted_indices, filtered)# a useful function to use the indices automatically
    return out

def decoding(
        max_tokens, temperature, prompt, top_p, 
        model_path='checkpoint/model/model.pt',
        special_tokens=['<|endoftext|>'], 
        vocab_path='checkpoint/vocab.pkl',
        merges_path='checkpoint/merges.pkl',
        device='cpu',
        ): 
    
    my_tokenizer = tokenizer.from_files(vocab_path, merges_path, special_tokens)
    special_tokens_ids = []
    for i in special_tokens:
        special_tokens_ids.append(my_tokenizer.encode(i)[0])
    prompt_ids = torch.tensor([my_tokenizer.encode(prompt)], device=device, dtype=torch.long)
    ckpt = torch.load(model_path, map_location=device)
    config = ckpt['config']
    model = Transformer_LM(
        d_model=config['d_model'], 
        d_ff=config['d_ff'],
        num_heads=config['num_heads'],
        theta=config['theta'],
        vocab_size=config['vocab_size'],
        context_length=config['context_length'],
        num_layers=config['num_layers'],
        dtype=config['dtype'],
        device=device
        )
    model.load_state_dict(ckpt['model'])

    model.eval()
    generated = 0
    while generated < max_tokens:
        LM_output = model(prompt_ids[ : , -config['context_length'] : ])
        logits = LM_output[0, -1, :]
        probs = softmax_temp(logits, dimension_i=-1, temperature=temperature)
        probs = top_p_filter(probs, top_p)
        next_token = torch.multinomial(probs, num_samples=1).view(1, 1)# a useful function for sampling
        prompt_ids = torch.cat([prompt_ids, next_token], dim=-1)
        if next_token.item() in special_tokens_ids:
            break
        generated += 1

    return my_tokenizer.decode(prompt_ids[0].tolist())