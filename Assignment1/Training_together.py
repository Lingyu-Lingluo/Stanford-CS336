import torch
import torch.nn as nn

import numpy as np
import wandb
import argparse
import einops
import pickle
import os
import time
from multiprocessing import Pool
# pyrefly: ignore [missing-import]
from resources.pretokenization import find_chunk_boundaries
from BPE_multiprocess import train_BPE
from Tokenizer import tokenizer
from LM import Transformer_LM
from TrainingFunction import *

parser = argparse.ArgumentParser()
parser.add_argument('--text_path', type=str, default='resources/TinyStories_train.txt')
parser.add_argument('--valtext_path', type=str, default='resources/TinyStories_valid.txt')
parser.add_argument('--vocab_size', type=int, default=10000)
parser.add_argument('--special_tokens', type=list, default=['<|endoftext|>'])
parser.add_argument('--model_dtype', default=torch.float32)
parser.add_argument('--d_model', type=int, default=512)
parser.add_argument('--d_ff', type=int, default=1344)
parser.add_argument('--num_heads', type=int, default=16)
parser.add_argument('--theta', type=float, default=10000)
parser.add_argument('--context_length', type=int, default=256)
parser.add_argument('--num_layers', type=int, default=4)
parser.add_argument('--device', type=str, default='cpu')
parser.add_argument('--step', type=int, default=20000)#need fine-tuning
parser.add_argument('--batch_size', type=int, default=64)#need fine-tuning
parser.add_argument('--val_batches', type=int, default=50)
parser.add_argument('--alpha_max', type=float, default=1e-3)#need fine-tuning
parser.add_argument('--alpha_min', type=float, default=1e-5)#need fine-tuning
parser.add_argument('--T_w', type=int, default=500)#need fine-tuning
parser.add_argument('--T_c', type=int, default=19999)#need fine-tuning
parser.add_argument('--M', type=float, default=1.0)#need fine-tuning
parser.add_argument('--checkpoint_path', type=str, default='checkpoint/model/model.pt') 
parser.add_argument('--save_step', type=int, default=2000)
parser.add_argument('--val_step', type=int, default=500)
parser.add_argument('--resume', action='store_true')
parser.add_argument('--tokenize_log_every', type=int, default=1000,
                    help='Print tokenize progress every N documents (use 1 for every story)')
parser.add_argument('--num_processes', type=int, default=10)

def save_checkpoint_with_config(model, optimizer, iteration, out, args, vocab):
    checkpoint_dir = os.path.dirname(out)
    if checkpoint_dir:
        os.makedirs(checkpoint_dir, exist_ok=True)
    save_checkpoint(model=model, optimizer=optimizer, iteration=iteration, out=out)
    ckpt = torch.load(out, map_location='cpu')
    ckpt['config'] = {
        'd_model': args.d_model,
        'd_ff': args.d_ff,
        'num_heads': args.num_heads,
        'theta': args.theta,
        'vocab_size': len(vocab),
        'context_length': args.context_length,
        'num_layers': args.num_layers,
        'dtype': args.model_dtype,
    }
    torch.save(ckpt, out)

def tokenize_chunk(tokenizer, text_path, start, end):
    start_time = time.time()
    pid = os.getpid()
    with open(text_path, 'rb') as f:
        f.seek(start)
        chunk = f.read(end - start)
        chunk = chunk.decode('utf-8', errors='ignore')
    chunk_tokenized = tokenizer.encode(chunk)
    end_time = time.time()
    print(f'PID:{pid}. Tokenizing chunk from {start} to {end} took {end_time - start_time} seconds')
    np.save(f'checkpoint/temp/temp_chunk_{start}_to_{end}.npy', np.array(chunk_tokenized, dtype=np.uint16))

def tokenize_file_with_progress(tokenizer, text_path, num_processes):
    print(f'Tokenizing {text_path} ...', flush=True)
    with open(text_path, 'rb') as f:
        boundaries = find_chunk_boundaries(f, desired_num_chunks=num_processes, split_special_token=tokenizer.special_tokens[0].encode('utf-8'))
        functions = []
        for start, end in zip(boundaries[:-1], boundaries[1:]):
            if os.path.exists(f'checkpoint/temp/temp_chunk_{start}_to_{end}.npy'):
                print(f'Chunk from {start} to {end} already tokenized, skipping')
            else:
                functions.append((tokenizer, text_path, start, end)) 
        with Pool(processes=num_processes) as pool:
            pool.starmap(tokenize_chunk, functions)
    chunk_list = [np.load(f'checkpoint/temp/temp_chunk_{start}_to_{end}.npy') for start, end in zip(boundaries[:-1], boundaries[1:])]
    return np.concatenate(chunk_list)   

def validate(model, valset, batch_size, context_length, device, num_batches):
    model.eval()
    total_loss = 0
    with torch.no_grad():
        for i in range(num_batches):
            input_seq, target = data_loading(x=valset, batch_size=batch_size, context_length=context_length, device=device)
            output = model(input_seq)
            output = einops.rearrange(output, 'b l v -> (b l) v')
            target = einops.rearrange(target, 'b l -> (b l)')
            loss = cross_entropy(output, target)
            total_loss += loss.item()
    model.train()
    return total_loss / num_batches

def train(args):
    start_time = time.time()
    wandb_config = vars(args).copy()
    wandb_config['model_config'] = {
        'd_model': args.d_model,
        'd_ff': args.d_ff,
        'num_heads': args.num_heads,
        'theta': args.theta,
        'vocab_size': args.vocab_size,
        'context_length': args.context_length,
        'num_layers': args.num_layers,
        'dtype': str(args.model_dtype),
    }
    wandb.init(project='Assignment1', name='Training_together', config=wandb_config)

    #Pre-main program
    if os.path.exists('checkpoint/vocab.pkl') and os.path.exists('checkpoint/merges.pkl'):
        with open('checkpoint/vocab.pkl', 'rb') as f:
            vocab = pickle.load(f)
        with open('checkpoint/merges.pkl', 'rb') as f: 
            merges_record = pickle.load(f)
    else:
        vocab, merges_record = train_BPE(
            input_path=args.text_path, vocab_size=args.vocab_size, special_tokens=args.special_tokens
        )
        with open('checkpoint/vocab.pkl', 'wb') as f:
            pickle.dump(vocab, f)
        with open('checkpoint/merges.pkl', 'wb') as f:
            pickle.dump(merges_record, f)

    wandb.config.update({
        'vocab_size': len(vocab),
        'merges_size': len(merges_record),
        'num_special_tokens': len(args.special_tokens),
    })

    my_tokenizer = tokenizer(vocab=vocab, merges=merges_record, special_tokens=args.special_tokens)
    if os.path.exists('checkpoint/trainset.npy') and os.path.exists('checkpoint/valset.npy'):
        trainset = np.load('checkpoint/trainset.npy', mmap_mode='r')
        valset = np.load('checkpoint/valset.npy', mmap_mode='r')
    else:
        os.makedirs('checkpoint', exist_ok=True)
        trainset = tokenize_file_with_progress(
            my_tokenizer, args.text_path, args.num_processes
        )
        np.save('checkpoint/trainset.npy', trainset)
        trainset = np.load('checkpoint/trainset.npy', mmap_mode='r')
        valset = tokenize_file_with_progress(
            my_tokenizer, args.valtext_path, args.num_processes
        )
        np.save('checkpoint/valset.npy', valset)
        valset = np.load('checkpoint/valset.npy', mmap_mode='r')

    #Initialize the model
    model = Transformer_LM(
        d_model=args.d_model,
        d_ff=args.d_ff, 
        num_heads=args.num_heads, 
        theta=args.theta, 
        vocab_size=len(vocab), 
        context_length=args.context_length,
        num_layers=args.num_layers,
        device=args.device,
        dtype=args.model_dtype)

    optimizer = AdamW(params=model.parameters())
    
    start_step = 0
    if os.path.exists(args.checkpoint_path) and args.resume:
        start_step = load_checkpoint(src=args.checkpoint_path, model=model, optimizer=optimizer)
        
    #Main training program
    for i in range(start_step, args.step):
        input_seq, target = data_loading(x=trainset, batch_size=args.batch_size, context_length=args.context_length, device=args.device)
        output = model(input_seq)
        output = einops.rearrange(output, 'b l v -> (b l) v')
        target = einops.rearrange(target, 'b l -> (b l)')
        loss = cross_entropy(output, target)
        schedule = learning_rate_schedule(t=i, alpha_max=args.alpha_max, alpha_min=args.alpha_min, T_w=args.T_w, T_c=args.T_c)
        optimizer.param_groups[0]['lr'] = schedule

        wandb.log({
            'loss': loss.item(),
            'lr': schedule,
            'wall_time': time.time() - start_time
        },
        step=i+1)
        print(f'Step {i+1}, Loss: {loss.item()}')

        optimizer.zero_grad()
        loss.backward()
        gradient_clipping(params=model.parameters(), M=args.M)
        optimizer.step()
        if (i+1) % args.save_step == 0:
            save_checkpoint_with_config(
                model=model, optimizer=optimizer, iteration=i+1,
                out=args.checkpoint_path, args=args, vocab=vocab,
            )

        if (i+1) % args.val_step == 0:
            val_loss = validate(model=model, valset=valset, batch_size=args.batch_size, context_length=args.context_length, device=args.device, num_batches=args.val_batches)
            wandb.log({
                'val_loss': val_loss,
                'wall_time': time.time() - start_time
            },
            step=i+1)
            print(f'Step {i+1}, Validation Loss: {val_loss}')

    if args.step > start_step:
        save_checkpoint_with_config(
            model=model, optimizer=optimizer, iteration=args.step,
            out=args.checkpoint_path, args=args, vocab=vocab,
        )

    if os.path.exists(args.checkpoint_path):
        artifact = wandb.Artifact(
            name=f'lm-checkpoint-{args.step}',
            type='model',
            description='Final Transformer LM checkpoint',
        )
        artifact.add_file(args.checkpoint_path, name='model.pt')
        wandb.log_artifact(artifact)
        print(f'Uploaded final checkpoint to W&B: {args.checkpoint_path}', flush=True)
        os.remove(args.checkpoint_path)

    print(f'Training completed in {time.time() - start_time} seconds')
    wandb.finish()
    
if __name__ == '__main__':
    args = parser.parse_args()
    train(args)