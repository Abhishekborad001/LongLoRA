"""
Simple Perplexity Evaluation

Compute perplexity of a model on evaluation data.

Usage:
    python eval_perplexity.py \
        --model_path checkpoint-1000 \
        --use_adaptive True \
        --eval_file data.txt \
        --output results.json
"""

import argparse
import json
import torch
import numpy as np
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM
from datasets import load_dataset

from llama_attn_replace import replace_llama_attn as replace_fixed
from llama_attn_replace_adaptive import replace_llama_attn as replace_adaptive


def load_model(model_path, use_adaptive):
    """Load model with correct attention mechanism"""
    print(f"Loading model: {model_path}")
    print(f"Adaptive: {use_adaptive}")
    
    if use_adaptive:
        replace_adaptive(True, False, True, inference=True)
    else:
        replace_fixed(True, False)
    
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    model.eval()
    return model, tokenizer


def compute_perplexity(model, tokenizer, texts, max_length=2048):
    """Compute perplexity on list of texts"""
    total_loss = 0.0
    total_tokens = 0
    
    with torch.no_grad():
        for text in tqdm(texts, desc="Computing PPL"):
            inputs = tokenizer(
                text,
                return_tensors="pt",
                max_length=max_length,
                truncation=True,
            ).to(model.device)
            
            outputs = model(**inputs, labels=inputs["input_ids"])
            total_loss += outputs.loss.item() * inputs["input_ids"].size(1)
            total_tokens += inputs["input_ids"].size(1)
    
    avg_loss = total_loss / total_tokens
    perplexity = np.exp(avg_loss)
    
    return perplexity


def load_eval_data(eval_file, num_samples=200):
    """Load evaluation data"""
    if eval_file:
        with open(eval_file, 'r') as f:
            texts = [line.strip() for line in f if line.strip()]
        return texts[:num_samples]
    else:
        # Use C4 validation
        dataset = load_dataset("c4", "en", split="validation", streaming=True)
        return [item['text'] for item, _ in zip(dataset, range(num_samples))]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--use_adaptive", type=bool, default=False)
    parser.add_argument("--eval_file", type=str, default=None)
    parser.add_argument("--output", type=str, default="perplexity.json")
    parser.add_argument("--num_samples", type=int, default=200)
    parser.add_argument("--max_length", type=int, default=2048)
    
    args = parser.parse_args()
    
    # Load model
    model, tokenizer = load_model(args.model_path, args.use_adaptive)
    
    # Load data
    print(f"\nLoading evaluation data...")
    texts = load_eval_data(args.eval_file, args.num_samples)
    print(f"Loaded {len(texts)} samples")
    
    # Compute perplexity
    print(f"\nComputing perplexity...")
    ppl = compute_perplexity(model, tokenizer, texts, args.max_length)
    
    # Save results
    results = {
        'model_path': args.model_path,
        'use_adaptive': args.use_adaptive,
        'perplexity': float(ppl),
        'num_samples': len(texts),
        'max_length': args.max_length,
    }
    
    with open(args.output, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n{'='*60}")
    print(f"Perplexity: {ppl:.4f}")
    print(f"Results saved to: {args.output}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()