"""
Evaluate perplexity using your own training/validation data

Usage:
    # If you have a validation file
    python eval_on_your_data.py \
        --model_path checkpoint-1000 \
        --use_adaptive False \
        --data_file /path/to/validation.txt
    
    # Or use a sample from your training data
    python eval_on_your_data.py \
        --model_path checkpoint-1000 \
        --use_adaptive False \
        --use_training_data True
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
    """Load model"""
    print(f"\nLoading {'Adaptive' if use_adaptive else 'Fixed'} S²-Attn model...")
    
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
    print("✓ Model loaded\n")
    return model, tokenizer


def load_your_training_data(num_samples=100):
    """Load the same dataset you used for training"""
    print("Loading RedPajama validation data (same as training)...")
    
    try:
        # Use the same dataset as your training
        dataset = load_dataset("kanahia1/RedPajama-2B-Sample", split="train", streaming=True)
        
        # Take samples from the end (as pseudo-validation)
        texts = []
        for i, item in enumerate(dataset):
            if i >= num_samples:
                break
            if 'text' in item and len(item['text']) > 100:
                texts.append(item['text'])
        
        print(f"✓ Loaded {len(texts)} samples\n")
        return texts
    except Exception as e:
        print(f"Error: {e}")
        print("Please provide a validation file with --data_file")
        return []


def compute_perplexity(model, tokenizer, texts, max_length=2048):
    """Compute perplexity"""
    total_loss = 0.0
    total_tokens = 0
    
    print(f"Computing perplexity on {len(texts)} samples...")
    
    with torch.no_grad():
        for text in tqdm(texts, desc="PPL"):
            inputs = tokenizer(
                text,
                return_tensors="pt",
                max_length=max_length,
                truncation=True,
            ).to(model.device)
            
            if inputs["input_ids"].size(1) < 10:
                continue
            
            try:
                outputs = model(**inputs, labels=inputs["input_ids"])
                total_loss += outputs.loss.item() * inputs["input_ids"].size(1)
                total_tokens += inputs["input_ids"].size(1)
            except RuntimeError as e:
                print(f"Skipping sample due to error: {e}")
                continue
    
    if total_tokens == 0:
        return float('inf')
    
    avg_loss = total_loss / total_tokens
    perplexity = np.exp(avg_loss)
    
    return perplexity


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--use_adaptive", type=lambda x: x.lower() == 'true', default=False)
    parser.add_argument("--data_file", type=str, default=None, help="Path to validation file")
    parser.add_argument("--use_training_data", action='store_true', help="Use training dataset")
    parser.add_argument("--output", type=str, default="perplexity.json")
    parser.add_argument("--num_samples", type=int, default=100)
    parser.add_argument("--max_length", type=int, default=2048)
    
    args = parser.parse_args()
    
    print("="*80)
    print("PERPLEXITY EVALUATION")
    print("="*80)
    
    # Load model
    model, tokenizer = load_model(args.model_path, args.use_adaptive)
    
    # Load data
    if args.data_file:
        print(f"Loading from file: {args.data_file}")
        with open(args.data_file, 'r') as f:
            texts = [line.strip() for line in f if line.strip()][:args.num_samples]
    elif args.use_training_data:
        texts = load_your_training_data(args.num_samples)
    else:
        print("Error: Provide --data_file or --use_training_data")
        return
    
    if not texts:
        print("No data loaded. Exiting.")
        return
    
    # Compute perplexity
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
    
    print(f"\n{'='*80}")
    print(f"RESULTS")
    print(f"{'='*80}")
    print(f"Model:      {args.model_path}")
    print(f"Adaptive:   {args.use_adaptive}")
    print(f"Perplexity: {ppl:.4f}")
    print(f"Samples:    {len(texts)}")
    print(f"Output:     {args.output}")
    print(f"{'='*80}\n")


if __name__ == "__main__":
    main()