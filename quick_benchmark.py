"""
Quick Benchmark: Fast comparison of two models

Usage:
    python quick_benchmark.py \
        --model_fixed path/to/checkpoint-1000 \
        --model_adaptive path/to/checkpoint-1000_adaptive \
        --prompt "Once upon a time"
"""

import argparse
import time
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

from llama_attn_replace import replace_llama_attn as replace_fixed
from llama_attn_replace_adaptive import replace_llama_attn as replace_adaptive


def load_model(model_path, use_adaptive=False):
    """Load model with appropriate attention mechanism"""
    print(f"\n{'='*60}")
    print(f"Loading {'Adaptive' if use_adaptive else 'Fixed'} S²-Attn model...")
    print(f"{'='*60}")
    
    # Set up attention
    if use_adaptive:
        replace_adaptive(use_flash_attn=True, use_full=False, use_adaptive=True, inference=True)
    else:
        replace_fixed(use_flash_attn=True, use_full=False)
    
    # Load model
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


def quick_benchmark(model, tokenizer, prompt, device="cuda"):
    """Run quick benchmark on a model"""
    
    # Prepare input
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    
    # Measure generation speed
    torch.cuda.synchronize()
    start = time.time()
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=50,
            do_sample=True,
            temperature=0.7,
            pad_token_id=tokenizer.eos_token_id,
        )
    
    torch.cuda.synchronize()
    elapsed = time.time() - start
    
    # Decode output
    generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    num_tokens = len(outputs[0]) - len(inputs.input_ids[0])
    tokens_per_sec = num_tokens / elapsed
    
    # Measure memory
    memory_mb = torch.cuda.max_memory_allocated() / 1024 / 1024
    
    return {
        'generated_text': generated_text,
        'num_tokens': num_tokens,
        'time_sec': elapsed,
        'tokens_per_sec': tokens_per_sec,
        'memory_mb': memory_mb,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_fixed", type=str, required=True)
    parser.add_argument("--model_adaptive", type=str, required=True)
    parser.add_argument("--prompt", type=str, default="Once upon a time in a distant land,")
    
    args = parser.parse_args()
    
    print("\n" + "="*80)
    print("QUICK BENCHMARK COMPARISON")
    print("="*80)
    print(f"\nPrompt: {args.prompt}\n")
    
    # Benchmark Fixed
    print("\n[1/2] Benchmarking Fixed S²-Attn...")
    model_fixed, tokenizer_fixed = load_model(args.model_fixed, use_adaptive=False)
    torch.cuda.reset_peak_memory_stats()
    results_fixed = quick_benchmark(model_fixed, tokenizer_fixed, args.prompt)
    
    print(f"Generated: {results_fixed['generated_text'][:100]}...")
    print(f"Speed: {results_fixed['tokens_per_sec']:.2f} tokens/sec")
    print(f"Memory: {results_fixed['memory_mb']:.2f} MB")
    
    del model_fixed, tokenizer_fixed
    torch.cuda.empty_cache()
    
    # Benchmark Adaptive
    print("\n[2/2] Benchmarking Adaptive S²-Attn...")
    model_adaptive, tokenizer_adaptive = load_model(args.model_adaptive, use_adaptive=True)
    torch.cuda.reset_peak_memory_stats()
    results_adaptive = quick_benchmark(model_adaptive, tokenizer_adaptive, args.prompt)
    
    print(f"Generated: {results_adaptive['generated_text'][:100]}...")
    print(f"Speed: {results_adaptive['tokens_per_sec']:.2f} tokens/sec")
    print(f"Memory: {results_adaptive['memory_mb']:.2f} MB")
    
    # Comparison
    print("\n" + "="*80)
    print("COMPARISON")
    print("="*80)
    
    speed_diff = (results_adaptive['tokens_per_sec'] - results_fixed['tokens_per_sec']) / results_fixed['tokens_per_sec'] * 100
    memory_diff = results_adaptive['memory_mb'] - results_fixed['memory_mb']
    
    print(f"\n📊 Speed:")
    print(f"  Fixed:    {results_fixed['tokens_per_sec']:.2f} tok/s")
    print(f"  Adaptive: {results_adaptive['tokens_per_sec']:.2f} tok/s")
    print(f"  → Difference: {speed_diff:+.2f}%")
    
    print(f"\n💾 Memory:")
    print(f"  Fixed:    {results_fixed['memory_mb']:.2f} MB")
    print(f"  Adaptive: {results_adaptive['memory_mb']:.2f} MB")
    print(f"  → Difference: {memory_diff:+.2f} MB")
    
    print("\n" + "="*80)
    
    if abs(speed_diff) < 5:
        print("✅ Speed impact is minimal (< 5%)")
    else:
        print(f"⚠️  Speed impact: {speed_diff:.1f}%")
    
    print()


if __name__ == "__main__":
    main()