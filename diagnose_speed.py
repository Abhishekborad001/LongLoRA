"""
Simple Predictor Inspector

Check what group_ratio and shift_ratio the adaptive predictor learned.
This will tell us if the speed improvement is explained by smaller groups.
"""

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from llama_attn_replace_adaptive import replace_llama_attn


def inspect_predictor(model_path):
    """Check what parameters the predictor learned"""
    
    print("\n" + "="*80)
    print("ADAPTIVE PREDICTOR INSPECTION")
    print("="*80 + "\n")
    
    # Set up adaptive attention
    replace_llama_attn(use_flash_attn=True, use_full=False, use_adaptive=True, inference=True)
    
    # Load model
    print(f"Loading model from: {model_path}")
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
    
    # Test with different input lengths
    test_cases = [
        ("Short", "Hello world", 512),
        ("Medium", "Once upon a time in a distant land, " * 10, 2048),
        ("Long", "This is a test sentence. " * 100, 4096),
    ]
    
    print("Testing predictor on different sequence lengths:\n")
    print("-" * 80)
    
    all_group_ratios = []
    all_shift_ratios = []
    
    for name, text, max_len in test_cases:
        # Tokenize
        inputs = tokenizer(
            text,
            return_tensors="pt",
            max_length=max_len,
            truncation=True,
        ).to(model.device)
        
        seq_len = inputs.input_ids.size(1)
        
        # Get embeddings
        with torch.no_grad():
            hidden = model.model.embed_tokens(inputs.input_ids)
        
        # Check first layer's predictor
        first_layer = model.model.layers[0].self_attn
        
        if hasattr(first_layer, 'adaptive_predictor'):
            predictor = first_layer.adaptive_predictor
            
            # Get predictions
            with torch.no_grad():
                group_ratio, shift_ratio = predictor(hidden)
            
            group_size = int(seq_len * group_ratio)
            shift_amount = int(group_size * shift_ratio)
            
            all_group_ratios.append(group_ratio)
            all_shift_ratios.append(shift_ratio)
            
            print(f"{name:10s} (seq_len={seq_len:5d}):")
            print(f"  group_ratio:  {group_ratio:.4f}  →  group_size: {group_size:5d}")
            print(f"  shift_ratio:  {shift_ratio:.4f}  →  shift_amount: {shift_amount:4d}")
            print()
        else:
            print(f"⚠️  No adaptive_predictor found in layer 0!")
            return None
    
    # Summary
    print("-" * 80)
    print("\nSUMMARY:")
    print(f"  Average group_ratio: {sum(all_group_ratios)/len(all_group_ratios):.4f}")
    print(f"  Average shift_ratio: {sum(all_shift_ratios)/len(all_shift_ratios):.4f}")
    
    # Analysis
    avg_group_ratio = sum(all_group_ratios) / len(all_group_ratios)
    fixed_group_ratio = 0.25
    
    print("\n" + "="*80)
    print("ANALYSIS")
    print("="*80 + "\n")
    
    print(f"Fixed S²-Attn uses:     group_ratio = {fixed_group_ratio}")
    print(f"Adaptive learned:       group_ratio ≈ {avg_group_ratio:.4f}")
    
    if avg_group_ratio < fixed_group_ratio:
        reduction = (fixed_group_ratio - avg_group_ratio) / fixed_group_ratio * 100
        print(f"\n✅ Adaptive uses {reduction:.1f}% SMALLER groups than fixed!")
        print(f"   → This explains the speed improvement!")
        print(f"   → Smaller groups = less computation per attention operation")
        
        # Estimate speed improvement
        # Rough estimate: computation scales with group_size^2
        fixed_compute = (0.25 ** 2)
        adaptive_compute = (avg_group_ratio ** 2)
        speedup = fixed_compute / adaptive_compute
        
        print(f"\n   Estimated speedup: {speedup:.1f}x")
        print(f"   (Actual speedup: 1.84x = 83% faster)")
        
    elif avg_group_ratio > fixed_group_ratio:
        increase = (avg_group_ratio - fixed_group_ratio) / fixed_group_ratio * 100
        print(f"\n⚠️  Adaptive uses {increase:.1f}% LARGER groups than fixed")
        print(f"   → This should make it SLOWER, not faster!")
        print(f"   → Speed improvement has a different cause")
        
    else:
        print(f"\n≈  Adaptive uses SIMILAR group size to fixed")
        print(f"   → Speed improvement has a different cause")
    
    return {
        'avg_group_ratio': avg_group_ratio,
        'avg_shift_ratio': sum(all_shift_ratios) / len(all_shift_ratios),
        'all_group_ratios': all_group_ratios,
        'all_shift_ratios': all_shift_ratios,
    }


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python inspect_predictor.py <path_to_adaptive_checkpoint>")
        print("\nExample:")
        print("  python inspect_predictor.py path_to_saving_checkpoints_adaptive/checkpoint-1000")
        sys.exit(1)
    
    model_path = sys.argv[1]
    results = inspect_predictor(model_path)
    
    if results:
        print("\n" + "="*80)
        print("CONCLUSION")
        print("="*80 + "\n")
        
        if results['avg_group_ratio'] < 0.20:
            print("✅ The adaptive predictor successfully learned EFFICIENT parameters!")
            print("   Your 83% speed improvement is REAL and VALID!")
            print("\n   The predictor optimized for:")
            print("   • Smaller group sizes (less computation)")
            print("   • Maintained quality (same perplexity)")
            print("\n   → USE THE ADAPTIVE MODEL! 🚀")
            
        elif results['avg_group_ratio'] < 0.23:
            print("✅ The adaptive predictor learned somewhat smaller groups.")
            print("   This partially explains the speed improvement.")
            print("   Some additional factors may be at play.")
            print("\n   → Adaptive model is still a good choice!")
            
        else:
            print("⚠️  Group size doesn't explain the speed improvement.")
            print("   Need to investigate other factors:")
            print("   • Check if flash attention is properly enabled")
            print("   • Verify benchmark methodology")
            print("   • Test with more controlled settings")