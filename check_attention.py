"""
Check if models are actually using different attention mechanisms
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import inspect

from llama_attn_replace import replace_llama_attn as replace_fixed
from llama_attn_replace_adaptive import replace_llama_attn as replace_adaptive


def check_attention_mechanism(model_path, use_adaptive, name):
    """Check what attention mechanism is actually being used"""
    
    print("\n" + "="*80)
    print(f"CHECKING: {name}")
    print("="*80 + "\n")
    
    # Set up attention
    if use_adaptive:
        print("Setting up: Adaptive S²-Attn")
        replace_adaptive(use_flash_attn=True, use_full=False, use_adaptive=True, inference=True)
    else:
        print("Setting up: Fixed S²-Attn")
        replace_fixed(use_flash_attn=True, use_full=False)
    
    # Load model
    print(f"Loading model: {model_path}")
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    
    model.eval()
    print("✓ Model loaded\n")
    
    # Check first layer
    first_layer = model.model.layers[0].self_attn
    
    print("Inspection:")
    print("-" * 80)
    
    # Check for adaptive_predictor
    has_predictor = hasattr(first_layer, 'adaptive_predictor')
    print(f"Has adaptive_predictor attribute: {has_predictor}")
    
    # Check the forward function
    forward_func = first_layer.forward
    forward_code = inspect.getsource(forward_func)
    
    # Look for key indicators
    has_adaptive_code = 'adaptive_predictor' in forward_code
    has_group_size_ratio = 'group_size_ratio' in forward_code
    has_shift_code = 'shift' in forward_code.lower()
    
    print(f"Forward function contains 'adaptive_predictor': {has_adaptive_code}")
    print(f"Forward function contains 'group_size_ratio': {has_group_size_ratio}")
    print(f"Forward function contains 'shift': {has_shift_code}")
    
    # Get function name
    func_name = forward_func.__name__ if hasattr(forward_func, '__name__') else "unknown"
    print(f"Forward function name: {func_name}")
    
    # Try to run a forward pass and see what happens
    print("\nTrying forward pass...")
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    test_input = tokenizer("Hello world", return_tensors="pt").to(model.device)
    
    try:
        with torch.no_grad():
            # Get hidden states
            hidden = model.model.embed_tokens(test_input.input_ids)
            
            # Try to call forward
            output = first_layer.forward(
                hidden,
                attention_mask=torch.ones_like(test_input.input_ids),
            )
            
            print("✓ Forward pass successful")
            
            # Check if predictor was called during forward
            if has_predictor and hasattr(first_layer, 'adaptive_predictor'):
                # Manually call predictor to see if it works
                try:
                    group_ratio, shift_ratio = first_layer.adaptive_predictor(hidden)
                    print(f"✓ Predictor callable: group_ratio={group_ratio:.4f}, shift_ratio={shift_ratio:.4f}")
                except Exception as e:
                    print(f"✗ Predictor not callable: {e}")
            
    except Exception as e:
        print(f"✗ Forward pass failed: {e}")
    
    return {
        'has_predictor': has_predictor,
        'has_adaptive_code': has_adaptive_code,
        'forward_func': func_name,
    }


def main():
    import sys
    
    if len(sys.argv) < 3:
        print("Usage: python check_attention.py <fixed_checkpoint> <adaptive_checkpoint>")
        print("\nExample:")
        print("  python check_attention.py \\")
        print("    path_to_saving_checkpoints/checkpoint-1000 \\")
        print("    path_to_saving_checkpoints_adaptive/checkpoint-1000")
        sys.exit(1)
    
    fixed_path = sys.argv[1]
    adaptive_path = sys.argv[2]
    
    # Check fixed
    results_fixed = check_attention_mechanism(fixed_path, False, "Fixed S²-Attn Model")
    
    # Clear cache
    import gc
    gc.collect()
    torch.cuda.empty_cache()
    
    # Check adaptive
    results_adaptive = check_attention_mechanism(adaptive_path, True, "Adaptive S²-Attn Model")
    
    # Compare
    print("\n" + "="*80)
    print("COMPARISON")
    print("="*80 + "\n")
    
    print("Attribute Comparison:")
    print(f"  Fixed has predictor:    {results_fixed['has_predictor']}")
    print(f"  Adaptive has predictor: {results_adaptive['has_predictor']}")
    
    print(f"\nForward Function:")
    print(f"  Fixed:    {results_fixed['forward_func']}")
    print(f"  Adaptive: {results_adaptive['forward_func']}")
    
    # Diagnosis
    print("\n" + "="*80)
    print("DIAGNOSIS")
    print("="*80 + "\n")
    
    if results_adaptive['has_predictor']:
        print("✅ Adaptive model HAS the predictor")
        print("   → Adaptive attention is available")
        if results_adaptive['has_adaptive_code']:
            print("   → Adaptive code is in forward function")
            print("   → Speed improvement is likely REAL")
        else:
            print("   ⚠️  But predictor is not being used in forward!")
            print("   → Predictor exists but is not called")
            print("   → Speed improvement has another cause")
    else:
        print("❌ Adaptive model DOES NOT have the predictor")
        print("   → Adaptive attention is NOT being used")
        print("   → Both models are using the same attention!")
        print("\n   Possible causes:")
        print("   1. Predictor was not saved during training")
        print("   2. Predictor is not being initialized in forward pass")
        print("   3. Model was trained without adaptive attention enabled")
        print("\n   The 83% speed difference has a DIFFERENT cause:")
        print("   • Different batch sizes or generation settings")
        print("   • GPU cache/warmup effects")
        print("   • Measurement artifact")
        print("\n   ⚠️  RECOMMENDATION:")
        print("   • Re-run benchmark with more controlled settings")
        print("   • Check training logs to verify predictor was trained")
        print("   • Ensure adaptive attention was properly enabled during training")


if __name__ == "__main__":
    main()