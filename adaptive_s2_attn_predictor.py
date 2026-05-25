"""
Adaptive S²-Attn Predictor Module

This module implements a trainable MLP that predicts dynamic group_ratio and shift_ratio
parameters for the Shifted Sparse Attention mechanism based on the content of hidden states.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class AdaptiveS2AttnPredictor(nn.Module):
    """
    A small trainable MLP that predicts group_ratio and shift_ratio from mean-pooled hidden states.
    
    Args:
        hidden_size: Dimension of the hidden states (e.g., 4096 for LLaMA models)
        mlp_hidden_size: Size of the hidden layer in the MLP (default: 256)
        group_ratio_min: Minimum value for group_ratio (default: 0.1)
        group_ratio_max: Maximum value for group_ratio (default: 0.5)
        shift_ratio_min: Minimum value for shift_ratio (default: 0.25)
        shift_ratio_max: Maximum value for shift_ratio (default: 0.75)
    """
    
    def __init__(
        self,
        hidden_size: int,
        mlp_hidden_size: int = 256,
        group_ratio_min: float = 0.1,
        group_ratio_max: float = 0.5,
        shift_ratio_min: float = 0.25,
        shift_ratio_max: float = 0.75,
    ):
        super().__init__()
        
        self.hidden_size = hidden_size
        self.group_ratio_min = group_ratio_min
        self.group_ratio_max = group_ratio_max
        self.shift_ratio_min = shift_ratio_min
        self.shift_ratio_max = shift_ratio_max
        
        # Small MLP: hidden_size -> mlp_hidden_size -> 2 outputs (group_ratio, shift_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, mlp_hidden_size),
            nn.ReLU(),
            nn.Linear(mlp_hidden_size, 2),  # 2 outputs: group_ratio, shift_ratio
        )
        
        # Initialize to produce reasonable default values
        self._init_weights()
    
    def _init_weights(self):
        """Initialize weights to produce values near the middle of the valid ranges."""
        # Initialize the final layer to output values that map to the middle of ranges
        nn.init.zeros_(self.mlp[-1].weight)
        # Bias initialization for middle values after sigmoid
        # sigmoid(0) = 0.5, which maps to the middle of each range
        nn.init.zeros_(self.mlp[-1].bias)
    
    def forward(self, hidden_states: torch.Tensor) -> tuple[float, float]:
        """
        Predict group_ratio and shift_ratio from hidden states.
        
        Args:
            hidden_states: Tensor of shape [bsz, seq_len, hidden_size]
        
        Returns:
            group_ratio: Float in [group_ratio_min, group_ratio_max]
            shift_ratio: Float in [shift_ratio_min, shift_ratio_max]
        """
        # Mean pool across sequence length and batch dimensions
        # [bsz, seq_len, hidden_size] -> [hidden_size]
        pooled = hidden_states.mean(dim=(0, 1))
        
        # Pass through MLP
        # [hidden_size] -> [2]
        logits = self.mlp(pooled)
        
        # Apply sigmoid to get values in [0, 1], then scale to target ranges
        probs = torch.sigmoid(logits)
        
        group_ratio = (
            self.group_ratio_min + 
            probs[0] * (self.group_ratio_max - self.group_ratio_min)
        )
        
        shift_ratio = (
            self.shift_ratio_min + 
            probs[1] * (self.shift_ratio_max - self.shift_ratio_min)
        )
        
        return group_ratio.item(), shift_ratio.item()
    
    def forward_batched(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Predict group_ratio and shift_ratio for each sample in the batch.
        
        Args:
            hidden_states: Tensor of shape [bsz, seq_len, hidden_size]
        
        Returns:
            group_ratios: Tensor of shape [bsz] with values in [group_ratio_min, group_ratio_max]
            shift_ratios: Tensor of shape [bsz] with values in [shift_ratio_min, shift_ratio_max]
        """
        # Mean pool across sequence length only
        # [bsz, seq_len, hidden_size] -> [bsz, hidden_size]
        pooled = hidden_states.mean(dim=1)
        
        # Pass through MLP
        # [bsz, hidden_size] -> [bsz, 2]
        logits = self.mlp(pooled)
        
        # Apply sigmoid to get values in [0, 1], then scale to target ranges
        probs = torch.sigmoid(logits)
        
        group_ratios = (
            self.group_ratio_min + 
            probs[:, 0] * (self.group_ratio_max - self.group_ratio_min)
        )
        
        shift_ratios = (
            self.shift_ratio_min + 
            probs[:, 1] * (self.shift_ratio_max - self.shift_ratio_min)
        )
        
        return group_ratios, shift_ratios


def test_predictor():
    """Test the AdaptiveS2AttnPredictor module."""
    hidden_size = 4096
    batch_size = 2
    seq_len = 32768
    
    # Create predictor
    predictor = AdaptiveS2AttnPredictor(hidden_size=hidden_size)
    
    # Create dummy hidden states
    hidden_states = torch.randn(batch_size, seq_len, hidden_size)
    
    # Test single prediction (mean over batch)
    group_ratio, shift_ratio = predictor(hidden_states)
    print(f"Single prediction:")
    print(f"  group_ratio: {group_ratio:.4f} (should be in [0.1, 0.5])")
    print(f"  shift_ratio: {shift_ratio:.4f} (should be in [0.25, 0.75])")
    
    # Test batched prediction
    group_ratios, shift_ratios = predictor.forward_batched(hidden_states)
    print(f"\nBatched prediction:")
    print(f"  group_ratios: {group_ratios}")
    print(f"  shift_ratios: {shift_ratios}")
    
    # Test that gradients flow
    loss = group_ratios.sum() + shift_ratios.sum()
    loss.backward()
    print(f"\nGradient check: predictor.mlp[0].weight.grad is not None: {predictor.mlp[0].weight.grad is not None}")


if __name__ == "__main__":
    test_predictor()