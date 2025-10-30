"""
SimAM: Simple Attention Module (Parameter-Free)
No learnable parameters = No checkpoint persistence issues!
"""

import torch
import torch.nn as nn

class SimAM(nn.Module):
    """
    Simple Attention Module (SimAM)
    Paper: "SimAM: A Simple, Parameter-Free Attention Module"
    
    Key advantage: NO parameters to save!
    """
    def __init__(self, lambda_param=1e-4):
        super().__init__()
        self.lambda_param = lambda_param
    
    def forward(self, x):
        """
        Apply parameter-free attention
        
        Args:
            x: [B, C, H, W]
        Returns:
            attended: [B, C, H, W]
        """
        b, c, h, w = x.shape
        
        # Calculate spatial mean
        mu = x.mean(dim=[2, 3], keepdim=True)
        
        # Calculate spatial variance
        x_minus_mu = x - mu
        variance = (x_minus_mu ** 2).sum(dim=[2, 3], keepdim=True) / (h * w)
        
        # Energy function (measures importance)
        energy = (x_minus_mu ** 2) / (4 * (variance + self.lambda_param)) + 0.5
        
        # Sigmoid activation for attention weights
        attention = torch.sigmoid(energy)
        
        return x * attention


def apply_simam_attention(x):
    """
    Functional version of SimAM (can be applied anywhere)
    """
    b, c, h, w = x.shape
    mu = x.mean(dim=[2, 3], keepdim=True)
    x_minus_mu = x - mu
    variance = (x_minus_mu ** 2).sum(dim=[2, 3], keepdim=True) / (h * w)
    energy = (x_minus_mu ** 2) / (4 * (variance + 1e-4)) + 0.5
    attention = torch.sigmoid(energy)
    return x * attention
