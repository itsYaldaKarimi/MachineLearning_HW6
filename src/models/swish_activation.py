"""Swish activation function implementation."""

import torch
import torch.nn as nn


class Swish(nn.Module):
    """
    Implements the Swish activation function.
    
    Swish(x) = x * sigmoid(beta * x)
    
    Parameters:
        beta (float, optional): The scaling parameter for the input x in the sigmoid
                                function. Default is 1.0.
    """
    
    def __init__(self, beta: float = 1.0):
        super().__init__()
        self.beta = beta

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of the Swish activation function.
        
        Args:
            x (torch.Tensor): Input tensor
            
        Returns:
            torch.Tensor: Output tensor after applying Swish activation
        """
        return x * torch.sigmoid(self.beta * x)
