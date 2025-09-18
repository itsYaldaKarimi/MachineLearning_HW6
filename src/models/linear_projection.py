"""Linear projection layer with Swish activation and residual connections."""

import torch
import torch.nn as nn
from .swish_activation import Swish


class LinearProjection(nn.Module):
    """
    A projection layer with Swish activation, batch normalization, dropout, and residual connections.

    This module takes an input tensor, applies a series of transformations, and produces an
    output tensor of the same shape, making use of residual connections and layer normalization.

    Parameters:
        embedding_dim (int): The dimensionality of the input embeddings.
        projection_dim (int, optional): The dimensionality of the projection. Default is 1024.
        dropout (float, optional): The dropout rate. Default is 0.05.

    Layers:
        - init_projection: Linear layer that projects the input to the specified projection_dim.
        - projection: Linear layer for further transformations.
        - swish: Swish activation function with a fixed beta of 1.0.
        - batch_norm: Batch normalization applied after projection.
        - fc: Fully connected layer for further transformations.
        - dropout: Dropout applied to the output of the fully connected layer.
        - layer_norm: Layer normalization applied after residual connection.
    """
    
    def __init__(self, embedding_dim: int, projection_dim: int = 1024, dropout: float = 0.05):
        super(LinearProjection, self).__init__()
        
        # Initial projection from input embedding to projection dimension
        self.init_projection = nn.Linear(embedding_dim, projection_dim)
        
        # Main projection layers
        self.projection = nn.Linear(projection_dim, projection_dim)
        self.swish = Swish(beta=1.0)
        self.batch_norm = nn.BatchNorm1d(projection_dim)
        self.fc = nn.Linear(projection_dim, projection_dim)
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(projection_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the projection layer.
        
        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, embedding_dim)
            
        Returns:
            torch.Tensor: Output tensor of shape (batch_size, projection_dim)
        """
        # Initial projection
        x = self.init_projection(x)
        
        # Main transformation
        x = self.projection(x)
        x = self.swish(x)
        x = self.batch_norm(x)
        x = self.fc(x)
        x = self.dropout(x)
        
        # Residual connection
        residual = x
        x = x + residual
        
        # Layer normalization
        x = self.layer_norm(x)
        
        return x
