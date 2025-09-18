"""
Custom projection layers for knowledge distillation
"""

import torch
import torch.nn as nn


class Swish(nn.Module):
    """
    Implements the Swish activation function.
    
    Parameters:
        beta (float, optional): The scaling parameter for the input x in the sigmoid
                                function. Default is 1.0.
    """
    def __init__(self, beta=1.0):
        super().__init__()
        self.beta = beta

    def forward(self, x):
        return x * torch.sigmoid(self.beta * x)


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
        - projection: Linear layer that projects the input to the specified `projection_dim`.
        - swish: Swish activation function with a fixed beta of 1.0.
        - batch_norm: Batch normalization applied after projection.
        - fc: Fully connected layer for further transformations.
        - dropout: Dropout applied to the output of the fully connected layer.
        - layer_norm: Layer normalization applied after residual connection.

    Methods:
        forward(x):
            Applies the projection, activation, normalization, dropout, residual connection,
            and layer normalization to the input tensor.

    Example:
        model = LinearProjection(embedding_dim=128, projection_dim=64, dropout=0.1)
        output = model(input_tensor)
    """
    def __init__(self, embedding_dim, projection_dim=1024, dropout=0.05):
        super(LinearProjection, self).__init__()
        self.projection = nn.Linear(projection_dim, projection_dim)
        self.swish = Swish(beta=1.0)
        self.batch_norm = nn.BatchNorm1d(projection_dim)
        self.fc = nn.Linear(projection_dim, projection_dim)
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(projection_dim)
        self.init_projection = nn.Linear(embedding_dim, projection_dim)

    def forward(self, x):
        x = self.init_projection(x)
        x = self.projection(x)
        x = self.swish(x)
        x = self.batch_norm(x)
        x = self.fc(x)
        x = self.dropout(x)
        res = x  # residual
        x += res
        x = self.layer_norm(x)
        return x
