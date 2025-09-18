"""Helper utility functions for knowledge distillation."""

import torch
import torch.nn as nn
from typing import Dict, Any


def get_cls_token(tensor: torch.Tensor, configs: Dict[str, Any]) -> torch.Tensor:
    """
    Extract the classification (CLS) token from the input tensor.

    Parameters:
        tensor (torch.Tensor): The input tensor of shape (batch_size, seq_length, hidden_dim).
        configs (dict): A dictionary containing configuration settings. Must include the key "cls_token_index"
                        which specifies the index of the CLS token in the sequence dimension.

    Returns:
        torch.Tensor: A tensor containing the CLS token for each example in the batch,
                      of shape (batch_size, 1, hidden_dim).
    """
    cls_id = configs["cls_token_index"]
    return tensor[:, cls_id, :].unsqueeze(1)


def flatten_middle(tensor: torch.Tensor) -> torch.Tensor:
    """
    Flatten the middle dimension (sequence length) of the input tensor, removing it.

    Parameters:
        tensor (torch.Tensor): The input tensor of shape (batch_size, seq_length, hidden_dim).

    Returns:
        torch.Tensor: A tensor of shape (batch_size, hidden_dim) with the middle dimension flattened out.
    """
    return tensor.squeeze(1)


def freeze_model(model: nn.Module) -> nn.Module:
    """
    Freeze all parameters of a given model.
    
    Parameters:
        model (torch.nn.Module): The PyTorch model whose parameters are to be frozen.
        
    Returns:
        torch.nn.Module: The frozen model
    """
    for param in model.parameters():
        param.requires_grad = False
    return model


def unfreeze_model(model: nn.Module) -> nn.Module:
    """
    Unfreeze all parameters of a given model.
    
    Parameters:
        model (torch.nn.Module): The PyTorch model whose parameters are to be unfrozen.
        
    Returns:
        torch.nn.Module: The unfrozen model
    """
    for param in model.parameters():
        param.requires_grad = True
    return model


def count_parameters(model: nn.Module) -> int:
    """
    Count the number of trainable parameters in a model.
    
    Parameters:
        model (torch.nn.Module): The PyTorch model to count parameters for.
        
    Returns:
        int: Number of trainable parameters
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def get_model_size(model: nn.Module) -> str:
    """
    Get the size of a model in MB.
    
    Parameters:
        model (torch.nn.Module): The PyTorch model to get size for.
        
    Returns:
        str: Model size in MB
    """
    param_size = 0
    for param in model.parameters():
        param_size += param.nelement() * param.element_size()
    
    buffer_size = 0
    for buffer in model.buffers():
        buffer_size += buffer.nelement() * buffer.element_size()
    
    size_all_mb = (param_size + buffer_size) / 1024**2
    return f"{size_all_mb:.2f} MB"
