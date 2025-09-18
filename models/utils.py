"""
Utility functions for model operations
"""

import torch
import torch.nn as nn


def getClsToken(tensor, configs):
    """
    Extracts the classification (CLS) token from the input tensor.

    Parameters:
        tensor (torch.Tensor): The input tensor of shape (batch_size, seq_length, hidden_dim).
        configs (dict): A dictionary containing configuration settings. Must include the key "cls_token_index"
                        which specifies the index of the CLS token in the sequence dimension.

    Returns:
        torch.Tensor: A tensor containing the CLS token for each example in the batch,
                      of shape (batch_size, 1, hidden_dim).
    """
    clsId = configs["cls_token_index"]
    return tensor[:, clsId, :].unsqueeze(1)


def flattenMiddle(tensor):
    """
    Flattens the middle dimension (sequence length) of the input tensor, removing it.

    Parameters:
        tensor (torch.Tensor): The input tensor of shape (batch_size, seq_length, hidden_dim).

    Returns:
        torch.Tensor: A tensor of shape (batch_size, hidden_dim) with the middle dimension flattened out.
    """
    return tensor.squeeze(1)


def freezeModel(model):
    """
    Freeze all parameters of a given model.
    
    Parameters:
        model (torch.nn.Module): The PyTorch model whose parameters are to be frozen.
    """
    for param in model.parameters():
        param.requires_grad = False
    return model


def getDevice(which="cuda:0", yellAtCpu=True):
    """
    Get the appropriate device for training.
    
    Parameters:
        which (str): Device specification
        yellAtCpu (bool): Whether to raise exception if CUDA is not available
        
    Returns:
        torch.device: The device to use for training
    """
    if torch.cuda.is_available():
        device = torch.device(which)
    else:
        if yellAtCpu:
            raise Exception("I won't run on CPU!")
        device = torch.device("cpu")
    
    return device
