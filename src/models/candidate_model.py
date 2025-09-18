"""Candidate model implementation for knowledge distillation."""

import torch
import torch.nn as nn
from transformers import AutoConfig, AutoTokenizer, AutoModel
from .linear_projection import LinearProjection


class CandidateModel(nn.Module):
    """
    Candidate (student) model for knowledge distillation.
    
    This model takes tokenized input and produces embeddings that should match
    the teacher model's embeddings through contrastive learning.
    """
    
    def __init__(self, model_name: str, unfreeze_layers: int = 10, trainable: bool = True):
        """
        Initialize the candidate model.
        
        Args:
            model_name (str): Name of the pre-trained model to use
            unfreeze_layers (int): Number of layers to unfreeze for training
            trainable (bool): Whether the model should be trainable
        """
        super().__init__()
        
        # Load pre-trained model and tokenizer
        self.config = AutoConfig.from_pretrained(model_name)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)
        
        # Projection layer
        self.candidate_projection = LinearProjection(
            embedding_dim=self.config.hidden_size,
            projection_dim=1024,
            dropout=0.05
        )
        
        # Batch normalization
        self.batch_norm = nn.BatchNorm1d(1, self.config.hidden_size)
        
        # Configuration
        self.target_token_idx = 0  # CLS token index
        self.unfreeze_layers = unfreeze_layers
        
        # Freeze/unfreeze layers based on configuration
        if not trainable:
            self._freeze_all_layers()
        else:
            self._unfreeze_layers()
    
    def _freeze_all_layers(self):
        """Freeze all parameters of the model."""
        for param in self.model.parameters():
            param.requires_grad = False
    
    def _unfreeze_layers(self):
        """Unfreeze the last N layers for fine-tuning."""
        # Freeze all layers first
        for param in self.model.parameters():
            param.requires_grad = False
        
        # Unfreeze the last N layers
        if hasattr(self.model, 'encoder'):
            # For models with encoder (like BERT)
            total_layers = len(self.model.encoder.layer)
            layers_to_unfreeze = min(self.unfreeze_layers, total_layers)
            
            for i in range(total_layers - layers_to_unfreeze, total_layers):
                for param in self.model.encoder.layer[i].parameters():
                    param.requires_grad = True
        elif hasattr(self.model, 'transformer'):
            # For other transformer architectures
            total_layers = len(self.model.transformer.h)
            layers_to_unfreeze = min(self.unfreeze_layers, total_layers)
            
            for i in range(total_layers - layers_to_unfreeze, total_layers):
                for param in self.model.transformer.h[i].parameters():
                    param.requires_grad = True
    
    def get_cls_token(self, tensor: torch.Tensor) -> torch.Tensor:
        """
        Extract the CLS token from the input tensor.
        
        Args:
            tensor (torch.Tensor): Input tensor of shape (batch_size, seq_length, hidden_dim)
            
        Returns:
            torch.Tensor: CLS token tensor of shape (batch_size, 1, hidden_dim)
        """
        return tensor[:, self.target_token_idx, :].unsqueeze(1)
    
    def flatten_middle(self, tensor: torch.Tensor) -> torch.Tensor:
        """
        Flatten the middle dimension of the input tensor.
        
        Args:
            tensor (torch.Tensor): Input tensor of shape (batch_size, 1, hidden_dim)
            
        Returns:
            torch.Tensor: Flattened tensor of shape (batch_size, hidden_dim)
        """
        return tensor.squeeze(1)
    
    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the candidate model.
        
        Args:
            input_ids (torch.Tensor): Tokenized input IDs
            attention_mask (torch.Tensor): Attention mask for the input
            
        Returns:
            torch.Tensor: Projected embeddings of shape (batch_size, projection_dim)
        """
        # Get model outputs
        outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
        
        # Extract CLS token
        cls_embed = self.get_cls_token(outputs.last_hidden_state)
        
        # Apply batch normalization
        cls_embed = self.batch_norm(cls_embed)
        
        # Flatten and project
        cls_embed = self.flatten_middle(cls_embed)
        cls_embed = self.candidate_projection(cls_embed)
        
        return cls_embed
