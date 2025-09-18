"""Configuration settings for the knowledge distillation project."""

import torch
from typing import Dict, Any


class Config:
    """Configuration class for knowledge distillation training."""
    
    def __init__(self):
        """Initialize configuration with default values."""
        self.device = self._get_device()
        self.reference_checkpoint = "EVA02-E-14-plus"  # teacher model
        self.candidate_checkpoint = "setu4993/smaller-LaBSE"  # student model
        
        # Data paths
        self.train_path = "data/train.csv"
        self.val_path = "data/val.csv"
        self.save_path = "./best-model.pth"
        
        # Language settings
        self.english = "en"
        self.persian = "fa"
        
        # Training hyperparameters
        self.batch_size = 128
        self.learning_rate = 1e-4
        self.epochs = 5
        self.tok_percentile = 99
        self.temperature = 20
        self.dropout = 0.05
        self.unfreezed_layers = 10
        self.weight_decay = 1e-5
        self.patience = 1
        self.factor = 0.8
        
        # Model architecture
        self.reference_embedding = 1024
        self.reference_context_length = 77
        self.reference_vocab_size = 49408
        self.reference_heads = 20
        self.reference_width = 1280
        self.reference_layers = 32
        self.cls_token_index = 0
        self.project_to = 1024
        
        # Computed during runtime
        self.candidate_embedding = None
        self.en_tok_percentile = None
        self.fa_tok_percentile = None
    
    def _get_device(self, which: str = "cuda:0", yell_at_cpu: bool = True) -> torch.device:
        """Get the appropriate device for training."""
        if torch.cuda.is_available():
            device = torch.device(which)
        else:
            if yell_at_cpu:
                raise Exception("CUDA is not available! This project requires GPU for training.")
            device = torch.device("cpu")
        return device
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration to dictionary."""
        return {
            key: value for key, value in self.__dict__.items()
            if not key.startswith('_')
        }
    
    def update(self, **kwargs):
        """Update configuration with new values."""
        for key, value in kwargs.items():
            if hasattr(self, key):
                setattr(self, key, value)
            else:
                raise ValueError(f"Unknown configuration parameter: {key}")
    
    def __str__(self) -> str:
        """String representation of configuration."""
        return f"Config(device={self.device}, batch_size={self.batch_size}, lr={self.learning_rate})"
