"""
Training package for Knowledge Distillation
"""

from .trainer import Trainer
from .loss import calcLoss, alternative_clip_loss

__all__ = ['Trainer', 'calcLoss', 'alternative_clip_loss']
