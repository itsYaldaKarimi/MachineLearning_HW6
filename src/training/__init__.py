"""Training module for knowledge distillation project."""

from .trainer import Trainer
from .loss_functions import calc_loss

__all__ = ["Trainer", "calc_loss"]
