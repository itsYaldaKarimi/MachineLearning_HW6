"""
Models package for Knowledge Distillation using Contrastive Learning
"""

from .clip_model import TextEncoder, CandidateModel
from .projection import Swish, LinearProjection
from .utils import getClsToken, flattenMiddle, freezeModel

__all__ = [
    'TextEncoder',
    'CandidateModel', 
    'Swish',
    'LinearProjection',
    'getClsToken',
    'flattenMiddle',
    'freezeModel'
]
