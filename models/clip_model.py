"""
CLIP-based models for knowledge distillation
"""

import torch
import torch.nn as nn
from transformers import AutoConfig, AutoTokenizer, AutoModel
import open_clip
from open_clip import model as TE

from .projection import LinearProjection
from .utils import getClsToken, flattenMiddle, freezeModel


class TextEncoder(nn.Module):
    """
    Text encoder for the teacher model using OpenCLIP architecture.
    """
    def __init__(self, configs):
        super().__init__()
        self.model = TE.TextTransformer(
            context_length=configs['reference_context_length'],
            vocab_size=configs["reference_vocab_size"],
            width=configs["reference_width"],
            layers=configs["reference_layers"],
            heads=configs["reference_heads"],
            output_dim=configs["reference_embedding"]
        )
    
    def forward(self, input_ids):
        return self.model(input_ids)


class CandidateModel(nn.Module):
    """
    Student model that learns to match teacher embeddings.
    """
    def __init__(self, model_name, unfreezeLayers, trainable=True, configs=None):
        super().__init__()
        self.configs = configs or {}
        self.candidateProjection = LinearProjection(
            embedding_dim=configs["candidate_embedding"] if configs else 768
        )
        
        # Load pre-trained model
        self.config = AutoConfig.from_pretrained(model_name)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)
        
        # Batch normalization
        self.batchNorm = nn.BatchNorm1d(1, configs["candidate_embedding"] if configs else 768)
        self.targetTokenIdx = configs["cls_token_index"] if configs else 0
        
        # Freeze/unfreeze layers
        if unfreezeLayers > 0:
            self._unfreeze_layers(unfreezeLayers)

    def _unfreeze_layers(self, num_layers):
        """Unfreeze the last num_layers of the transformer."""
        if hasattr(self.model, 'encoder'):
            # For BERT-like models
            total_layers = len(self.model.encoder.layer)
            for i, layer in enumerate(self.model.encoder.layer):
                if i >= total_layers - num_layers:
                    for param in layer.parameters():
                        param.requires_grad = True
                else:
                    for param in layer.parameters():
                        param.requires_grad = False

    def forward(self, input_ids, attention_mask):
        output = self.model(input_ids=input_ids, attention_mask=attention_mask)
        clsEmbed = getClsToken(output.last_hidden_state, self.configs)
        clsEmbed = self.batchNorm(clsEmbed)
        clsEmbed = self.candidateProjection(flattenMiddle(clsEmbed))
        return clsEmbed


def create_models(configs):
    """
    Create and initialize teacher and student models.
    
    Parameters:
        configs (dict): Configuration dictionary
        
    Returns:
        tuple: (reference_model, candidate_model, reference_tokenizer, candidate_tokenizer)
    """
    # Create reference model (teacher)
    referenceModel = TextEncoder(configs).to(configs["device"])
    referenceModel = freezeModel(referenceModel)
    
    # Create candidate model (student)
    candidateModel = CandidateModel(
        model_name=configs["candidate_checkpoint"], 
        unfreezeLayers=configs["unfreezed_layers"],
        configs=configs
    ).to(configs["device"])
    
    # Create tokenizers
    referenceTokenizer = open_clip.get_tokenizer(configs["reference_checkPoint"])
    candidateTokenizer = AutoTokenizer.from_pretrained(configs["candidate_checkpoint"])
    
    return referenceModel, candidateModel, referenceTokenizer, candidateTokenizer
