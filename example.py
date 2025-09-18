#!/usr/bin/env python3
"""
Example script for Knowledge Distillation using Contrastive Learning.

This script demonstrates how to use the knowledge distillation framework
to train a student model using contrastive learning with CLIP loss.
"""

import torch
import sys
import os

# Add src to path
sys.path.append('src')

from config.config import Config
from data.dataset import create_dataloaders, setup_tokenizers
from models.candidate_model import CandidateModel
from training.trainer import Trainer
from utils.helpers import freeze_model
from utils.metrics import print_training_summary


def main():
    """Main function to run knowledge distillation training."""
    
    print("=" * 60)
    print("Knowledge Distillation using Contrastive Learning")
    print("=" * 60)
    
    # Load configuration
    config = Config()
    print(f"Configuration loaded: {config}")
    
    # Check if CUDA is available
    if not torch.cuda.is_available():
        print("Warning: CUDA is not available. Training will be slow on CPU.")
        print("Consider using a GPU-enabled environment for better performance.")
    
    try:
        # Create data loaders
        print("\n1. Loading and preprocessing data...")
        train_loader, val_loader = create_dataloaders(config.to_dict())
        print(f"   Training batches: {len(train_loader)}")
        print(f"   Validation batches: {len(val_loader)}")
        
        # Setup tokenizers
        print("\n2. Setting up tokenizers...")
        reference_tokenizer, candidate_tokenizer = setup_tokenizers(config.to_dict())
        print("   Tokenizers loaded successfully")
        
        # Create models
        print("\n3. Creating models...")
        
        # Candidate model (student)
        candidate_model = CandidateModel(
            model_name=config.candidate_checkpoint,
            unfreeze_layers=config.unfreezed_layers,
            trainable=True
        ).to(config.device)
        
        # Reference model (teacher) - simplified for demo
        from open_clip import model as TE
        reference_model = TE.TextTransformer(
            context_length=config.reference_context_length,
            vocab_size=config.reference_vocab_size,
            width=config.reference_width,
            layers=config.reference_layers,
            heads=config.reference_heads,
            output_dim=config.reference_embedding
        ).to(config.device)
        
        # Freeze reference model
        reference_model = freeze_model(reference_model)
        
        models = {
            "referenceModel": reference_model,
            "candidateModel": candidate_model
        }
        
        print(f"   Candidate model parameters: {sum(p.numel() for p in candidate_model.parameters() if p.requires_grad):,}")
        print(f"   Reference model parameters: {sum(p.numel() for p in reference_model.parameters()):,}")
        
        # Initialize trainer
        print("\n4. Initializing trainer...")
        trainer = Trainer(config.to_dict())
        
        # Start training
        print("\n5. Starting training...")
        print(f"   Epochs: {config.epochs}")
        print(f"   Batch size: {config.batch_size}")
        print(f"   Learning rate: {config.learning_rate}")
        print(f"   Temperature: {config.temperature}")
        
        metrics = trainer.train(
            train_loader=train_loader,
            val_loader=val_loader,
            models=models,
            reference_tokenizer=reference_tokenizer,
            candidate_tokenizer=candidate_tokenizer,
            save_path=config.save_path
        )
        
        # Print results
        print("\n6. Training completed!")
        print_training_summary(metrics)
        
        # Save metrics
        metrics.to_csv('training_metrics.csv', index=False)
        print(f"\nTraining metrics saved to 'training_metrics.csv'")
        
        if os.path.exists(config.save_path):
            print(f"Best model saved to '{config.save_path}'")
        
        print("\n" + "=" * 60)
        print("Knowledge distillation training completed successfully!")
        print("=" * 60)
        
    except Exception as e:
        print(f"\nError during training: {str(e)}")
        print("Please check your configuration and data files.")
        return 1
    
    return 0


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
