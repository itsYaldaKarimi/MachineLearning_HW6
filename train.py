#!/usr/bin/env python3
"""
Main training script for Knowledge Distillation using Contrastive Learning
"""

import yaml
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import ReduceLROnPlateau
import argparse
import os

from models.clip_model import create_models
from models.utils import getDevice
from data.dataset import getDatasetsCSV, getDsByLang
from data.preprocessing import applyPreprocess, calcPrcentileTokens
from training.trainer import Trainer
from training.loss import calcLoss


def load_config(config_path):
    """Load configuration from YAML file."""
    with open(config_path, 'r') as file:
        config = yaml.safe_load(file)
    return config


def setup_data(configs):
    """Setup and preprocess datasets."""
    print("Loading datasets...")
    
    # Load datasets
    oldCols = ["en", "fa"]
    datasetTrain, datasetVal = getDatasetsCSV(
        oldCols[0], oldCols[1], 
        configs["english"], configs["persian"], 
        configs["train_path"], configs["val_path"]
    )
    
    # Get data extraction functions
    getPersianDs, getEnglishDs = getDsByLang(configs["persian"], configs["english"])
    
    print("Before Preprocessing:", datasetTrain[0])
    
    # Apply preprocessing
    datasetTrain, datasetVal = applyPreprocess([datasetTrain, datasetVal], configs)
    
    print("After Preprocessing:", datasetTrain[0])
    
    # Create data loaders
    trainDataloader = DataLoader(datasetTrain, batch_size=configs['batch_size'], shuffle=True)
    valDataloader = DataLoader(datasetVal, batch_size=configs['batch_size'], shuffle=False)
    
    return trainDataloader, valDataloader, getPersianDs, getEnglishDs


def setup_models_and_tokenizers(configs):
    """Setup models and tokenizers."""
    print("Setting up models and tokenizers...")
    
    # Create models
    referenceModel, candidateModel, referenceTokenizer, candidateTokenizer = create_models(configs)
    
    # Calculate token percentiles
    print("Calculating token percentiles...")
    faTokenPercentile = calcPrcentileTokens(
        datasetTrain, candidateTokenizer, configs["persian"]
    )
    enTokenPercentile = calcPrcentileTokens(
        datasetTrain, referenceTokenizer, configs["english"]
    )
    
    # Update configs with token percentiles
    configs["en_tok_percentile"] = enTokenPercentile
    configs["fa_tok_percentile"] = faTokenPercentile
    
    print(f"Persian token percentile: {faTokenPercentile}")
    print(f"English token percentile: {enTokenPercentile}")
    
    # Create models dictionary
    models = {
        "referenceModel": referenceModel,
        "candidateModel": candidateModel
    }
    
    return models, referenceTokenizer, candidateTokenizer


def setup_training(configs, models):
    """Setup training components."""
    print("Setting up training components...")
    
    # Temperature parameter
    temperature = torch.nn.Parameter(torch.tensor(configs['temperature']).float())
    
    # Optimizer
    optimizer = torch.optim.AdamW(
        list(models['candidateModel'].parameters()) + [temperature],
        weight_decay=configs["weight_decay"],
        lr=configs['lr']
    )
    
    # Learning rate scheduler
    lrScheduler = ReduceLROnPlateau(
        optimizer, 'max', 
        patience=configs['patience'], 
        factor=configs['factor']
    )
    
    return temperature, optimizer, lrScheduler


def main():
    """Main training function."""
    parser = argparse.ArgumentParser(description='Train Knowledge Distillation Model')
    parser.add_argument('--config', type=str, default='config.yaml', 
                       help='Path to configuration file')
    parser.add_argument('--device', type=str, default=None,
                       help='Device to use for training (overrides config)')
    
    args = parser.parse_args()
    
    # Load configuration
    configs = load_config(args.config)
    
    # Override device if specified
    if args.device:
        configs['device'] = args.device
    
    # Set device
    configs['device'] = getDevice(configs['device'])
    print(f"Using device: {configs['device']}")
    
    # Create save directory
    os.makedirs(os.path.dirname(configs['save_path']), exist_ok=True)
    
    # Setup data
    trainDataloader, valDataloader, getPersianDs, getEnglishDs = setup_data(configs)
    
    # Setup models
    models, referenceTokenizer, candidateTokenizer = setup_models_and_tokenizers(configs)
    
    # Setup training
    temperature, optimizer, lrScheduler = setup_training(configs, models)
    
    # Create trainer
    trainer = Trainer(models, referenceTokenizer, candidateTokenizer, configs)
    
    # Start training
    print("Starting training...")
    metrics = trainer.train(
        trainDataloader, valDataloader, optimizer, lrScheduler,
        temperature, getPersianDs, getEnglishDs, configs['epochs']
    )
    
    # Save metrics
    metrics.to_csv('training_metrics.csv', index=False)
    print("Training metrics saved to training_metrics.csv")
    
    print("Training completed successfully!")


if __name__ == "__main__":
    main()
