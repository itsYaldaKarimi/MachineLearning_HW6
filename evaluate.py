#!/usr/bin/env python3
"""
Evaluation script for Knowledge Distillation model
"""

import yaml
import torch
import torch.nn.functional as F
import numpy as np
from torch.utils.data import DataLoader
import argparse
import os

from models.clip_model import create_models
from models.utils import getDevice
from data.dataset import getDatasetsCSV, getDsByLang
from data.preprocessing import applyPreprocess
from training.loss import calcLoss


def load_config(config_path):
    """Load configuration from YAML file."""
    with open(config_path, 'r') as file:
        config = yaml.safe_load(file)
    return config


def evaluate_model(models, dataloader, referenceTokenizer, candidateTokenizer, 
                   temperature, getPersianDs, getEnglishDs, configs):
    """
    Evaluate the model on a dataset.
    
    Parameters:
        models (dict): Dictionary containing reference and candidate models
        dataloader (DataLoader): Data loader for evaluation
        referenceTokenizer: Tokenizer for reference model
        candidateTokenizer: Tokenizer for candidate model
        temperature (torch.nn.Parameter): Temperature parameter
        getPersianDs (callable): Function to extract Persian data
        getEnglishDs (callable): Function to extract English data
        configs (dict): Configuration dictionary
        
    Returns:
        tuple: (avg_loss, avg_accuracy, predictions, similarities)
    """
    models['candidateModel'].eval()
    
    totalLoss = 0.0
    totalCorrects = 0
    all_predictions = []
    all_similarities = []
    
    print("Evaluation Starts!")
    
    with torch.no_grad():
        for (index, pairs) in enumerate(dataloader):
            # Tokenize inputs
            candidateTokenized = candidateTokenizer(
                getPersianDs(pairs), 
                padding='max_length', 
                truncation=True, 
                return_tensors="pt", 
                max_length=configs["fa_tok_percentile"]
            )
            referenceTextTokenized = referenceTokenizer(getEnglishDs(pairs))
            
            batch = {
                "candidate": candidateTokenized,
                "reference": referenceTextTokenized
            }
            
            # Compute loss and accuracy
            loss, corrects = calcLoss(
                batch, 
                models['referenceModel'], 
                models['candidateModel'], 
                temperature, 
                configs
            )
            
            totalCorrects += corrects
            totalLoss += loss.item()
            
            # Store predictions and similarities for analysis
            candidateTokenized = batch["candidate"].to(configs["device"])
            referenceTokenized = batch["reference"].to(configs["device"])
            
            referenceEmbeds = models['referenceModel'](referenceTokenized)
            candidateEmbeds = models['candidateModel'](
                input_ids=candidateTokenized["input_ids"],
                attention_mask=candidateTokenized["attention_mask"]
            )
            
            # Normalize embeddings
            referenceEmbeds = F.normalize(referenceEmbeds, p=2, dim=-1)
            candidateEmbeds = F.normalize(candidateEmbeds, p=2, dim=-1)
            
            # Compute similarities
            similarities = torch.matmul(candidateEmbeds, referenceEmbeds.t())
            predictions = torch.argmax(similarities, dim=1)
            
            all_predictions.extend(predictions.cpu().numpy())
            all_similarities.extend(similarities.cpu().numpy())
    
    avgLoss = totalLoss / len(dataloader.dataset)
    avgAccuracy = totalCorrects / len(dataloader.dataset)
    
    print(f"Evaluation loss: {avgLoss:.6f}")
    print(f"Evaluation accuracy: {avgAccuracy:.6f}")
    
    return avgLoss, avgAccuracy, all_predictions, all_similarities


def analyze_similarities(similarities, predictions, num_samples=10):
    """
    Analyze similarity patterns in the model predictions.
    
    Parameters:
        similarities (list): List of similarity matrices
        predictions (list): List of predictions
        num_samples (int): Number of samples to analyze
    """
    print("\nSimilarity Analysis:")
    print("-" * 50)
    
    # Convert to numpy arrays
    similarities = np.array(similarities)
    predictions = np.array(predictions)
    
    # Analyze diagonal similarities (correct predictions)
    diagonal_similarities = []
    off_diagonal_similarities = []
    
    for i, sim_matrix in enumerate(similarities[:num_samples]):
        # Diagonal elements (correct pairs)
        diagonal_sim = np.diag(sim_matrix)
        diagonal_similarities.extend(diagonal_sim)
        
        # Off-diagonal elements (incorrect pairs)
        mask = ~np.eye(sim_matrix.shape[0], dtype=bool)
        off_diag_sim = sim_matrix[mask]
        off_diagonal_similarities.extend(off_diag_sim)
    
    print(f"Average diagonal similarity (correct pairs): {np.mean(diagonal_similarities):.4f}")
    print(f"Average off-diagonal similarity (incorrect pairs): {np.mean(off_diagonal_similarities):.4f}")
    print(f"Similarity gap: {np.mean(diagonal_similarities) - np.mean(off_diagonal_similarities):.4f}")


def main():
    """Main evaluation function."""
    parser = argparse.ArgumentParser(description='Evaluate Knowledge Distillation Model')
    parser.add_argument('--config', type=str, default='config.yaml',
                       help='Path to configuration file')
    parser.add_argument('--model_path', type=str, required=True,
                       help='Path to trained model')
    parser.add_argument('--data_split', type=str, default='val',
                       choices=['train', 'val'],
                       help='Data split to evaluate on')
    
    args = parser.parse_args()
    
    # Load configuration
    configs = load_config(args.config)
    configs['device'] = getDevice(configs['device'])
    
    print(f"Using device: {configs['device']}")
    print(f"Loading model from: {args.model_path}")
    
    # Setup data
    oldCols = ["en", "fa"]
    datasetTrain, datasetVal = getDatasetsCSV(
        oldCols[0], oldCols[1], 
        configs["english"], configs["persian"], 
        configs["train_path"], configs["val_path"]
    )
    
    getPersianDs, getEnglishDs = getDsByLang(configs["persian"], configs["english"])
    
    # Apply preprocessing
    datasetTrain, datasetVal = applyPreprocess([datasetTrain, datasetVal], configs)
    
    # Select dataset
    if args.data_split == 'train':
        dataset = datasetTrain
    else:
        dataset = datasetVal
    
    dataloader = DataLoader(dataset, batch_size=configs['batch_size'], shuffle=False)
    
    # Setup models
    referenceModel, candidateModel, referenceTokenizer, candidateTokenizer = create_models(configs)
    
    # Load trained model
    candidateModel.load_state_dict(torch.load(args.model_path, map_location=configs['device']))
    candidateModel.eval()
    
    models = {
        "referenceModel": referenceModel,
        "candidateModel": candidateModel
    }
    
    # Temperature parameter (use config value)
    temperature = torch.nn.Parameter(torch.tensor(configs['temperature']).float())
    
    # Evaluate model
    loss, accuracy, predictions, similarities = evaluate_model(
        models, dataloader, referenceTokenizer, candidateTokenizer,
        temperature, getPersianDs, getEnglishDs, configs
    )
    
    # Analyze results
    analyze_similarities(similarities, predictions)
    
    print(f"\nFinal Results:")
    print(f"Loss: {loss:.6f}")
    print(f"Accuracy: {accuracy:.6f}")
    
    # Save results
    results = {
        'loss': loss,
        'accuracy': accuracy,
        'predictions': predictions,
        'similarities': similarities
    }
    
    torch.save(results, f'evaluation_results_{args.data_split}.pth')
    print(f"Results saved to evaluation_results_{args.data_split}.pth")


if __name__ == "__main__":
    main()
