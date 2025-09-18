"""
Training utilities for knowledge distillation
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm import tqdm
import pandas as pd
import numpy as np

from .loss import calcLoss


class Trainer:
    """
    Trainer class for knowledge distillation using contrastive learning.
    """
    
    def __init__(self, models, referenceTokenizer, candidateTokenizer, configs):
        self.models = models
        self.referenceTokenizer = referenceTokenizer
        self.candidateTokenizer = candidateTokenizer
        self.configs = configs
        self.device = configs["device"]
        
        # Initialize metrics tracking
        self.metrics = pd.DataFrame(columns=[
            "Avg-train-loss", "Avg-train-accuracy",
            "Avg-val-loss", "Avg-val-accuracy"
        ])
        
    def train_epoch(self, dataloader, optimizer, temperature, getPersianDs, getEnglishDs):
        """
        Train for one epoch.
        
        Parameters:
            dataloader (DataLoader): Training data loader
            optimizer (torch.optim.Optimizer): Optimizer
            temperature (torch.nn.Parameter): Temperature parameter
            getPersianDs (callable): Function to extract Persian data
            getEnglishDs (callable): Function to extract English data
            
        Returns:
            tuple: (avg_loss, avg_accuracy)
        """
        self.models['candidateModel'].train()
        
        totalLoss = 0.0
        totalCorrects = 0
        
        print("Training Starts!")
        for (index, pairs) in tqdm(enumerate(dataloader), total=len(dataloader)):
            # Tokenize inputs
            candidateTokenized = self.candidateTokenizer(
                getPersianDs(pairs), 
                padding='max_length', 
                truncation=True, 
                return_tensors="pt", 
                max_length=self.configs["fa_tok_percentile"]
            )
            referenceTextTokenized = self.referenceTokenizer(getEnglishDs(pairs))
            
            batch = {
                "candidate": candidateTokenized,
                "reference": referenceTextTokenized
            }
            
            # Compute loss
            loss, corrects = calcLoss(
                batch, 
                self.models['referenceModel'], 
                self.models['candidateModel'], 
                temperature, 
                self.configs
            )
            
            totalCorrects += corrects
            totalLoss += loss.item()
            
            # Backward pass
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
        
        avgLoss = totalLoss / len(dataloader.dataset)
        avgAccuracy = totalCorrects / len(dataloader.dataset)
        
        print(f"train loss: {avgLoss:.6f}")
        print(f"train accuracy: {avgAccuracy:.6f}")
        
        return avgLoss, avgAccuracy
    
    def validate_epoch(self, dataloader, temperature, getPersianDs, getEnglishDs):
        """
        Validate for one epoch.
        
        Parameters:
            dataloader (DataLoader): Validation data loader
            temperature (torch.nn.Parameter): Temperature parameter
            getPersianDs (callable): Function to extract Persian data
            getEnglishDs (callable): Function to extract English data
            
        Returns:
            tuple: (avg_loss, avg_accuracy)
        """
        self.models['candidateModel'].eval()
        
        print("Validation Starts!")
        totalLoss = 0.0
        totalCorrects = 0
        
        with torch.no_grad():
            for (index, pairs) in tqdm(enumerate(dataloader), total=len(dataloader)):
                # Tokenize inputs
                candidateTokenized = self.candidateTokenizer(
                    getPersianDs(pairs), 
                    padding='max_length', 
                    truncation=True, 
                    return_tensors="pt", 
                    max_length=self.configs["fa_tok_percentile"]
                )
                referenceTextTokenized = self.referenceTokenizer(getEnglishDs(pairs))
                
                batch = {
                    "candidate": candidateTokenized,
                    "reference": referenceTextTokenized
                }
                
                # Compute loss
                loss, corrects = calcLoss(
                    batch, 
                    self.models['referenceModel'], 
                    self.models['candidateModel'], 
                    temperature, 
                    self.configs
                )
                
                totalCorrects += corrects
                totalLoss += loss.item()
        
        avgLoss = totalLoss / len(dataloader.dataset)
        avgAccuracy = totalCorrects / len(dataloader.dataset)
        
        print(f"val loss: {avgLoss:.6f}")
        print(f"val accuracy: {avgAccuracy:.6f}")
        
        return avgLoss, avgAccuracy
    
    def train(self, train_dataloader, val_dataloader, optimizer, lr_scheduler, 
              temperature, getPersianDs, getEnglishDs, epochs):
        """
        Full training loop.
        
        Parameters:
            train_dataloader (DataLoader): Training data loader
            val_dataloader (DataLoader): Validation data loader
            optimizer (torch.optim.Optimizer): Optimizer
            lr_scheduler (torch.optim.lr_scheduler): Learning rate scheduler
            temperature (torch.nn.Parameter): Temperature parameter
            getPersianDs (callable): Function to extract Persian data
            getEnglishDs (callable): Function to extract English data
            epochs (int): Number of epochs to train
            
        Returns:
            pd.DataFrame: Training metrics
        """
        bestValAcc = float('-inf')
        
        for epoch in range(epochs):
            print(f"\nEpoch {epoch + 1}/{epochs}")
            print("-" * 50)
            
            # Training
            trainLoss, trainAcc = self.train_epoch(
                train_dataloader, optimizer, temperature, getPersianDs, getEnglishDs
            )
            
            # Validation
            valLoss, valAcc = self.validate_epoch(
                val_dataloader, temperature, getPersianDs, getEnglishDs
            )
            
            # Update metrics
            self.metrics.loc[epoch + 1] = [trainLoss, trainAcc, valLoss, valAcc]
            
            # Learning rate scheduling
            lr_scheduler.step(valAcc)
            
            # Print temperature
            print(f"Temperature at this epoch: {temperature.item():.6f}")
            
            # Save best model
            if valAcc > bestValAcc:
                bestValAcc = valAcc
                torch.save(self.models['candidateModel'].state_dict(), self.configs['save_path'])
                print(f"New best model saved with validation accuracy: {bestValAcc:.6f}")
        
        print(f'\nBest validation accuracy: {bestValAcc:.6f}')
        print("Training completed!")
        
        return self.metrics
