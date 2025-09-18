"""Training utilities for knowledge distillation."""

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm import tqdm
import pandas as pd
from typing import Dict, Any, Tuple, Optional
from ..utils.metrics import plot_training_history, print_training_summary
from .loss_functions import calc_loss


class Trainer:
    """
    Trainer class for knowledge distillation using contrastive learning.
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize the trainer.
        
        Args:
            config (Dict[str, Any]): Configuration dictionary
        """
        self.config = config
        self.device = config["device"]
        self.best_val_acc = float('-inf')
        self.metrics = pd.DataFrame(columns=[
            "Avg-train-loss", "Avg-train-accuracy", 
            "Avg-val-loss", "Avg-val-accuracy"
        ])
        
    def setup_optimizer(self, models: Dict[str, nn.Module]) -> Tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.ReduceLROnPlateau]:
        """
        Setup optimizer and learning rate scheduler.
        
        Args:
            models (Dict[str, nn.Module]): Dictionary containing models
            
        Returns:
            Tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.ReduceLROnPlateau]: Optimizer and scheduler
        """
        # Setup temperature as a learnable parameter
        temperature = torch.nn.Parameter(torch.tensor(self.config['temperature']).float())
        
        # Setup optimizer with temperature parameter
        optimizer = AdamW(
            list(models['candidateModel'].parameters()) + [temperature],
            weight_decay=self.config["weight_decay"],
            lr=self.config['learning_rate']
        )
        
        # Setup learning rate scheduler
        scheduler = ReduceLROnPlateau(
            optimizer, 
            'max', 
            patience=self.config['patience'], 
            factor=self.config['factor']
        )
        
        return optimizer, scheduler, temperature
    
    def train_epoch(
        self, 
        dataloader, 
        models: Dict[str, nn.Module], 
        reference_tokenizer, 
        candidate_tokenizer, 
        optimizer: torch.optim.Optimizer, 
        temperature: torch.Tensor
    ) -> Tuple[float, float]:
        """
        Train for one epoch.
        
        Args:
            dataloader: Training data loader
            models (Dict[str, nn.Module]): Dictionary containing models
            reference_tokenizer: Reference model tokenizer
            candidate_tokenizer: Candidate model tokenizer
            optimizer: Optimizer
            temperature: Temperature parameter
            
        Returns:
            Tuple[float, float]: Average loss and accuracy
        """
        models['candidateModel'].train()
        
        total_loss = 0.0
        total_corrects = 0
        
        print("Training Starts!")
        for (index, pairs) in tqdm(enumerate(dataloader), total=len(dataloader)):
            # Tokenize inputs
            candidate_tokenized = candidate_tokenizer(
                pairs[self.config["persian"]], 
                padding='max_length', 
                truncation=True, 
                return_tensors="pt", 
                max_length=self.config["fa_tok_percentile"]
            )
            reference_text_tokenized = reference_tokenizer(pairs[self.config["english"]])
            
            batch = {
                "candidate": candidate_tokenized,
                "reference": reference_text_tokenized
            }
            
            # Calculate loss
            loss, corrects = calc_loss(
                batch, 
                models['referenceModel'], 
                models['candidateModel'], 
                temperature.item(), 
                self.config
            )
            
            total_corrects += corrects
            total_loss += loss.item()
            
            # Backward pass
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
        
        avg_loss = total_loss / len(dataloader.dataset)
        avg_accuracy = total_corrects / len(dataloader.dataset)
        
        print(f"Train loss: {avg_loss:.6f}")
        print(f"Train accuracy: {avg_accuracy:.6f}")
        
        return avg_loss, avg_accuracy
    
    def validate_epoch(
        self, 
        dataloader, 
        models: Dict[str, nn.Module], 
        reference_tokenizer, 
        candidate_tokenizer, 
        temperature: torch.Tensor
    ) -> Tuple[float, float]:
        """
        Validate for one epoch.
        
        Args:
            dataloader: Validation data loader
            models (Dict[str, nn.Module]): Dictionary containing models
            reference_tokenizer: Reference model tokenizer
            candidate_tokenizer: Candidate model tokenizer
            temperature: Temperature parameter
            
        Returns:
            Tuple[float, float]: Average loss and accuracy
        """
        models['candidateModel'].eval()
        
        print("Validation Starts!")
        total_loss = 0.0
        total_corrects = 0
        
        with torch.no_grad():
            for (index, pairs) in tqdm(enumerate(dataloader), total=len(dataloader)):
                # Tokenize inputs
                candidate_tokenized = candidate_tokenizer(
                    pairs[self.config["persian"]], 
                    padding='max_length', 
                    truncation=True, 
                    return_tensors="pt", 
                    max_length=self.config["fa_tok_percentile"]
                )
                reference_text_tokenized = reference_tokenizer(pairs[self.config["english"]])
                
                batch = {
                    "candidate": candidate_tokenized,
                    "reference": reference_text_tokenized
                }
                
                # Calculate loss
                loss, corrects = calc_loss(
                    batch, 
                    models['referenceModel'], 
                    models['candidateModel'], 
                    temperature.item(), 
                    self.config
                )
                
                total_corrects += corrects
                total_loss += loss.item()
        
        avg_loss = total_loss / len(dataloader.dataset)
        avg_accuracy = total_corrects / len(dataloader.dataset)
        
        print(f"Validation loss: {avg_loss:.6f}")
        print(f"Validation accuracy: {avg_accuracy:.6f}")
        
        return avg_loss, avg_accuracy
    
    def train(
        self, 
        train_loader, 
        val_loader, 
        models: Dict[str, nn.Module], 
        reference_tokenizer, 
        candidate_tokenizer,
        save_path: Optional[str] = None
    ) -> pd.DataFrame:
        """
        Main training loop.
        
        Args:
            train_loader: Training data loader
            val_loader: Validation data loader
            models (Dict[str, nn.Module]): Dictionary containing models
            reference_tokenizer: Reference model tokenizer
            candidate_tokenizer: Candidate model tokenizer
            save_path (str, optional): Path to save the best model
            
        Returns:
            pd.DataFrame: Training metrics
        """
        # Setup optimizer and scheduler
        optimizer, scheduler, temperature = self.setup_optimizer(models)
        
        print(f"Starting training for {self.config['epochs']} epochs...")
        print(f"Device: {self.device}")
        print(f"Batch size: {self.config['batch_size']}")
        print(f"Learning rate: {self.config['learning_rate']}")
        print(f"Temperature: {self.config['temperature']}")
        
        for epoch in range(self.config['epochs']):
            print(f"\nEpoch {epoch + 1}/{self.config['epochs']}")
            print("-" * 50)
            
            # Training
            train_loss, train_acc = self.train_epoch(
                train_loader, models, reference_tokenizer, 
                candidate_tokenizer, optimizer, temperature
            )
            
            # Validation
            val_loss, val_acc = self.validate_epoch(
                val_loader, models, reference_tokenizer, 
                candidate_tokenizer, temperature
            )
            
            # Update metrics
            self.metrics.loc[epoch + 1] = [train_loss, train_acc, val_loss, val_acc]
            
            # Update learning rate
            scheduler.step(val_acc)
            
            # Update best model
            if val_acc > self.best_val_acc:
                self.best_val_acc = val_acc
                if save_path:
                    torch.save({
                        'model_state_dict': models['candidateModel'].state_dict(),
                        'optimizer_state_dict': optimizer.state_dict(),
                        'temperature': temperature,
                        'epoch': epoch,
                        'val_acc': val_acc,
                        'config': self.config
                    }, save_path)
                    print(f"New best model saved with validation accuracy: {val_acc:.4f}")
            
            print(f"Temperature at this epoch: {temperature.item():.4f}")
            print(f"Current learning rate: {optimizer.param_groups[0]['lr']:.6f}")
        
        print(f"\nTraining completed!")
        print(f"Best validation accuracy: {self.best_val_acc:.4f}")
        
        # Print training summary
        print_training_summary(self.metrics)
        
        return self.metrics
    
    def plot_results(self, save_path: Optional[str] = None):
        """
        Plot training results.
        
        Args:
            save_path (str, optional): Path to save the plot
        """
        plot_training_history(self.metrics, save_path)
