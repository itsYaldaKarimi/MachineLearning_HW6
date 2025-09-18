"""Metrics and visualization utilities for knowledge distillation."""

import matplotlib.pyplot as plt
import pandas as pd
import torch
import torch.nn.functional as F
from typing import Dict, Any, Optional


def plot_metric(metric_data: pd.DataFrame, metric_name: str) -> None:
    """
    Plot a specific metric from the training history.
    
    Args:
        metric_data (pd.DataFrame): DataFrame containing metric data
        metric_name (str): Name of the metric to plot
        
    Raises:
        ValueError: If metric name is not found in the data
    """
    if metric_name is None or metric_name not in metric_data.columns:
        raise ValueError(f"Metric '{metric_name}' not found in data")
    
    metric_data[metric_name].plot()
    plt.xlabel('Epochs')
    plt.ylabel(metric_name)
    plt.title(f'Plot of {metric_name}')
    plt.grid(True)
    plt.show()


def calculate_accuracy(predictions: torch.Tensor, targets: torch.Tensor) -> float:
    """
    Calculate accuracy from predictions and targets.
    
    Args:
        predictions (torch.Tensor): Model predictions
        targets (torch.Tensor): Ground truth targets
        
    Returns:
        float: Accuracy score
    """
    correct = (predictions == targets).sum().item()
    total = targets.size(0)
    return correct / total


def calculate_contrastive_accuracy(
    candidate_embeds: torch.Tensor, 
    reference_embeds: torch.Tensor
) -> float:
    """
    Calculate accuracy for contrastive learning task.
    
    Args:
        candidate_embeds (torch.Tensor): Candidate model embeddings
        reference_embeds (torch.Tensor): Reference model embeddings
        
    Returns:
        float: Contrastive accuracy
    """
    # Normalize embeddings
    candidate_embeds = F.normalize(candidate_embeds, p=2, dim=-1)
    reference_embeds = F.normalize(reference_embeds, p=2, dim=-1)
    
    # Compute similarity matrix
    similarity = torch.matmul(candidate_embeds, reference_embeds.t())
    
    # Get predictions (highest similarity for each candidate)
    predictions = torch.argmax(similarity, dim=1)
    targets = torch.arange(similarity.size(0), device=similarity.device)
    
    return calculate_accuracy(predictions, targets)


def plot_training_history(metrics: pd.DataFrame, save_path: Optional[str] = None) -> None:
    """
    Plot comprehensive training history.
    
    Args:
        metrics (pd.DataFrame): DataFrame containing training metrics
        save_path (str, optional): Path to save the plot
    """
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Plot training loss
    axes[0, 0].plot(metrics.index, metrics['Avg-train-loss'], label='Train Loss', color='blue')
    axes[0, 0].plot(metrics.index, metrics['Avg-val-loss'], label='Val Loss', color='red')
    axes[0, 0].set_title('Training and Validation Loss')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True)
    
    # Plot training accuracy
    axes[0, 1].plot(metrics.index, metrics['Avg-train-accuracy'], label='Train Acc', color='blue')
    axes[0, 1].plot(metrics.index, metrics['Avg-val-accuracy'], label='Val Acc', color='red')
    axes[0, 1].set_title('Training and Validation Accuracy')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Accuracy')
    axes[0, 1].legend()
    axes[0, 1].grid(True)
    
    # Plot loss comparison
    axes[1, 0].plot(metrics.index, metrics['Avg-train-loss'], label='Train Loss', color='blue')
    axes[1, 0].plot(metrics.index, metrics['Avg-val-loss'], label='Val Loss', color='red')
    axes[1, 0].set_title('Loss Comparison')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('Loss')
    axes[1, 0].legend()
    axes[1, 0].grid(True)
    
    # Plot accuracy comparison
    axes[1, 1].plot(metrics.index, metrics['Avg-train-accuracy'], label='Train Acc', color='blue')
    axes[1, 1].plot(metrics.index, metrics['Avg-val-accuracy'], label='Val Acc', color='red')
    axes[1, 1].set_title('Accuracy Comparison')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Accuracy')
    axes[1, 1].legend()
    axes[1, 1].grid(True)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()


def print_training_summary(metrics: pd.DataFrame) -> None:
    """
    Print a summary of training results.
    
    Args:
        metrics (pd.DataFrame): DataFrame containing training metrics
    """
    print("\n" + "="*50)
    print("TRAINING SUMMARY")
    print("="*50)
    
    # Best validation accuracy
    best_val_acc = metrics['Avg-val-accuracy'].max()
    best_epoch = metrics['Avg-val-accuracy'].idxmax()
    
    print(f"Best Validation Accuracy: {best_val_acc:.4f} (Epoch {best_epoch})")
    print(f"Final Training Accuracy: {metrics['Avg-train-accuracy'].iloc[-1]:.4f}")
    print(f"Final Validation Accuracy: {metrics['Avg-val-accuracy'].iloc[-1]:.4f}")
    print(f"Final Training Loss: {metrics['Avg-train-loss'].iloc[-1]:.4f}")
    print(f"Final Validation Loss: {metrics['Avg-val-loss'].iloc[-1]:.4f}")
    
    print("\nTraining Progress:")
    print(metrics.tail(3))
    print("="*50)
