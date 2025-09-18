"""Dataset utilities for knowledge distillation project."""

import pandas as pd
import numpy as np
import torch
from datasets import Dataset
from torch.utils.data import DataLoader
from typing import Tuple, List, Dict, Any
from transformers import AutoTokenizer
import open_clip


def get_datasets_csv(
    prev_en_col: str, 
    prev_fa_col: str, 
    new_en_col: str, 
    new_fa_col: str, 
    train_path: str, 
    val_path: str
) -> Tuple[Dataset, Dataset]:
    """
    Load datasets from CSV files and convert to HuggingFace datasets.
    
    Args:
        prev_en_col (str): Original English column name
        prev_fa_col (str): Original Persian column name
        new_en_col (str): New English column name
        new_fa_col (str): New Persian column name
        train_path (str): Path to training CSV file
        val_path (str): Path to validation CSV file
        
    Returns:
        Tuple[Dataset, Dataset]: Training and validation datasets
        
    Raises:
        ValueError: If datasets are empty or missing
    """
    # Load CSV files
    df_train = pd.read_csv(train_path)
    df_val = pd.read_csv(val_path)
    
    if df_train.empty:
        raise ValueError("Training dataset is empty or missing")
    
    if df_val.empty:
        raise ValueError("Validation dataset is empty or missing")
    
    # Rename columns and select relevant columns
    df_train = df_train.loc[:, [prev_en_col, prev_fa_col]].rename(
        columns={prev_en_col: new_en_col, prev_fa_col: new_fa_col}
    )
    df_val = df_val.loc[:, [prev_en_col, prev_fa_col]].rename(
        columns={prev_en_col: new_en_col, prev_fa_col: new_fa_col}
    )
    
    # Convert to HuggingFace datasets
    dataset_train = Dataset.from_pandas(df_train)
    dataset_val = Dataset.from_pandas(df_val)
    
    return dataset_train, dataset_val


def get_ds_by_lang(persian_col: str, english_col: str) -> Tuple[callable, callable]:
    """
    Create functions to extract Persian and English data from datasets.
    
    Args:
        persian_col (str): Persian column name
        english_col (str): English column name
        
    Returns:
        Tuple[callable, callable]: Functions to extract Persian and English data
    """
    def get_persian_ds(dataset):
        return dataset[persian_col]
    
    def get_english_ds(dataset):
        return dataset[english_col]
    
    # Add labels for identification
    get_persian_ds.label = persian_col
    get_english_ds.label = english_col
    
    return get_persian_ds, get_english_ds


def calc_percentile_tokens(
    dataset: Dataset, 
    tokenizer: Any, 
    field: str, 
    percentile: float = 99, 
    threshold: int = 1
) -> int:
    """
    Calculate the token length at a specific percentile for a dataset field.
    
    Args:
        dataset (Dataset): The dataset containing the data to be tokenized
        tokenizer: A tokenizer function or object
        field (str): The field in the dataset whose token lengths are to be calculated
        percentile (float): The percentile to compute (default is 99)
        threshold (int): A value to add to the calculated percentile token length
        
    Returns:
        int: The token length at the specified percentile plus the threshold
    """
    tokenized = tokenizer(dataset[field])
    
    if not isinstance(tokenized, torch.Tensor):
        token_lengths = [len(sen) for sen in tokenized['input_ids']]
    else:
        token_lengths = [tensor.nonzero().size(0) for tensor in tokenized]
    
    percentile_length = np.percentile(token_lengths, percentile)
    return int(percentile_length) + threshold


def create_dataloaders(
    config: Dict[str, Any], 
    train_dataset: Dataset = None, 
    val_dataset: Dataset = None
) -> Tuple[DataLoader, DataLoader]:
    """
    Create data loaders for training and validation.
    
    Args:
        config (Dict[str, Any]): Configuration dictionary
        train_dataset (Dataset, optional): Training dataset
        val_dataset (Dataset, optional): Validation dataset
        
    Returns:
        Tuple[DataLoader, DataLoader]: Training and validation data loaders
    """
    if train_dataset is None or val_dataset is None:
        # Load datasets from CSV files
        train_dataset, val_dataset = get_datasets_csv(
            "en", "fa", config["english"], config["persian"], 
            config["train_path"], config["val_path"]
        )
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset, 
        batch_size=config['batch_size'], 
        shuffle=True
    )
    val_loader = DataLoader(
        val_dataset, 
        batch_size=config['batch_size'], 
        shuffle=False
    )
    
    return train_loader, val_loader


def setup_tokenizers(config: Dict[str, Any]) -> Tuple[Any, Any]:
    """
    Setup tokenizers for reference and candidate models.
    
    Args:
        config (Dict[str, Any]): Configuration dictionary
        
    Returns:
        Tuple[Any, Any]: Reference and candidate tokenizers
    """
    # Setup reference tokenizer (CLIP)
    reference_tokenizer = open_clip.get_tokenizer(config["reference_checkpoint"])
    
    # Setup candidate tokenizer
    candidate_tokenizer = AutoTokenizer.from_pretrained(config["candidate_checkpoint"])
    
    return reference_tokenizer, candidate_tokenizer
