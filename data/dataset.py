"""
Dataset utilities for knowledge distillation
"""

import pandas as pd
from datasets import Dataset
from torch.utils.data import Dataset as TorchDataset


def getDatasetsCSV(prevEnCol, prevFaCol, newEnCol, newFaCol, trainPath, valPath):
    """
    Load datasets from CSV files and convert to HuggingFace datasets.
    
    Parameters:
        prevEnCol (str): Original English column name
        prevFaCol (str): Original Persian column name  
        newEnCol (str): New English column name
        newFaCol (str): New Persian column name
        trainPath (str): Path to training CSV
        valPath (str): Path to validation CSV
        
    Returns:
        tuple: (datasetTrain, datasetVal)
    """
    df = pd.read_csv(trainPath)
    dfVal = pd.read_csv(valPath)

    if df.empty:
        raise ValueError("Training dataset is empty or missing")

    if dfVal.empty:
        raise ValueError("Validation dataset is empty or missing")

    dfTraind = df.loc[:, [prevEnCol, prevFaCol]].rename(columns={prevEnCol: newEnCol, prevFaCol: newFaCol})
    dfVal = dfVal.loc[:, [prevEnCol, prevFaCol]].rename(columns={prevEnCol: newEnCol, prevFaCol: newFaCol})

    datasetTrain = Dataset.from_pandas(dfTraind)
    datasetVal = Dataset.from_pandas(dfVal)

    return datasetTrain, datasetVal


def getDsByLang(persianCol, englishCol):
    """
    Create functions to extract Persian and English data from datasets.
    
    Parameters:
        persianCol (str): Persian column name
        englishCol (str): English column name
        
    Returns:
        tuple: (getPersianDs, getEnglishDs)
    """
    def getPersianDs(dataset):
        return dataset[persianCol]

    def getEnglishDs(dataset):
        return dataset[englishCol]

    getPersianDs.label = persianCol
    getEnglishDs.label = englishCol

    return getPersianDs, getEnglishDs


class KnowledgeDistillationDataset(TorchDataset):
    """
    PyTorch dataset for knowledge distillation training.
    """
    def __init__(self, data, tokenizer, max_length=512):
        self.data = data
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        item = self.data[idx]
        return {
            'text': item['text'],
            'input_ids': item['input_ids'],
            'attention_mask': item['attention_mask']
        }
