"""
Data preprocessing utilities for knowledge distillation
"""

import re
import string
import numpy as np
import torch
from typing import List, Dict, Any


class Normalizer():
    """
    Text normalization for English and Persian text.
    """
    def __init__(self):
        # Persian character normalization
        translation_src = ' ىكي""0123456789%إأآئيؤةك'
        translation_dst = ' یکی""۰۱۲۳۴۵۶۷۸۹٪اااییوهک'

        self.translations = str.maketrans(translation_src, translation_dst)

        # Text cleaning patterns
        patterns = [
            (r' {2,}', ' '),  # remove extra spaces
            (r'\n+', ' '),  # replace newlines with space
            (r'\u200c+', ' '),  # replace ZWNJs with space
            (r'[ـ\r]', '')  # remove keshide, carriage returns
        ]

        self.character_refinement_patterns = [(re.compile(pattern), repl) for pattern, repl in patterns]

    def normalizeFa(self, text):
        """Normalize Persian text."""
        text = text.lower().translate(self.translations)
        text = re.sub('[^a-zA-Z۰-۹آ-ی ]', ' ', text)

        for pattern, repl in self.character_refinement_patterns:
            text = pattern.sub(repl, text)
        return text.strip()

    def normalizeEn(self, text):
        """Normalize English text."""
        text = text.lower()
        text = text.translate(str.maketrans('', '', string.punctuation))  # Remove punctuation
        return text


def applyPreprocess(datasets, configs, Normalizer=Normalizer):
    """
    Apply preprocessing to datasets.
    
    Parameters:
        datasets (list): List of datasets to preprocess
        configs (dict): Configuration dictionary
        Normalizer (class): Normalizer class to use
        
    Returns:
        list: Preprocessed datasets
    """
    def applyRowNormalization(example):
        example[configs['persian']] = normalizer.normalizeFa(example[configs['persian']])
        example[configs['english']] = normalizer.normalizeEn(example[configs['english']])
        return example

    normalizer = Normalizer()
    newDatasets = []
    
    for dataset in datasets:
        newDatasets.append(dataset.map(applyRowNormalization))

    return newDatasets


def preprocessSentence(text, lang, mostFreq=None, Normalizer=Normalizer, configs=None):
    """
    Preprocess a single sentence.
    
    Parameters:
        text (str): Input text
        lang (str): Language ('en' or 'fa')
        mostFreq (any): Unused parameter for compatibility
        Normalizer (class): Normalizer class
        configs (dict): Configuration dictionary
        
    Returns:
        str: Preprocessed text
    """
    normalizer = Normalizer()
    if lang == configs['persian']:
        normalized = normalizer.normalizeFa(text)
    elif lang == configs['english']:
        normalized = normalizer.normalizeEn(text)
    else:
        raise ValueError("Not supported lang")

    return normalized


def calcPrcentileTokens(dataset, tokenizer, field, percentile=99, threshold=1):
    """
    Calculate the token length at a specific percentile for a dataset field.

    This function tokenizes the data in the specified field of the dataset and calculates
    the token length at the given percentile. An optional threshold can be added to the result.

    Parameters:
        dataset (dict or Dataset): The dataset containing the data to be tokenized.
        tokenizer (callable): A tokenizer function or object with a callable interface
                              (e.g., HuggingFace tokenizer).
        field (str): The field in the dataset whose token lengths are to be calculated.
        percentile (float, optional): The percentile to compute (default is 99).
        threshold (int, optional): A value to add to the calculated percentile token length
                                    (default is 1).

    Returns:
        int: The token length at the specified percentile plus the threshold.
    """
    tokenized = tokenizer(dataset[field])
    if not isinstance(tokenized, torch.Tensor):
        tokenLengths = list(map(lambda sen: len(sen), tokenized['input_ids']))
    else:
        tokenLengths = [tensor.nonzero().size(0) for tensor in tokenized]
    percentileLength = np.percentile(tokenLengths, percentile)
    return int(percentileLength) + threshold
