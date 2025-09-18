"""Text preprocessing utilities for English and Persian text."""

import re
import string
from typing import Dict, Any


class Normalizer:
    """
    Text normalizer for English and Persian text preprocessing.
    
    This class provides methods to normalize and clean text data,
    handling character mapping, punctuation removal, and whitespace normalization.
    """
    
    def __init__(self):
        """Initialize the normalizer with character mappings and patterns."""
        # Character translation mappings for Persian text
        translation_src = ' ىكي""0123456789%إأآئيؤةك'
        translation_dst = ' یکی""۰۱۲۳۴۵۶۷۸۹٪اااییوهک'
        self.translations = str.maketrans(translation_src, translation_dst)
        
        # Regex patterns for text refinement
        patterns = [
            (r' {2,}', ' '),      # Remove extra spaces
            (r'\n+', ' '),         # Replace newlines with space
            (r'\u200c+', ' '),     # Replace ZWNJs with space
            (r'[ـ\r]', '')         # Remove keshide, carriage returns
        ]
        
        self.character_refinement_patterns = [
            (re.compile(pattern), repl) for pattern, repl in patterns
    
    def normalize_fa(self, text: str) -> str:
        """
        Normalize Persian text.
        
        Args:
            text (str): Input Persian text
            
        Returns:
            str: Normalized Persian text
        """
        # Convert to lowercase and apply character translations
        text = text.lower().translate(self.translations)
        
        # Remove non-alphanumeric characters except Persian and English letters
        text = re.sub('[^a-zA-Z۰-۹آ-ی ]', ' ', text)
        
        # Apply character refinement patterns
        for pattern, repl in self.character_refinement_patterns:
            text = pattern.sub(repl, text)
        
        return text.strip()
    
    def normalize_en(self, text: str) -> str:
        """
        Normalize English text.
        
        Args:
            text (str): Input English text
            
        Returns:
            str: Normalized English text
        """
        # Convert to lowercase
        text = text.lower()
        
        # Remove punctuation
        text = text.translate(str.maketrans('', '', string.punctuation))
        
        return text.strip()


def preprocess_sentence(text: str, lang: str, normalizer: Normalizer = None) -> str:
    """
    Preprocess a single sentence based on language.
    
    Args:
        text (str): Input text to preprocess
        lang (str): Language code ('en' for English, 'fa' for Persian)
        normalizer (Normalizer, optional): Normalizer instance
        
    Returns:
        str: Preprocessed text
        
    Raises:
        ValueError: If language is not supported
    """
    if normalizer is None:
        normalizer = Normalizer()
    
    if lang == "fa":
        return normalizer.normalize_fa(text)
    elif lang == "en":
        return normalizer.normalize_en(text)
    else:
        raise ValueError(f"Unsupported language: {lang}. Supported languages: 'en', 'fa'")


def apply_preprocessing(datasets, config: Dict[str, Any], normalizer: Normalizer = None):
    """
    Apply preprocessing to datasets.
    
    Args:
        datasets: List of datasets to preprocess
        config (Dict[str, Any]): Configuration dictionary
        normalizer (Normalizer, optional): Normalizer instance
        
    Returns:
        List: List of preprocessed datasets
    """
    if normalizer is None:
        normalizer = Normalizer()
    
    def apply_row_normalization(example):
        """Apply normalization to a single example."""
        example[config['persian']] = normalizer.normalize_fa(example[config['persian']])
        example[config['english']] = normalizer.normalize_en(example[config['english']])
        return example
    
    new_datasets = []
    for dataset in datasets:
        new_datasets.append(dataset.map(apply_row_normalization))
    
    return new_datasets
