"""
Data Preprocessing Module for Spam Email Classification

This module provides comprehensive text preprocessing capabilities including
text cleaning, normalization, feature extraction, and data splitting for
the spam email classification project.

Author: IoT Data Analysis Project
Date: 2025-11-19
"""

import re
import pandas as pd
import numpy as np
from typing import List, Tuple, Optional, Dict, Any
from sklearn.model_selection import train_test_split, StratifiedShuffleSplit
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
import logging
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from nltk.tokenize import word_tokenize
import string
import warnings

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

warnings.filterwarnings('ignore', category=UserWarning)

class TextPreprocessor:
    """
    Comprehensive text preprocessing pipeline for spam email classification.
    
    This class provides methods for text cleaning, normalization, tokenization,
    and feature extraction using TF-IDF vectorization.
    """
    
    def __init__(self, 
                 language: str = 'english',
                 max_features: int = 5000,
                 min_df: int = 2,
                 max_df: float = 0.95,
                 ngram_range: Tuple[int, int] = (1, 2)):
        """
        Initialize the TextPreprocessor.
        
        Args:
            language (str): Language for stopwords
            max_features (int): Maximum number of TF-IDF features
            min_df (int): Minimum document frequency for TF-IDF
            max_df (float): Maximum document frequency for TF-IDF
            ngram_range (tuple): N-gram range for TF-IDF
        """
        self.language = language
        self.max_features = max_features
        self.min_df = min_df
        self.max_df = max_df
        self.ngram_range = ngram_range
        
        # Initialize components
        self.stemmer = PorterStemmer()
        self.stop_words = set(stopwords.words(language))
        self.label_encoder = LabelEncoder()
        self.tfidf_vectorizer = None
        
        # Track fitted state
        self.is_fitted = False
        
        logger.info(f"TextPreprocessor initialized with max_features={max_features}")
    
    def clean_text(self, text: str) -> str:
        """
        Clean and normalize text data.
        
        This method performs comprehensive text cleaning including:
        - Converting to lowercase
        - Removing URLs, emails, phone numbers
        - Removing special characters and digits
        - Removing extra whitespace
        
        Args:
            text (str): Raw text to clean
            
        Returns:
            str: Cleaned text
        """
        if not isinstance(text, str):
            return ""
        
        # Convert to lowercase
        text = text.lower()
        
        # Remove URLs
        text = re.sub(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+', '', text)
        text = re.sub(r'www\.(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+', '', text)
        
        # Remove email addresses
        text = re.sub(r'\\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\\.[A-Z|a-z]{2,}\\b', '', text)
        
        # Remove phone numbers
        text = re.sub(r'\\b\\d{3}[-.]?\\d{3}[-.]?\\d{4}\\b', '', text)
        text = re.sub(r'\\b\\d{10}\\b', '', text)
        
        # Remove digits
        text = re.sub(r'\\d+', '', text)
        
        # Remove punctuation
        text = text.translate(str.maketrans('', '', string.punctuation))
        
        # Remove extra whitespace
        text = re.sub(r'\\s+', ' ', text)
        text = text.strip()
        
        return text
    
    def tokenize_and_stem(self, text: str) -> List[str]:
        """
        Tokenize text and apply stemming.
        
        Args:
            text (str): Cleaned text
            
        Returns:
            List[str]: List of stemmed tokens
        """
        if not text:
            return []
        
        try:
            # Tokenize
            tokens = word_tokenize(text)
            
            # Remove stopwords and apply stemming
            stemmed_tokens = [
                self.stemmer.stem(token) 
                for token in tokens 
                if token not in self.stop_words and len(token) > 2
            ]
            
            return stemmed_tokens
            
        except Exception as e:
            logger.warning(f"Error in tokenization: {e}")
            return []
    
    def preprocess_text(self, text: str) -> str:
        """
        Complete text preprocessing pipeline.
        
        Args:
            text (str): Raw text
            
        Returns:
            str: Preprocessed text
        """
        # Clean text
        cleaned_text = self.clean_text(text)
        
        # Tokenize and stem
        tokens = self.tokenize_and_stem(cleaned_text)
        
        # Join tokens back to string
        return ' '.join(tokens)
    
    def fit_transform_features(self, texts: List[str]) -> np.ndarray:
        """
        Fit TF-IDF vectorizer and transform texts to features.
        
        Args:
            texts (List[str]): List of preprocessed texts
            
        Returns:
            np.ndarray: TF-IDF feature matrix
        """
        # Initialize TF-IDF vectorizer
        self.tfidf_vectorizer = TfidfVectorizer(
            max_features=self.max_features,
            min_df=self.min_df,
            max_df=self.max_df,
            ngram_range=self.ngram_range,
            stop_words='english'  # Additional stopword filtering
        )
        
        # Fit and transform
        feature_matrix = self.tfidf_vectorizer.fit_transform(texts)
        
        logger.info(f"TF-IDF vectorizer fitted with {len(self.tfidf_vectorizer.vocabulary_)} features")
        logger.info(f"Feature matrix shape: {feature_matrix.shape}")
        
        self.is_fitted = True
        return feature_matrix.toarray()
    
    def transform_features(self, texts: List[str]) -> np.ndarray:
        """
        Transform texts to features using fitted vectorizer.
        
        Args:
            texts (List[str]): List of preprocessed texts
            
        Returns:
            np.ndarray: TF-IDF feature matrix
            
        Raises:
            ValueError: If vectorizer is not fitted
        """
        if self.tfidf_vectorizer is None:
            raise ValueError("TF-IDF vectorizer not fitted. Call fit_transform_features first.")
        
        feature_matrix = self.tfidf_vectorizer.transform(texts)
        return feature_matrix.toarray()
    
    def encode_labels(self, labels: List[str]) -> Tuple[np.ndarray, Dict[str, int]]:
        """
        Encode string labels to integers.
        
        Args:
            labels (List[str]): List of string labels
            
        Returns:
            Tuple[np.ndarray, Dict[str, int]]: Encoded labels and label mapping
        """
        encoded_labels = self.label_encoder.fit_transform(labels)
        label_mapping = {
            label: code for code, label in enumerate(self.label_encoder.classes_)
        }
        
        logger.info(f"Label encoding: {label_mapping}")
        return encoded_labels, label_mapping
    
    def get_feature_names(self) -> List[str]:
        """
        Get feature names from the fitted TF-IDF vectorizer.
        
        Returns:
            List[str]: List of feature names
        """
        if self.tfidf_vectorizer is None:
            return []
        return self.tfidf_vectorizer.get_feature_names_out().tolist()
    
    def get_feature_importance(self, feature_indices: List[int], top_n: int = 20) -> List[Tuple[str, float]]:
        """
        Get top important features based on TF-IDF scores.
        
        Args:
            feature_indices (List[int]): Indices of important features
            top_n (int): Number of top features to return
            
        Returns:
            List[Tuple[str, float]]: List of (feature_name, importance_score) tuples
        """
        if self.tfidf_vectorizer is None:
            return []
        
        feature_names = self.get_feature_names()
        
        # Get feature importance scores
        importance_scores = []
        for idx in feature_indices[:top_n]:
            if idx < len(feature_names):
                importance_scores.append((feature_names[idx], float(idx)))
        
        return importance_scores

class DataSplitter:
    """
    Handles data splitting with stratification and validation.
    """
    
    def __init__(self, test_size: float = 0.2, val_size: float = 0.2, random_state: int = 42):
        """
        Initialize the DataSplitter.
        
        Args:
            test_size (float): Proportion of data for testing
            val_size (float): Proportion of training data for validation
            random_state (int): Random seed for reproducibility
        """
        self.test_size = test_size
        self.val_size = val_size
        self.random_state = random_state
    
    def split_data(self, X: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Split data into train, validation, and test sets with stratification.
        
        Args:
            X (np.ndarray): Feature matrix
            y (np.ndarray): Target labels
            
        Returns:
            Tuple: (X_train, X_val, X_test, y_train, y_val, y_test)
        """
        # First split: separate test set
        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y, 
            test_size=self.test_size, 
            random_state=self.random_state, 
            stratify=y
        )
        
        # Second split: separate train and validation sets
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, 
            test_size=self.val_size, 
            random_state=self.random_state, 
            stratify=y_temp
        )
        
        logger.info(f"Data split - Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")
        logger.info(f"Train labels distribution: {np.bincount(y_train)}")
        logger.info(f"Val labels distribution: {np.bincount(y_val)}")
        logger.info(f"Test labels distribution: {np.bincount(y_test)}")
        
        return X_train, X_val, X_test, y_train, y_val, y_test

class DataPreprocessingPipeline:
    """
    Complete data preprocessing pipeline combining all preprocessing steps.
    """
    
    def __init__(self, **kwargs):
        """
        Initialize the complete preprocessing pipeline.
        
        Args:
            **kwargs: Arguments passed to TextPreprocessor and DataSplitter
        """
        self.text_preprocessor = TextPreprocessor(**{k: v for k, v in kwargs.items() if k in ['language', 'max_features', 'min_df', 'max_df', 'ngram_range']})
        self.data_splitter = DataSplitter(**{k: v for k, v in kwargs.items() if k in ['test_size', 'val_size', 'random_state']})
        
        self.label_mapping = None
        self.preprocessing_stats = {}
    
    def fit_transform(self, df: pd.DataFrame, text_column: str = 'message', label_column: str = 'label') -> Dict[str, Any]:
        """
        Complete preprocessing pipeline: fit and transform data.
        
        Args:
            df (pd.DataFrame): Input dataframe
            text_column (str): Name of text column
            label_column (str): Name of label column
            
        Returns:
            Dict[str, Any]: Dictionary containing processed data and metadata
        """
        logger.info("Starting complete preprocessing pipeline...")
        
        # Preprocess texts
        logger.info("Preprocessing texts...")
        preprocessed_texts = [
            self.text_preprocessor.preprocess_text(text) 
            for text in df[text_column].astype(str)
        ]
        
        # Extract features
        logger.info("Extracting TF-IDF features...")
        X = self.text_preprocessor.fit_transform_features(preprocessed_texts)
        
        # Encode labels
        logger.info("Encoding labels...")
        y, self.label_mapping = self.text_preprocessor.encode_labels(df[label_column].tolist())
        
        # Split data
        logger.info("Splitting data...")
        X_train, X_val, X_test, y_train, y_val, y_test = self.data_splitter.split_data(X, y)
        
        # Calculate preprocessing statistics
        self.preprocessing_stats = {
            'original_samples': len(df),
            'features': X.shape[1],
            'train_samples': len(X_train),
            'val_samples': len(X_val),
            'test_samples': len(X_test),
            'label_distribution': dict(zip(*np.unique(y, return_counts=True))),
            'feature_names_count': len(self.text_preprocessor.get_feature_names())
        }
        
        logger.info(f"Preprocessing completed. Stats: {self.preprocessing_stats}")
        
        return {
            'X_train': X_train,
            'X_val': X_val,
            'X_test': X_test,
            'y_train': y_train,
            'y_val': y_val,
            'y_test': y_test,
            'label_mapping': self.label_mapping,
            'feature_names': self.text_preprocessor.get_feature_names(),
            'preprocessing_stats': self.preprocessing_stats,
            'text_preprocessor': self.text_preprocessor,
            'data_splitter': self.data_splitter
        }
    
    def transform_new_data(self, texts: List[str]) -> np.ndarray:
        """
        Transform new text data using fitted preprocessor.
        
        Args:
            texts (List[str]): List of texts to transform
            
        Returns:
            np.ndarray: Transformed feature matrix
        """
        if not self.text_preprocessor.is_fitted:
            raise ValueError("Pipeline not fitted. Call fit_transform first.")
        
        # Preprocess texts
        preprocessed_texts = [
            self.text_preprocessor.preprocess_text(text) 
            for text in texts
        ]
        
        # Transform to features
        return self.text_preprocessor.transform_features(preprocessed_texts)

# Convenience function
def preprocess_spam_data(df: pd.DataFrame, **kwargs) -> Dict[str, Any]:
    """
    Convenience function to preprocess spam email data.
    
    Args:
        df (pd.DataFrame): Input dataframe with 'message' and 'label' columns
        **kwargs: Additional arguments for preprocessing pipeline
        
    Returns:
        Dict[str, Any]: Processed data and metadata
    """
    pipeline = DataPreprocessingPipeline(**kwargs)
    return pipeline.fit_transform(df)

if __name__ == "__main__":
    # Example usage
    from data_manager import load_spam_dataset
    
    # Load data
    df = load_spam_dataset()
    
    # Preprocess data
    processed_data = preprocess_spam_data(df)
    
    print("Preprocessing completed!")
    print(f"Feature matrix shape: {processed_data['X_train'].shape}")
    print(f"Label mapping: {processed_data['label_mapping']}")
    print(f"Stats: {processed_data['preprocessing_stats']}")