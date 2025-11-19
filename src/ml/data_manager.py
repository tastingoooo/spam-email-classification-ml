"""
Data Management Module for Spam Email Classification

This module handles data loading, validation, and management for the spam email
classification project. It supports downloading data from remote URLs and
local file management.

Author: IoT Data Analysis Project
Date: 2025-11-19
"""

import os
import pandas as pd
import requests
from typing import Optional, Tuple
import logging
from pathlib import Path
import hashlib

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class DataManager:
    """
    Manages data loading, validation, and storage for the spam classification project.
    
    This class provides methods to download data from remote sources, validate data
    integrity, and manage local data storage with version control capabilities.
    """
    
    def __init__(self, data_dir: str = "data"):
        """
        Initialize the DataManager.
        
        Args:
            data_dir (str): Directory to store data files
        """
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(exist_ok=True)
        
        # Default dataset configuration
        self.dataset_config = {
            'sms_spam': {
                'url': 'https://raw.githubusercontent.com/PacktPublishing/Hands-On-Artificial-Intelligence-for-Cybersecurity/refs/heads/master/Chapter03/datasets/sms_spam_no_header.csv',
                'filename': 'sms_spam_dataset.csv',
                'columns': ['label', 'message'],
                'expected_classes': ['ham', 'spam']
            }
        }
    
    def download_data(self, dataset_name: str = 'sms_spam', force_reload: bool = False) -> Path:
        """
        Download dataset from configured URL.
        
        Args:
            dataset_name (str): Name of the dataset configuration to use
            force_reload (bool): Force re-download even if file exists
            
        Returns:
            Path: Path to the downloaded file
            
        Raises:
            ValueError: If dataset configuration not found
            ConnectionError: If download fails
        """
        if dataset_name not in self.dataset_config:
            raise ValueError(f"Unknown dataset: {dataset_name}")
        
        config = self.dataset_config[dataset_name]
        file_path = self.data_dir / config['filename']
        
        # Check if file already exists
        if file_path.exists() and not force_reload:
            logger.info(f"Dataset already exists at {file_path}")
            return file_path
        
        try:
            logger.info(f"Downloading dataset from {config['url']}")
            response = requests.get(config['url'], timeout=30)
            response.raise_for_status()
            
            # Save the data
            with open(file_path, 'wb') as f:
                f.write(response.content)
            
            logger.info(f"Dataset downloaded successfully to {file_path}")
            return file_path
            
        except requests.RequestException as e:
            logger.error(f"Failed to download dataset: {e}")
            raise ConnectionError(f"Could not download dataset: {e}")
    
    def load_data(self, dataset_name: str = 'sms_spam', download_if_missing: bool = True) -> pd.DataFrame:
        """
        Load dataset into a pandas DataFrame.
        
        Args:
            dataset_name (str): Name of the dataset to load
            download_if_missing (bool): Download dataset if not found locally
            
        Returns:
            pd.DataFrame: Loaded dataset
            
        Raises:
            FileNotFoundError: If file not found and download_if_missing is False
            ValueError: If data validation fails
        """
        config = self.dataset_config[dataset_name]
        file_path = self.data_dir / config['filename']
        
        # Download if missing
        if not file_path.exists() and download_if_missing:
            file_path = self.download_data(dataset_name)
        elif not file_path.exists():
            raise FileNotFoundError(f"Dataset file not found: {file_path}")
        
        try:
            # Load the CSV file
            df = pd.read_csv(file_path, names=config['columns'], encoding='utf-8')
            logger.info(f"Loaded dataset with shape: {df.shape}")
            
            # Validate the data
            self._validate_data(df, config)
            
            return df
            
        except Exception as e:
            logger.error(f"Failed to load dataset: {e}")
            raise ValueError(f"Could not load dataset: {e}")
    
    def _validate_data(self, df: pd.DataFrame, config: dict) -> None:
        """
        Validate the loaded dataset.
        
        Args:
            df (pd.DataFrame): Dataset to validate
            config (dict): Dataset configuration
            
        Raises:
            ValueError: If validation fails
        """
        # Check if DataFrame is empty
        if df.empty:
            raise ValueError("Dataset is empty")
        
        # Check for required columns
        expected_columns = config['columns']
        if not all(col in df.columns for col in expected_columns):
            raise ValueError(f"Missing required columns. Expected: {expected_columns}")
        
        # Check for missing values
        missing_counts = df.isnull().sum()
        if missing_counts.any():
            logger.warning(f"Found missing values: {missing_counts.to_dict()}")
        
        # Validate label classes
        if 'expected_classes' in config:
            unique_labels = df['label'].unique()
            expected_classes = config['expected_classes']
            unexpected_labels = set(unique_labels) - set(expected_classes)
            if unexpected_labels:
                logger.warning(f"Found unexpected label classes: {unexpected_labels}")
        
        # Log data statistics
        label_counts = df['label'].value_counts()
        logger.info(f"Label distribution: {label_counts.to_dict()}")
        
        # Check for class imbalance
        if len(label_counts) > 1:
            imbalance_ratio = label_counts.max() / label_counts.min()
            if imbalance_ratio > 3:
                logger.warning(f"Dataset shows class imbalance (ratio: {imbalance_ratio:.2f})")
    
    def get_data_info(self, dataset_name: str = 'sms_spam') -> dict:
        """
        Get information about a dataset.
        
        Args:
            dataset_name (str): Name of the dataset
            
        Returns:
            dict: Dataset information including file size, modification time, etc.
        """
        config = self.dataset_config[dataset_name]
        file_path = self.data_dir / config['filename']
        
        info = {
            'dataset_name': dataset_name,
            'file_path': str(file_path),
            'exists': file_path.exists(),
            'url': config['url']
        }
        
        if file_path.exists():
            stat = file_path.stat()
            info.update({
                'file_size_bytes': stat.st_size,
                'file_size_mb': stat.st_size / (1024 * 1024),
                'modified_time': stat.st_mtime,
                'file_hash': self._calculate_file_hash(file_path)
            })
        
        return info
    
    def _calculate_file_hash(self, file_path: Path) -> str:
        """Calculate MD5 hash of a file for integrity checking."""
        hash_md5 = hashlib.md5()
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(4096), b""):
                hash_md5.update(chunk)
        return hash_md5.hexdigest()

# Utility functions for easy access
def load_spam_dataset(data_dir: str = "data", force_download: bool = False) -> pd.DataFrame:
    """
    Convenience function to load the spam dataset.
    
    Args:
        data_dir (str): Directory containing data files
        force_download (bool): Force re-download of data
        
    Returns:
        pd.DataFrame: Loaded spam dataset
    """
    manager = DataManager(data_dir)
    if force_download:
        manager.download_data('sms_spam', force_reload=True)
    return manager.load_data('sms_spam')

if __name__ == "__main__":
    # Example usage
    manager = DataManager()
    
    # Get data info
    info = manager.get_data_info()
    print("Dataset Info:", info)
    
    # Load data
    df = manager.load_data()
    print(f"Loaded dataset shape: {df.shape}")
    print(f"Label distribution:\n{df['label'].value_counts()}")
    print(f"Sample data:\n{df.head()}")