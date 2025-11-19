"""
Simple SVM Model for Spam Email Classification

A simplified implementation to get the basic ML pipeline working.
This focuses on core functionality without complex preprocessing.

Author: IoT Data Analysis Project
Date: 2025-11-19
"""

import pandas as pd
import numpy as np
from sklearn.svm import SVC
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix
import re
import string
import logging
import joblib
from pathlib import Path

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class SimpleSpamClassifier:
    """
    Simple SVM-based spam email classifier with basic text preprocessing.
    """
    
    def __init__(self, max_features=5000, test_size=0.2, random_state=42):
        """
        Initialize the classifier.
        
        Args:
            max_features (int): Maximum number of TF-IDF features
            test_size (float): Proportion of data for testing
            random_state (int): Random seed for reproducibility
        """
        self.max_features = max_features
        self.test_size = test_size
        self.random_state = random_state
        
        # Initialize components
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            stop_words='english',
            lowercase=True,
            ngram_range=(1, 2)
        )
        self.label_encoder = LabelEncoder()
        self.model = SVC(random_state=random_state, probability=True)
        
        # Storage for results
        self.results = {}
        self.is_trained = False
        
        logger.info(f"SimpleSpamClassifier initialized with max_features={max_features}")
    
    def simple_preprocess(self, text):
        """
        Simple text preprocessing.
        
        Args:
            text (str): Raw text
            
        Returns:
            str: Cleaned text
        """
        if not isinstance(text, str):
            return ""
        
        # Convert to lowercase
        text = text.lower()
        
        # Remove punctuation and digits
        text = re.sub(r'[{}0-9]'.format(re.escape(string.punctuation)), ' ', text)
        
        # Remove extra whitespace
        text = ' '.join(text.split())
        
        return text
    
    def prepare_data(self, df, text_column='message', label_column='label'):
        """
        Prepare data for training.
        
        Args:
            df (pd.DataFrame): Input dataframe
            text_column (str): Name of text column
            label_column (str): Name of label column
            
        Returns:
            tuple: Prepared data splits
        """
        logger.info("Preparing data...")
        
        # Simple preprocessing
        texts = df[text_column].astype(str).apply(self.simple_preprocess)
        labels = df[label_column]
        
        # Encode labels
        y = self.label_encoder.fit_transform(labels)
        label_mapping = {label: code for code, label in enumerate(self.label_encoder.classes_)}
        logger.info(f"Label mapping: {label_mapping}")
        
        # Extract features
        X = self.vectorizer.fit_transform(texts)
        logger.info(f"Feature matrix shape: {X.shape}")
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=self.test_size, random_state=self.random_state, 
            stratify=y
        )
        
        logger.info(f"Train shape: {X_train.shape}, Test shape: {X_test.shape}")
        logger.info(f"Train labels: {np.bincount(y_train)}, Test labels: {np.bincount(y_test)}")
        
        return X_train, X_test, y_train, y_test, label_mapping
    
    def train(self, X_train, y_train, tune_hyperparameters=True):
        """
        Train the SVM model.
        
        Args:
            X_train: Training features
            y_train: Training labels
            tune_hyperparameters (bool): Whether to tune hyperparameters
        """
        logger.info("Training SVM model...")
        
        if tune_hyperparameters:
            # Grid search for best parameters
            param_grid = {
                'C': [0.1, 1, 10],
                'kernel': ['linear', 'rbf'],
                'gamma': ['scale', 'auto']
            }
            
            grid_search = GridSearchCV(
                SVC(random_state=self.random_state, probability=True),
                param_grid,
                cv=3,
                scoring='f1',
                n_jobs=-1
            )
            
            grid_search.fit(X_train, y_train)
            self.model = grid_search.best_estimator_
            
            logger.info(f"Best parameters: {grid_search.best_params_}")
            logger.info(f"Best CV score: {grid_search.best_score_:.4f}")
        else:
            # Train with default parameters
            self.model.fit(X_train, y_train)
        
        self.is_trained = True
        logger.info("Model training completed")
    
    def evaluate(self, X_test, y_test):
        """
        Evaluate the model.
        
        Args:
            X_test: Test features
            y_test: Test labels
            
        Returns:
            dict: Evaluation results
        """
        if not self.is_trained:
            raise ValueError("Model not trained yet")
        
        logger.info("Evaluating model...")
        
        # Make predictions
        y_pred = self.model.predict(X_test)
        y_proba = self.model.predict_proba(X_test)
        
        # Calculate metrics
        results = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, average='weighted', zero_division=0),
            'recall': recall_score(y_test, y_pred, average='weighted', zero_division=0),
            'f1': f1_score(y_test, y_pred, average='weighted', zero_division=0),
            'confusion_matrix': confusion_matrix(y_test, y_pred),
            'classification_report': classification_report(y_test, y_pred, 
                                                         target_names=self.label_encoder.classes_)
        }
        
        # Store results
        self.results = results
        
        # Log results
        logger.info(f"Accuracy: {results['accuracy']:.4f}")
        logger.info(f"Precision: {results['precision']:.4f}")
        logger.info(f"Recall: {results['recall']:.4f}")
        logger.info(f"F1-score: {results['f1']:.4f}")
        
        return results
    
    def predict(self, texts):
        """
        Make predictions on new texts.
        
        Args:
            texts (list): List of texts to classify
            
        Returns:
            tuple: (predictions, probabilities)
        """
        if not self.is_trained:
            raise ValueError("Model not trained yet")
        
        # Preprocess texts
        processed_texts = [self.simple_preprocess(text) for text in texts]
        
        # Extract features
        X = self.vectorizer.transform(processed_texts)
        
        # Make predictions
        predictions = self.model.predict(X)
        probabilities = self.model.predict_proba(X)
        
        # Convert back to original labels
        label_predictions = self.label_encoder.inverse_transform(predictions)
        
        return label_predictions, probabilities
    
    def save_model(self, model_dir="models"):
        """
        Save the trained model.
        
        Args:
            model_dir (str): Directory to save model
        """
        if not self.is_trained:
            raise ValueError("Model not trained yet")
        
        model_path = Path(model_dir)
        model_path.mkdir(exist_ok=True)
        
        # Save components
        joblib.dump(self.model, model_path / "svm_model.pkl")
        joblib.dump(self.vectorizer, model_path / "vectorizer.pkl")
        joblib.dump(self.label_encoder, model_path / "label_encoder.pkl")
        
        logger.info(f"Model saved to {model_path}")
    
    def load_model(self, model_dir="models"):
        """
        Load a trained model.
        
        Args:
            model_dir (str): Directory containing model files
        """
        model_path = Path(model_dir)
        
        # Load components
        self.model = joblib.load(model_path / "svm_model.pkl")
        self.vectorizer = joblib.load(model_path / "vectorizer.pkl")
        self.label_encoder = joblib.load(model_path / "label_encoder.pkl")
        
        self.is_trained = True
        logger.info(f"Model loaded from {model_path}")

def train_simple_spam_classifier(df, **kwargs):
    """
    Convenience function to train a spam classifier.
    
    Args:
        df (pd.DataFrame): Input dataframe
        **kwargs: Additional arguments for the classifier
        
    Returns:
        SimpleSpamClassifier: Trained classifier
    """
    classifier = SimpleSpamClassifier(**kwargs)
    
    # Prepare data
    X_train, X_test, y_train, y_test, label_mapping = classifier.prepare_data(df)
    
    # Train model
    classifier.train(X_train, y_train)
    
    # Evaluate model
    results = classifier.evaluate(X_test, y_test)
    
    # Store additional info
    classifier.label_mapping = label_mapping
    classifier.X_test = X_test
    classifier.y_test = y_test
    
    return classifier

if __name__ == "__main__":
    # Example usage
    from data_manager import load_spam_dataset
    
    # Load data
    df = load_spam_dataset()
    
    # Train classifier
    classifier = train_simple_spam_classifier(df, max_features=1000)
    
    # Test predictions
    test_texts = [
        "Free money! Click here now!",
        "Hi, how are you doing today?"
    ]
    
    predictions, probabilities = classifier.predict(test_texts)
    
    for text, pred, prob in zip(test_texts, predictions, probabilities):
        print(f"Text: {text}")
        print(f"Prediction: {pred}")
        print(f"Probability: {prob}")
        print("---")