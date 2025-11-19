"""
Visualization Components for Spam Email Classification

This module provides comprehensive visualization capabilities including
confusion matrices, performance metrics, ROC curves, and feature importance
plots for the spam email classification project.

Author: IoT Data Analysis Project
Date: 2025-11-19
"""

import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve, auc, precision_recall_curve
from sklearn.metrics import confusion_matrix, classification_report
import logging
from pathlib import Path

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Set style
plt.style.use('default')
sns.set_palette("husl")

class SpamClassificationVisualizer:
    """
    Comprehensive visualization toolkit for spam classification results.
    """
    
    def __init__(self, figsize=(10, 6), style='seaborn-v0_8'):
        """
        Initialize the visualizer.
        
        Args:
            figsize (tuple): Default figure size
            style (str): Matplotlib style
        """
        self.figsize = figsize
        self.style = style
        self.colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
        
        logger.info("SpamClassificationVisualizer initialized")
    
    def plot_confusion_matrix(self, y_true, y_pred, labels=None, normalize=False, 
                            title="Confusion Matrix", save_path=None):
        """
        Plot confusion matrix with enhanced styling.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            labels: Label names
            normalize (bool): Whether to normalize the matrix
            title (str): Plot title
            save_path (str): Path to save the plot
            
        Returns:
            matplotlib.figure.Figure: The figure object
        """
        # Calculate confusion matrix
        cm = confusion_matrix(y_true, y_pred)
        
        if normalize:
            cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
            fmt = '.2f'
        else:
            fmt = 'd'
        
        # Create plot
        fig, ax = plt.subplots(figsize=self.figsize)
        
        # Use seaborn heatmap
        sns.heatmap(cm, 
                   annot=True, 
                   fmt=fmt, 
                   cmap='Blues',
                   xticklabels=labels or ['Ham', 'Spam'],
                   yticklabels=labels or ['Ham', 'Spam'],
                   ax=ax)
        
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.set_xlabel('Predicted Label', fontsize=12)
        ax.set_ylabel('True Label', fontsize=12)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Confusion matrix saved to {save_path}")
        
        return fig
    
    def plot_interactive_confusion_matrix(self, y_true, y_pred, labels=None):
        """
        Create interactive confusion matrix using Plotly.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels  
            labels: Label names
            
        Returns:
            plotly.graph_objects.Figure: Interactive figure
        """
        cm = confusion_matrix(y_true, y_pred)
        labels = labels or ['Ham', 'Spam']
        
        # Create heatmap
        fig = go.Figure(data=go.Heatmap(
            z=cm,
            x=labels,
            y=labels,
            colorscale='Blues',
            text=cm,
            texttemplate="%{text}",
            textfont={"size": 16},
            hoverongaps=False
        ))
        
        fig.update_layout(
            title="Interactive Confusion Matrix",
            xaxis_title="Predicted Label",
            yaxis_title="True Label",
            font=dict(size=12)
        )
        
        return fig
    
    def plot_roc_curve(self, y_true, y_proba, title="ROC Curve", save_path=None):
        """
        Plot ROC curve.
        
        Args:
            y_true: True binary labels
            y_proba: Predicted probabilities for positive class
            title (str): Plot title
            save_path (str): Path to save the plot
            
        Returns:
            matplotlib.figure.Figure: The figure object
        """
        # Calculate ROC curve
        fpr, tpr, _ = roc_curve(y_true, y_proba)
        roc_auc = auc(fpr, tpr)
        
        # Create plot
        fig, ax = plt.subplots(figsize=self.figsize)
        
        ax.plot(fpr, tpr, color=self.colors[0], lw=2, 
               label=f'ROC curve (AUC = {roc_auc:.3f})')
        ax.plot([0, 1], [0, 1], color='gray', lw=1, linestyle='--', alpha=0.7)
        
        ax.set_xlim([0.0, 1.0])
        ax.set_ylim([0.0, 1.05])
        ax.set_xlabel('False Positive Rate', fontsize=12)
        ax.set_ylabel('True Positive Rate', fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.legend(loc="lower right")
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"ROC curve saved to {save_path}")
        
        return fig
    
    def plot_precision_recall_curve(self, y_true, y_proba, title="Precision-Recall Curve", save_path=None):
        """
        Plot Precision-Recall curve.
        
        Args:
            y_true: True binary labels
            y_proba: Predicted probabilities for positive class
            title (str): Plot title
            save_path (str): Path to save the plot
            
        Returns:
            matplotlib.figure.Figure: The figure object
        """
        # Calculate PR curve
        precision, recall, _ = precision_recall_curve(y_true, y_proba)
        pr_auc = auc(recall, precision)
        
        # Create plot
        fig, ax = plt.subplots(figsize=self.figsize)
        
        ax.plot(recall, precision, color=self.colors[1], lw=2,
               label=f'PR curve (AUC = {pr_auc:.3f})')
        
        ax.set_xlim([0.0, 1.0])
        ax.set_ylim([0.0, 1.05])
        ax.set_xlabel('Recall', fontsize=12)
        ax.set_ylabel('Precision', fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.legend(loc="lower left")
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"PR curve saved to {save_path}")
        
        return fig
    
    def plot_metrics_comparison(self, metrics_dict, title="Model Performance Metrics", save_path=None):
        """
        Plot comparison of different metrics.
        
        Args:
            metrics_dict (dict): Dictionary of metric names and values
            title (str): Plot title
            save_path (str): Path to save the plot
            
        Returns:
            matplotlib.figure.Figure: The figure object
        """
        metrics = list(metrics_dict.keys())
        values = list(metrics_dict.values())
        
        fig, ax = plt.subplots(figsize=self.figsize)
        
        bars = ax.bar(metrics, values, color=self.colors[:len(metrics)], alpha=0.8)
        
        # Add value labels on bars
        for bar, value in zip(bars, values):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.005,
                   f'{value:.3f}', ha='center', va='bottom', fontweight='bold')
        
        ax.set_ylim([0, 1])
        ax.set_ylabel('Score', fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.grid(True, axis='y', alpha=0.3)
        
        # Rotate x-axis labels if needed
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Metrics comparison saved to {save_path}")
        
        return fig
    
    def plot_feature_importance(self, feature_names, importance_scores, top_n=20, 
                              title="Top Features", save_path=None):
        """
        Plot feature importance.
        
        Args:
            feature_names (list): List of feature names
            importance_scores (list): List of importance scores
            top_n (int): Number of top features to show
            title (str): Plot title
            save_path (str): Path to save the plot
            
        Returns:
            matplotlib.figure.Figure: The figure object
        """
        # Sort features by importance
        indices = np.argsort(importance_scores)[-top_n:]
        
        fig, ax = plt.subplots(figsize=(8, max(6, top_n * 0.3)))
        
        ax.barh(range(len(indices)), [importance_scores[i] for i in indices],
               color=self.colors[2], alpha=0.8)
        
        ax.set_yticks(range(len(indices)))
        ax.set_yticklabels([feature_names[i] for i in indices])
        ax.set_xlabel('Importance Score', fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.grid(True, axis='x', alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Feature importance plot saved to {save_path}")
        
        return fig
    
    def create_performance_dashboard(self, classifier, X_test, y_test, save_dir=None):
        """
        Create a comprehensive performance dashboard.
        
        Args:
            classifier: Trained classifier object
            X_test: Test features
            y_test: Test labels
            save_dir (str): Directory to save plots
            
        Returns:
            dict: Dictionary of created figures
        """
        logger.info("Creating performance dashboard...")
        
        # Make predictions
        y_pred = classifier.model.predict(X_test)
        y_proba = classifier.model.predict_proba(X_test)[:, 1]  # Probability of positive class
        
        # Create save directory if specified
        if save_dir:
            save_path = Path(save_dir)
            save_path.mkdir(exist_ok=True)
        
        figures = {}
        
        # 1. Confusion Matrix
        fig_cm = self.plot_confusion_matrix(
            y_test, y_pred, 
            labels=classifier.label_encoder.classes_,
            title="Confusion Matrix",
            save_path=save_path / "confusion_matrix.png" if save_dir else None
        )
        figures['confusion_matrix'] = fig_cm
        
        # 2. ROC Curve
        fig_roc = self.plot_roc_curve(
            y_test, y_proba,
            title="ROC Curve",
            save_path=save_path / "roc_curve.png" if save_dir else None
        )
        figures['roc_curve'] = fig_roc
        
        # 3. Precision-Recall Curve
        fig_pr = self.plot_precision_recall_curve(
            y_test, y_proba,
            title="Precision-Recall Curve", 
            save_path=save_path / "pr_curve.png" if save_dir else None
        )
        figures['pr_curve'] = fig_pr
        
        # 4. Metrics Comparison
        metrics = {
            'Accuracy': classifier.results['accuracy'],
            'Precision': classifier.results['precision'],
            'Recall': classifier.results['recall'],
            'F1-Score': classifier.results['f1']
        }
        
        fig_metrics = self.plot_metrics_comparison(
            metrics,
            title="Model Performance Metrics",
            save_path=save_path / "metrics_comparison.png" if save_dir else None
        )
        figures['metrics_comparison'] = fig_metrics
        
        logger.info("Performance dashboard created successfully")
        return figures
    
    def plot_label_distribution(self, labels, title="Label Distribution", save_path=None):
        """
        Plot distribution of labels in the dataset.
        
        Args:
            labels: Array of labels
            title (str): Plot title
            save_path (str): Path to save the plot
            
        Returns:
            matplotlib.figure.Figure: The figure object
        """
        unique_labels, counts = np.unique(labels, return_counts=True)
        
        fig, ax = plt.subplots(figsize=self.figsize)
        
        bars = ax.bar(unique_labels, counts, color=self.colors[:len(unique_labels)], alpha=0.8)
        
        # Add count labels on bars
        for bar, count in zip(bars, counts):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + max(counts) * 0.01,
                   f'{count}', ha='center', va='bottom', fontweight='bold')
        
        ax.set_ylabel('Count', fontsize=12)
        ax.set_xlabel('Label', fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.grid(True, axis='y', alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Label distribution plot saved to {save_path}")
        
        return fig

# Convenience function
def visualize_spam_classification_results(classifier, X_test, y_test, save_dir="visualizations"):
    """
    Convenience function to create all visualizations.
    
    Args:
        classifier: Trained classifier
        X_test: Test features
        y_test: Test labels
        save_dir (str): Directory to save visualizations
        
    Returns:
        dict: Dictionary of created figures
    """
    visualizer = SpamClassificationVisualizer()
    return visualizer.create_performance_dashboard(classifier, X_test, y_test, save_dir)

if __name__ == "__main__":
    # Example usage
    from simple_svm_model import train_simple_spam_classifier
    from data_manager import load_spam_dataset
    
    # Load data and train model
    df = load_spam_dataset()
    classifier = train_simple_spam_classifier(df, max_features=1000)
    
    # Create visualizations
    figures = visualize_spam_classification_results(
        classifier, classifier.X_test, classifier.y_test
    )
    
    print("Visualizations created!")
    print(f"Created {len(figures)} plots")
    
    # Show plots
    plt.show()