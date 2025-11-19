"""
Basic tests for the Spam Email Classification system.

These tests verify core functionality of the ML pipeline and components.
"""

import sys
from pathlib import Path
import pytest

# Add src to path
current_dir = Path(__file__).parent
src_dir = current_dir.parent / "src"
sys.path.append(str(src_dir))

def test_data_manager():
    """Test data loading functionality."""
    from ml.data_manager import DataManager
    
    manager = DataManager()
    
    # Test data info retrieval
    info = manager.get_data_info()
    assert isinstance(info, dict)
    assert 'dataset_name' in info
    assert 'url' in info
    
    # Test data loading
    df = manager.load_data()
    assert len(df) > 0
    assert 'label' in df.columns
    assert 'message' in df.columns
    
    print("✅ Data manager tests passed")

def test_simple_svm_model():
    """Test SVM model functionality."""
    from ml.simple_svm_model import SimpleSpamClassifier
    from ml.data_manager import load_spam_dataset
    
    # Load small sample of data for testing
    df = load_spam_dataset()
    df_sample = df.sample(100, random_state=42)
    
    # Initialize classifier
    classifier = SimpleSpamClassifier(max_features=100)
    
    # Test data preparation
    X_train, X_test, y_train, y_test, label_mapping = classifier.prepare_data(df_sample)
    
    assert X_train.shape[0] > 0
    assert X_test.shape[0] > 0
    assert len(label_mapping) == 2
    
    # Test training
    classifier.train(X_train, y_train, tune_hyperparameters=False)
    assert classifier.is_trained
    
    # Test evaluation
    results = classifier.evaluate(X_test, y_test)
    assert 'accuracy' in results
    assert 0 <= results['accuracy'] <= 1
    
    # Test prediction
    test_texts = ["Free money now!", "How are you?"]
    predictions, probabilities = classifier.predict(test_texts)
    assert len(predictions) == 2
    assert len(probabilities) == 2
    
    print("✅ SVM model tests passed")

def test_text_preprocessing():
    """Test text preprocessing functionality."""
    from ml.simple_svm_model import SimpleSpamClassifier
    
    classifier = SimpleSpamClassifier()
    
    # Test simple preprocessing
    text = "Hello! How are you doing? Visit www.example.com for FREE money!!!"
    cleaned = classifier.simple_preprocess(text)
    
    assert cleaned.lower() == cleaned  # Should be lowercase
    assert "!!!" not in cleaned  # Punctuation removed
    assert len(cleaned) > 0
    
    print("✅ Text preprocessing tests passed")

def test_streamlit_components():
    """Test that Streamlit app components can be imported."""
    try:
        # Test imports
        import streamlit as st
        import plotly.graph_objects as go
        import plotly.express as px
        
        print("✅ Streamlit components import successfully")
        
    except ImportError as e:
        pytest.fail(f"Streamlit components import failed: {e}")

def run_all_tests():
    """Run all tests manually."""
    print("🧪 Running Spam Classification Tests...\n")
    
    try:
        test_data_manager()
        test_simple_svm_model()
        test_text_preprocessing()
        test_streamlit_components()
        
        print("\n🎉 All tests passed successfully!")
        
    except Exception as e:
        print(f"\n❌ Test failed: {e}")
        raise

if __name__ == "__main__":
    run_all_tests()