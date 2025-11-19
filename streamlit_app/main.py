"""
Streamlit Frontend for Spam Email Classification

Interactive web application for spam email classification with real-time
predictions, visualizations, and model performance monitoring.

Author: IoT Data Analysis Project
Date: 2025-11-19
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import sys
import os
from pathlib import Path

# Add src directory to path
current_dir = Path(__file__).parent
src_dir = current_dir.parent / "src"
sys.path.append(str(src_dir))

# Import our modules
from ml.data_manager import load_spam_dataset
from ml.simple_svm_model import SimpleSpamClassifier, train_simple_spam_classifier
from visualization.spam_visualizer import SpamClassificationVisualizer

# Page configuration
st.set_page_config(
    page_title="Spam Email Classifier",
    page_icon="📧",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    .prediction-box {
        background-color: #e8f4fd;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_data():
    """Load the spam dataset."""
    return load_spam_dataset()

@st.cache_resource
def train_model(max_features=1000):
    """Train the spam classification model."""
    df = load_data()
    return train_simple_spam_classifier(df, max_features=max_features)

def create_interactive_confusion_matrix(y_true, y_pred, labels):
    """Create interactive confusion matrix."""
    from sklearn.metrics import confusion_matrix
    
    cm = confusion_matrix(y_true, y_pred)
    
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
        title="Confusion Matrix",
        xaxis_title="Predicted Label",
        yaxis_title="True Label",
        width=400,
        height=400
    )
    
    return fig

def create_metrics_chart(results):
    """Create metrics comparison chart."""
    metrics = ['accuracy', 'precision', 'recall', 'f1']
    values = [results[metric] for metric in metrics]
    
    fig = go.Figure(data=[
        go.Bar(x=metrics, y=values, 
               marker_color=['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728'])
    ])
    
    fig.update_layout(
        title="Model Performance Metrics",
        yaxis_title="Score",
        xaxis_title="Metrics",
        yaxis=dict(range=[0, 1]),
        width=400,
        height=400
    )
    
    # Add value labels on bars
    for i, v in enumerate(values):
        fig.add_annotation(
            x=metrics[i],
            y=v + 0.02,
            text=f"{v:.3f}",
            showarrow=False,
            font=dict(size=12, color="black")
        )
    
    return fig

def create_roc_curve(y_true, y_proba):
    """Create ROC curve."""
    from sklearn.metrics import roc_curve, auc
    
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    roc_auc = auc(fpr, tpr)
    
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=fpr, y=tpr,
        mode='lines',
        name=f'ROC Curve (AUC = {roc_auc:.3f})',
        line=dict(color='#1f77b4', width=2)
    ))
    
    fig.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1],
        mode='lines',
        name='Random',
        line=dict(color='gray', dash='dash'),
        showlegend=False
    ))
    
    fig.update_layout(
        title="ROC Curve",
        xaxis_title="False Positive Rate",
        yaxis_title="True Positive Rate",
        width=400,
        height=400
    )
    
    return fig

def main():
    """Main Streamlit application."""
    
    # Header
    st.markdown('<h1 class="main-header">📧 Spam Email Classification Dashboard</h1>', 
                unsafe_allow_html=True)
    
    # Sidebar
    st.sidebar.header("⚙️ Configuration")
    
    # Model parameters
    max_features = st.sidebar.slider("Max TF-IDF Features", 500, 5000, 1000, 250)
    
    # Load/train model
    with st.spinner("Loading model..."):
        classifier = train_model(max_features)
    
    # Main navigation
    tab1, tab2, tab3, tab4 = st.tabs(["🔍 Prediction", "📊 Performance", "📈 Visualizations", "📋 Dataset"])
    
    # Tab 1: Prediction Interface
    with tab1:
        st.header("Real-time Spam Detection")
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            # Text input methods
            input_method = st.radio("Input Method:", 
                                   ["Single Text", "Batch Upload"])
            
            if input_method == "Single Text":
                # Single text prediction
                user_text = st.text_area(
                    "Enter email/SMS text to classify:",
                    placeholder="Type your message here...",
                    height=150
                )
                
                if st.button("🔍 Classify", type="primary"):
                    if user_text.strip():
                        # Make prediction
                        predictions, probabilities = classifier.predict([user_text])
                        
                        # Display results
                        prediction = predictions[0]
                        prob = probabilities[0]
                        
                        # Color coding
                        color = "🔴" if prediction == "spam" else "🟢"
                        
                        st.markdown(f"""
                        <div class="prediction-box">
                            <h3>{color} Prediction: {prediction.upper()}</h3>
                            <p><strong>Confidence:</strong> {max(prob):.2%}</p>
                            <p><strong>Spam Probability:</strong> {prob[1]:.2%}</p>
                            <p><strong>Ham Probability:</strong> {prob[0]:.2%}</p>
                        </div>
                        """, unsafe_allow_html=True)
                    else:
                        st.warning("Please enter some text to classify.")
            
            else:
                # Batch upload
                uploaded_file = st.file_uploader(
                    "Upload CSV file with 'message' column",
                    type=['csv']
                )
                
                if uploaded_file:
                    df_upload = pd.read_csv(uploaded_file)
                    
                    if 'message' in df_upload.columns:
                        st.success(f"Loaded {len(df_upload)} messages")
                        
                        if st.button("🔍 Classify All", type="primary"):
                            # Make batch predictions
                            predictions, probabilities = classifier.predict(df_upload['message'].tolist())
                            
                            df_upload['prediction'] = predictions
                            df_upload['spam_probability'] = [p[1] for p in probabilities]
                            
                            # Display results
                            st.subheader("Batch Classification Results")
                            st.dataframe(df_upload)
                            
                            # Download results
                            csv = df_upload.to_csv(index=False)
                            st.download_button(
                                "📥 Download Results",
                                csv,
                                "spam_classification_results.csv",
                                "text/csv"
                            )
                    else:
                        st.error("CSV file must contain a 'message' column")
        
        with col2:
            # Quick examples
            st.subheader("📝 Quick Examples")
            
            examples = [
                "Free money! Click here now! Limited time offer!",
                "Hi John, are we still meeting for lunch tomorrow?",
                "WINNER! You've won $1000! Click link to claim prize!",
                "Thanks for your help with the project today.",
                "Urgent! Your account will be closed! Act now!"
            ]
            
            for i, example in enumerate(examples):
                if st.button(f"Try Example {i+1}", key=f"example_{i}"):
                    st.text_area("Example text:", example, key=f"example_text_{i}")
    
    # Tab 2: Performance Metrics
    with tab2:
        st.header("Model Performance Overview")
        
        # Key metrics
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric(
                "Accuracy",
                f"{classifier.results['accuracy']:.1%}",
                delta=None
            )
        
        with col2:
            st.metric(
                "Precision", 
                f"{classifier.results['precision']:.1%}",
                delta=None
            )
        
        with col3:
            st.metric(
                "Recall",
                f"{classifier.results['recall']:.1%}",
                delta=None
            )
        
        with col4:
            st.metric(
                "F1-Score",
                f"{classifier.results['f1']:.1%}",
                delta=None
            )
        
        # Classification report
        st.subheader("📋 Detailed Classification Report")
        st.text(classifier.results['classification_report'])
        
        # Model info
        st.subheader("🔧 Model Configuration")
        col1, col2 = st.columns(2)
        
        with col1:
            st.info(f"""
            **Model Type:** Support Vector Machine (SVM)
            **Kernel:** {classifier.model.kernel}
            **C Parameter:** {classifier.model.C}
            """)
        
        with col2:
            st.info(f"""
            **Features:** {max_features} TF-IDF features
            **Training Samples:** {classifier.X_test.shape[0] * 4}  
            **Test Samples:** {classifier.X_test.shape[0]}
            """)
    
    # Tab 3: Visualizations
    with tab3:
        st.header("Model Performance Visualizations")
        
        # Get predictions for visualizations
        y_pred = classifier.model.predict(classifier.X_test)
        y_proba = classifier.model.predict_proba(classifier.X_test)[:, 1]
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Confusion Matrix
            st.subheader("🔢 Confusion Matrix")
            fig_cm = create_interactive_confusion_matrix(
                classifier.y_test, y_pred, classifier.label_encoder.classes_
            )
            st.plotly_chart(fig_cm, use_container_width=True)
            
            # Metrics Chart
            st.subheader("📊 Performance Metrics")
            fig_metrics = create_metrics_chart(classifier.results)
            st.plotly_chart(fig_metrics, use_container_width=True)
        
        with col2:
            # ROC Curve
            st.subheader("📈 ROC Curve")
            fig_roc = create_roc_curve(classifier.y_test, y_proba)
            st.plotly_chart(fig_roc, use_container_width=True)
            
            # Feature importance (if available)
            st.subheader("🔤 Top TF-IDF Features")
            if hasattr(classifier.vectorizer, 'get_feature_names_out'):
                feature_names = classifier.vectorizer.get_feature_names_out()
                # Show top features (simplified)
                top_features = feature_names[:20]  # First 20 features as example
                feature_df = pd.DataFrame({
                    'Feature': top_features,
                    'Index': range(len(top_features))
                })
                st.dataframe(feature_df, use_container_width=True)
    
    # Tab 4: Dataset Information
    with tab4:
        st.header("Dataset Overview")
        
        # Load dataset info
        df = load_data()
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("📊 Dataset Statistics")
            st.info(f"""
            **Total Samples:** {len(df):,}
            **Ham Messages:** {len(df[df['label'] == 'ham']):,}
            **Spam Messages:** {len(df[df['label'] == 'spam']):,}
            **Spam Ratio:** {len(df[df['label'] == 'spam']) / len(df):.1%}
            """)
            
            # Label distribution chart
            label_counts = df['label'].value_counts()
            fig_dist = px.pie(
                values=label_counts.values,
                names=label_counts.index,
                title="Label Distribution",
                color_discrete_map={'ham': '#2ca02c', 'spam': '#d62728'}
            )
            st.plotly_chart(fig_dist, use_container_width=True)
        
        with col2:
            st.subheader("📝 Sample Messages")
            
            # Show sample messages
            st.write("**Ham Examples:**")
            ham_samples = df[df['label'] == 'ham']['message'].sample(3)
            for i, msg in enumerate(ham_samples):
                st.write(f"{i+1}. {msg[:100]}...")
            
            st.write("**Spam Examples:**")
            spam_samples = df[df['label'] == 'spam']['message'].sample(3)
            for i, msg in enumerate(spam_samples):
                st.write(f"{i+1}. {msg[:100]}...")
        
        # Raw data view
        if st.checkbox("Show Raw Dataset"):
            st.subheader("🗂️ Raw Dataset")
            st.dataframe(df.head(100), use_container_width=True)
    
    # Footer
    st.markdown("---")
    st.markdown(
        "**Spam Email Classification Dashboard** | "
        "Built with Streamlit | IoT Data Analysis Project 2025"
    )

if __name__ == "__main__":
    main()