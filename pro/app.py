"""
ML Classification System with AI Assistant
Main Streamlit Application

This application provides a complete interface for:
- Uploading and configuring CSV data
- Training classification models
- Evaluating model performance
- Saving and loading trained models
- AI-powered chat for data understanding
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, Any, List, Optional
import os

# Import local modules
from data_loader import (
    load_csv, preview_data, get_column_info, get_column_statistics,
    preprocess_data, split_data, validate_data, create_preprocessing_pipeline
)
from models import (
    get_available_models, train_model, evaluate_model, get_feature_importance,
    save_model_package, load_model_package, list_saved_models, predict_single
)
from config import ModelConfig
from ai_assistant import AIAssistant, test_api_connection


# Page configuration
st.set_page_config(
    page_title="ML Classification System",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .stMetric {
        background-color: #f0f2f6;
        padding: 15px;
        border-radius: 10px;
    }
    .success-box {
        background-color: #d4edda;
        border: 1px solid #c3e6cb;
        padding: 10px;
        border-radius: 5px;
        color: #155724;
    }
    .warning-box {
        background-color: #fff3cd;
        border: 1px solid #ffeeba;
        padding: 10px;
        border-radius: 5px;
        color: #856404;
    }
    .chat-message {
        padding: 10px;
        border-radius: 10px;
        margin: 5px 0;
    }
    .user-message {
        background-color: #e3f2fd;
        text-align: right;
    }
    .assistant-message {
        background-color: #f5f5f5;
    }
</style>
""", unsafe_allow_html=True)


def init_session_state():
    """Initialize session state variables."""
    defaults = {
        'api_provider': 'openai',
        'api_key': '',
        'api_model': None,
        'api_connected': False,
        'uploaded_files': [],
        'dataframe': None,
        'column_info': None,
        'feature_columns': [],
        'target_column': None,
        'preprocessor': None,
        'label_encoder': None,
        'trained_model': None,
        'model_type': None,
        'metrics': None,
        'feature_importance': None,
        'ai_assistant': None,
        'chat_history': [],
        'loaded_model_path': None
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def render_sidebar():
    """Render the sidebar with API key management and navigation."""
    with st.sidebar:
        st.title("🤖 ML Assistant")
        st.markdown("---")
        
        # API Key Management Section
        st.header("🔐 API Configuration")
        
        provider = st.selectbox(
            "AI Provider",
            options=['openai', 'anthropic', 'google'],
            index=['openai', 'anthropic', 'google'].index(st.session_state.api_provider) if st.session_state.api_provider in ['openai', 'anthropic', 'google'] else 0,
            key='provider_select',
            help="Select your AI provider (Google = Gemini)"
        )
        st.session_state.api_provider = provider
        
        # Model selection for Google AI
        if provider == 'google':
            google_models = [
                'gemini-1.5-flash',
                'gemini-1.5-flash-8b', 
                'gemini-1.5-pro',
                'gemini-2.0-flash-exp',
                'gemini-exp-1206'
            ]
            selected_model = st.selectbox(
                "Model",
                options=google_models,
                index=google_models.index(st.session_state.api_model) if st.session_state.api_model in google_models else 0,
                key='model_select',
                help="Select a Gemini model from AI Studio"
            )
            st.session_state.api_model = selected_model
        else:
            st.session_state.api_model = None
        
        api_key = st.text_input(
            "API Key",
            type="password",
            value=st.session_state.api_key,
            placeholder=f"Enter your {provider.title()} API key",
            help="Your API key is stored in memory only and never saved to disk"
        )
        st.session_state.api_key = api_key
        
        col1, col2 = st.columns(2)
        with col1:
            if st.button("🔗 Test Connection", disabled=not api_key):
                # Reset AI assistant so it will reinitialize with new credentials
                st.session_state.ai_assistant = None
                st.session_state._assistant_initialized = False
                with st.spinner("Testing..."):
                    result = test_api_connection(provider, api_key, st.session_state.api_model)
                    if result['success']:
                        st.session_state.api_connected = True
                        st.success("✅ Connected!")
                    else:
                        st.session_state.api_connected = False
                        st.error(f"❌ {result['message'][:50]}...")
        
        with col2:
            if st.session_state.api_connected:
                st.success("Active")
            else:
                st.warning("Inactive")
        
        st.markdown("---")
        
        # Model Management Section
        st.header("📁 Saved Models")
        saved_models = list_saved_models()
        
        if saved_models:
            model_names = [m['name'] for m in saved_models]
            selected_model = st.selectbox(
                "Select a model to load",
                options=[""] + model_names,
                index=0
            )
            
            if selected_model and st.button("📥 Load Model"):
                model_info = next(m for m in saved_models if m['name'] == selected_model)
                with st.spinner("Loading model..."):
                    try:
                        model, preprocessor, label_encoder, config = load_model_package(model_info['path'])
                        st.session_state.trained_model = model
                        st.session_state.preprocessor = preprocessor
                        st.session_state.label_encoder = label_encoder
                        st.session_state.model_type = config.model_type
                        st.session_state.feature_columns = config.feature_columns
                        st.session_state.target_column = config.target_column
                        st.session_state.metrics = config.metrics
                        st.session_state.loaded_model_path = model_info['path']
                        st.success(f"✅ Loaded: {selected_model}")
                    except Exception as e:
                        st.error(f"Error loading model: {e}")
        else:
            st.info("No saved models yet")
        
        st.markdown("---")
        st.caption("💡 API keys are stored in memory only")
        st.caption("🔒 Keys are never saved to disk")


def render_data_upload():
    """Render the data upload and configuration section."""
    st.header("📊 Data Upload & Configuration")
    
    # File Upload
    uploaded_files = st.file_uploader(
        "Upload CSV files",
        type=['csv'],
        accept_multiple_files=True,
        help="Upload one or more CSV files for analysis"
    )
    
    if uploaded_files:
        st.session_state.uploaded_files = uploaded_files
        
        # Select which file to use
        file_names = [f.name for f in uploaded_files]
        selected_file = st.selectbox("Select file to analyze", file_names)
        
        # Load selected file
        selected_file_obj = next(f for f in uploaded_files if f.name == selected_file)
        selected_file_obj.seek(0)  # Reset file pointer
        
        try:
            df = load_csv(selected_file_obj)
            st.session_state.dataframe = df
            st.session_state.column_info = get_column_info(df)
            
            # Data Preview
            st.subheader("📋 Data Preview")
            st.dataframe(preview_data(df, 10), use_container_width=True)
            
            # Column Information
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Rows", len(df))
            with col2:
                st.metric("Columns", len(df.columns))
            with col3:
                missing = df.isnull().sum().sum()
                st.metric("Missing Values", missing)
            
            # Column Configuration
            st.subheader("⚙️ Column Configuration")
            
            col1, col2 = st.columns(2)
            
            with col1:
                target_column = st.selectbox(
                    "🎯 Target Column (for classification)",
                    options=[""] + list(df.columns),
                    index=0,
                    help="Select the column you want to predict"
                )
                if target_column:
                    st.session_state.target_column = target_column
                    # Show class distribution
                    st.write("**Class Distribution:**")
                    value_counts = df[target_column].value_counts()
                    st.bar_chart(value_counts)
            
            with col2:
                available_features = [c for c in df.columns if c != target_column]
                feature_columns = st.multiselect(
                    "📊 Feature Columns (inputs)",
                    options=available_features,
                    default=available_features if len(available_features) <= 10 else [],
                    help="Select columns to use as features for prediction"
                )
                st.session_state.feature_columns = feature_columns
            
            # Validation
            if target_column and feature_columns:
                validation = validate_data(df, feature_columns, target_column)
                if validation['valid']:
                    st.success("✅ Data configuration is valid")
                    if validation['warnings']:
                        for warning in validation['warnings']:
                            st.warning(warning)
                else:
                    for error in validation['errors']:
                        st.error(error)
                        
        except Exception as e:
            st.error(f"Error loading file: {e}")
    else:
        st.info("👆 Upload a CSV file to get started")


def render_preprocessing():
    """Render preprocessing configuration section."""
    st.header("🔧 Preprocessing Configuration")
    
    if st.session_state.dataframe is None:
        st.warning("Please upload data first")
        return
    
    df = st.session_state.dataframe
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Missing Value Handling")
        numeric_strategy = st.selectbox(
            "Numeric columns",
            options=['mean', 'median', 'most_frequent'],
            index=0,
            help="Strategy for filling missing numeric values"
        )
        categorical_strategy = st.selectbox(
            "Categorical columns",
            options=['most_frequent', 'constant'],
            index=0,
            help="Strategy for filling missing categorical values"
        )
    
    with col2:
        st.subheader("Feature Encoding")
        scale_numeric = st.checkbox("Scale numeric features", value=True, help="Apply StandardScaler to numeric columns")
        encode_categorical = st.selectbox(
            "Categorical encoding",
            options=['onehot', 'label'],
            index=0,
            help="Method for encoding categorical features"
        )
    
    st.subheader("Train/Test Split")
    test_size = st.slider(
        "Test set size (%)",
        min_value=10,
        max_value=50,
        value=20,
        step=5,
        help="Percentage of data to reserve for testing"
    ) / 100
    
    # Store preprocessing config
    st.session_state.preprocessing_config = {
        'numeric_strategy': numeric_strategy,
        'categorical_strategy': categorical_strategy,
        'scale_numeric': scale_numeric,
        'encode_categorical': encode_categorical,
        'test_size': test_size
    }
    
    st.info(f"📊 Training: {(1-test_size)*100:.0f}% | Testing: {test_size*100:.0f}%")


def render_training():
    """Render the model training section."""
    st.header("🎓 Model Training")
    
    if st.session_state.dataframe is None:
        st.warning("Please upload data first")
        return
    
    if not st.session_state.feature_columns or not st.session_state.target_column:
        st.warning("Please configure feature and target columns first")
        return
    
    # Model Selection
    available_models = get_available_models()
    model_name = st.selectbox(
        "Select Classification Algorithm",
        options=list(available_models.keys()),
        help="Choose the machine learning algorithm to train"
    )
    model_type = available_models[model_name]
    
    # Training Button
    if st.button("🚀 Train Model", type="primary", use_container_width=True):
        with st.spinner("Training model..."):
            try:
                df = st.session_state.dataframe
                feature_columns = st.session_state.feature_columns
                target_column = st.session_state.target_column
                
                # Remove rows with missing target values
                df_clean = df.dropna(subset=[target_column])
                
                # Preprocess data
                X, y, preprocessor, label_encoder = preprocess_data(
                    df_clean, feature_columns, target_column
                )
                
                # Split data
                config = st.session_state.get('preprocessing_config', {})
                test_size = config.get('test_size', 0.2)
                X_train, X_test, y_train, y_test = split_data(X, y, test_size=test_size)
                
                # Train model
                model = train_model(model_type, X_train, y_train)
                
                # Evaluate
                class_labels = [str(c) for c in label_encoder.classes_]
                metrics = evaluate_model(model, X_test, y_test, class_labels)
                
                # Get feature importance
                feature_importance = get_feature_importance(model, feature_columns)
                
                # Store in session state
                st.session_state.trained_model = model
                st.session_state.preprocessor = preprocessor
                st.session_state.label_encoder = label_encoder
                st.session_state.model_type = model_type
                st.session_state.metrics = metrics
                st.session_state.feature_importance = feature_importance
                
                st.success(f"✅ Model trained successfully! Accuracy: {metrics['accuracy']:.3f}")
                
            except Exception as e:
                st.error(f"Training error: {e}")
                import traceback
                st.code(traceback.format_exc())


def render_evaluation():
    """Render model evaluation metrics and visualizations."""
    st.header("📈 Model Evaluation")
    
    if st.session_state.metrics is None:
        st.warning("Please train a model first")
        return
    
    metrics = st.session_state.metrics
    
    # Metrics Display
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Accuracy", f"{metrics['accuracy']:.3f}")
    with col2:
        st.metric("Precision", f"{metrics['precision_weighted']:.3f}")
    with col3:
        st.metric("Recall", f"{metrics['recall_weighted']:.3f}")
    with col4:
        st.metric("F1 Score", f"{metrics['f1_weighted']:.3f}")
    
    # Confusion Matrix
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Confusion Matrix")
        cm = np.array(metrics['confusion_matrix'])
        fig, ax = plt.subplots(figsize=(8, 6))
        
        labels = metrics.get('label_names', [str(i) for i in range(len(cm))])
        sns.heatmap(
            cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=labels, yticklabels=labels, ax=ax
        )
        ax.set_xlabel('Predicted')
        ax.set_ylabel('Actual')
        ax.set_title('Confusion Matrix')
        st.pyplot(fig)
        plt.close()
    
    with col2:
        st.subheader("Feature Importance")
        if st.session_state.feature_importance:
            importance = st.session_state.feature_importance
            # Take top 10
            top_features = dict(list(importance.items())[:10])
            
            fig, ax = plt.subplots(figsize=(8, 6))
            features = list(top_features.keys())
            values = list(top_features.values())
            
            colors = plt.cm.Blues(np.linspace(0.4, 0.8, len(features)))
            ax.barh(features[::-1], values[::-1], color=colors[::-1])
            ax.set_xlabel('Importance')
            ax.set_title('Top 10 Feature Importances')
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()
        else:
            st.info("Feature importance not available for this model type")
    
    # Classification Report
    if 'classification_report' in metrics:
        st.subheader("Detailed Classification Report")
        report = metrics['classification_report']
        
        # Convert to DataFrame for display
        report_df = pd.DataFrame(report).T
        # Filter to only show class-level metrics
        report_df = report_df.drop(['accuracy'], errors='ignore')
        st.dataframe(report_df.style.format("{:.3f}"), use_container_width=True)


def render_model_save():
    """Render model saving section."""
    st.header("💾 Save Model")
    
    if st.session_state.trained_model is None:
        st.warning("Please train a model first")
        return
    
    col1, col2 = st.columns([3, 1])
    
    with col1:
        model_name = st.text_input(
            "Model Name",
            value=f"{st.session_state.model_type}_model",
            help="Enter a name for your saved model"
        )
    
    with col2:
        st.write("")  # Spacing
        st.write("")
        if st.button("💾 Save Model", type="primary"):
            with st.spinner("Saving..."):
                try:
                    config = ModelConfig(
                        name=model_name,
                        feature_columns=st.session_state.feature_columns,
                        target_column=st.session_state.target_column,
                        model_type=st.session_state.model_type,
                        preprocessing=st.session_state.get('preprocessing_config', {}),
                        metrics=st.session_state.metrics
                    )
                    
                    save_path = save_model_package(
                        st.session_state.trained_model,
                        st.session_state.preprocessor,
                        st.session_state.label_encoder,
                        config,
                        model_name
                    )
                    st.success(f"✅ Model saved to: {save_path}")
                except Exception as e:
                    st.error(f"Error saving model: {e}")


def render_prediction():
    """Render prediction interface."""
    st.header("🔮 Make Predictions")
    
    if st.session_state.trained_model is None:
        st.warning("Please train or load a model first")
        return
    
    st.subheader("Enter Feature Values")
    
    feature_columns = st.session_state.feature_columns
    df = st.session_state.dataframe
    
    input_data = {}
    
    # Create input fields in columns
    cols = st.columns(3)
    for i, col in enumerate(feature_columns):
        with cols[i % 3]:
            if df is not None and col in df.columns:
                if df[col].dtype in [np.float64, np.int64, np.float32, np.int32]:
                    default_val = float(df[col].mean()) if not df[col].isnull().all() else 0.0
                    input_data[col] = st.number_input(
                        col, value=default_val, format="%.4f"
                    )
                else:
                    options = df[col].dropna().unique().tolist()
                    if options:
                        input_data[col] = st.selectbox(col, options=options)
                    else:
                        input_data[col] = st.text_input(col)
            else:
                input_data[col] = st.text_input(col)
    
    if st.button("🔮 Predict", type="primary"):
        with st.spinner("Making prediction..."):
            try:
                result = predict_single(
                    st.session_state.trained_model,
                    st.session_state.preprocessor,
                    st.session_state.label_encoder,
                    feature_columns,
                    input_data
                )
                
                st.success(f"**Predicted Class: {result['predicted_label']}**")
                
                if 'probabilities' in result:
                    st.subheader("Class Probabilities")
                    probs = result['probabilities']
                    prob_df = pd.DataFrame({
                        'Class': list(probs.keys()),
                        'Probability': list(probs.values())
                    })
                    st.bar_chart(prob_df.set_index('Class'))
                
                # Store for AI explanation
                st.session_state.last_prediction = {
                    'input_data': input_data,
                    'result': result
                }
                
            except Exception as e:
                st.error(f"Prediction error: {e}")


def render_ai_chat():
    """Render the AI chat interface."""
    st.header("💬 AI Assistant")
    
    if not st.session_state.api_key:
        st.warning("Please enter your API key in the sidebar to use the AI assistant")
        return
    
    # Initialize AI assistant if needed
    if st.session_state.ai_assistant is None or not hasattr(st.session_state, '_assistant_initialized'):
        try:
            st.session_state.ai_assistant = AIAssistant(
                st.session_state.api_provider,
                st.session_state.api_key,
                model=st.session_state.api_model
            )
            st.session_state._assistant_initialized = True
        except Exception as e:
            st.error(f"Error initializing AI assistant: {e}")
            return
    
    assistant = st.session_state.ai_assistant
    
    # Update context
    if st.session_state.dataframe is not None:
        assistant.set_data_context(st.session_state.dataframe)
    
    if st.session_state.trained_model is not None:
        labels = list(st.session_state.label_encoder.classes_) if st.session_state.label_encoder else None
        assistant.set_model_context(
            st.session_state.model_type or "Unknown",
            st.session_state.feature_columns,
            st.session_state.target_column,
            st.session_state.feature_importance,
            labels
        )
    
    if st.session_state.metrics is not None:
        assistant.set_metrics_context(st.session_state.metrics)
    
    # Quick Action Buttons
    st.subheader("Quick Actions")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        if st.button("📊 Explain Dataset", disabled=st.session_state.dataframe is None):
            with st.spinner("Analyzing dataset..."):
                response = assistant.explain_dataset()
                st.session_state.chat_history.append({"role": "assistant", "content": response})
    
    with col2:
        if st.button("📈 Explain Model Results", disabled=st.session_state.metrics is None):
            with st.spinner("Analyzing results..."):
                response = assistant.explain_model_results()
                st.session_state.chat_history.append({"role": "assistant", "content": response})
    
    with col3:
        last_pred = st.session_state.get('last_prediction')
        if st.button("🔮 Explain Last Prediction", disabled=last_pred is None):
            with st.spinner("Explaining prediction..."):
                response = assistant.explain_prediction(
                    last_pred['input_data'],
                    last_pred['result']['predicted_label'],
                    last_pred['result'].get('probabilities')
                )
                st.session_state.chat_history.append({"role": "assistant", "content": response})
    
    st.markdown("---")
    
    # Chat History Display
    st.subheader("Chat")
    
    chat_container = st.container()
    with chat_container:
        for msg in st.session_state.chat_history:
            if msg['role'] == 'user':
                st.markdown(f"**You:** {msg['content']}")
            else:
                st.markdown(f"**Assistant:** {msg['content']}")
            st.markdown("---")
    
    # Chat Input
    col1, col2 = st.columns([5, 1])
    with col1:
        user_input = st.text_input(
            "Ask a question",
            placeholder="e.g., Which features are most important? How can I improve my model?",
            label_visibility="collapsed"
        )
    with col2:
        send_clicked = st.button("Send", type="primary")
    
    if send_clicked and user_input:
        st.session_state.chat_history.append({"role": "user", "content": user_input})
        with st.spinner("Thinking..."):
            response = assistant.chat(user_input)
            st.session_state.chat_history.append({"role": "assistant", "content": response})
        st.rerun()
    
    # Clear chat button
    if st.button("🗑️ Clear Chat"):
        st.session_state.chat_history = []
        if assistant:
            assistant.clear_conversation()
        st.rerun()


def main():
    """Main application entry point."""
    init_session_state()
    
    # Render sidebar
    render_sidebar()
    
    # Main content area with tabs
    st.title("🤖 ML Classification System with AI Assistant")
    st.markdown("Upload your data, train models, and get AI-powered insights!")
    
    # Create tabs for different sections
    tabs = st.tabs([
        "📊 Data Upload",
        "🔧 Preprocessing", 
        "🎓 Training",
        "📈 Evaluation",
        "💾 Save Model",
        "🔮 Predict",
        "💬 AI Chat"
    ])
    
    with tabs[0]:
        render_data_upload()
    
    with tabs[1]:
        render_preprocessing()
    
    with tabs[2]:
        render_training()
    
    with tabs[3]:
        render_evaluation()
    
    with tabs[4]:
        render_model_save()
    
    with tabs[5]:
        render_prediction()
    
    with tabs[6]:
        render_ai_chat()


if __name__ == "__main__":
    main()
