"""
Model training, evaluation, and persistence module for the ML Classification System.
Supports multiple classification algorithms and provides comprehensive evaluation metrics.
"""

import os
import joblib
import numpy as np
from datetime import datetime
from typing import Dict, Any, List, Tuple, Optional
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)

from config import ModelConfig, save_config, load_config, get_models_dir

# Try to import XGBoost, fall back to GradientBoosting if not available
try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False


def get_available_models() -> Dict[str, str]:
    """
    Get dictionary of available classification models.
    
    Returns:
        Dictionary mapping model display names to model identifiers
    """
    models = {
        'Logistic Regression': 'logistic_regression',
        'Random Forest': 'random_forest',
        'Support Vector Machine': 'svm',
        'Gradient Boosting': 'gradient_boosting'
    }
    if XGBOOST_AVAILABLE:
        models['XGBoost'] = 'xgboost'
    return models


def create_model(model_type: str, **kwargs) -> Any:
    """
    Create a classifier instance based on model type.
    
    Args:
        model_type: Model identifier string
        **kwargs: Additional model parameters
        
    Returns:
        Sklearn-compatible classifier instance
    """
    models = {
        'logistic_regression': LogisticRegression(max_iter=1000, random_state=42),
        'random_forest': RandomForestClassifier(n_estimators=100, random_state=42),
        'svm': SVC(probability=True, random_state=42),
        'gradient_boosting': GradientBoostingClassifier(n_estimators=100, random_state=42)
    }
    
    if XGBOOST_AVAILABLE:
        models['xgboost'] = XGBClassifier(n_estimators=100, random_state=42, use_label_encoder=False, eval_metric='logloss')
    
    if model_type not in models:
        raise ValueError(f"Unknown model type: {model_type}. Available: {list(models.keys())}")
    
    return models[model_type]


def train_model(model_type: str, X_train: np.ndarray, y_train: np.ndarray) -> Any:
    """
    Train a classification model.
    
    Args:
        model_type: Model identifier string
        X_train: Training features
        y_train: Training labels
        
    Returns:
        Trained model instance
    """
    model = create_model(model_type)
    model.fit(X_train, y_train)
    return model


def evaluate_model(
    model: Any,
    X_test: np.ndarray,
    y_test: np.ndarray,
    label_names: Optional[List[str]] = None
) -> Dict[str, Any]:
    """
    Evaluate a trained model and return comprehensive metrics.
    
    Args:
        model: Trained classifier
        X_test: Test features
        y_test: True test labels
        label_names: Optional list of class label names
        
    Returns:
        Dictionary containing all evaluation metrics
    """
    y_pred = model.predict(X_test)
    
    # Handle probability predictions
    try:
        y_proba = model.predict_proba(X_test)
    except AttributeError:
        y_proba = None
    
    # Calculate metrics
    metrics = {
        'accuracy': float(accuracy_score(y_test, y_pred)),
        'precision_macro': float(precision_score(y_test, y_pred, average='macro', zero_division=0)),
        'recall_macro': float(recall_score(y_test, y_pred, average='macro', zero_division=0)),
        'f1_macro': float(f1_score(y_test, y_pred, average='macro', zero_division=0)),
        'precision_weighted': float(precision_score(y_test, y_pred, average='weighted', zero_division=0)),
        'recall_weighted': float(recall_score(y_test, y_pred, average='weighted', zero_division=0)),
        'f1_weighted': float(f1_score(y_test, y_pred, average='weighted', zero_division=0)),
        'confusion_matrix': confusion_matrix(y_test, y_pred).tolist(),
        'predictions': y_pred.tolist(),
        'true_labels': y_test.tolist()
    }
    
    # Per-class metrics
    if label_names is not None:
        report = classification_report(y_test, y_pred, target_names=label_names, output_dict=True, zero_division=0)
        metrics['classification_report'] = report
        metrics['label_names'] = label_names
    
    return metrics


def get_feature_importance(model: Any, feature_names: List[str]) -> Dict[str, float]:
    """
    Extract feature importances from the model.
    
    Args:
        model: Trained classifier
        feature_names: List of feature names
        
    Returns:
        Dictionary mapping feature names to importance scores
    """
    importances = {}
    
    # Handle different model types
    if hasattr(model, 'feature_importances_'):
        # Tree-based models (Random Forest, XGBoost, Gradient Boosting)
        raw_importances = model.feature_importances_
    elif hasattr(model, 'coef_'):
        # Linear models (Logistic Regression)
        # Use absolute mean of coefficients across classes
        coef = model.coef_
        if coef.ndim > 1:
            raw_importances = np.abs(coef).mean(axis=0)
        else:
            raw_importances = np.abs(coef)
    else:
        # SVM or other models without direct feature importance
        return {name: 0.0 for name in feature_names}
    
    # Match importances to feature names
    # Note: After preprocessing (especially one-hot encoding), the number of 
    # features may differ from original feature names
    if len(raw_importances) == len(feature_names):
        for name, imp in zip(feature_names, raw_importances):
            importances[name] = float(imp)
    else:
        # If transformed features don't match, return indices
        for i, imp in enumerate(raw_importances):
            name = feature_names[i] if i < len(feature_names) else f"feature_{i}"
            importances[name] = float(imp)
    
    # Sort by importance
    importances = dict(sorted(importances.items(), key=lambda x: x[1], reverse=True))
    
    return importances


def save_model_package(
    model: Any,
    preprocessor: Any,
    label_encoder: Any,
    config: ModelConfig,
    name: str
) -> str:
    """
    Save a complete model package (model, preprocessor, encoder, config).
    
    Args:
        model: Trained classifier
        preprocessor: Fitted preprocessor (ColumnTransformer)
        label_encoder: Fitted LabelEncoder
        config: Model configuration
        name: Name for the saved model
        
    Returns:
        Path to the saved model directory
    """
    models_dir = get_models_dir()
    
    # Create a safe filename
    safe_name = "".join(c if c.isalnum() or c in '-_' else '_' for c in name)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    model_folder = os.path.join(models_dir, f"{safe_name}_{timestamp}")
    os.makedirs(model_folder, exist_ok=True)
    
    # Save components
    joblib.dump(model, os.path.join(model_folder, 'model.joblib'))
    joblib.dump(preprocessor, os.path.join(model_folder, 'preprocessor.joblib'))
    joblib.dump(label_encoder, os.path.join(model_folder, 'label_encoder.joblib'))
    
    # Update and save config
    config.name = name
    config.created_at = datetime.now().isoformat()
    save_config(config, os.path.join(model_folder, 'config.json'))
    
    return model_folder


def load_model_package(model_path: str) -> Tuple[Any, Any, Any, ModelConfig]:
    """
    Load a complete model package.
    
    Args:
        model_path: Path to the model directory
        
    Returns:
        Tuple of (model, preprocessor, label_encoder, config)
    """
    model = joblib.load(os.path.join(model_path, 'model.joblib'))
    preprocessor = joblib.load(os.path.join(model_path, 'preprocessor.joblib'))
    label_encoder = joblib.load(os.path.join(model_path, 'label_encoder.joblib'))
    config = load_config(os.path.join(model_path, 'config.json'))
    
    return model, preprocessor, label_encoder, config


def list_saved_models() -> List[Dict[str, Any]]:
    """
    List all saved models.
    
    Returns:
        List of dictionaries with model info (name, path, created_at, model_type)
    """
    models_dir = get_models_dir()
    saved_models = []
    
    if not os.path.exists(models_dir):
        return saved_models
    
    for folder in os.listdir(models_dir):
        folder_path = os.path.join(models_dir, folder)
        config_path = os.path.join(folder_path, 'config.json')
        
        if os.path.isdir(folder_path) and os.path.exists(config_path):
            try:
                config = load_config(config_path)
                saved_models.append({
                    'name': config.name,
                    'path': folder_path,
                    'created_at': config.created_at,
                    'model_type': config.model_type,
                    'target_column': config.target_column,
                    'feature_columns': config.feature_columns
                })
            except Exception:
                # Skip invalid model folders
                continue
    
    # Sort by creation date (newest first)
    saved_models.sort(key=lambda x: x.get('created_at', ''), reverse=True)
    
    return saved_models


def predict_single(
    model: Any,
    preprocessor: Any,
    label_encoder: Any,
    feature_columns: List[str],
    input_data: Dict[str, Any]
) -> Dict[str, Any]:
    """
    Make a prediction for a single input.
    
    Args:
        model: Trained classifier
        preprocessor: Fitted preprocessor
        label_encoder: Fitted LabelEncoder
        feature_columns: List of feature column names
        input_data: Dictionary of feature values
        
    Returns:
        Dictionary with predicted label and probabilities
    """
    import pandas as pd
    
    # Create DataFrame from input
    df = pd.DataFrame([input_data])
    
    # Ensure all feature columns are present
    for col in feature_columns:
        if col not in df.columns:
            df[col] = np.nan
    
    # Select and order columns
    df = df[feature_columns]
    
    # Preprocess
    X = preprocessor.transform(df)
    
    # Predict
    prediction = model.predict(X)[0]
    predicted_label = label_encoder.inverse_transform([prediction])[0]
    
    result = {
        'predicted_label': str(predicted_label),
        'predicted_class_index': int(prediction)
    }
    
    # Get probabilities if available
    if hasattr(model, 'predict_proba'):
        probabilities = model.predict_proba(X)[0]
        class_labels = label_encoder.classes_
        result['probabilities'] = {
            str(label): float(prob) 
            for label, prob in zip(class_labels, probabilities)
        }
    
    return result
