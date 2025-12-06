"""
Data loading and preprocessing module for the ML Classification System.
Handles CSV upload, validation, and preprocessing pipelines.
"""

import pandas as pd
import numpy as np
from typing import Tuple, List, Dict, Any, Optional
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import io


def load_csv(file) -> pd.DataFrame:
    """
    Load a CSV file into a pandas DataFrame.
    
    Args:
        file: File-like object (from Streamlit uploader) or file path
        
    Returns:
        pandas DataFrame with the loaded data
    """
    if isinstance(file, str):
        return pd.read_csv(file)
    else:
        # Handle Streamlit UploadedFile
        return pd.read_csv(io.BytesIO(file.read()))


def preview_data(df: pd.DataFrame, n_rows: int = 5) -> pd.DataFrame:
    """
    Get a preview of the first N rows.
    
    Args:
        df: Input DataFrame
        n_rows: Number of rows to preview
        
    Returns:
        First n_rows of the DataFrame
    """
    return df.head(n_rows)


def get_column_info(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Get detailed information about DataFrame columns.
    
    Args:
        df: Input DataFrame
        
    Returns:
        Dictionary with column info including types, missing values, unique counts
    """
    info = {
        'columns': list(df.columns),
        'dtypes': {col: str(df[col].dtype) for col in df.columns},
        'missing_counts': df.isnull().sum().to_dict(),
        'missing_percentages': (df.isnull().sum() / len(df) * 100).to_dict(),
        'unique_counts': df.nunique().to_dict(),
        'numeric_columns': df.select_dtypes(include=[np.number]).columns.tolist(),
        'categorical_columns': df.select_dtypes(include=['object', 'category']).columns.tolist(),
        'total_rows': len(df),
        'total_columns': len(df.columns)
    }
    return info


def get_column_statistics(df: pd.DataFrame) -> Dict[str, Dict[str, Any]]:
    """
    Get statistics for each column.
    
    Args:
        df: Input DataFrame
        
    Returns:
        Dictionary with statistics for each column
    """
    stats = {}
    for col in df.columns:
        col_stats = {'dtype': str(df[col].dtype)}
        if df[col].dtype in [np.float64, np.int64, np.float32, np.int32]:
            col_stats.update({
                'mean': float(df[col].mean()) if not df[col].isnull().all() else None,
                'std': float(df[col].std()) if not df[col].isnull().all() else None,
                'min': float(df[col].min()) if not df[col].isnull().all() else None,
                'max': float(df[col].max()) if not df[col].isnull().all() else None,
                'median': float(df[col].median()) if not df[col].isnull().all() else None
            })
        else:
            value_counts = df[col].value_counts()
            col_stats.update({
                'unique_values': int(df[col].nunique()),
                'most_common': str(value_counts.index[0]) if len(value_counts) > 0 else None,
                'most_common_count': int(value_counts.iloc[0]) if len(value_counts) > 0 else None
            })
        stats[col] = col_stats
    return stats


def create_preprocessing_pipeline(
    numeric_columns: List[str],
    categorical_columns: List[str],
    numeric_strategy: str = 'mean',
    categorical_strategy: str = 'most_frequent',
    scale_numeric: bool = True,
    encode_categorical: str = 'onehot'
) -> ColumnTransformer:
    """
    Create a preprocessing pipeline for the data.
    
    Args:
        numeric_columns: List of numeric column names
        categorical_columns: List of categorical column names
        numeric_strategy: Strategy for imputing numeric values ('mean', 'median', 'constant')
        categorical_strategy: Strategy for imputing categorical values ('most_frequent', 'constant')
        scale_numeric: Whether to apply standard scaling to numeric columns
        encode_categorical: Encoding method for categorical ('onehot' or 'label')
        
    Returns:
        ColumnTransformer with preprocessing steps
    """
    transformers = []
    
    # Numeric pipeline
    if numeric_columns:
        numeric_steps = [('imputer', SimpleImputer(strategy=numeric_strategy))]
        if scale_numeric:
            numeric_steps.append(('scaler', StandardScaler()))
        numeric_pipeline = Pipeline(numeric_steps)
        transformers.append(('numeric', numeric_pipeline, numeric_columns))
    
    # Categorical pipeline
    if categorical_columns:
        categorical_steps = [('imputer', SimpleImputer(strategy=categorical_strategy, fill_value='missing'))]
        if encode_categorical == 'onehot':
            categorical_steps.append(('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False)))
        transformers.append(('categorical', Pipeline(categorical_steps), categorical_columns))
    
    if not transformers:
        # Return a passthrough transformer if no columns
        return ColumnTransformer(transformers=[], remainder='passthrough')
    
    return ColumnTransformer(transformers=transformers, remainder='drop')


def preprocess_data(
    df: pd.DataFrame,
    feature_columns: List[str],
    target_column: str,
    preprocessor: Optional[ColumnTransformer] = None,
    fit: bool = True
) -> Tuple[np.ndarray, np.ndarray, ColumnTransformer, LabelEncoder]:
    """
    Preprocess the data for training or prediction.
    
    Args:
        df: Input DataFrame
        feature_columns: List of feature column names
        target_column: Target column name
        preprocessor: Optional existing preprocessor (for prediction)
        fit: Whether to fit the preprocessor (True for training)
        
    Returns:
        Tuple of (X_processed, y_encoded, preprocessor, label_encoder)
    """
    X = df[feature_columns].copy()
    y = df[target_column].copy()
    
    # Identify column types
    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
    
    # Create preprocessor if not provided
    if preprocessor is None:
        preprocessor = create_preprocessing_pipeline(numeric_cols, categorical_cols)
    
    # Fit and transform or just transform
    if fit:
        X_processed = preprocessor.fit_transform(X)
    else:
        X_processed = preprocessor.transform(X)
    
    # Encode target variable
    label_encoder = LabelEncoder()
    if fit:
        y_encoded = label_encoder.fit_transform(y)
    else:
        y_encoded = label_encoder.transform(y)
    
    return X_processed, y_encoded, preprocessor, label_encoder


def split_data(
    X: np.ndarray,
    y: np.ndarray,
    test_size: float = 0.2,
    random_state: int = 42
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Split data into training and testing sets.
    
    Args:
        X: Feature matrix
        y: Target vector
        test_size: Proportion of data for testing
        random_state: Random seed for reproducibility
        
    Returns:
        Tuple of (X_train, X_test, y_train, y_test)
    """
    return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)


def validate_data(df: pd.DataFrame, feature_columns: List[str], target_column: str) -> Dict[str, Any]:
    """
    Validate the data configuration.
    
    Args:
        df: Input DataFrame
        feature_columns: Selected feature columns
        target_column: Selected target column
        
    Returns:
        Dictionary with validation results and any warnings/errors
    """
    results = {
        'valid': True,
        'errors': [],
        'warnings': []
    }
    
    # Check if target column exists
    if target_column not in df.columns:
        results['valid'] = False
        results['errors'].append(f"Target column '{target_column}' not found in data")
    
    # Check if feature columns exist
    missing_features = [col for col in feature_columns if col not in df.columns]
    if missing_features:
        results['valid'] = False
        results['errors'].append(f"Feature columns not found: {missing_features}")
    
    # Check if target is in features
    if target_column in feature_columns:
        results['valid'] = False
        results['errors'].append("Target column cannot be in feature columns")
    
    # Check for empty feature list
    if not feature_columns:
        results['valid'] = False
        results['errors'].append("At least one feature column must be selected")
    
    # Warnings for missing values
    if results['valid']:
        missing_in_features = df[feature_columns].isnull().sum().sum()
        if missing_in_features > 0:
            results['warnings'].append(f"Found {missing_in_features} missing values in features (will be imputed)")
        
        missing_in_target = df[target_column].isnull().sum()
        if missing_in_target > 0:
            results['warnings'].append(f"Found {missing_in_target} missing values in target column")
    
    return results
