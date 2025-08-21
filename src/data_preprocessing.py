"""
Data preprocessing utilities for student score prediction.

This module contains functions for loading, cleaning, and preprocessing
the student performance dataset.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')


def load_dataset(file_path):
    """
    Load the student performance dataset from CSV file.
    
    Args:
        file_path (str): Path to the CSV file
        
    Returns:
        pd.DataFrame: Loaded dataset
    """
    try:
        data = pd.read_csv(file_path)
        print(f"Dataset loaded successfully: {data.shape[0]} rows, {data.shape[1]} columns")
        return data
    except FileNotFoundError:
        print(f"Error: Dataset not found at {file_path}")
        print("Please ensure the CSV file exists at the specified path.")
        return None
    except Exception as e:
        print(f"Error loading dataset: {str(e)}")
        return None


def explore_dataset(data):
    """
    Perform basic exploration of the dataset.
    
    Args:
        data (pd.DataFrame): The dataset to explore
        
    Returns:
        dict: Dictionary containing exploration results
    """
    if data is None:
        return None
        
    exploration = {
        'shape': data.shape,
        'columns': data.columns.tolist(),
        'dtypes': data.dtypes.to_dict(),
        'missing_values': data.isnull().sum().to_dict(),
        'numerical_features': data.select_dtypes(include=['int64', 'float64']).columns.tolist(),
        'categorical_features': data.select_dtypes(include=['object']).columns.tolist(),
        'basic_stats': data.describe().to_dict()
    }
    
    return exploration


def handle_missing_values(data, strategy='auto'):
    """
    Handle missing values in the dataset.
    
    Args:
        data (pd.DataFrame): Dataset with potential missing values
        strategy (str): Strategy for handling missing values ('auto', 'drop', 'fill')
        
    Returns:
        pd.DataFrame: Dataset with missing values handled
    """
    if data is None:
        return None
        
    data_cleaned = data.copy()
    
    # Check for missing values
    missing_info = data_cleaned.isnull().sum()
    missing_columns = missing_info[missing_info > 0]
    
    if len(missing_columns) == 0:
        print("No missing values found in the dataset.")
        return data_cleaned
    
    print(f"Found missing values in {len(missing_columns)} columns:")
    for col, count in missing_columns.items():
        percentage = (count / len(data_cleaned)) * 100
        print(f"  {col}: {count} ({percentage:.2f}%)")
    
    if strategy == 'auto':
        # Handle categorical columns with mode
        categorical_cols = data_cleaned.select_dtypes(include=['object']).columns
        for col in categorical_cols:
            if data_cleaned[col].isnull().sum() > 0:
                mode_value = data_cleaned[col].mode()[0]
                data_cleaned[col].fillna(mode_value, inplace=True)
                print(f"Filled {col} missing values with mode: {mode_value}")
        
        # Handle numerical columns with median
        numerical_cols = data_cleaned.select_dtypes(include=['int64', 'float64']).columns
        for col in numerical_cols:
            if data_cleaned[col].isnull().sum() > 0:
                median_value = data_cleaned[col].median()
                data_cleaned[col].fillna(median_value, inplace=True)
                print(f"Filled {col} missing values with median: {median_value}")
    
    elif strategy == 'drop':
        data_cleaned = data_cleaned.dropna()
        print(f"Dropped rows with missing values. New shape: {data_cleaned.shape}")
    
    return data_cleaned


def encode_categorical_features(data, categorical_columns=None):
    """
    Encode categorical features using Label Encoding.
    
    Args:
        data (pd.DataFrame): Dataset with categorical features
        categorical_columns (list): List of categorical columns to encode
        
    Returns:
        tuple: (encoded_data, encoders_dict)
    """
    if data is None:
        return None, None
        
    data_encoded = data.copy()
    encoders = {}
    
    if categorical_columns is None:
        categorical_columns = data_encoded.select_dtypes(include=['object']).columns.tolist()
    
    for col in categorical_columns:
        if col in data_encoded.columns:
            encoder = LabelEncoder()
            data_encoded[col] = encoder.fit_transform(data_encoded[col].astype(str))
            encoders[col] = encoder
            print(f"Encoded categorical feature: {col}")
    
    return data_encoded, encoders


def prepare_features_target(data, target_column='Exam_Score', feature_columns=None):
    """
    Prepare feature matrix X and target vector y.
    
    Args:
        data (pd.DataFrame): Processed dataset
        target_column (str): Name of the target column
        feature_columns (list): List of feature columns to use
        
    Returns:
        tuple: (X, y, feature_names)
    """
    if data is None:
        return None, None, None
        
    if target_column not in data.columns:
        print(f"Error: Target column '{target_column}' not found in dataset.")
        return None, None, None
    
    if feature_columns is None:
        # Use all columns except target
        feature_columns = [col for col in data.columns if col != target_column]
    
    # Validate feature columns exist
    valid_features = [col for col in feature_columns if col in data.columns]
    if len(valid_features) != len(feature_columns):
        missing_features = set(feature_columns) - set(valid_features)
        print(f"Warning: Features not found in dataset: {missing_features}")
    
    X = data[valid_features]
    y = data[target_column]
    
    print(f"Prepared features: {len(valid_features)} columns")
    print(f"Feature matrix shape: {X.shape}")
    print(f"Target vector shape: {y.shape}")
    
    return X, y, valid_features


def split_data(X, y, test_size=0.2, random_state=42):
    """
    Split data into training and testing sets.
    
    Args:
        X (pd.DataFrame): Feature matrix
        y (pd.Series): Target vector
        test_size (float): Proportion of data for testing
        random_state (int): Random state for reproducibility
        
    Returns:
        tuple: (X_train, X_test, y_train, y_test)
    """
    if X is None or y is None:
        return None, None, None, None
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    
    print(f"Data split completed:")
    print(f"  Training set: {X_train.shape[0]} samples ({(1-test_size)*100:.0f}%)")
    print(f"  Testing set: {X_test.shape[0]} samples ({test_size*100:.0f}%)")
    
    return X_train, X_test, y_train, y_test


def scale_features(X_train, X_test=None):
    """
    Scale features using StandardScaler.
    
    Args:
        X_train (pd.DataFrame): Training features
        X_test (pd.DataFrame): Testing features (optional)
        
    Returns:
        tuple: (X_train_scaled, X_test_scaled, scaler) or (X_train_scaled, scaler)
    """
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    
    if X_test is not None:
        X_test_scaled = scaler.transform(X_test)
        return X_train_scaled, X_test_scaled, scaler
    
    return X_train_scaled, scaler


def get_feature_correlations(data, target_column='Exam_Score'):
    """
    Calculate correlations between features and target variable.
    
    Args:
        data (pd.DataFrame): Dataset
        target_column (str): Name of target column
        
    Returns:
        pd.Series: Correlations sorted by absolute value
    """
    if data is None or target_column not in data.columns:
        return None
    
    # Select only numerical columns
    numerical_data = data.select_dtypes(include=['int64', 'float64'])
    
    if target_column not in numerical_data.columns:
        print(f"Warning: Target column '{target_column}' is not numerical.")
        return None
    
    correlations = numerical_data.corr()[target_column].drop(target_column)
    correlations_sorted = correlations.sort_values(key=abs, ascending=False)
    
    return correlations_sorted


def select_features_by_correlation(data, target_column='Exam_Score', threshold=0.3, top_k=None):
    """
    Select features based on correlation with target variable.
    
    Args:
        data (pd.DataFrame): Dataset
        target_column (str): Name of target column
        threshold (float): Minimum correlation threshold
        top_k (int): Number of top features to select (optional)
        
    Returns:
        list: List of selected feature names
    """
    correlations = get_feature_correlations(data, target_column)
    
    if correlations is None:
        return []
    
    # Select features above threshold
    selected_features = correlations[abs(correlations) >= threshold].index.tolist()
    
    # If top_k is specified, select top k features
    if top_k is not None:
        selected_features = correlations.head(top_k).index.tolist()
    
    print(f"Selected {len(selected_features)} features based on correlation:")
    for feature in selected_features:
        print(f"  {feature}: {correlations[feature]:.3f}")
    
    return selected_features


if __name__ == "__main__":
    # Example usage
    print("Data preprocessing utilities for student score prediction")
    print("This module provides functions for data loading, cleaning, and preprocessing.")
