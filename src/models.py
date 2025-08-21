"""
Machine learning models for student score prediction.

This module contains functions for training, evaluating, and using
machine learning models for predicting student exam scores.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import cross_val_score
import joblib
import warnings
warnings.filterwarnings('ignore')


class StudentScorePredictor:
    """
    A class for predicting student exam scores using various regression models.
    """
    
    def __init__(self, model_type='linear_regression'):
        """
        Initialize the predictor with a specified model type.
        
        Args:
            model_type (str): Type of model to use
                - 'linear_regression': Linear Regression
                - 'ridge': Ridge Regression
                - 'lasso': Lasso Regression
                - 'random_forest': Random Forest Regressor
                - 'svr': Support Vector Regression
        """
        self.model_type = model_type
        self.model = None
        self.feature_names = None
        self.is_trained = False
        
        # Initialize model based on type
        self._initialize_model()
    
    def _initialize_model(self):
        """Initialize the model based on the specified type."""
        if self.model_type == 'linear_regression':
            self.model = LinearRegression()
        elif self.model_type == 'ridge':
            self.model = Ridge(alpha=1.0)
        elif self.model_type == 'lasso':
            self.model = Lasso(alpha=1.0)
        elif self.model_type == 'random_forest':
            self.model = RandomForestRegressor(n_estimators=100, random_state=42)
        elif self.model_type == 'svr':
            self.model = SVR(kernel='rbf')
        else:
            raise ValueError(f"Unsupported model type: {self.model_type}")
    
    def train(self, X_train, y_train, feature_names=None):
        """
        Train the model on the training data.
        
        Args:
            X_train (array-like): Training features
            y_train (array-like): Training targets
            feature_names (list): Names of features (optional)
        """
        self.model.fit(X_train, y_train)
        self.feature_names = feature_names
        self.is_trained = True
        
        print(f"{self.model_type.replace('_', ' ').title()} model trained successfully!")
        print(f"Training samples: {len(X_train)}")
        
        # Display model-specific information
        if hasattr(self.model, 'coef_'):
            print(f"Number of features: {len(self.model.coef_)}")
            if self.feature_names and len(self.feature_names) == len(self.model.coef_):
                print("Feature coefficients:")
                for name, coef in zip(self.feature_names, self.model.coef_):
                    print(f"  {name}: {coef:.4f}")
            if hasattr(self.model, 'intercept_'):
                print(f"Intercept: {self.model.intercept_:.4f}")
    
    def predict(self, X):
        """
        Make predictions on new data.
        
        Args:
            X (array-like): Features for prediction
            
        Returns:
            np.array: Predicted scores
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions.")
        
        return self.model.predict(X)
    
    def evaluate(self, X_test, y_test):
        """
        Evaluate the model on test data.
        
        Args:
            X_test (array-like): Test features
            y_test (array-like): Test targets
            
        Returns:
            dict: Dictionary containing evaluation metrics
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before evaluation.")
        
        y_pred = self.predict(X_test)
        
        metrics = {
            'r2_score': r2_score(y_test, y_pred),
            'mse': mean_squared_error(y_test, y_pred),
            'rmse': np.sqrt(mean_squared_error(y_test, y_pred)),
            'mae': mean_absolute_error(y_test, y_pred)
        }
        
        return metrics
    
    def cross_validate(self, X, y, cv=5):
        """
        Perform cross-validation on the model.
        
        Args:
            X (array-like): All features
            y (array-like): All targets
            cv (int): Number of cross-validation folds
            
        Returns:
            dict: Cross-validation scores
        """
        if not self.is_trained:
            print("Warning: Performing cross-validation on untrained model.")
        
        cv_scores = cross_val_score(self.model, X, y, cv=cv, scoring='r2')
        
        cv_results = {
            'mean_score': cv_scores.mean(),
            'std_score': cv_scores.std(),
            'scores': cv_scores.tolist()
        }
        
        return cv_results
    
    def get_feature_importance(self):
        """
        Get feature importance (for applicable models).
        
        Returns:
            dict: Feature importance scores
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before getting feature importance.")
        
        importance = {}
        
        if hasattr(self.model, 'feature_importances_'):
            # For tree-based models
            importance_scores = self.model.feature_importances_
            if self.feature_names:
                importance = dict(zip(self.feature_names, importance_scores))
            else:
                importance = {f'feature_{i}': score for i, score in enumerate(importance_scores)}
        
        elif hasattr(self.model, 'coef_'):
            # For linear models, use absolute coefficients
            coef_scores = np.abs(self.model.coef_)
            if self.feature_names:
                importance = dict(zip(self.feature_names, coef_scores))
            else:
                importance = {f'feature_{i}': score for i, score in enumerate(coef_scores)}
        
        return importance
    
    def save_model(self, file_path):
        """
        Save the trained model to disk.
        
        Args:
            file_path (str): Path to save the model
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before saving.")
        
        model_data = {
            'model': self.model,
            'model_type': self.model_type,
            'feature_names': self.feature_names,
            'is_trained': self.is_trained
        }
        
        joblib.dump(model_data, file_path)
        print(f"Model saved to: {file_path}")
    
    @classmethod
    def load_model(cls, file_path):
        """
        Load a trained model from disk.
        
        Args:
            file_path (str): Path to the saved model
            
        Returns:
            StudentScorePredictor: Loaded model instance
        """
        model_data = joblib.load(file_path)
        
        predictor = cls(model_data['model_type'])
        predictor.model = model_data['model']
        predictor.feature_names = model_data['feature_names']
        predictor.is_trained = model_data['is_trained']
        
        print(f"Model loaded from: {file_path}")
        return predictor


def compare_models(X_train, X_test, y_train, y_test, feature_names=None):
    """
    Compare multiple models on the same dataset.
    
    Args:
        X_train, X_test: Training and testing features
        y_train, y_test: Training and testing targets
        feature_names (list): Names of features
        
    Returns:
        pd.DataFrame: Comparison results
    """
    model_types = ['linear_regression', 'ridge', 'lasso', 'random_forest']
    results = []
    
    for model_type in model_types:
        try:
            print(f"\\nTraining {model_type.replace('_', ' ').title()}...")
            
            # Initialize and train model
            predictor = StudentScorePredictor(model_type)
            predictor.train(X_train, y_train, feature_names)
            
            # Evaluate on test set
            test_metrics = predictor.evaluate(X_test, y_test)
            
            # Evaluate on training set (to check for overfitting)
            train_metrics = predictor.evaluate(X_train, y_train)
            
            # Store results
            results.append({
                'Model': model_type.replace('_', ' ').title(),
                'Train_R2': train_metrics['r2_score'],
                'Test_R2': test_metrics['r2_score'],
                'Train_RMSE': train_metrics['rmse'],
                'Test_RMSE': test_metrics['rmse'],
                'Train_MAE': train_metrics['mae'],
                'Test_MAE': test_metrics['mae'],
                'Overfitting': train_metrics['r2_score'] - test_metrics['r2_score']
            })
            
        except Exception as e:
            print(f"Error training {model_type}: {str(e)}")
    
    # Create comparison DataFrame
    comparison_df = pd.DataFrame(results)
    return comparison_df


def evaluate_model_comprehensive(predictor, X_train, X_test, y_train, y_test):
    """
    Perform comprehensive evaluation of a trained model.
    
    Args:
        predictor: Trained StudentScorePredictor instance
        X_train, X_test: Training and testing features
        y_train, y_test: Training and testing targets
        
    Returns:
        dict: Comprehensive evaluation results
    """
    if not predictor.is_trained:
        raise ValueError("Model must be trained before comprehensive evaluation.")
    
    # Predictions
    y_train_pred = predictor.predict(X_train)
    y_test_pred = predictor.predict(X_test)
    
    # Calculate metrics for both sets
    train_metrics = {
        'r2_score': r2_score(y_train, y_train_pred),
        'mse': mean_squared_error(y_train, y_train_pred),
        'rmse': np.sqrt(mean_squared_error(y_train, y_train_pred)),
        'mae': mean_absolute_error(y_train, y_train_pred)
    }
    
    test_metrics = {
        'r2_score': r2_score(y_test, y_test_pred),
        'mse': mean_squared_error(y_test, y_test_pred),
        'rmse': np.sqrt(mean_squared_error(y_test, y_test_pred)),
        'mae': mean_absolute_error(y_test, y_test_pred)
    }
    
    # Cross-validation
    X_all = np.vstack([X_train, X_test])
    y_all = np.concatenate([y_train, y_test])
    cv_results = predictor.cross_validate(X_all, y_all)
    
    # Feature importance (if available)
    feature_importance = predictor.get_feature_importance()
    
    # Overfitting analysis
    overfitting_score = train_metrics['r2_score'] - test_metrics['r2_score']
    
    # Performance interpretation
    if test_metrics['r2_score'] >= 0.8:
        performance_rating = "Excellent"
    elif test_metrics['r2_score'] >= 0.6:
        performance_rating = "Good"
    elif test_metrics['r2_score'] >= 0.4:
        performance_rating = "Moderate"
    else:
        performance_rating = "Poor"
    
    results = {
        'train_metrics': train_metrics,
        'test_metrics': test_metrics,
        'cv_results': cv_results,
        'feature_importance': feature_importance,
        'overfitting_score': overfitting_score,
        'performance_rating': performance_rating,
        'predictions': {
            'y_train_pred': y_train_pred,
            'y_test_pred': y_test_pred
        }
    }
    
    return results


def create_prediction_intervals(predictor, X, confidence_level=0.95):
    """
    Create prediction intervals for model predictions (simplified version).
    
    Args:
        predictor: Trained StudentScorePredictor instance
        X: Features for prediction
        confidence_level: Confidence level for intervals
        
    Returns:
        dict: Predictions with intervals
    """
    predictions = predictor.predict(X)
    
    # Simplified prediction intervals (assuming normal distribution)
    # In practice, you might want to use more sophisticated methods
    std_dev = np.std(predictions)
    z_score = 1.96 if confidence_level == 0.95 else 2.58  # 95% or 99%
    
    margin_error = z_score * std_dev
    lower_bound = predictions - margin_error
    upper_bound = predictions + margin_error
    
    return {
        'predictions': predictions,
        'lower_bound': lower_bound,
        'upper_bound': upper_bound,
        'confidence_level': confidence_level
    }


if __name__ == "__main__":
    # Example usage
    print("Machine learning models for student score prediction")
    print("This module provides classes and functions for training and evaluating ML models.")
