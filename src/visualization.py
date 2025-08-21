"""
Visualization utilities for student score prediction analysis.

This module contains functions for creating various plots and visualizations
to analyze student performance data and model results.
"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

# Set default plotting style
plt.style.use('default')
sns.set_palette("husl")


def plot_data_distribution(data, target_column='Exam_Score', figsize=(15, 10)):
    """
    Plot distribution of features and target variable.
    
    Args:
        data (pd.DataFrame): Dataset
        target_column (str): Name of target column
        figsize (tuple): Figure size
    """
    numerical_cols = data.select_dtypes(include=['int64', 'float64']).columns.tolist()
    n_cols = min(6, len(numerical_cols))
    
    if n_cols == 0:
        print("No numerical columns found for distribution plotting.")
        return
    
    fig, axes = plt.subplots(2, 3, figsize=figsize)
    axes = axes.flatten()
    
    for i, col in enumerate(numerical_cols[:n_cols]):
        if i < 6:
            axes[i].hist(data[col], bins=30, alpha=0.7, edgecolor='black')
            axes[i].set_title(f'Distribution of {col}')
            axes[i].set_xlabel(col)
            axes[i].set_ylabel('Frequency')
            axes[i].grid(True, alpha=0.3)
    
    # Hide unused subplots
    for i in range(n_cols, 6):
        axes[i].set_visible(False)
    
    plt.tight_layout()
    plt.show()


def plot_feature_relationships(data, target_column='Exam_Score', figsize=(15, 10)):
    """
    Plot relationships between features and target variable.
    
    Args:
        data (pd.DataFrame): Dataset
        target_column (str): Name of target column
        figsize (tuple): Figure size
    """
    numerical_cols = data.select_dtypes(include=['int64', 'float64']).columns.tolist()
    
    if target_column in numerical_cols:
        numerical_cols.remove(target_column)
    
    n_features = min(5, len(numerical_cols))
    
    if n_features == 0:
        print("No numerical features found for relationship plotting.")
        return
    
    fig, axes = plt.subplots(2, 3, figsize=figsize)
    axes = axes.flatten()
    
    # Target distribution
    axes[0].hist(data[target_column], bins=30, alpha=0.7, color='skyblue', edgecolor='black')
    axes[0].set_title(f'Distribution of {target_column}')
    axes[0].set_xlabel(target_column)
    axes[0].set_ylabel('Frequency')
    axes[0].grid(True, alpha=0.3)
    
    # Feature vs target relationships
    colors = ['coral', 'lightgreen', 'gold', 'plum', 'lightcoral']
    for i, col in enumerate(numerical_cols[:n_features]):
        axes[i+1].scatter(data[col], data[target_column], alpha=0.6, color=colors[i % len(colors)])
        axes[i+1].set_title(f'{col} vs {target_column}')
        axes[i+1].set_xlabel(col)
        axes[i+1].set_ylabel(target_column)
        axes[i+1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()


def plot_correlation_matrix(data, figsize=(12, 8)):
    """
    Plot correlation matrix heatmap.
    
    Args:
        data (pd.DataFrame): Dataset
        figsize (tuple): Figure size
    """
    # Select only numerical columns
    numerical_data = data.select_dtypes(include=['int64', 'float64'])
    
    if numerical_data.empty:
        print("No numerical columns found for correlation analysis.")
        return
    
    correlation_matrix = numerical_data.corr()
    
    plt.figure(figsize=figsize)
    sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0, 
                square=True, linewidths=0.5, fmt='.2f')
    plt.title('Correlation Matrix of Numerical Features')
    plt.tight_layout()
    plt.show()
    
    return correlation_matrix


def plot_model_predictions(y_true, y_pred, model_name='Model', figsize=(15, 5)):
    """
    Plot model predictions vs actual values.
    
    Args:
        y_true (array-like): Actual values
        y_pred (array-like): Predicted values
        model_name (str): Name of the model
        figsize (tuple): Figure size
    """
    fig, axes = plt.subplots(1, 3, figsize=figsize)
    
    # Actual vs Predicted scatter plot
    axes[0].scatter(y_true, y_pred, alpha=0.6, color='blue')
    axes[0].plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], 'r--', lw=2)
    axes[0].set_xlabel('Actual Exam Scores')
    axes[0].set_ylabel('Predicted Exam Scores')
    axes[0].set_title(f'{model_name}: Actual vs Predicted')
    axes[0].grid(True, alpha=0.3)
    
    # Residuals plot
    residuals = y_true - y_pred
    axes[1].scatter(y_pred, residuals, alpha=0.6, color='green')
    axes[1].axhline(y=0, color='r', linestyle='--')
    axes[1].set_xlabel('Predicted Exam Scores')
    axes[1].set_ylabel('Residuals')
    axes[1].set_title(f'{model_name}: Residuals Plot')
    axes[1].grid(True, alpha=0.3)
    
    # Residuals distribution
    axes[2].hist(residuals, bins=20, alpha=0.7, color='orange', edgecolor='black')
    axes[2].set_xlabel('Residuals')
    axes[2].set_ylabel('Frequency')
    axes[2].set_title(f'{model_name}: Residuals Distribution')
    axes[2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()


def plot_feature_importance(importance_dict, model_name='Model', figsize=(10, 6)):
    """
    Plot feature importance.
    
    Args:
        importance_dict (dict): Dictionary of feature importance scores
        model_name (str): Name of the model
        figsize (tuple): Figure size
    """
    if not importance_dict:
        print("No feature importance data available.")
        return
    
    # Sort features by importance
    sorted_features = dict(sorted(importance_dict.items(), key=lambda x: abs(x[1]), reverse=True))
    
    features = list(sorted_features.keys())
    importances = list(sorted_features.values())
    
    plt.figure(figsize=figsize)
    bars = plt.barh(features, importances, color='skyblue')
    plt.xlabel('Importance Score')
    plt.title(f'{model_name}: Feature Importance')
    plt.grid(True, alpha=0.3)
    
    # Add value labels on bars
    for bar, importance in zip(bars, importances):
        plt.text(bar.get_width() + max(importances)*0.01, bar.get_y() + bar.get_height()/2, 
                f'{importance:.3f}', ha='left', va='center')
    
    plt.tight_layout()
    plt.show()


def plot_model_comparison(comparison_df, figsize=(15, 10)):
    """
    Plot comparison of multiple models.
    
    Args:
        comparison_df (pd.DataFrame): DataFrame with model comparison results
        figsize (tuple): Figure size
    """
    if comparison_df.empty:
        print("No comparison data available.")
        return
    
    fig, axes = plt.subplots(2, 2, figsize=figsize)
    
    # R² Score comparison
    axes[0, 0].bar(comparison_df['Model'], comparison_df['Test_R2'], color='lightblue', alpha=0.7)
    axes[0, 0].set_title('R² Score Comparison (Test Set)')
    axes[0, 0].set_ylabel('R² Score')
    axes[0, 0].tick_params(axis='x', rotation=45)
    axes[0, 0].grid(True, alpha=0.3)
    
    # RMSE comparison
    axes[0, 1].bar(comparison_df['Model'], comparison_df['Test_RMSE'], color='lightcoral', alpha=0.7)
    axes[0, 1].set_title('RMSE Comparison (Test Set)')
    axes[0, 1].set_ylabel('RMSE')
    axes[0, 1].tick_params(axis='x', rotation=45)
    axes[0, 1].grid(True, alpha=0.3)
    
    # MAE comparison
    axes[1, 0].bar(comparison_df['Model'], comparison_df['Test_MAE'], color='lightgreen', alpha=0.7)
    axes[1, 0].set_title('MAE Comparison (Test Set)')
    axes[1, 0].set_ylabel('MAE')
    axes[1, 0].tick_params(axis='x', rotation=45)
    axes[1, 0].grid(True, alpha=0.3)
    
    # Overfitting analysis
    axes[1, 1].bar(comparison_df['Model'], comparison_df['Overfitting'], color='gold', alpha=0.7)
    axes[1, 1].set_title('Overfitting Analysis')
    axes[1, 1].set_ylabel('Train R² - Test R²')
    axes[1, 1].tick_params(axis='x', rotation=45)
    axes[1, 1].axhline(y=0.1, color='r', linestyle='--', alpha=0.7, label='Overfitting Threshold')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()


def plot_clustering_analysis(data, n_clusters=4, features=None, target_column='Exam_Score', figsize=(15, 10)):
    """
    Perform and visualize clustering analysis.
    
    Args:
        data (pd.DataFrame): Dataset
        n_clusters (int): Number of clusters
        features (list): Features to use for clustering
        target_column (str): Name of target column
        figsize (tuple): Figure size
    """
    if features is None:
        # Use all numerical features
        features = data.select_dtypes(include=['int64', 'float64']).columns.tolist()
        if target_column in features:
            features.remove(target_column)
    
    if len(features) < 2:
        print("Need at least 2 features for clustering visualization.")
        return
    
    # Prepare clustering data
    clustering_data = data[features + [target_column]].copy()
    
    # Standardize features
    scaler = StandardScaler()
    features_scaled = scaler.fit_transform(clustering_data[features])
    
    # Perform clustering
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    cluster_labels = kmeans.fit_predict(features_scaled)
    clustering_data['Cluster'] = cluster_labels
    
    # Create visualizations
    fig, axes = plt.subplots(2, 3, figsize=figsize)
    
    # 2D scatter plot of clusters (using first two features)
    scatter = axes[0, 0].scatter(clustering_data[features[0]], 
                                clustering_data[features[1]], 
                                c=cluster_labels, cmap='viridis', alpha=0.6)
    axes[0, 0].set_xlabel(features[0])
    axes[0, 0].set_ylabel(features[1])
    axes[0, 0].set_title('Student Clusters (Feature Space)')
    plt.colorbar(scatter, ax=axes[0, 0], label='Cluster')
    
    # Exam scores by cluster
    for cluster in range(n_clusters):
        cluster_scores = clustering_data[clustering_data['Cluster'] == cluster][target_column]
        axes[0, 1].hist(cluster_scores, alpha=0.6, label=f'Cluster {cluster}', bins=15)
    axes[0, 1].set_xlabel('Exam Score')
    axes[0, 1].set_ylabel('Frequency')
    axes[0, 1].set_title('Exam Score Distribution by Cluster')
    axes[0, 1].legend()
    
    # Box plot of exam scores by cluster
    cluster_scores_list = [clustering_data[clustering_data['Cluster'] == i][target_column] 
                          for i in range(n_clusters)]
    axes[0, 2].boxplot(cluster_scores_list, labels=[f'Cluster {i}' for i in range(n_clusters)])
    axes[0, 2].set_ylabel('Exam Score')
    axes[0, 2].set_title('Exam Score Box Plot by Cluster')
    
    # Cluster centers heatmap
    cluster_centers_original = scaler.inverse_transform(kmeans.cluster_centers_)
    cluster_centers_df = pd.DataFrame(cluster_centers_original, 
                                     columns=features,
                                     index=[f'Cluster {i}' for i in range(n_clusters)])
    sns.heatmap(cluster_centers_df.T, annot=True, cmap='RdYlBu_r', ax=axes[1, 0])
    axes[1, 0].set_title('Cluster Centers (Feature Values)')
    
    # Cluster size pie chart
    cluster_counts = pd.Series(cluster_labels).value_counts().sort_index()
    axes[1, 1].pie(cluster_counts.values, labels=[f'Cluster {i}' for i in range(n_clusters)], 
                   autopct='%1.1f%%', startangle=90)
    axes[1, 1].set_title('Distribution of Students Across Clusters')
    
    # Feature distribution by cluster (using first feature)
    for cluster in range(n_clusters):
        cluster_feature = clustering_data[clustering_data['Cluster'] == cluster][features[0]]
        axes[1, 2].hist(cluster_feature, alpha=0.6, label=f'Cluster {cluster}', bins=10)
    axes[1, 2].set_xlabel(features[0])
    axes[1, 2].set_ylabel('Frequency')
    axes[1, 2].set_title(f'{features[0]} Distribution by Cluster')
    axes[1, 2].legend()
    
    plt.tight_layout()
    plt.show()
    
    # Print cluster analysis
    print("\\nCluster Analysis:")
    cluster_analysis = clustering_data.groupby('Cluster').agg({
        target_column: ['mean', 'std', 'count'],
        **{feature: 'mean' for feature in features}
    }).round(2)
    
    print(cluster_analysis)
    
    return clustering_data, kmeans


def plot_learning_curves(model, X, y, cv=5, figsize=(10, 6)):
    """
    Plot learning curves to analyze model performance vs training set size.
    
    Args:
        model: Trained model
        X (array-like): Features
        y (array-like): Target
        cv (int): Number of cross-validation folds
        figsize (tuple): Figure size
    """
    from sklearn.model_selection import learning_curve
    
    train_sizes, train_scores, val_scores = learning_curve(
        model, X, y, cv=cv, n_jobs=-1, 
        train_sizes=np.linspace(0.1, 1.0, 10)
    )
    
    plt.figure(figsize=figsize)
    
    plt.plot(train_sizes, np.mean(train_scores, axis=1), 'o-', label='Training Score', color='blue')
    plt.fill_between(train_sizes, np.mean(train_scores, axis=1) - np.std(train_scores, axis=1),
                     np.mean(train_scores, axis=1) + np.std(train_scores, axis=1), alpha=0.1, color='blue')
    
    plt.plot(train_sizes, np.mean(val_scores, axis=1), 'o-', label='Validation Score', color='red')
    plt.fill_between(train_sizes, np.mean(val_scores, axis=1) - np.std(val_scores, axis=1),
                     np.mean(val_scores, axis=1) + np.std(val_scores, axis=1), alpha=0.1, color='red')
    
    plt.xlabel('Training Set Size')
    plt.ylabel('R² Score')
    plt.title('Learning Curves')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


def create_comprehensive_report_plots(data, model_results, target_column='Exam_Score', save_path=None):
    """
    Create comprehensive set of plots for analysis report.
    
    Args:
        data (pd.DataFrame): Original dataset
        model_results (dict): Results from model evaluation
        target_column (str): Name of target column
        save_path (str): Path to save plots (optional)
    """
    # Set up the figure
    fig = plt.figure(figsize=(20, 15))
    
    # 1. Data distribution
    plt.subplot(3, 4, 1)
    plt.hist(data[target_column], bins=30, alpha=0.7, color='skyblue', edgecolor='black')
    plt.title('Target Variable Distribution')
    plt.xlabel(target_column)
    plt.ylabel('Frequency')
    
    # 2. Actual vs Predicted
    plt.subplot(3, 4, 2)
    y_test = model_results.get('y_test', [])
    y_pred = model_results.get('y_pred', [])
    if len(y_test) > 0 and len(y_pred) > 0:
        plt.scatter(y_test, y_pred, alpha=0.6)
        plt.plot([min(y_test), max(y_test)], [min(y_test), max(y_test)], 'r--')
        plt.xlabel('Actual Scores')
        plt.ylabel('Predicted Scores')
        plt.title('Actual vs Predicted')
    
    # 3. Residuals plot
    plt.subplot(3, 4, 3)
    if len(y_test) > 0 and len(y_pred) > 0:
        residuals = y_test - y_pred
        plt.scatter(y_pred, residuals, alpha=0.6)
        plt.axhline(y=0, color='r', linestyle='--')
        plt.xlabel('Predicted Scores')
        plt.ylabel('Residuals')
        plt.title('Residuals Plot')
    
    # 4. Model metrics
    plt.subplot(3, 4, 4)
    metrics = model_results.get('test_metrics', {})
    if metrics:
        metric_names = list(metrics.keys())
        metric_values = list(metrics.values())
        plt.bar(metric_names, metric_values, color='lightcoral')
        plt.title('Model Performance Metrics')
        plt.xticks(rotation=45)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Comprehensive report plots saved to: {save_path}")
    
    plt.show()


if __name__ == "__main__":
    # Example usage
    print("Visualization utilities for student score prediction analysis")
    print("This module provides functions for creating various plots and visualizations.")
