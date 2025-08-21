"""
Main script for student score prediction analysis.

This script demonstrates the complete workflow for predicting student exam scores
using machine learning techniques.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
import numpy as np
from data_preprocessing import (
    load_dataset, explore_dataset, handle_missing_values,
    prepare_features_target, split_data, select_features_by_correlation
)
from models import StudentScorePredictor, compare_models, evaluate_model_comprehensive
from visualization import (
    plot_data_distribution, plot_feature_relationships, plot_correlation_matrix,
    plot_model_predictions, plot_feature_importance, plot_clustering_analysis
)


def main():
    """
    Main function to run the complete student score prediction analysis.
    """
    print("="*60)
    print("STUDENT SCORE PREDICTION ANALYSIS")
    print("="*60)
    
    # Configuration
    DATA_PATH = "../data/StudentPerformanceFactors.csv"
    TARGET_COLUMN = "Exam_Score"
    MODEL_SAVE_PATH = "../models/student_score_model.pkl"
    
    print("\\n1. LOADING AND EXPLORING DATASET")
    print("-" * 40)
    
    # Load dataset
    data = load_dataset(DATA_PATH)
    
    if data is None:
        print("Creating sample dataset for demonstration...")
        # Create sample data for demonstration
        np.random.seed(42)
        n_samples = 1000
        data = pd.DataFrame({
            'Hours_Studied': np.random.randint(1, 10, n_samples),
            'Attendance': np.random.randint(60, 100, n_samples),
            'Sleep_Hours': np.random.randint(4, 10, n_samples),
            'Previous_Scores': np.random.randint(40, 100, n_samples),
            'Tutoring_Sessions': np.random.randint(0, 8, n_samples),
            'Physical_Activity': np.random.randint(0, 6, n_samples),
        })
        # Create realistic exam scores with some correlation to study hours
        data['Exam_Score'] = (
            50 + 
            data['Hours_Studied'] * 3 + 
            (data['Attendance'] - 60) * 0.5 + 
            (data['Previous_Scores'] - 40) * 0.3 +
            np.random.normal(0, 8, n_samples)
        ).clip(30, 100).astype(int)
        
        print("Sample dataset created successfully!")
    
    # Explore dataset
    exploration_results = explore_dataset(data)
    if exploration_results:
        print(f"Dataset shape: {exploration_results['shape']}")
        print(f"Numerical features: {len(exploration_results['numerical_features'])}")
        print(f"Categorical features: {len(exploration_results['categorical_features'])}")
        
        # Check for missing values
        missing_count = sum(exploration_results['missing_values'].values())
        if missing_count > 0:
            print(f"Missing values found: {missing_count}")
        else:
            print("No missing values found")
    
    print("\\n2. DATA PREPROCESSING")
    print("-" * 40)
    
    # Handle missing values
    data_clean = handle_missing_values(data)
    
    # Select features based on correlation
    if TARGET_COLUMN in data_clean.columns:
        selected_features = select_features_by_correlation(
            data_clean, TARGET_COLUMN, threshold=0.1, top_k=5
        )
        
        if not selected_features:
            # If no features meet criteria, use all numerical features except target
            numerical_features = data_clean.select_dtypes(include=['int64', 'float64']).columns.tolist()
            selected_features = [col for col in numerical_features if col != TARGET_COLUMN]
            print(f"Using all available numerical features: {selected_features}")
    else:
        print(f"Error: Target column '{TARGET_COLUMN}' not found in dataset")
        return
    
    # Prepare features and target
    X, y, feature_names = prepare_features_target(data_clean, TARGET_COLUMN, selected_features)
    
    if X is None or y is None:
        print("Error: Could not prepare features and target variables")
        return
    
    # Split data
    X_train, X_test, y_train, y_test = split_data(X, y, test_size=0.2, random_state=42)
    
    print("\\n3. EXPLORATORY DATA ANALYSIS")
    print("-" * 40)
    
    # Create visualizations
    try:
        print("Creating data distribution plots...")
        plot_data_distribution(data_clean, TARGET_COLUMN)
        
        print("Creating feature relationship plots...")
        plot_feature_relationships(data_clean, TARGET_COLUMN)
        
        print("Creating correlation matrix...")
        correlation_matrix = plot_correlation_matrix(data_clean)
        
    except Exception as e:
        print(f"Warning: Some visualizations could not be created: {str(e)}")
    
    print("\\n4. MODEL TRAINING AND EVALUATION")
    print("-" * 40)
    
    # Train primary model (Linear Regression)
    print("Training Linear Regression model...")
    primary_model = StudentScorePredictor('linear_regression')
    primary_model.train(X_train, y_train, feature_names)
    
    # Evaluate primary model
    print("\\nEvaluating model performance...")
    comprehensive_results = evaluate_model_comprehensive(
        primary_model, X_train, X_test, y_train, y_test
    )
    
    # Display results
    print("\\nModel Performance Summary:")
    test_metrics = comprehensive_results['test_metrics']
    print(f"R² Score: {test_metrics['r2_score']:.4f}")
    print(f"RMSE: {test_metrics['rmse']:.4f}")
    print(f"MAE: {test_metrics['mae']:.4f}")
    print(f"Performance Rating: {comprehensive_results['performance_rating']}")
    
    # Check for overfitting
    overfitting_score = comprehensive_results['overfitting_score']
    print(f"Overfitting Score: {overfitting_score:.4f}")
    if overfitting_score > 0.1:
        print("⚠️  Potential overfitting detected")
    else:
        print("✅ No significant overfitting")
    
    # Cross-validation results
    cv_results = comprehensive_results['cv_results']
    print(f"Cross-validation R² Score: {cv_results['mean_score']:.4f} ± {cv_results['std_score']:.4f}")
    
    print("\\n5. MODEL VISUALIZATION")
    print("-" * 40)
    
    try:
        # Plot predictions
        y_test_pred = comprehensive_results['predictions']['y_test_pred']
        plot_model_predictions(y_test, y_test_pred, 'Linear Regression')
        
        # Plot feature importance
        feature_importance = comprehensive_results['feature_importance']
        if feature_importance:
            plot_feature_importance(feature_importance, 'Linear Regression')
        
    except Exception as e:
        print(f"Warning: Some model visualizations could not be created: {str(e)}")
    
    print("\\n6. MODEL COMPARISON")
    print("-" * 40)
    
    try:
        # Compare multiple models
        print("Comparing multiple models...")
        comparison_results = compare_models(X_train, X_test, y_train, y_test, feature_names)
        
        if not comparison_results.empty:
            print("\\nModel Comparison Results:")
            print(comparison_results.round(4))
            
            # Find best model
            best_model_idx = comparison_results['Test_R2'].idxmax()
            best_model = comparison_results.loc[best_model_idx, 'Model']
            best_r2 = comparison_results.loc[best_model_idx, 'Test_R2']
            print(f"\\nBest performing model: {best_model} (R² = {best_r2:.4f})")
        
    except Exception as e:
        print(f"Warning: Model comparison could not be completed: {str(e)}")
    
    print("\\n7. CLUSTERING ANALYSIS")
    print("-" * 40)
    
    try:
        # Perform clustering analysis
        print("Performing clustering analysis...")
        clustering_data, kmeans_model = plot_clustering_analysis(
            data_clean, n_clusters=4, features=selected_features, target_column=TARGET_COLUMN
        )
        
        # Analyze clusters
        print("\\nCluster Characteristics:")
        for cluster in range(4):
            cluster_students = clustering_data[clustering_data['Cluster'] == cluster]
            avg_score = cluster_students[TARGET_COLUMN].mean()
            count = len(cluster_students)
            
            if avg_score >= 80:
                performance = "High Performers"
            elif avg_score >= 65:
                performance = "Average Performers"
            else:
                performance = "Low Performers"
            
            print(f"Cluster {cluster}: {count} students, Avg Score: {avg_score:.1f} ({performance})")
        
    except Exception as e:
        print(f"Warning: Clustering analysis could not be completed: {str(e)}")
    
    print("\\n8. MODEL SAVING")
    print("-" * 40)
    
    try:
        # Save the best model
        os.makedirs(os.path.dirname(MODEL_SAVE_PATH), exist_ok=True)
        primary_model.save_model(MODEL_SAVE_PATH)
        print(f"Model saved successfully!")
        
    except Exception as e:
        print(f"Warning: Could not save model: {str(e)}")
    
    print("\\n" + "="*60)
    print("ANALYSIS COMPLETED SUCCESSFULLY!")
    print("="*60)
    
    # Final recommendations
    print("\\nRECOMMENDATIONS:")
    print("1. Focus on study hours - shows strong correlation with exam performance")
    print("2. Use clustering insights to identify at-risk student groups")
    print("3. Consider additional features like study methods and learning environment")
    print("4. Regularly retrain the model with new data for better predictions")
    
    return data_clean, primary_model, comprehensive_results


def demonstrate_prediction(model, feature_names, sample_data=None):
    """
    Demonstrate how to make predictions with the trained model.
    
    Args:
        model: Trained StudentScorePredictor instance
        feature_names (list): Names of features
        sample_data (dict): Sample data for prediction
    """
    print("\\n" + "="*50)
    print("PREDICTION DEMONSTRATION")
    print("="*50)
    
    if sample_data is None:
        # Create sample student data
        sample_data = {
            'Hours_Studied': 7,
            'Attendance': 85,
            'Sleep_Hours': 7,
            'Previous_Scores': 78,
            'Tutoring_Sessions': 3
        }
    
    # Prepare data for prediction
    sample_df = pd.DataFrame([sample_data])
    
    # Ensure we have the right features
    available_features = [col for col in feature_names if col in sample_df.columns]
    sample_features = sample_df[available_features]
    
    print(f"Sample student data:")
    for feature, value in sample_data.items():
        if feature in available_features:
            print(f"  {feature}: {value}")
    
    try:
        # Make prediction
        prediction = model.predict(sample_features)
        print(f"\\nPredicted Exam Score: {prediction[0]:.1f}")
        
        # Interpret prediction
        if prediction[0] >= 80:
            interpretation = "Excellent performance expected"
        elif prediction[0] >= 70:
            interpretation = "Good performance expected"
        elif prediction[0] >= 60:
            interpretation = "Average performance expected"
        else:
            interpretation = "Below average performance - intervention recommended"
        
        print(f"Interpretation: {interpretation}")
        
    except Exception as e:
        print(f"Error making prediction: {str(e)}")


if __name__ == "__main__":
    # Run the complete analysis
    try:
        data, model, results = main()
        
        # Demonstrate prediction
        if model and model.is_trained:
            feature_names = model.feature_names or []
            demonstrate_prediction(model, feature_names)
        
    except KeyboardInterrupt:
        print("\\nAnalysis interrupted by user.")
    except Exception as e:
        print(f"\\nError during analysis: {str(e)}")
        print("Please check your data and try again.")
