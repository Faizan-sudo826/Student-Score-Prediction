"""
Quick test script to verify project functionality.
"""

import sys
import os
import numpy as np
import pandas as pd

# Add src to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

def quick_test():
    print("🚀 Quick Project Test")
    print("=" * 40)
    
    try:
        # Test imports
        print("1. Testing imports...")
        from data_preprocessing import load_dataset, explore_dataset
        from models import StudentScorePredictor
        from visualization import plot_data_distribution
        print("   ✅ All modules imported successfully!")
        
        # Create sample data
        print("\n2. Creating sample data...")
        np.random.seed(42)
        sample_data = pd.DataFrame({
            'Hours_Studied': np.random.randint(1, 10, 100),
            'Attendance': np.random.randint(60, 100, 100),
            'Previous_Scores': np.random.randint(40, 100, 100),
            'Exam_Score': np.random.randint(50, 100, 100)
        })
        print(f"   ✅ Sample data created: {sample_data.shape}")
        
        # Test model
        print("\n3. Testing model training...")
        X = sample_data[['Hours_Studied', 'Attendance', 'Previous_Scores']]
        y = sample_data['Exam_Score']
        
        model = StudentScorePredictor('linear_regression')
        model.train(X, y, X.columns.tolist())
        
        # Make prediction
        prediction = model.predict(X.iloc[:1])
        print(f"   ✅ Model trained and prediction made: {prediction[0]:.1f}")
        
        # Test evaluation
        metrics = model.evaluate(X, y)
        print(f"   ✅ Model evaluation - R² Score: {metrics['r2_score']:.3f}")
        
        print("\n🎉 All tests passed! Project is ready to use.")
        print("\nNext steps:")
        print("- Download dataset from Kaggle")
        print("- Run: python main.py (for complete analysis)")
        print("- Or open Jupyter notebook for interactive analysis")
        
        return True
        
    except Exception as e:
        print(f"❌ Error: {str(e)}")
        return False

if __name__ == "__main__":
    success = quick_test()
    if not success:
        print("\n⚠️ There are issues with the setup. Please check the environment.")
    sys.exit(0 if success else 1)
