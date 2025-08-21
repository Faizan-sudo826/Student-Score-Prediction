# Student Score Prediction Models

This directory will contain trained machine learning models for student score prediction.

## Model Files

After running the analysis, you'll find:

- `student_score_model.pkl` - Trained Linear Regression model
- Additional model files from comparison studies

## Model Usage

```python
from src.models import StudentScorePredictor

# Load a saved model
model = StudentScorePredictor.load_model('models/student_score_model.pkl')

# Make predictions
predictions = model.predict(X_new)
```

## Model Performance

The models are evaluated using:
- R² Score (Coefficient of Determination)
- Root Mean Squared Error (RMSE)
- Mean Absolute Error (MAE)
- Cross-validation scores

## Model Types Supported

1. **Linear Regression** - Primary model for interpretability
2. **Ridge Regression** - Regularized linear model
3. **Lasso Regression** - Feature selection through regularization
4. **Random Forest** - Ensemble method for comparison
5. **Support Vector Regression** - Non-linear modeling capability
