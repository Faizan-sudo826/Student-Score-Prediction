# 🚀 How to Run the Student Score Prediction Project

## 📋 Quick Start Guide

Here are the **exact commands** to run your project:

### ✅ Method 1: Complete Automated Analysis

```bash
# Step 1: Navigate to project directory
cd "d:\Machine Learning Internship\Task 1"

# Step 2: Navigate to source directory  
cd src

# Step 3: Run the main analysis
python main.py
```

**What this does:**
- Loads dataset (or creates sample data if not found)
- Performs complete data analysis
- Trains machine learning models
- Generates visualizations
- Saves trained model
- Provides performance metrics

### ✅ Method 2: Interactive Jupyter Notebook

```bash
# Step 1: Navigate to project directory
cd "d:\Machine Learning Internship\Task 1"

# Step 2: Start Jupyter Notebook
jupyter notebook

# Step 3: In the browser, open:
# notebooks/student_score_prediction_analysis.ipynb
```

**What this does:**
- Opens interactive development environment
- Step-by-step code execution
- Detailed explanations and learning
- Ability to modify and experiment

### ✅ Method 3: Environment Verification

```bash
# Navigate to project directory
cd "d:\Machine Learning Internship\Task 1"

# Test if everything is set up correctly
python test_environment.py
```

## 📊 Dataset Setup (Optional but Recommended)

1. **Download dataset** from: https://www.kaggle.com/datasets/lainguyn123/student-performance-factors
2. **Save as**: `data\StudentPerformanceFactors.csv`
3. **Note**: If you don't have the dataset, the project will create sample data automatically

## 🎯 Recommended Execution Order

### For First-Time Users:
```bash
# 1. Verify environment
cd "d:\Machine Learning Internship\Task 1"
python test_environment.py

# 2. Try quick analysis
cd src
python main.py

# 3. Explore interactively
cd ..
jupyter notebook
# Then open: notebooks/student_score_prediction_analysis.ipynb
```

## 📈 Expected Output

When you run `python src/main.py`, you should see:

```
============================================================
STUDENT SCORE PREDICTION ANALYSIS
============================================================

1. LOADING AND EXPLORING DATASET
----------------------------------------
Dataset loaded successfully: 1000 rows, 7 columns
Numerical features: 7
Categorical features: 0
No missing values found

2. DATA PREPROCESSING
----------------------------------------
Selected 5 features based on correlation:
  Hours_Studied: 0.XXX
  Attendance: 0.XXX
  Previous_Scores: 0.XXX
  Sleep_Hours: 0.XXX
  Tutoring_Sessions: 0.XXX

3. MODEL TRAINING AND EVALUATION
----------------------------------------
Linear Regression model trained successfully!
Model Performance Summary:
R² Score: 0.XXXX
RMSE: X.XX
MAE: X.XX
Performance Rating: Good/Excellent
```

## 🛠️ Troubleshooting

### If you get import errors:
```bash
# Make sure you're in the src directory when running main.py
cd "d:\Machine Learning Internship\Task 1\src"
python main.py
```

### If Jupyter doesn't start:
```bash
# Install/reinstall Jupyter
pip install jupyter

# Then try again
jupyter notebook
```

### If packages are missing:
```bash
pip install -r requirements.txt
```

## 🎓 What Each File Does

- **`src/main.py`** - Complete analysis pipeline
- **`notebooks/student_score_prediction_analysis.ipynb`** - Interactive tutorial
- **`test_environment.py`** - Verifies setup
- **`src/data_preprocessing.py`** - Data cleaning functions
- **`src/models.py`** - Machine learning models
- **`src/visualization.py`** - Plotting functions

## 🚀 Ready to Start?

**Copy and paste these commands:**

```bash
cd "d:\Machine Learning Internship\Task 1\src"
python main.py
```

That's it! Your analysis will run automatically and show you the results. 🎉
