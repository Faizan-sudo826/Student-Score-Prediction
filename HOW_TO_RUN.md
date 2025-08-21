# 🚀 How to Run the Student Score Prediction Project

## 📋 Prerequisites Check

First, make sure your environment is ready:

```bash
# Navigate to project directory
cd "d:\Machine Learning Internship\Task 1"

# Test environment setup
python test_environment.py
```

## 🎯 Three Ways to Run the Project

### Method 1: 📓 Interactive Jupyter Notebook (Recommended for Learning)

**Best for**: Step-by-step learning, experimentation, and understanding each component

```bash
# Start Jupyter Notebook
jupyter notebook

# Then open: notebooks/student_score_prediction_analysis.ipynb
```

**What you'll get**:
- Interactive code execution
- Detailed explanations for each step
- Ability to modify and experiment
- Visual outputs inline

### Method 2: 🤖 Automated Analysis Script

**Best for**: Complete analysis in one go, production-like execution

```bash
# Navigate to source directory
cd src

# Run the complete analysis
python main.py
```

**What you'll get**:
- Complete automated workflow
- All analysis steps executed automatically
- Model training and evaluation
- Visualizations generated
- Model saved for future use

### Method 3: 🧩 Modular Component Testing

**Best for**: Testing individual components, debugging, custom workflows

```bash
# Test data preprocessing
cd src
python -c "from data_preprocessing import *; print('Data preprocessing module working!')"

# Test models
python -c "from models import *; print('Models module working!')"

# Test visualization
python -c "from visualization import *; print('Visualization module working!')"
```

## 📊 Dataset Setup

**⚠️ Important**: Download the dataset first!

1. **Download from Kaggle**:
   - Visit: https://www.kaggle.com/datasets/lainguyn123/student-performance-factors
   - Download: `StudentPerformanceFactors.csv`

2. **Save to correct location**:
   ```
   d:\Machine Learning Internship\Task 1\data\StudentPerformanceFactors.csv
   ```

3. **Or run with sample data** (for testing):
   - The project will automatically generate sample data if the real dataset is not found

## 🔄 Step-by-Step Execution

### Option A: Complete Workflow (Recommended)

```bash
# 1. Navigate to project
cd "d:\Machine Learning Internship\Task 1"

# 2. Verify environment
python test_environment.py

# 3. Run complete analysis
cd src
python main.py
```

### Option B: Jupyter Notebook Workflow

```bash
# 1. Navigate to project
cd "d:\Machine Learning Internship\Task 1"

# 2. Start Jupyter
jupyter notebook

# 3. Open the notebook file:
#    notebooks/student_score_prediction_analysis.ipynb

# 4. Run cells step by step using Shift+Enter
```

## 📈 What Each Method Produces

### Jupyter Notebook Output:
- ✅ Interactive data exploration
- ✅ Step-by-step visualizations
- ✅ Detailed explanations
- ✅ Ability to modify parameters
- ✅ Learning-focused experience

### Main Script Output:
- ✅ Complete analysis report
- ✅ Model performance metrics
- ✅ Saved trained model (`.pkl` file)
- ✅ Generated visualizations
- ✅ Clustering analysis results
- ✅ Production-ready workflow

## 🛠️ Troubleshooting Common Issues

### Issue 1: Environment Problems
```bash
# Solution: Reinstall packages
pip install -r requirements.txt

# Or install individually:
pip install pandas matplotlib scikit-learn seaborn numpy jupyter
```

### Issue 2: Dataset Not Found
```bash
# The script will automatically create sample data
# But for real analysis, download from Kaggle and place in data/ folder
```

### Issue 3: Import Errors
```bash
# Make sure you're in the right directory
cd "d:\Machine Learning Internship\Task 1"

# Check if modules exist
dir src\
```

### Issue 4: Jupyter Not Starting
```bash
# Install/reinstall Jupyter
pip install jupyter

# Start with specific port
jupyter notebook --port=8888
```

## 📊 Expected Output Examples

### When running `python src/main.py`:

```
============================================================
STUDENT SCORE PREDICTION ANALYSIS
============================================================

1. LOADING AND EXPLORING DATASET
----------------------------------------
Dataset loaded successfully: 6607 rows, 20 columns
Numerical features: 7
Categorical features: 13
No missing values found

2. DATA PREPROCESSING
----------------------------------------
Selected features for modeling: ['Hours_Studied', 'Attendance', 'Previous_Scores', 'Sleep_Hours', 'Tutoring_Sessions']
Feature matrix shape: (6607, 5)
Target vector shape: (6607,)

...

4. MODEL TRAINING AND EVALUATION
----------------------------------------
Linear Regression model trained successfully!
Model Performance Summary:
R² Score: 0.8234
RMSE: 8.45
MAE: 6.78
Performance Rating: Excellent
```

## 🎯 Quick Start Commands

**For immediate testing**:
```bash
cd "d:\Machine Learning Internship\Task 1\src"
python main.py
```

**For interactive learning**:
```bash
cd "d:\Machine Learning Internship\Task 1"
jupyter notebook notebooks/student_score_prediction_analysis.ipynb
```

**For environment check**:
```bash
cd "d:\Machine Learning Internship\Task 1"
python test_environment.py
```

## 📁 Generated Files After Running

After successful execution, you'll have:

- `models/student_score_model.pkl` - Trained model
- Various visualization plots displayed
- Console output with analysis results
- Performance metrics and recommendations

## 🎓 Learning Path Recommendation

1. **Start with**: Environment test (`python test_environment.py`)
2. **Then**: Jupyter notebook for learning (`jupyter notebook`)
3. **Finally**: Complete script for full analysis (`python src/main.py`)

Choose the method that best fits your learning style and immediate needs! 🚀
