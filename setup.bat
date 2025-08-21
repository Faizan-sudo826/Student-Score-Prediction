@echo off
echo ========================================
echo Student Score Prediction - Quick Start
echo ========================================
echo.

echo Checking Python environment...
python --version
echo.

echo Installing/Updating required packages...
pip install -r requirements.txt
echo.

echo Running environment test...
python test_environment.py
echo.

echo ========================================
echo Setup completed!
echo ========================================
echo.

echo Next steps:
echo 1. Download dataset from: https://www.kaggle.com/datasets/lainguyn123/student-performance-factors
echo 2. Save as: data\StudentPerformanceFactors.csv
echo 3. Run: python src\main.py (for complete analysis)
echo 4. Or open: notebooks\student_score_prediction_analysis.ipynb (for interactive analysis)
echo.

pause
