"""
Environment test script for student score prediction project.

This script tests if all dependencies are properly installed and 
the environment is set up correctly.
"""

import sys
import os

def test_python_version():
    """Test Python version compatibility."""
    print("Testing Python version...")
    version = sys.version_info
    print(f"Python version: {version.major}.{version.minor}.{version.micro}")
    
    if version.major >= 3 and version.minor >= 8:
        print("✅ Python version is compatible")
        return True
    else:
        print("❌ Python version should be 3.8 or higher")
        return False

def test_required_packages():
    """Test if all required packages are installed."""
    print("\nTesting required packages...")
    
    required_packages = [
        'pandas',
        'numpy', 
        'matplotlib',
        'seaborn',
        'scikit-learn',
        'jupyter'
    ]
    
    missing_packages = []
    
    for package in required_packages:
        try:
            __import__(package)
            print(f"✅ {package} is installed")
        except ImportError:
            print(f"❌ {package} is NOT installed")
            missing_packages.append(package)
    
    return len(missing_packages) == 0, missing_packages

def test_project_structure():
    """Test if project structure is correct."""
    print("\nTesting project structure...")
    
    required_dirs = [
        'data',
        'notebooks', 
        'src',
        'models',
        'visualizations'
    ]
    
    required_files = [
        'requirements.txt',
        'README.md',
        'src/data_preprocessing.py',
        'src/models.py',
        'src/visualization.py',
        'src/main.py'
    ]
    
    missing_items = []
    
    # Check directories
    for directory in required_dirs:
        if os.path.exists(directory):
            print(f"✅ Directory '{directory}' exists")
        else:
            print(f"❌ Directory '{directory}' is missing")
            missing_items.append(directory)
    
    # Check files
    for file_path in required_files:
        if os.path.exists(file_path):
            print(f"✅ File '{file_path}' exists")
        else:
            print(f"❌ File '{file_path}' is missing")
            missing_items.append(file_path)
    
    return len(missing_items) == 0, missing_items

def test_imports():
    """Test if project modules can be imported."""
    print("\nTesting project module imports...")
    
    try:
        sys.path.append('src')
        
        import data_preprocessing
        print("✅ data_preprocessing module imported successfully")
        
        import models
        print("✅ models module imported successfully")
        
        import visualization
        print("✅ visualization module imported successfully")
        
        return True
        
    except ImportError as e:
        print(f"❌ Import error: {str(e)}")
        return False

def main():
    """Run all environment tests."""
    print("=" * 60)
    print("STUDENT SCORE PREDICTION - ENVIRONMENT TEST")
    print("=" * 60)
    
    tests_passed = 0
    total_tests = 4
    
    # Test Python version
    if test_python_version():
        tests_passed += 1
    
    # Test required packages
    packages_ok, missing_packages = test_required_packages()
    if packages_ok:
        tests_passed += 1
    else:
        print(f"\nTo install missing packages, run:")
        print(f"pip install {' '.join(missing_packages)}")
    
    # Test project structure
    structure_ok, missing_items = test_project_structure()
    if structure_ok:
        tests_passed += 1
    else:
        print(f"\nMissing items: {missing_items}")
    
    # Test imports
    if test_imports():
        tests_passed += 1
    
    # Summary
    print("\n" + "=" * 60)
    print("ENVIRONMENT TEST SUMMARY")
    print("=" * 60)
    
    print(f"Tests passed: {tests_passed}/{total_tests}")
    
    if tests_passed == total_tests:
        print("🎉 Environment is ready for machine learning tasks!")
        print("\nNext steps:")
        print("1. Download the dataset from Kaggle")
        print("2. Place it in the 'data' directory")
        print("3. Run the Jupyter notebook or main.py script")
    else:
        print("⚠️  Environment setup is incomplete")
        print("Please fix the issues above before proceeding")
    
    return tests_passed == total_tests

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
