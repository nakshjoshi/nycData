"""
Test script for NYC Taxi Trip Data Analysis
Verifies all components are working correctly
"""

import sys
import os
import pandas as pd
import numpy as np

# Add src directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

def test_imports():
    """Test if all required packages can be imported"""
    print("🧪 Testing package imports...")
    
    try:
        import pandas as pd
        print("✅ pandas imported successfully")
    except ImportError as e:
        print(f"❌ pandas import failed: {e}")
        return False
    
    try:
        import numpy as np
        print("✅ numpy imported successfully")
    except ImportError as e:
        print(f"❌ numpy import failed: {e}")
        return False
    
    try:
        import sklearn
        print("✅ scikit-learn imported successfully")
    except ImportError as e:
        print(f"❌ scikit-learn import failed: {e}")
        return False
    
    try:
        import xgboost
        print("✅ xgboost imported successfully")
    except ImportError as e:
        print(f"❌ xgboost import failed: {e}")
        return False
    
    try:
        import streamlit
        print("✅ streamlit imported successfully")
    except ImportError as e:
        print(f"❌ streamlit import failed: {e}")
        return False
    
    try:
        import plotly
        print("✅ plotly imported successfully")
    except ImportError as e:
        print(f"❌ plotly import failed: {e}")
        return False
    
    return True

def test_data_file():
    """Test if the dataset file exists"""
    print("\n📁 Testing dataset availability...")
    
    dataset_path = "Dataset/yellow_tripdata_2015-01.csv"
    
    if os.path.exists(dataset_path):
        print(f"✅ Dataset found: {dataset_path}")
        
        # Check file size
        file_size = os.path.getsize(dataset_path) / (1024**3)  # GB
        print(f"📊 File size: {file_size:.2f} GB")
        
        return True
    else:
        print(f"❌ Dataset not found: {dataset_path}")
        print("Please download the NYC taxi dataset and place it in the Dataset/ folder")
        return False

def test_modules():
    """Test if custom modules can be imported"""
    print("\n🔧 Testing custom modules...")
    
    try:
        from src.data_loader import TaxiDataLoader
        print("✅ data_loader module imported successfully")
    except ImportError as e:
        print(f"❌ data_loader import failed: {e}")
        return False
    
    try:
        from src.utils import haversine_distance
        print("✅ utils module imported successfully")
    except ImportError as e:
        print(f"❌ utils import failed: {e}")
        return False
    
    try:
        from src.feature_engineering import TaxiFeatureEngineer
        print("✅ feature_engineering module imported successfully")
    except ImportError as e:
        print(f"❌ feature_engineering import failed: {e}")
        return False
    
    return True

def test_small_data_processing():
    """Test data processing with small sample"""
    print("\n🚀 Testing data processing...")
    
    if not os.path.exists("Dataset/yellow_tripdata_2015-01.csv"):
        print("⚠️ Skipping data processing test - dataset not found")
        return True
    
    try:
        from src.data_loader import TaxiDataLoader
        
        # Test with very small sample
        loader = TaxiDataLoader("Dataset/yellow_tripdata_2015-01.csv")
        sample_data = loader.load_sample(1000)
        
        print(f"✅ Loaded sample data: {sample_data.shape}")
        print(f"📊 Memory usage: {sample_data.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
        
        # Test basic statistics
        print(f"📈 Average fare: ${sample_data['fare_amount'].mean():.2f}")
        print(f"🚗 Average distance: {sample_data['trip_distance'].mean():.2f} miles")
        
        return True
        
    except Exception as e:
        print(f"❌ Data processing test failed: {e}")
        return False

def test_directories():
    """Test if required directories exist"""
    print("\n📁 Testing directory structure...")
    
    required_dirs = ['src', 'streamlit_app', 'models', 'Dataset']
    
    all_exist = True
    for directory in required_dirs:
        if os.path.exists(directory):
            print(f"✅ {directory}/ directory exists")
        else:
            print(f"❌ {directory}/ directory missing")
            all_exist = False
    
    return all_exist

def run_all_tests():
    """Run all tests"""
    print("🚕 NYC Taxi Trip Data Analysis - System Test")
    print("=" * 50)
    
    test_results = []
    
    # Run all tests
    test_results.append(("Package Imports", test_imports()))
    test_results.append(("Directory Structure", test_directories()))
    test_results.append(("Dataset File", test_data_file()))
    test_results.append(("Custom Modules", test_modules()))
    test_results.append(("Data Processing", test_small_data_processing()))
    
    # Summary
    print("\n" + "=" * 50)
    print("🏁 TEST SUMMARY")
    print("=" * 50)
    
    all_passed = True
    for test_name, result in test_results:
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"{test_name}: {status}")
        if not result:
            all_passed = False
    
    print("\n" + "=" * 50)
    if all_passed:
        print("🎉 ALL TESTS PASSED! System is ready for analysis.")
        print("\n🚀 Next steps:")
        print("1. Run analysis: python main.py")
        print("2. Launch dashboard: streamlit run streamlit_app/app.py")
    else:
        print("⚠️ Some tests failed. Please fix the issues before proceeding.")
        print("\n🔧 Common fixes:")
        print("1. Install missing packages: pip install -r requirements.txt")
        print("2. Download dataset to Dataset/yellow_tripdata_2015-01.csv")
        print("3. Check file paths and directory structure")
    
    return all_passed

if __name__ == "__main__":
    run_all_tests()
