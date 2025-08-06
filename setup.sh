#!/bin/bash

# NYC Taxi Trip Data Analysis - Setup Script
# This script sets up the environment and installs dependencies

echo "🚕 NYC Taxi Trip Data Analysis - Setup Script"
echo "=============================================="

# Check if Python is installed
if ! command -v python &> /dev/null; then
    echo "❌ Python is not installed. Please install Python 3.8+ first."
    exit 1
fi

# Check Python version
python_version=$(python --version 2>&1 | awk '{print $2}')
echo "✅ Python version: $python_version"

# Create virtual environment if it doesn't exist
if [ ! -d "venv" ]; then
    echo "📦 Creating virtual environment..."
    python -m venv venv
fi

# Activate virtual environment
echo "🔄 Activating virtual environment..."
if [[ "$OSTYPE" == "msys" ]] || [[ "$OSTYPE" == "win32" ]]; then
    source venv/Scripts/activate
else
    source venv/bin/activate
fi

# Upgrade pip
echo "⬆️ Upgrading pip..."
python -m pip install --upgrade pip

# Install requirements
echo "📚 Installing required packages..."
pip install -r requirements.txt

# Create necessary directories
echo "📁 Creating project directories..."
mkdir -p models
mkdir -p logs
mkdir -p temp

# Check if dataset exists
if [ ! -f "Dataset/yellow_tripdata_2015-01.csv" ]; then
    echo "⚠️ Dataset not found!"
    echo "Please download the NYC taxi dataset and place it in the Dataset/ folder"
    echo "Expected file: Dataset/yellow_tripdata_2015-01.csv"
    echo ""
    echo "You can download the dataset from:"
    echo "https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page"
else
    echo "✅ Dataset found: Dataset/yellow_tripdata_2015-01.csv"
fi

echo ""
echo "🎉 Setup completed successfully!"
echo ""
echo "📋 Next steps:"
echo "1. Ensure your dataset is in Dataset/yellow_tripdata_2015-01.csv"
echo "2. Run the analysis: python main.py"
echo "3. Launch dashboard: streamlit run streamlit_app/app.py"
echo ""
echo "🔧 Additional commands:"
echo "• Quick analysis: python -c \"from main import run_quick_analysis; run_quick_analysis()\""
echo "• Full analysis: python -c \"from main import run_full_analysis; run_full_analysis()\""
echo ""
echo "📖 For more information, see README.md"
