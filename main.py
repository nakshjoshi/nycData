"""
Main execution script for NYC Taxi Trip Data Analysis
Runs the complete data science pipeline
"""

import sys
import os
import logging
from datetime import datetime

# Add src directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.data_loader import TaxiDataLoader
from src.eda import TaxiEDA
from src.feature_engineering import TaxiFeatureEngineer
from src.model import TaxiModelTrainer

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('nyc_taxi_analysis.log'),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger(__name__)

def run_complete_pipeline(sample_size=100000, run_eda=True, run_modeling=True):
    """
    Run the complete NYC Taxi data analysis pipeline
    
    Args:
        sample_size (int): Number of rows to process for analysis
        run_eda (bool): Whether to run exploratory data analysis
        run_modeling (bool): Whether to run model training
    """
    
    print("="*80)
    print("🚕 NYC TAXI TRIP DATA ANALYSIS - COMPLETE PIPELINE")
    print("="*80)
    print(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Sample size: {sample_size:,} rows")
    print(f"Run EDA: {run_eda}")
    print(f"Run Modeling: {run_modeling}")
    print("="*80)
    
    # 1. Data Loading
    logger.info("Step 1: Loading taxi data...")
    try:
        file_path = "Dataset/yellow_tripdata_2015-01.csv"
        loader = TaxiDataLoader(file_path)
        
        # Get dataset info
        dataset_info = loader.get_data_info()
        print(f"\n📊 Dataset Information:")
        print(f"   • Columns: {len(dataset_info['columns'])}")
        print(f"   • Sample memory usage: {dataset_info['memory_usage']:.2f} MB")
        
        # Load sample data
        sample_data = loader.load_sample(sample_size)
        logger.info(f"Loaded sample data: {sample_data.shape}")
        
    except Exception as e:
        logger.error(f"Error loading data: {str(e)}")
        return None
    
    # 2. Exploratory Data Analysis
    if run_eda:
        logger.info("Step 2: Running Exploratory Data Analysis...")
        try:
            eda = TaxiEDA(sample_data)
            eda_results = eda.run_complete_eda()
            
            print(f"\n📈 EDA Results:")
            insights = eda_results['insights']
            print(f"   • Total trips analyzed: {insights['total_trips']:,}")
            print(f"   • Total revenue: {insights['total_revenue']:,.2f}")
            print(f"   • Average fare: ${insights['avg_fare']:.2f}")
            print(f"   • Peak hour: {insights['peak_hour']}:00")
            
        except Exception as e:
            logger.error(f"Error in EDA: {str(e)}")
            eda_results = None
    else:
        eda_results = None
    
    # 3. Feature Engineering
    logger.info("Step 3: Running Feature Engineering...")
    try:
        feature_engineer = TaxiFeatureEngineer(sample_data)
        feature_results = feature_engineer.engineer_all_features()
        
        print(f"\n🔧 Feature Engineering Results:")
        print(f"   • Initial shape: {feature_results['initial_shape']}")
        print(f"   • Final shape: {feature_results['final_shape']}")
        print(f"   • Selected features: {len(feature_results['selected_features'])}")
        
        processed_data = feature_results['processed_data']
        
    except Exception as e:
        logger.error(f"Error in feature engineering: {str(e)}")
        return None
    
    # 4. Model Training
    if run_modeling:
        logger.info("Step 4: Training Machine Learning Models...")
        try:
            model_trainer = TaxiModelTrainer(processed_data)
            training_results = model_trainer.train_all_models()
            
            print(f"\n🤖 Model Training Results:")
            for model_type, results in training_results.items():
                if results and 'Random Forest' in results:
                    if 'test_r2' in results['Random Forest']:
                        print(f"   • {model_type}: R² = {results['Random Forest']['test_r2']:.3f}")
                    elif 'accuracy' in results['Random Forest']:
                        print(f"   • {model_type}: Accuracy = {results['Random Forest']['accuracy']:.3f}")
            
        except Exception as e:
            logger.error(f"Error in model training: {str(e)}")
            training_results = None
    else:
        training_results = None
    
    # 5. Summary
    print(f"\n🎉 PIPELINE COMPLETED SUCCESSFULLY!")
    print(f"Completed at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("\n📁 Generated Files:")
    print("   • Trained models saved in: models/")
    print("   • Visualizations saved in: models/")
    print("   • Log file: nyc_taxi_analysis.log")
    print("\n🚀 Next Steps:")
    print("   • Run Streamlit dashboard: streamlit run streamlit_app/app.py")
    print("   • Explore model performance visualizations")
    print("   • Use trained models for predictions")
    
    return {
        'dataset_info': dataset_info,
        'eda_results': eda_results,
        'feature_results': feature_results,
        'training_results': training_results,
        'processed_data': processed_data
    }

def run_quick_analysis(sample_size=25000):
    """Quick analysis for development and testing"""
    print("🚀 Running Quick Analysis...")
    return run_complete_pipeline(sample_size=sample_size, run_eda=True, run_modeling=False)

def run_full_analysis(sample_size=100000):
    """Full analysis with all components"""
    print("🔥 Running Full Analysis...")
    return run_complete_pipeline(sample_size=sample_size, run_eda=True, run_modeling=True)

def main():
    """Main function with user options"""
    print("\n🚕 NYC Taxi Trip Data Analysis")
    print("Choose analysis type:")
    print("1. Quick Analysis (25k rows, EDA only)")
    print("2. Full Analysis (100k rows, EDA + Modeling)")
    print("3. Custom Analysis")
    
    try:
        choice = input("\nEnter your choice (1-3): ").strip()
        
        if choice == '1':
            results = run_quick_analysis()
        elif choice == '2':
            results = run_full_analysis()
        elif choice == '3':
            sample_size = int(input("Enter sample size: "))
            run_eda = input("Run EDA? (y/n): ").lower() == 'y'
            run_modeling = input("Run modeling? (y/n): ").lower() == 'y'
            results = run_complete_pipeline(sample_size, run_eda, run_modeling)
        else:
            print("Invalid choice. Running quick analysis...")
            results = run_quick_analysis()
        
        return results
        
    except KeyboardInterrupt:
        print("\n\nAnalysis interrupted by user.")
        return None
    except Exception as e:
        logger.error(f"Error in main execution: {str(e)}")
        return None

if __name__ == "__main__":
    results = main()
