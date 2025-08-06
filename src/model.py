"""
Comprehensive Machine Learning Models for NYC Taxi Trip Data Analysis
Multiple prediction models with evaluation and interpretation
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, accuracy_score, classification_report
import xgboost as xgb
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

from data_loader import TaxiDataLoader
from feature_engineering import TaxiFeatureEngineer
import logging

logger = logging.getLogger(__name__)

class TaxiModelTrainer:
    """Comprehensive model training for multiple prediction tasks"""
    
    def __init__(self, data: pd.DataFrame):
        self.data = data.copy()
        self.models = {}
        self.model_results = {}
        
    def prepare_data_for_modeling(self, target_col, test_size=0.2):
        """Prepare data for modeling"""
        logger.info(f"Preparing data for {target_col} prediction...")
        
        # Get numerical features only
        numerical_cols = self.data.select_dtypes(include=[np.number]).columns.tolist()
        
        # Remove target and datetime columns
        exclude_cols = [target_col, 'tpep_pickup_datetime', 'tpep_dropoff_datetime']
        feature_cols = [col for col in numerical_cols if col not in exclude_cols]
        
        # Prepare features and target
        X = self.data[feature_cols].fillna(0)
        y = self.data[target_col].fillna(0)
        
        # Remove any remaining infinite values
        X = X.replace([np.inf, -np.inf], np.nan).fillna(0)
        y = y.replace([np.inf, -np.inf], np.nan).fillna(0)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42
        )
        
        logger.info(f"Data prepared: Train shape {X_train.shape}, Test shape {X_test.shape}")
        
        return X_train, X_test, y_train, y_test, feature_cols
    
    def train_fare_prediction_models(self):
        """Train models for fare amount prediction"""
        logger.info("Training fare prediction models...")
        
        X_train, X_test, y_train, y_test, feature_cols = self.prepare_data_for_modeling('fare_amount')
        
        models = {
            'Linear Regression': LinearRegression(),
            'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
            'XGBoost': xgb.XGBRegressor(n_estimators=100, random_state=42, n_jobs=-1)
        }
        
        results = {}
        
        for name, model in models.items():
            logger.info(f"Training {name}...")
            
            # Train model
            model.fit(X_train, y_train)
            
            # Predictions
            y_pred_train = model.predict(X_train)
            y_pred_test = model.predict(X_test)
            
            # Evaluation metrics
            train_rmse = np.sqrt(mean_squared_error(y_train, y_pred_train))
            test_rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))
            train_mae = mean_absolute_error(y_train, y_pred_train)
            test_mae = mean_absolute_error(y_test, y_pred_test)
            train_r2 = r2_score(y_train, y_pred_train)
            test_r2 = r2_score(y_test, y_pred_test)
            
            results[name] = {
                'model': model,
                'train_rmse': train_rmse,
                'test_rmse': test_rmse,
                'train_mae': train_mae,
                'test_mae': test_mae,
                'train_r2': train_r2,
                'test_r2': test_r2,
                'predictions': y_pred_test,
                'actual': y_test
            }
            
            logger.info(f"{name} - Test RMSE: {test_rmse:.2f}, Test R²: {test_r2:.3f}")
        
        self.models['fare_prediction'] = models
        self.model_results['fare_prediction'] = results
        
        return results
    
    def train_duration_prediction_models(self):
        """Train models for trip duration prediction"""
        logger.info("Training trip duration prediction models...")
        
        # Filter data to have trip_duration
        duration_data = self.data[self.data['trip_duration'].notna() & (self.data['trip_duration'] > 0)]
        
        if len(duration_data) == 0:
            logger.warning("No valid trip duration data found")
            return {}
        
        # Temporarily set data for duration prediction
        original_data = self.data
        self.data = duration_data
        
        X_train, X_test, y_train, y_test, feature_cols = self.prepare_data_for_modeling('trip_duration')
        
        # Restore original data
        self.data = original_data
        
        models = {
            'Linear Regression': LinearRegression(),
            'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
            'XGBoost': xgb.XGBRegressor(n_estimators=100, random_state=42, n_jobs=-1)
        }
        
        results = {}
        
        for name, model in models.items():
            logger.info(f"Training {name} for duration prediction...")
            
            # Train model
            model.fit(X_train, y_train)
            
            # Predictions
            y_pred_test = model.predict(X_test)
            
            # Evaluation metrics
            test_rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))
            test_mae = mean_absolute_error(y_test, y_pred_test)
            test_r2 = r2_score(y_test, y_pred_test)
            
            results[name] = {
                'model': model,
                'test_rmse': test_rmse,
                'test_mae': test_mae,
                'test_r2': test_r2,
                'predictions': y_pred_test,
                'actual': y_test
            }
            
            logger.info(f"{name} - Test RMSE: {test_rmse:.2f} min, Test R²: {test_r2:.3f}")
        
        self.models['duration_prediction'] = models
        self.model_results['duration_prediction'] = results
        
        return results
    
    def train_payment_type_models(self):
        """Train models for payment type classification"""
        logger.info("Training payment type classification models...")
        
        # Filter valid payment types
        payment_data = self.data[self.data['payment_type'].notna()]
        
        if len(payment_data) == 0:
            logger.warning("No valid payment type data found")
            return {}
        
        # Temporarily set data for payment prediction
        original_data = self.data
        self.data = payment_data
        
        X_train, X_test, y_train, y_test, feature_cols = self.prepare_data_for_modeling('payment_type')
        
        # Restore original data
        self.data = original_data
        
        models = {
            'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
            'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
            'XGBoost': xgb.XGBClassifier(n_estimators=100, random_state=42, n_jobs=-1)
        }
        
        results = {}
        
        for name, model in models.items():
            logger.info(f"Training {name} for payment type classification...")
            
            try:
                # Train model
                model.fit(X_train, y_train)
                
                # Predictions
                y_pred_test = model.predict(X_test)
                
                # Evaluation metrics
                accuracy = accuracy_score(y_test, y_pred_test)
                
                results[name] = {
                    'model': model,
                    'accuracy': accuracy,
                    'predictions': y_pred_test,
                    'actual': y_test,
                    'classification_report': classification_report(y_test, y_pred_test)
                }
                
                logger.info(f"{name} - Test Accuracy: {accuracy:.3f}")
                
            except Exception as e:
                logger.error(f"Error training {name}: {str(e)}")
                continue
        
        self.models['payment_prediction'] = models
        self.model_results['payment_prediction'] = results
        
        return results
    
    def train_distance_prediction_models(self):
        """Train models for trip distance prediction"""
        logger.info("Training trip distance prediction models...")
        
        X_train, X_test, y_train, y_test, feature_cols = self.prepare_data_for_modeling('trip_distance')
        
        models = {
            'Linear Regression': LinearRegression(),
            'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
            'XGBoost': xgb.XGBRegressor(n_estimators=100, random_state=42, n_jobs=-1)
        }
        
        results = {}
        
        for name, model in models.items():
            logger.info(f"Training {name} for distance prediction...")
            
            # Train model
            model.fit(X_train, y_train)
            
            # Predictions
            y_pred_test = model.predict(X_test)
            
            # Evaluation metrics
            test_rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))
            test_mae = mean_absolute_error(y_test, y_pred_test)
            test_r2 = r2_score(y_test, y_pred_test)
            
            results[name] = {
                'model': model,
                'test_rmse': test_rmse,
                'test_mae': test_mae,
                'test_r2': test_r2,
                'predictions': y_pred_test,
                'actual': y_test
            }
            
            logger.info(f"{name} - Test RMSE: {test_rmse:.2f} miles, Test R²: {test_r2:.3f}")
        
        self.models['distance_prediction'] = models
        self.model_results['distance_prediction'] = results
        
        return results
    
    def get_feature_importance(self, model_type='fare_prediction'):
        """Get feature importance for tree-based models"""
        if model_type not in self.models:
            logger.warning(f"Model type {model_type} not found")
            return {}
        
        importance_results = {}
        
        for name, model in self.models[model_type].items():
            if hasattr(model, 'feature_importances_'):
                # Get feature names
                target_col = {'fare_prediction': 'fare_amount', 
                             'duration_prediction': 'trip_duration',
                             'distance_prediction': 'trip_distance'}.get(model_type, 'fare_amount')
                
                _, _, _, _, feature_cols = self.prepare_data_for_modeling(target_col)
                
                importance_df = pd.DataFrame({
                    'feature': feature_cols,
                    'importance': model.feature_importances_
                }).sort_values('importance', ascending=False)
                
                importance_results[name] = importance_df
        
        return importance_results
    
    def plot_model_comparison(self, model_type='fare_prediction'):
        """Plot model comparison"""
        if model_type not in self.model_results:
            logger.warning(f"No results found for {model_type}")
            return
        
        results = self.model_results[model_type]
        
        # Determine metrics based on model type
        if 'payment' in model_type:
            # Classification metrics
            metrics = ['accuracy']
            metric_values = {name: [res['accuracy']] for name, res in results.items()}
        else:
            # Regression metrics
            metrics = ['test_rmse', 'test_mae', 'test_r2']
            metric_values = {name: [res[metric] for metric in metrics] for name, res in results.items()}
        
        # Create comparison plot
        fig, axes = plt.subplots(1, len(metrics), figsize=(15, 5))
        if len(metrics) == 1:
            axes = [axes]
        
        for i, metric in enumerate(metrics):
            model_names = list(metric_values.keys())
            values = [metric_values[name][i] for name in model_names]
            
            axes[i].bar(model_names, values)
            axes[i].set_title(f'{metric.upper()}')
            axes[i].set_ylabel(metric)
            axes[i].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        plt.savefig(f'../models/{model_type}_comparison.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_feature_importance(self, model_type='fare_prediction', top_n=15):
        """Plot feature importance for the best performing model"""
        importance_results = self.get_feature_importance(model_type)
        
        if not importance_results:
            logger.warning("No feature importance results found")
            return
        
        # Get the best model (highest R² for regression, accuracy for classification)
        if model_type == 'payment_prediction':
            best_model = max(self.model_results[model_type].items(), 
                           key=lambda x: x[1]['accuracy'])[0]
        else:
            best_model = max(self.model_results[model_type].items(), 
                           key=lambda x: x[1]['test_r2'])[0]
        
        if best_model not in importance_results:
            logger.warning(f"No importance results for {best_model}")
            return
        
        importance_df = importance_results[best_model].head(top_n)
        
        plt.figure(figsize=(12, 8))
        sns.barplot(data=importance_df, x='importance', y='feature')
        plt.title(f'Top {top_n} Feature Importance - {best_model} ({model_type})')
        plt.xlabel('Importance')
        plt.tight_layout()
        plt.savefig(f'../models/{model_type}_feature_importance.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        return importance_df
    
    def save_models(self, model_dir='../models/'):
        """Save trained models"""
        logger.info("Saving trained models...")
        
        for model_type, models in self.models.items():
            for name, model in models.items():
                filename = f"{model_dir}{model_type}_{name.lower().replace(' ', '_')}.pkl"
                joblib.dump(model, filename)
                logger.info(f"Saved {name} model to {filename}")
    
    def generate_model_report(self):
        """Generate comprehensive model performance report"""
        print("\n" + "="*80)
        print("                   NYC TAXI MODELS PERFORMANCE REPORT")
        print("="*80)
        
        for model_type, results in self.model_results.items():
            print(f"\n🎯 {model_type.upper().replace('_', ' ')}")
            print("-" * 60)
            
            if 'payment' in model_type:
                # Classification results
                for name, res in results.items():
                    print(f"  {name}:")
                    print(f"    • Accuracy: {res['accuracy']:.3f}")
            else:
                # Regression results
                for name, res in results.items():
                    print(f"  {name}:")
                    print(f"    • Test RMSE: {res['test_rmse']:.3f}")
                    print(f"    • Test MAE: {res['test_mae']:.3f}")
                    print(f"    • Test R²: {res['test_r2']:.3f}")
        
        # Best models summary
        print(f"\n🏆 BEST MODELS SUMMARY")
        print("-" * 60)
        
        for model_type, results in self.model_results.items():
            if 'payment' in model_type:
                best_model = max(results.items(), key=lambda x: x[1]['accuracy'])
                print(f"  {model_type}: {best_model[0]} (Accuracy: {best_model[1]['accuracy']:.3f})")
            else:
                best_model = max(results.items(), key=lambda x: x[1]['test_r2'])
                print(f"  {model_type}: {best_model[0]} (R²: {best_model[1]['test_r2']:.3f})")
    
    def train_all_models(self):
        """Train all prediction models"""
        logger.info("Starting comprehensive model training...")
        
        # Train all models
        fare_results = self.train_fare_prediction_models()
        duration_results = self.train_duration_prediction_models()
        payment_results = self.train_payment_type_models()
        distance_results = self.train_distance_prediction_models()
        
        # Generate visualizations
        for model_type in self.model_results.keys():
            try:
                self.plot_model_comparison(model_type)
                self.plot_feature_importance(model_type)
            except Exception as e:
                logger.error(f"Error creating plots for {model_type}: {str(e)}")
        
        # Save models
        self.save_models()
        
        # Generate report
        self.generate_model_report()
        
        logger.info("All models trained successfully!")
        
        return {
            'fare_results': fare_results,
            'duration_results': duration_results,
            'payment_results': payment_results,
            'distance_results': distance_results,
            'models': self.models,
            'results': self.model_results
        }

def main():
    """Main function to train all models"""
    # Load and prepare data
    file_path = "../Dataset/yellow_tripdata_2015-01.csv"
    loader = TaxiDataLoader(file_path)
    sample_data = loader.load_sample(100000)  # Use 100k for training
    
    # Feature engineering
    feature_engineer = TaxiFeatureEngineer(sample_data)
    feature_results = feature_engineer.engineer_all_features()
    processed_data = feature_results['processed_data']
    
    # Model training
    model_trainer = TaxiModelTrainer(processed_data)
    training_results = model_trainer.train_all_models()
    
    return training_results

if __name__ == "__main__":
    results = main()
