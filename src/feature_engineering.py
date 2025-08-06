"""
Feature Engineering module for NYC Taxi Trip Data Analysis
Comprehensive feature creation, selection, and extraction
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
from sklearn.feature_selection import SelectKBest, f_regression, mutual_info_regression
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.cluster import KMeans
import logging

from utils import (extract_time_features, haversine_distance, calculate_trip_duration,
                  create_location_clusters, detect_outliers, assign_borough)

logger = logging.getLogger(__name__)

class TaxiFeatureEngineer:
    """Comprehensive feature engineering for taxi data"""
    
    def __init__(self, data: pd.DataFrame):
        self.data = data.copy()
        self.scalers = {}
        self.encoders = {}
        self.feature_selector = None
        
    def create_basic_features(self):
        """Create basic derived features"""
        logger.info("Creating basic features...")
        
        # Trip duration
        self.data['trip_duration'] = calculate_trip_duration(
            self.data['tpep_pickup_datetime'], 
            self.data['tpep_dropoff_datetime']
        )
        
        # Haversine distance
        self.data['haversine_distance'] = self.data.apply(
            lambda row: haversine_distance(
                row['pickup_latitude'], row['pickup_longitude'],
                row['dropoff_latitude'], row['dropoff_longitude']
            ), axis=1
        )
        
        # Speed calculation
        self.data['avg_speed'] = np.where(
            self.data['trip_duration'] > 0,
            self.data['haversine_distance'] / (self.data['trip_duration'] / 60),
            np.nan
        )
        
        # Distance difference (reported vs calculated)
        self.data['distance_diff'] = abs(self.data['trip_distance'] - self.data['haversine_distance'])
        
        # Fare per mile
        self.data['fare_per_mile'] = np.where(
            self.data['trip_distance'] > 0,
            self.data['fare_amount'] / self.data['trip_distance'],
            np.nan
        )
        
        # Tip percentage
        self.data['tip_percentage'] = np.where(
            self.data['fare_amount'] > 0,
            self.data['tip_amount'] / self.data['fare_amount'] * 100,
            0
        )
        
        logger.info(f"Basic features created. Shape: {self.data.shape}")
    
    def create_temporal_features(self):
        """Create comprehensive time-based features"""
        logger.info("Creating temporal features...")
        
        # Extract basic time features
        time_features = extract_time_features(self.data['tpep_pickup_datetime'])
        self.data = pd.concat([self.data, time_features], axis=1)
        
        # Additional temporal features
        self.data['hour_sin'] = np.sin(2 * np.pi * self.data['hour'] / 24)
        self.data['hour_cos'] = np.cos(2 * np.pi * self.data['hour'] / 24)
        self.data['day_sin'] = np.sin(2 * np.pi * self.data['day'] / 31)
        self.data['day_cos'] = np.cos(2 * np.pi * self.data['day'] / 31)
        self.data['month_sin'] = np.sin(2 * np.pi * self.data['month'] / 12)
        self.data['month_cos'] = np.cos(2 * np.pi * self.data['month'] / 12)
        
        # Time of day categories
        self.data['time_of_day'] = pd.cut(
            self.data['hour'],
            bins=[0, 6, 12, 18, 24],
            labels=['Night', 'Morning', 'Afternoon', 'Evening'],
            include_lowest=True
        )
        
        # Season (approximate)
        self.data['season'] = pd.cut(
            self.data['month'],
            bins=[0, 3, 6, 9, 12],
            labels=['Winter', 'Spring', 'Summer', 'Fall'],
            include_lowest=True
        )
        
        logger.info("Temporal features created")
    
    def create_geospatial_features(self):
        """Create geospatial features"""
        logger.info("Creating geospatial features...")
        
        # Distance from city center (Times Square: 40.7589, -73.9851)
        times_square_lat, times_square_lon = 40.7589, -73.9851
        
        self.data['pickup_distance_from_center'] = self.data.apply(
            lambda row: haversine_distance(
                row['pickup_latitude'], row['pickup_longitude'],
                times_square_lat, times_square_lon
            ), axis=1
        )
        
        self.data['dropoff_distance_from_center'] = self.data.apply(
            lambda row: haversine_distance(
                row['dropoff_latitude'], row['dropoff_longitude'],
                times_square_lat, times_square_lon
            ), axis=1
        )
        
        # Direction features
        self.data['lat_diff'] = self.data['dropoff_latitude'] - self.data['pickup_latitude']
        self.data['lon_diff'] = self.data['dropoff_longitude'] - self.data['pickup_longitude']
        
        # Bearing (direction of travel)
        self.data['bearing'] = np.arctan2(self.data['lon_diff'], self.data['lat_diff']) * 180 / np.pi
        
        # Location clusters
        self.data = create_location_clusters(self.data, n_clusters=20)
        
        # Borough assignment (approximate)
        self.data['pickup_borough'] = self.data.apply(
            lambda row: assign_borough(row['pickup_latitude'], row['pickup_longitude']), axis=1
        )
        self.data['dropoff_borough'] = self.data.apply(
            lambda row: assign_borough(row['dropoff_latitude'], row['dropoff_longitude']), axis=1
        )
        
        # Same borough indicator
        self.data['same_borough'] = (self.data['pickup_borough'] == self.data['dropoff_borough']).astype(int)
        
        logger.info("Geospatial features created")
    
    def create_interaction_features(self):
        """Create interaction features between existing variables"""
        logger.info("Creating interaction features...")
        
        # Distance-time interactions
        self.data['distance_hour'] = self.data['trip_distance'] * self.data['hour']
        self.data['duration_hour'] = self.data['trip_duration'] * self.data['hour']
        
        # Passenger-distance interactions
        self.data['passenger_distance'] = self.data['passenger_count'] * self.data['trip_distance']
        self.data['passenger_duration'] = self.data['passenger_count'] * self.data['trip_duration']
        
        # Weekend-rush hour combinations
        self.data['weekend_rush'] = self.data['is_weekend'] * self.data['is_rush_hour']
        
        # Rate code interactions
        self.data['rate_distance'] = self.data['RateCodeID'] * self.data['trip_distance']
        
        logger.info("Interaction features created")
    
    def encode_categorical_features(self):
        """Encode categorical variables"""
        logger.info("Encoding categorical features...")
        
        # Label encoding for ordinal features
        ordinal_features = ['time_of_day', 'season']
        for feature in ordinal_features:
            if feature in self.data.columns:
                le = LabelEncoder()
                self.data[f'{feature}_encoded'] = le.fit_transform(self.data[feature].astype(str))
                self.encoders[feature] = le
        
        # One-hot encoding for nominal features
        nominal_features = ['pickup_borough', 'dropoff_borough', 'VendorID', 'RateCodeID', 'payment_type']
        for feature in nominal_features:
            if feature in self.data.columns and self.data[feature].nunique() < 10:
                dummies = pd.get_dummies(self.data[feature], prefix=feature, drop_first=True)
                self.data = pd.concat([self.data, dummies], axis=1)
        
        logger.info("Categorical encoding completed")
    
    def handle_outliers(self, method='iqr', factor=1.5):
        """Detect and handle outliers"""
        logger.info(f"Handling outliers using {method} method...")
        
        numerical_features = ['fare_amount', 'trip_distance', 'trip_duration', 'avg_speed', 'tip_amount']
        outlier_counts = {}
        
        for feature in numerical_features:
            if feature in self.data.columns:
                outliers = detect_outliers(self.data[feature], method=method, factor=factor)
                outlier_counts[feature] = outliers.sum()
                
                # Option 1: Remove outliers
                # self.data = self.data[~outliers]
                
                # Option 2: Cap outliers
                if method == 'iqr':
                    Q1 = self.data[feature].quantile(0.25)
                    Q3 = self.data[feature].quantile(0.75)
                    IQR = Q3 - Q1
                    lower_bound = Q1 - factor * IQR
                    upper_bound = Q3 + factor * IQR
                    
                    self.data[feature] = np.clip(self.data[feature], lower_bound, upper_bound)
        
        logger.info(f"Outliers handled. Counts: {outlier_counts}")
        return outlier_counts
    
    def select_features(self, target_col, method='mutual_info', k=20):
        """Perform feature selection"""
        logger.info(f"Selecting top {k} features using {method}...")
        
        # Get numerical features only
        numerical_cols = self.data.select_dtypes(include=[np.number]).columns.tolist()
        
        # Remove target and datetime columns
        exclude_cols = [target_col, 'tpep_pickup_datetime', 'tpep_dropoff_datetime']
        feature_cols = [col for col in numerical_cols if col not in exclude_cols]
        
        # Prepare data
        X = self.data[feature_cols].fillna(0)
        y = self.data[target_col].fillna(0)
        
        # Select features based on method
        if method == 'mutual_info':
            selector = SelectKBest(score_func=mutual_info_regression, k=k)
        else:  # f_regression
            selector = SelectKBest(score_func=f_regression, k=k)
        
        X_selected = selector.fit_transform(X, y)
        selected_features = [feature_cols[i] for i in selector.get_support(indices=True)]
        
        self.feature_selector = selector
        
        logger.info(f"Selected features: {selected_features}")
        return selected_features, selector.scores_
    
    def extract_features_pca(self, n_components=10):
        """Extract features using PCA"""
        logger.info(f"Extracting {n_components} PCA components...")
        
        # Get numerical features
        numerical_cols = self.data.select_dtypes(include=[np.number]).columns.tolist()
        exclude_cols = ['tpep_pickup_datetime', 'tpep_dropoff_datetime']
        feature_cols = [col for col in numerical_cols if col not in exclude_cols]
        
        # Prepare data
        X = self.data[feature_cols].fillna(0)
        
        # Standardize features
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # Apply PCA
        pca = PCA(n_components=n_components)
        X_pca = pca.fit_transform(X_scaled)
        
        # Add PCA components to data
        pca_cols = [f'pca_component_{i+1}' for i in range(n_components)]
        pca_df = pd.DataFrame(X_pca, columns=pca_cols, index=self.data.index)
        self.data = pd.concat([self.data, pca_df], axis=1)
        
        self.scalers['pca_scaler'] = scaler
        self.encoders['pca'] = pca
        
        logger.info(f"PCA completed. Explained variance ratio: {pca.explained_variance_ratio_}")
        return pca.explained_variance_ratio_
    
    def create_aggregated_features(self):
        """Create aggregated features based on groupings"""
        logger.info("Creating aggregated features...")
        
        # Average fare by hour
        hourly_avg_fare = self.data.groupby('hour')['fare_amount'].mean()
        self.data['hourly_avg_fare'] = self.data['hour'].map(hourly_avg_fare)
        
        # Average fare by pickup location cluster
        if 'pickup_cluster' in self.data.columns:
            cluster_avg_fare = self.data.groupby('pickup_cluster')['fare_amount'].mean()
            self.data['cluster_avg_fare'] = self.data['pickup_cluster'].map(cluster_avg_fare)
        
        # Trip count by vendor
        vendor_trip_count = self.data.groupby('VendorID').size()
        self.data['vendor_trip_count'] = self.data['VendorID'].map(vendor_trip_count)
        
        logger.info("Aggregated features created")
    
    def scale_features(self, features_to_scale=None):
        """Scale numerical features"""
        logger.info("Scaling features...")
        
        if features_to_scale is None:
            features_to_scale = self.data.select_dtypes(include=[np.number]).columns.tolist()
            exclude_cols = ['tpep_pickup_datetime', 'tpep_dropoff_datetime']
            features_to_scale = [col for col in features_to_scale if col not in exclude_cols]
        
        scaler = StandardScaler()
        self.data[features_to_scale] = scaler.fit_transform(self.data[features_to_scale].fillna(0))
        self.scalers['standard_scaler'] = scaler
        
        logger.info(f"Scaled {len(features_to_scale)} features")
    
    def get_feature_importance_correlation(self, target_col):
        """Calculate feature importance based on correlation with target"""
        numerical_cols = self.data.select_dtypes(include=[np.number]).columns.tolist()
        exclude_cols = [target_col, 'tpep_pickup_datetime', 'tpep_dropoff_datetime']
        feature_cols = [col for col in numerical_cols if col not in exclude_cols]
        
        correlations = {}
        for col in feature_cols:
            corr = self.data[col].corr(self.data[target_col])
            correlations[col] = abs(corr) if not np.isnan(corr) else 0
        
        # Sort by importance
        sorted_correlations = sorted(correlations.items(), key=lambda x: x[1], reverse=True)
        
        return sorted_correlations
    
    def engineer_all_features(self, target_col='fare_amount'):
        """Run complete feature engineering pipeline"""
        logger.info("Starting complete feature engineering pipeline...")
        
        initial_shape = self.data.shape
        
        # Create features
        self.create_basic_features()
        self.create_temporal_features()
        self.create_geospatial_features()
        self.create_interaction_features()
        self.create_aggregated_features()
        
        # Encode categorical variables
        self.encode_categorical_features()
        
        # Handle outliers
        outlier_info = self.handle_outliers()
        
        # Feature selection and extraction
        selected_features, feature_scores = self.select_features(target_col, k=25)
        pca_variance = self.extract_features_pca(n_components=10)
        
        # Get feature importance
        feature_importance = self.get_feature_importance_correlation(target_col)
        
        final_shape = self.data.shape
        
        logger.info(f"Feature engineering completed!")
        logger.info(f"Shape changed from {initial_shape} to {final_shape}")
        
        return {
            'initial_shape': initial_shape,
            'final_shape': final_shape,
            'selected_features': selected_features,
            'feature_scores': feature_scores,
            'pca_variance': pca_variance,
            'feature_importance': feature_importance[:20],  # Top 20
            'outlier_info': outlier_info,
            'processed_data': self.data
        }

def main():
    """Main function to test feature engineering"""
    # This would be called from the main pipeline
    from data_loader import TaxiDataLoader
    
    file_path = "../Dataset/yellow_tripdata_2015-01.csv"
    loader = TaxiDataLoader(file_path)
    sample_data = loader.load_sample(50000)
    
    # Run feature engineering
    feature_engineer = TaxiFeatureEngineer(sample_data)
    results = feature_engineer.engineer_all_features()
    
    print("Feature Engineering Results:")
    print(f"Selected Features: {results['selected_features']}")
    print(f"Top Feature Correlations: {results['feature_importance'][:10]}")
    
    return results

if __name__ == "__main__":
    results = main()
