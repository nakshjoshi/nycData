"""
Utility functions for NYC Taxi Trip Data Analysis
"""

import numpy as np
import pandas as pd
from haversine import haversine, Unit
from typing import Tuple, List
import logging

logger = logging.getLogger(__name__)

def haversine_distance(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Calculate distance between two points using Haversine formula"""
    try:
        point1 = (lat1, lon1)
        point2 = (lat2, lon2)
        return haversine(point1, point2, unit=Unit.MILES)
    except:
        return np.nan

def calculate_trip_duration(pickup_time: pd.Series, dropoff_time: pd.Series) -> pd.Series:
    """Calculate trip duration in minutes"""
    duration = (dropoff_time - pickup_time).dt.total_seconds() / 60
    # Filter out unrealistic durations (negative or > 3 hours)
    duration = duration.where((duration > 0) & (duration <= 180))
    return duration

def extract_time_features(datetime_series: pd.Series) -> pd.DataFrame:
    """Extract time-based features from datetime column"""
    features = pd.DataFrame()
    
    features['hour'] = datetime_series.dt.hour
    features['day'] = datetime_series.dt.day
    features['month'] = datetime_series.dt.month
    features['day_of_week'] = datetime_series.dt.dayofweek
    features['is_weekend'] = (datetime_series.dt.dayofweek >= 5).astype(int)
    
    # Rush hour definition (7-9 AM and 5-7 PM on weekdays)
    rush_hour_morning = (features['hour'].between(7, 9)) & (features['day_of_week'] < 5)
    rush_hour_evening = (features['hour'].between(17, 19)) & (features['day_of_week'] < 5)
    features['is_rush_hour'] = (rush_hour_morning | rush_hour_evening).astype(int)
    
    return features

def detect_outliers(series: pd.Series, method: str = 'iqr', factor: float = 1.5) -> pd.Series:
    """Detect outliers using IQR or Z-score method"""
    if method == 'iqr':
        Q1 = series.quantile(0.25)
        Q3 = series.quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - factor * IQR
        upper_bound = Q3 + factor * IQR
        return (series < lower_bound) | (series > upper_bound)
    
    elif method == 'zscore':
        z_scores = np.abs((series - series.mean()) / series.std())
        return z_scores > factor
    
    else:
        raise ValueError("Method must be 'iqr' or 'zscore'")

def create_location_clusters(df: pd.DataFrame, n_clusters: int = 20) -> pd.DataFrame:
    """Create location clusters using KMeans"""
    from sklearn.cluster import KMeans
    
    # Combine pickup and dropoff coordinates
    pickup_coords = df[['pickup_latitude', 'pickup_longitude']].dropna()
    dropoff_coords = df[['dropoff_latitude', 'dropoff_longitude']].dropna()
    
    if len(pickup_coords) > 0:
        kmeans_pickup = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        df['pickup_cluster'] = np.nan
        df.loc[pickup_coords.index, 'pickup_cluster'] = kmeans_pickup.fit_predict(pickup_coords)
    
    if len(dropoff_coords) > 0:
        kmeans_dropoff = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        df['dropoff_cluster'] = np.nan
        df.loc[dropoff_coords.index, 'dropoff_cluster'] = kmeans_dropoff.fit_predict(dropoff_coords)
    
    return df

def get_memory_usage(df: pd.DataFrame) -> str:
    """Get memory usage of DataFrame in human-readable format"""
    memory_mb = df.memory_usage(deep=True).sum() / 1024**2
    return f"{memory_mb:.2f} MB"

def reduce_memory_usage(df: pd.DataFrame) -> pd.DataFrame:
    """Reduce memory usage by optimizing data types"""
    start_mem = df.memory_usage(deep=True).sum() / 1024**2
    
    for col in df.columns:
        col_type = df[col].dtype
        
        if col_type != object:
            c_min = df[col].min()
            c_max = df[col].max()
            
            if str(col_type)[:3] == 'int':
                if c_min > np.iinfo(np.int8).min and c_max < np.iinfo(np.int8).max:
                    df[col] = df[col].astype(np.int8)
                elif c_min > np.iinfo(np.int16).min and c_max < np.iinfo(np.int16).max:
                    df[col] = df[col].astype(np.int16)
                elif c_min > np.iinfo(np.int32).min and c_max < np.iinfo(np.int32).max:
                    df[col] = df[col].astype(np.int32)
            
            elif str(col_type)[:5] == 'float':
                if c_min > np.finfo(np.float32).min and c_max < np.finfo(np.float32).max:
                    df[col] = df[col].astype(np.float32)
    
    end_mem = df.memory_usage(deep=True).sum() / 1024**2
    logger.info(f'Memory usage decreased from {start_mem:.2f} MB to {end_mem:.2f} MB '
               f'({100 * (start_mem - end_mem) / start_mem:.1f}% reduction)')
    
    return df

def get_nyc_borough_bounds() -> dict:
    """Get approximate bounding boxes for NYC boroughs"""
    return {
        'manhattan': {
            'lat_min': 40.700, 'lat_max': 40.800,
            'lon_min': -74.020, 'lon_max': -73.930
        },
        'brooklyn': {
            'lat_min': 40.570, 'lat_max': 40.740,
            'lon_min': -74.040, 'lon_max': -73.830
        },
        'queens': {
            'lat_min': 40.540, 'lat_max': 40.800,
            'lon_min': -73.960, 'lon_max': -73.700
        },
        'bronx': {
            'lat_min': 40.790, 'lat_max': 40.880,
            'lon_min': -73.930, 'lon_max': -73.750
        },
        'staten_island': {
            'lat_min': 40.470, 'lat_max': 40.650,
            'lon_min': -74.260, 'lon_max': -74.050
        }
    }

def assign_borough(lat: float, lon: float) -> str:
    """Assign borough based on coordinates (rough approximation)"""
    bounds = get_nyc_borough_bounds()
    
    for borough, bbox in bounds.items():
        if (bbox['lat_min'] <= lat <= bbox['lat_max'] and 
            bbox['lon_min'] <= lon <= bbox['lon_max']):
            return borough
    
    return 'unknown'

def calculate_speed(distance: float, duration: float) -> float:
    """Calculate average speed in mph"""
    if duration > 0:
        return distance / (duration / 60)  # Convert minutes to hours
    return np.nan

def create_distance_bins(distances: pd.Series, n_bins: int = 5) -> pd.Series:
    """Create distance bins for categorical analysis"""
    return pd.cut(distances, bins=n_bins, labels=[f'Bin_{i+1}' for i in range(n_bins)])

def validate_coordinates(lat: float, lon: float, bounds: dict = None) -> bool:
    """Validate if coordinates are within expected bounds"""
    if bounds is None:
        # Default NYC bounds
        bounds = {'lat_min': 40.4, 'lat_max': 41.0, 'lon_min': -74.3, 'lon_max': -73.7}
    
    return (bounds['lat_min'] <= lat <= bounds['lat_max'] and 
            bounds['lon_min'] <= lon <= bounds['lon_max'])

def format_currency(amount: float) -> str:
    """Format currency for display"""
    return f"${amount:.2f}"

def format_distance(distance: float) -> str:
    """Format distance for display"""
    return f"{distance:.2f} miles"

def format_duration(minutes: float) -> str:
    """Format duration for display"""
    if minutes < 60:
        return f"{minutes:.0f} min"
    else:
        hours = minutes / 60
        return f"{hours:.1f} hr"
