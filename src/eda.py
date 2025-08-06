"""
Exploratory Data Analysis module for NYC Taxi Trip Data
Comprehensive EDA with visualizations and statistical analysis
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings('ignore')

from data_loader import TaxiDataLoader
from utils import extract_time_features, haversine_distance, calculate_trip_duration
import logging

logger = logging.getLogger(__name__)

class TaxiEDA:
    """Comprehensive EDA for NYC Taxi Data"""
    
    def __init__(self, data: pd.DataFrame):
        self.data = data.copy()
        self.prepare_data()
        
    def prepare_data(self):
        """Prepare data with additional features for analysis"""
        logger.info("Preparing data for EDA...")
        
        # Calculate trip duration
        self.data['trip_duration'] = calculate_trip_duration(
            self.data['tpep_pickup_datetime'], 
            self.data['tpep_dropoff_datetime']
        )
        
        # Calculate Haversine distance
        self.data['haversine_distance'] = self.data.apply(
            lambda row: haversine_distance(
                row['pickup_latitude'], row['pickup_longitude'],
                row['dropoff_latitude'], row['dropoff_longitude']
            ), axis=1
        )
        
        # Extract time features
        time_features = extract_time_features(self.data['tpep_pickup_datetime'])
        self.data = pd.concat([self.data, time_features], axis=1)
        
        # Calculate speed
        self.data['avg_speed'] = np.where(
            self.data['trip_duration'] > 0,
            self.data['haversine_distance'] / (self.data['trip_duration'] / 60),
            np.nan
        )
        
        logger.info(f"Data prepared: {self.data.shape}")
    
    def basic_statistics(self):
        """Generate basic statistical summary"""
        print("=== BASIC STATISTICS ===")
        print(f"Dataset Shape: {self.data.shape}")
        print(f"Date Range: {self.data['tpep_pickup_datetime'].min()} to {self.data['tpep_pickup_datetime'].max()}")
        print(f"Memory Usage: {self.data.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
        
        # Numerical summary
        numerical_cols = ['fare_amount', 'trip_distance', 'trip_duration', 
                         'passenger_count', 'tip_amount', 'total_amount']
        print("\n=== NUMERICAL FEATURES SUMMARY ===")
        print(self.data[numerical_cols].describe())
        
        # Categorical summary
        categorical_cols = ['VendorID', 'RateCodeID', 'payment_type']
        print("\n=== CATEGORICAL FEATURES SUMMARY ===")
        for col in categorical_cols:
            if col in self.data.columns:
                print(f"\n{col} distribution:")
                print(self.data[col].value_counts())
    
    def plot_fare_analysis(self):
        """Comprehensive fare amount analysis"""
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=['Fare Distribution', 'Fare vs Distance', 
                          'Fare vs Duration', 'Fare by Hour'],
            specs=[[{"secondary_y": False}, {"secondary_y": False}],
                   [{"secondary_y": False}, {"secondary_y": False}]]
        )
        
        # Fare distribution
        fig.add_trace(
            go.Histogram(x=self.data['fare_amount'], nbinsx=50, name='Fare Distribution'),
            row=1, col=1
        )
        
        # Fare vs Distance
        sample_data = self.data.sample(n=min(10000, len(self.data)))
        fig.add_trace(
            go.Scatter(x=sample_data['trip_distance'], y=sample_data['fare_amount'],
                      mode='markers', opacity=0.6, name='Fare vs Distance'),
            row=1, col=2
        )
        
        # Fare vs Duration
        fig.add_trace(
            go.Scatter(x=sample_data['trip_duration'], y=sample_data['fare_amount'],
                      mode='markers', opacity=0.6, name='Fare vs Duration'),
            row=2, col=1
        )
        
        # Fare by Hour
        hourly_fare = self.data.groupby('hour')['fare_amount'].mean().reset_index()
        fig.add_trace(
            go.Scatter(x=hourly_fare['hour'], y=hourly_fare['fare_amount'],
                      mode='lines+markers', name='Avg Fare by Hour'),
            row=2, col=2
        )
        
        fig.update_layout(height=800, title_text="Comprehensive Fare Analysis")
        fig.show()
    
    def plot_temporal_analysis(self):
        """Analyze temporal patterns in taxi trips"""
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=['Trips by Hour', 'Trips by Day of Week',
                          'Trips by Month', 'Weekend vs Weekday'],
        )
        
        # Trips by hour
        hourly_trips = self.data['hour'].value_counts().sort_index()
        fig.add_trace(
            go.Bar(x=hourly_trips.index, y=hourly_trips.values, name='Trips by Hour'),
            row=1, col=1
        )
        
        # Trips by day of week
        day_names = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
        daily_trips = self.data['day_of_week'].value_counts().sort_index()
        fig.add_trace(
            go.Bar(x=[day_names[i] for i in daily_trips.index], y=daily_trips.values, 
                  name='Trips by Day'),
            row=1, col=2
        )
        
        # Trips by month
        monthly_trips = self.data['month'].value_counts().sort_index()
        fig.add_trace(
            go.Bar(x=monthly_trips.index, y=monthly_trips.values, name='Trips by Month'),
            row=2, col=1
        )
        
        # Weekend vs Weekday
        weekend_trips = self.data['is_weekend'].value_counts()
        fig.add_trace(
            go.Bar(x=['Weekday', 'Weekend'], y=[weekend_trips[0], weekend_trips[1]], 
                  name='Weekend vs Weekday'),
            row=2, col=2
        )
        
        fig.update_layout(height=800, title_text="Temporal Patterns Analysis")
        fig.show()
    
    def plot_geospatial_analysis(self):
        """Geospatial analysis of pickup and dropoff locations"""
        # Sample data for performance
        sample_size = min(50000, len(self.data))
        sample_data = self.data.sample(n=sample_size)
        
        fig = make_subplots(
            rows=1, cols=2,
            subplot_titles=['Pickup Locations', 'Dropoff Locations'],
            specs=[[{"type": "scatter"}, {"type": "scatter"}]]
        )
        
        # Pickup locations
        fig.add_trace(
            go.Scattergl(
                x=sample_data['pickup_longitude'],
                y=sample_data['pickup_latitude'],
                mode='markers',
                marker=dict(size=2, opacity=0.6, color='blue'),
                name='Pickup Locations'
            ),
            row=1, col=1
        )
        
        # Dropoff locations
        fig.add_trace(
            go.Scattergl(
                x=sample_data['dropoff_longitude'],
                y=sample_data['dropoff_latitude'],
                mode='markers',
                marker=dict(size=2, opacity=0.6, color='red'),
                name='Dropoff Locations'
            ),
            row=1, col=2
        )
        
        fig.update_layout(
            height=600,
            title_text=f"Geospatial Distribution (Sample of {sample_size:,} trips)"
        )
        fig.show()
    
    def plot_correlation_matrix(self):
        """Generate correlation matrix for numerical features"""
        numerical_cols = ['fare_amount', 'trip_distance', 'trip_duration', 
                         'passenger_count', 'tip_amount', 'total_amount',
                         'haversine_distance', 'avg_speed', 'hour', 'day_of_week']
        
        # Filter columns that exist in the data
        available_cols = [col for col in numerical_cols if col in self.data.columns]
        correlation_data = self.data[available_cols].corr()
        
        fig = px.imshow(
            correlation_data,
            text_auto=True,
            aspect="auto",
            title="Correlation Matrix of Numerical Features",
            color_continuous_scale='RdBu_r'
        )
        fig.show()
        
        return correlation_data
    
    def plot_passenger_analysis(self):
        """Analysis of passenger count patterns"""
        fig = make_subplots(
            rows=1, cols=3,
            subplot_titles=['Passenger Distribution', 'Fare by Passenger Count', 'Trip Distance by Passengers']
        )
        
        # Passenger count distribution
        passenger_dist = self.data['passenger_count'].value_counts().sort_index()
        fig.add_trace(
            go.Bar(x=passenger_dist.index, y=passenger_dist.values, name='Passenger Distribution'),
            row=1, col=1
        )
        
        # Average fare by passenger count
        fare_by_passengers = self.data.groupby('passenger_count')['fare_amount'].mean()
        fig.add_trace(
            go.Bar(x=fare_by_passengers.index, y=fare_by_passengers.values, name='Avg Fare'),
            row=1, col=2
        )
        
        # Trip distance by passenger count
        distance_by_passengers = self.data.groupby('passenger_count')['trip_distance'].mean()
        fig.add_trace(
            go.Bar(x=distance_by_passengers.index, y=distance_by_passengers.values, name='Avg Distance'),
            row=1, col=3
        )
        
        fig.update_layout(height=500, title_text="Passenger Count Analysis")
        fig.show()
    
    def plot_payment_analysis(self):
        """Analysis of payment types and tipping patterns"""
        fig = make_subplots(
            rows=1, cols=3,
            subplot_titles=['Payment Type Distribution', 'Tip Amount Distribution', 'Tip vs Fare']
        )
        
        # Payment type distribution
        payment_dist = self.data['payment_type'].value_counts()
        fig.add_trace(
            go.Pie(labels=payment_dist.index, values=payment_dist.values, name="Payment Types"),
            row=1, col=1
        )
        
        # Tip amount distribution
        fig.add_trace(
            go.Histogram(x=self.data['tip_amount'], nbinsx=50, name='Tip Distribution'),
            row=1, col=2
        )
        
        # Tip vs Fare scatter
        sample_data = self.data.sample(n=min(10000, len(self.data)))
        fig.add_trace(
            go.Scatter(x=sample_data['fare_amount'], y=sample_data['tip_amount'],
                      mode='markers', opacity=0.6, name='Tip vs Fare'),
            row=1, col=3
        )
        
        fig.update_layout(height=500, title_text="Payment and Tipping Analysis")
        fig.show()
    
    def generate_insights_report(self):
        """Generate comprehensive insights report"""
        print("\n" + "="*60)
        print("          NYC TAXI DATA INSIGHTS REPORT")
        print("="*60)
        
        # Basic statistics
        total_trips = len(self.data)
        total_revenue = self.data['total_amount'].sum()
        avg_fare = self.data['fare_amount'].mean()
        avg_distance = self.data['trip_distance'].mean()
        avg_duration = self.data['trip_duration'].mean()
        
        print(f"\n📊 OVERVIEW:")
        print(f"   • Total Trips: {total_trips:,}")
        print(f"   • Total Revenue: ${total_revenue:,.2f}")
        print(f"   • Average Fare: ${avg_fare:.2f}")
        print(f"   • Average Distance: {avg_distance:.2f} miles")
        print(f"   • Average Duration: {avg_duration:.1f} minutes")
        
        # Peak hours
        peak_hour = self.data['hour'].value_counts().index[0]
        peak_day = self.data['day_of_week'].value_counts().index[0]
        day_names = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
        
        print(f"\n🕐 TEMPORAL PATTERNS:")
        print(f"   • Peak Hour: {peak_hour}:00")
        print(f"   • Busiest Day: {day_names[peak_day]}")
        print(f"   • Rush Hour Trips: {self.data['is_rush_hour'].sum():,}")
        print(f"   • Weekend Trips: {self.data['is_weekend'].sum():,}")
        
        # Payment insights
        tip_percentage = (self.data['tip_amount'] / self.data['fare_amount'] * 100).mean()
        cash_percentage = (self.data['payment_type'] == 2).mean() * 100
        
        print(f"\n💳 PAYMENT INSIGHTS:")
        print(f"   • Average Tip Percentage: {tip_percentage:.1f}%")
        print(f"   • Cash Payment Percentage: {cash_percentage:.1f}%")
        
        # Distance and speed insights
        long_trips = (self.data['trip_distance'] > 10).sum()
        avg_speed = self.data['avg_speed'].mean()
        
        print(f"\n🚗 TRIP CHARACTERISTICS:")
        print(f"   • Long Trips (>10 miles): {long_trips:,}")
        print(f"   • Average Speed: {avg_speed:.1f} mph")
        print(f"   • Most Common Passenger Count: {self.data['passenger_count'].mode()[0]}")
        
        return {
            'total_trips': total_trips,
            'total_revenue': total_revenue,
            'avg_fare': avg_fare,
            'avg_distance': avg_distance,
            'avg_duration': avg_duration,
            'peak_hour': peak_hour,
            'tip_percentage': tip_percentage
        }
    
    def run_complete_eda(self):
        """Run complete EDA pipeline"""
        logger.info("Starting comprehensive EDA...")
        
        # Basic statistics
        self.basic_statistics()
        
        # Visualizations
        self.plot_fare_analysis()
        self.plot_temporal_analysis()
        self.plot_geospatial_analysis()
        correlation_matrix = self.plot_correlation_matrix()
        self.plot_passenger_analysis()
        self.plot_payment_analysis()
        
        # Generate insights
        insights = self.generate_insights_report()
        
        logger.info("EDA completed successfully!")
        
        return {
            'correlation_matrix': correlation_matrix,
            'insights': insights,
            'processed_data': self.data
        }

def main():
    """Main function to run EDA"""
    # Load sample data
    file_path = "../Dataset/yellow_tripdata_2015-01.csv"
    loader = TaxiDataLoader(file_path)
    sample_data = loader.load_sample(100000)  # Load 100k rows for EDA
    
    # Run EDA
    eda = TaxiEDA(sample_data)
    results = eda.run_complete_eda()
    
    return results

if __name__ == "__main__":
    results = main()
