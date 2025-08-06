# NYC Taxi Trip Data Analysis & Fare Prediction Project

🎯 **Goal**: Build an end-to-end data science pipeline using a 2GB NYC taxi dataset with memory-efficient processing, comprehensive analysis, and multiple prediction models.

## 📁 Project Structure
```
NYC Taxi Trip Data Analysis/
│
├── Dataset/
│   └── yellow_tripdata_2015-01.csv
│
├── src/
│   ├── data_loader.py       # Memory-efficient data loading
│   ├── eda.py              # Exploratory Data Analysis
│   ├── feature_engineering.py # Feature creation and selection
│   ├── model.py            # ML model training and evaluation
│   └── utils.py            # Utility functions
│
├── streamlit_app/
│   └── app.py              # Interactive Streamlit dashboard
│
├── models/                 # Saved model files
├── requirements.txt
└── README.md
```

## 🎯 Prediction Models Implemented

### 1. Fare Amount Prediction (Regression)
- **Target**: `fare_amount`
- **Models**: Linear Regression, Random Forest, XGBoost
- **Features**: trip_distance, passenger_count, coordinates, time features
- **Metrics**: RMSE, MAE, R²

### 2. Trip Duration Prediction (Regression)
- **Target**: `trip_duration` (minutes)
- **Purpose**: ETA estimation and traffic analysis
- **Features**: coordinates, distance, time patterns

### 3. Payment Type Prediction (Classification)
- **Target**: `payment_type`
- **Purpose**: Behavior profiling and fraud detection
- **Models**: Random Forest, Logistic Regression, XGBoost

### 4. Trip Distance Prediction (Regression)
- **Target**: `trip_distance`
- **Purpose**: Distance estimation when coordinates unavailable

### 5. Zone Demand Prediction (Time Series)
- **Target**: Number of rides per zone over time
- **Purpose**: Fleet optimization and resource allocation

## 🛠️ Key Features

- **Memory Optimization**: Chunked processing for 2GB dataset
- **Geospatial Analysis**: Haversine distance, coordinate clustering
- **Feature Engineering**: Time-based, geo-based features
- **Interactive Dashboard**: Streamlit with maps and predictions
- **Model Interpretability**: Feature importance analysis
- **Deployment Ready**: Modular structure with saved models

## 🚀 Getting Started

1. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Run EDA and Model Training**:
   ```python
   python src/data_loader.py
   python src/eda.py
   python src/feature_engineering.py
   python src/model.py
   ```

3. **Launch Streamlit Dashboard**:
   ```bash
   streamlit run streamlit_app/app.py
   ```

## 📊 Dataset Information

- **File**: `yellow_tripdata_2015-01.csv` (~2GB)
- **Columns**: VendorID, pickup/dropoff times and locations, passenger_count, trip_distance, fare details, payment info
- **Processing**: Chunked reading with memory optimization

## 🧠 System Requirements

- **RAM**: ~10GB available
- **Processor**: i5-12500H
- **Strategy**: Memory-efficient processing with pandas chunking and dtype optimization

## 📈 Visualizations

- Trip distance vs fare scatter plots
- Pickup/dropoff heatmaps
- Time-based trip frequency analysis
- Correlation matrices
- Feature importance plots
- Interactive maps with Folium/PyDeck

## 🎨 Streamlit Features

- **Interactive Predictions**: Input trip details to get fare estimates
- **Data Exploration**: Dynamic filtering and visualization
- **Model Performance**: Evaluation metrics and comparisons
- **Geospatial Maps**: Interactive NYC taxi trip visualization
- **Feature Analysis**: Correlation and importance insights
