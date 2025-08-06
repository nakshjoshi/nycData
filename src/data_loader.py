"""
Memory-efficient data loading module for NYC Taxi Trip Data Analysis
Handles large dataset (~2GB) with chunked processing and optimization
"""

import pandas as pd
import numpy as np
from typing import Generator, Dict, Any
import logging

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class TaxiDataLoader:
    """Memory-efficient taxi data loader with chunked processing"""
    
    def __init__(self, file_path: str, chunk_size: int = 100000):
        self.file_path = file_path
        self.chunk_size = chunk_size
        self.dtypes = self._get_optimized_dtypes()
        
    def _get_optimized_dtypes(self) -> Dict[str, Any]:
        """Define optimized data types to reduce memory usage"""
        return {
            'VendorID': 'uint8',
            'passenger_count': 'uint8',
            'trip_distance': 'float32',
            'pickup_longitude': 'float32',
            'pickup_latitude': 'float32',
            'RateCodeID': 'uint8',
            'store_and_fwd_flag': 'category',
            'dropoff_longitude': 'float32',
            'dropoff_latitude': 'float32',
            'payment_type': 'uint8',
            'fare_amount': 'float32',
            'extra': 'float32',
            'mta_tax': 'float32',
            'tip_amount': 'float32',
            'tolls_amount': 'float32',
            'improvement_surcharge': 'float32',
            'total_amount': 'float32'
        }
    
    def load_chunks(self) -> Generator[pd.DataFrame, None, None]:
        """Load data in chunks for memory-efficient processing"""
        try:
            logger.info(f"Loading data in chunks of {self.chunk_size:,} rows")
            
            chunk_reader = pd.read_csv(
                self.file_path,
                chunksize=self.chunk_size,
                dtype=self.dtypes,
                parse_dates=['tpep_pickup_datetime', 'tpep_dropoff_datetime'],
                low_memory=False
            )
            
            chunk_count = 0
            for chunk in chunk_reader:
                chunk_count += 1
                logger.info(f"Processing chunk {chunk_count}: {len(chunk):,} rows")
                yield self._clean_chunk(chunk)
                
        except Exception as e:
            logger.error(f"Error loading data: {str(e)}")
            raise
    
    def _clean_chunk(self, chunk: pd.DataFrame) -> pd.DataFrame:
        """Basic cleaning for each chunk"""
        # Remove rows with null values in critical columns
        critical_cols = ['tpep_pickup_datetime', 'tpep_dropoff_datetime', 
                        'pickup_longitude', 'pickup_latitude', 
                        'dropoff_longitude', 'dropoff_latitude', 'fare_amount']
        
        chunk = chunk.dropna(subset=critical_cols)
        
        # Filter valid coordinates (NYC area roughly)
        nyc_bounds = {
            'lat_min': 40.4, 'lat_max': 41.0,
            'lon_min': -74.3, 'lon_max': -73.7
        }
        
        chunk = chunk[
            (chunk['pickup_latitude'].between(nyc_bounds['lat_min'], nyc_bounds['lat_max'])) &
            (chunk['pickup_longitude'].between(nyc_bounds['lon_min'], nyc_bounds['lon_max'])) &
            (chunk['dropoff_latitude'].between(nyc_bounds['lat_min'], nyc_bounds['lat_max'])) &
            (chunk['dropoff_longitude'].between(nyc_bounds['lon_min'], nyc_bounds['lon_max']))
        ]
        
        # Remove invalid fares and distances
        chunk = chunk[
            (chunk['fare_amount'] > 0) & (chunk['fare_amount'] <= 200) &
            (chunk['trip_distance'] > 0) & (chunk['trip_distance'] <= 100) &
            (chunk['passenger_count'] > 0) & (chunk['passenger_count'] <= 8)
        ]
        
        return chunk
    
    def load_sample(self, sample_size: int = 100000, random_sample: bool = True) -> pd.DataFrame:
        """Load a sample of the data for development and testing
        
        Args:
            sample_size: Number of rows to sample
            random_sample: If True, randomly sample from the entire dataset. 
                          If False, take the first N rows (faster but less representative)
        """
        logger.info(f"Loading {'random ' if random_sample else ''}sample of {sample_size:,} rows")
        
        if random_sample:
            # Get total number of rows first (excluding header)
            total_rows = sum(1 for _ in open(self.file_path)) - 1
            logger.info(f"Total dataset size: {total_rows:,} rows")
            
            # Calculate skip probability for random sampling
            skip_prob = 1 - (sample_size / total_rows)
            
            # Read with random sampling
            sample_data = pd.read_csv(
                self.file_path,
                dtype=self.dtypes,
                parse_dates=['tpep_pickup_datetime', 'tpep_dropoff_datetime'],
                skiprows=lambda i: i > 0 and np.random.random() < skip_prob,
                low_memory=False
            )
            
            # If we got more than requested, randomly select subset
            if len(sample_data) > sample_size:
                sample_data = sample_data.sample(n=sample_size, random_state=42)
                
        else:
            # Sequential sampling (faster)
            sample_data = pd.read_csv(
                self.file_path,
                nrows=sample_size,
                dtype=self.dtypes,
                parse_dates=['tpep_pickup_datetime', 'tpep_dropoff_datetime'],
                low_memory=False
            )
        
        logger.info(f"Loaded {len(sample_data):,} rows before cleaning")
        cleaned_data = self._clean_chunk(sample_data)
        logger.info(f"Final sample size after cleaning: {len(cleaned_data):,} rows")
        
        return cleaned_data
    
    def process_full_dataset(self, max_rows: int = None) -> pd.DataFrame:
        """Process the entire dataset or a large portion efficiently using chunks
        
        Args:
            max_rows: Maximum number of rows to process. If None, process entire dataset.
        """
        logger.info(f"Processing {'full dataset' if max_rows is None else f'up to {max_rows:,} rows'}")
        
        processed_chunks = []
        total_processed = 0
        
        for chunk in self.load_chunks():
            processed_chunks.append(chunk)
            total_processed += len(chunk)
            
            logger.info(f"Processed {total_processed:,} rows so far...")
            
            if max_rows and total_processed >= max_rows:
                logger.info(f"Reached maximum row limit of {max_rows:,}")
                break
                
        # Combine all chunks
        if processed_chunks:
            full_data = pd.concat(processed_chunks, ignore_index=True)
            
            # If we exceeded max_rows, trim to exact size
            if max_rows and len(full_data) > max_rows:
                full_data = full_data.head(max_rows)
                
            logger.info(f"Final dataset size: {len(full_data):,} rows")
            return full_data
        else:
            logger.warning("No data was processed")
            return pd.DataFrame()
    
    def get_data_info(self) -> Dict[str, Any]:
        """Get basic information about the dataset"""
        # Read just the first chunk to get info
        first_chunk = next(self.load_chunks())
        
        info = {
            'columns': list(first_chunk.columns),
            'sample_shape': first_chunk.shape,
            'memory_usage': first_chunk.memory_usage(deep=True).sum() / 1024**2,  # MB
            'data_types': first_chunk.dtypes.to_dict(),
            'null_counts': first_chunk.isnull().sum().to_dict()
        }
        
        logger.info(f"Dataset info: {info['sample_shape'][1]} columns, "
                   f"Sample memory usage: {info['memory_usage']:.2f} MB")
        
        return info

def process_full_dataset(file_path: str, output_path: str = None) -> pd.DataFrame:
    """Process the full dataset and optionally save cleaned version"""
    loader = TaxiDataLoader(file_path)
    
    processed_chunks = []
    total_rows = 0
    
    for chunk in loader.load_chunks():
        processed_chunks.append(chunk)
        total_rows += len(chunk)
        
        # Optional: Break early for memory constraints
        if total_rows > 1_000_000:  # Limit to 1M rows for development
            logger.warning(f"Stopping at {total_rows:,} rows to manage memory")
            break
    
    # Combine all chunks
    full_data = pd.concat(processed_chunks, ignore_index=True)
    logger.info(f"Final dataset shape: {full_data.shape}")
    
    if output_path:
        full_data.to_csv(output_path, index=False)
        logger.info(f"Cleaned dataset saved to {output_path}")
    
    return full_data

if __name__ == "__main__":
    # Example usage
    file_path = "../Dataset/yellow_tripdata_2015-01.csv"
    
    # Load sample for development
    loader = TaxiDataLoader(file_path)
    sample_data = loader.load_sample(50000)
    print(f"Sample data loaded: {sample_data.shape}")
    print(f"Memory usage: {sample_data.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
    
    # Get dataset info
    info = loader.get_data_info()
    print("\nDataset Information:")
    for key, value in info.items():
        print(f"{key}: {value}")
