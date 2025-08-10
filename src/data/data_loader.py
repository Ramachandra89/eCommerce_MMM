"""Data loading and preprocessing module for Marketing Mix Model."""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import logging
from datetime import datetime, timedelta

logger = logging.getLogger(__name__)

class DataLoader:
    """Handles loading and preprocessing of eCommerce and marketing data."""
    
    def __init__(self, config):
        """Initialize DataLoader with configuration.
        
        Args:
            config: Configuration object containing data settings
        """
        self.config = config
        self.data_dir = config.raw_data_dir
        self.processed_dir = config.processed_data_dir
        
    def load_all_data(self) -> Dict[str, pd.DataFrame]:
        """Load all required datasets for MMM analysis.
        
        Returns:
            Dictionary containing all loaded datasets
        """
        logger.info("Loading all datasets for MMM analysis")
        
        datasets = {}
        
        # Load sales data
        datasets['sales'] = self._load_or_generate_sales_data()
        
        # Load marketing spend data
        datasets['marketing_spend'] = self._load_or_generate_marketing_data()
        
        # Load external factors (optional)
        datasets['external'] = self._load_or_generate_external_data()
        
        logger.info(f"Loaded {len(datasets)} datasets successfully")
        return datasets
    
    def _load_or_generate_sales_data(self) -> pd.DataFrame:
        """Load sales data or generate synthetic data for demo purposes."""
        sales_file = self.data_dir / "sales_data.csv"
        
        if sales_file.exists():
            logger.info(f"Loading sales data from {sales_file}")
            return pd.read_csv(sales_file, parse_dates=['date'])
        else:
            logger.info("Sales data not found. Generating synthetic sales data")
            return self._generate_synthetic_sales_data()
    
    def _load_or_generate_marketing_data(self) -> pd.DataFrame:
        """Load marketing spend data or generate synthetic data."""
        marketing_file = self.data_dir / "marketing_spend.csv"
        
        if marketing_file.exists():
            logger.info(f"Loading marketing data from {marketing_file}")
            return pd.read_csv(marketing_file, parse_dates=['date'])
        else:
            logger.info("Marketing data not found. Generating synthetic marketing data")
            return self._generate_synthetic_marketing_data()
    
    def _load_or_generate_external_data(self) -> pd.DataFrame:
        """Load external factors data or generate synthetic data."""
        external_file = self.data_dir / "external_factors.csv"
        
        if external_file.exists():
            logger.info(f"Loading external data from {external_file}")
            return pd.read_csv(external_file, parse_dates=['date'])
        else:
            logger.info("External data not found. Generating synthetic external data")
            return self._generate_synthetic_external_data()
    
    def _generate_synthetic_sales_data(self) -> pd.DataFrame:
        """Generate realistic synthetic sales data for demonstration."""
        logger.info("Generating synthetic sales data with seasonal patterns")
        
        # Date range for 2 years of daily data
        start_date = datetime(2022, 1, 1)
        end_date = datetime(2023, 12, 31)
        dates = pd.date_range(start=start_date, end=end_date, freq='D')
        
        np.random.seed(42)
        
        # Base sales with trend and seasonality
        n_days = len(dates)
        trend = np.linspace(50000, 70000, n_days)
        
        # Weekly seasonality (higher on weekends)
        weekly_pattern = 1 + 0.3 * np.sin(2 * np.pi * np.arange(n_days) / 7)
        
        # Monthly seasonality (holiday effects)
        monthly_pattern = 1 + 0.2 * np.sin(2 * np.pi * np.arange(n_days) / 365.25 * 12)
        
        # Random noise
        noise = np.random.normal(0, 0.1, n_days)
        
        # Combined sales
        sales = trend * weekly_pattern * monthly_pattern * (1 + noise)
        sales = np.maximum(sales, 0)  # Ensure non-negative sales
        
        df = pd.DataFrame({
            'date': dates,
            'sales': sales,
            'units_sold': sales / 50,  # Average unit price of $50
            'revenue': sales
        })
        
        # Save for future use
        self.data_dir.mkdir(parents=True, exist_ok=True)
        df.to_csv(self.data_dir / "sales_data.csv", index=False)
        
        return df
    
    def _generate_synthetic_marketing_data(self) -> pd.DataFrame:
        """Generate realistic synthetic marketing spend data."""
        logger.info("Generating synthetic marketing spend data")
        
        # Date range matching sales data
        start_date = datetime(2022, 1, 1)
        end_date = datetime(2023, 12, 31)
        dates = pd.date_range(start=start_date, end=end_date, freq='D')
        
        np.random.seed(42)
        n_days = len(dates)
        
        # Different spend patterns for each channel
        channels_config = {
            'google_ads': {'base': 5000, 'variation': 0.3, 'trend': 1.2},
            'meta_ads': {'base': 3000, 'variation': 0.4, 'trend': 1.1},
            'tiktok_ads': {'base': 1500, 'variation': 0.5, 'trend': 1.5},
            'email': {'base': 500, 'variation': 0.2, 'trend': 1.0},
            'display': {'base': 1000, 'variation': 0.3, 'trend': 0.9}
        }
        
        data = {'date': dates}
        
        for channel, config in channels_config.items():
            # Base spend with trend
            base_trend = np.linspace(config['base'], 
                                   config['base'] * config['trend'], 
                                   n_days)
            
            # Weekly patterns (lower spend on weekends for some channels)
            if channel in ['google_ads', 'meta_ads']:
                weekly_mult = 1 + 0.2 * np.sin(2 * np.pi * np.arange(n_days) / 7 + np.pi)
            else:
                weekly_mult = np.ones(n_days)
            
            # Random variation
            random_mult = 1 + np.random.normal(0, config['variation'], n_days)
            random_mult = np.maximum(random_mult, 0.1)  # Minimum 10% of base
            
            # Final spend
            spend = base_trend * weekly_mult * random_mult
            data[f'{channel}_spend'] = spend
            
            # Add impressions and clicks (for demonstration)
            data[f'{channel}_impressions'] = spend * np.random.uniform(100, 500, n_days)
            data[f'{channel}_clicks'] = data[f'{channel}_impressions'] * np.random.uniform(0.01, 0.05, n_days)
        
        df = pd.DataFrame(data)
        
        # Save for future use
        df.to_csv(self.data_dir / "marketing_spend.csv", index=False)
        
        return df
    
    def _generate_synthetic_external_data(self) -> pd.DataFrame:
        """Generate synthetic external factors data."""
        logger.info("Generating synthetic external factors data")
        
        # Date range matching other data
        start_date = datetime(2022, 1, 1)
        end_date = datetime(2023, 12, 31)
        dates = pd.date_range(start=start_date, end=end_date, freq='D')
        
        np.random.seed(42)
        n_days = len(dates)
        
        # External factors
        data = {
            'date': dates,
            'temperature': 20 + 15 * np.sin(2 * np.pi * np.arange(n_days) / 365.25) + np.random.normal(0, 3, n_days),
            'competitor_activity': np.random.uniform(0.5, 2.0, n_days),
            'economic_index': 100 + np.cumsum(np.random.normal(0, 0.5, n_days)),
            'holiday_flag': np.random.binomial(1, 0.05, n_days),  # 5% chance of holiday
            'promotion_flag': np.random.binomial(1, 0.1, n_days)  # 10% chance of promotion
        }
        
        df = pd.DataFrame(data)
        
        # Save for future use
        df.to_csv(self.data_dir / "external_factors.csv", index=False)
        
        return df
    
    def preprocess_data(self, datasets: Dict[str, pd.DataFrame]) -> pd.DataFrame:
        """Merge and preprocess all datasets for modeling.
        
        Args:
            datasets: Dictionary of individual datasets
            
        Returns:
            Combined and preprocessed dataset
        """
        logger.info("Preprocessing and merging datasets")
        
        # Start with sales data
        df = datasets['sales'].copy()
        
        # Merge marketing spend data
        df = df.merge(datasets['marketing_spend'], on='date', how='inner')
        
        # Merge external factors
        df = df.merge(datasets['external'], on='date', how='left')
        
        # Sort by date
        df = df.sort_values('date').reset_index(drop=True)
        
        # Handle missing values
        df = self._handle_missing_values(df)
        
        # Add derived features
        df = self._add_derived_features(df)
        
        # Save processed data
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        processed_file = self.processed_dir / f"processed_data_{datetime.now().strftime('%Y%m%d')}.csv"
        df.to_csv(processed_file, index=False)
        
        logger.info(f"Preprocessed data saved to {processed_file}")
        logger.info(f"Final dataset shape: {df.shape}")
        
        return df
    
    def _handle_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """Handle missing values in the dataset."""
        logger.info("Handling missing values")
        
        # Forward fill external factors
        external_cols = ['temperature', 'competitor_activity', 'economic_index']
        for col in external_cols:
            if col in df.columns:
                df[col] = df[col].fillna(method='ffill').fillna(method='bfill')
        
        # Fill binary flags with 0
        flag_cols = ['holiday_flag', 'promotion_flag']
        for col in flag_cols:
            if col in df.columns:
                df[col] = df[col].fillna(0)
        
        return df
    
    def _add_derived_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add derived features to the dataset."""
        logger.info("Adding derived features")
        
        # Date features
        df['year'] = df['date'].dt.year
        df['month'] = df['date'].dt.month
        df['day_of_week'] = df['date'].dt.dayofweek
        df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
        
        # Total marketing spend
        spend_cols = [col for col in df.columns if col.endswith('_spend')]
        df['total_marketing_spend'] = df[spend_cols].sum(axis=1)
        
        # Marketing efficiency (if we have clicks data)
        for channel in self.config.data.channels:
            spend_col = f'{channel}_spend'
            clicks_col = f'{channel}_clicks'
            if spend_col in df.columns and clicks_col in df.columns:
                df[f'{channel}_cpc'] = df[spend_col] / (df[clicks_col] + 1)  # +1 to avoid division by zero
        
        # Rolling averages (7-day)
        for col in spend_cols:
            df[f'{col}_7d_avg'] = df[col].rolling(window=7, min_periods=1).mean()
        
        return df
    
    def get_data_summary(self, df: pd.DataFrame) -> Dict:
        """Generate a summary of the dataset.
        
        Args:
            df: Preprocessed dataset
            
        Returns:
            Dictionary containing dataset summary statistics
        """
        summary = {
            'shape': df.shape,
            'date_range': {
                'start': df['date'].min().strftime('%Y-%m-%d'),
                'end': df['date'].max().strftime('%Y-%m-%d'),
                'days': len(df)
            },
            'sales_stats': {
                'mean_daily_sales': df['sales'].mean(),
                'total_sales': df['sales'].sum(),
                'sales_std': df['sales'].std()
            },
            'marketing_stats': {
                'total_spend': df['total_marketing_spend'].sum(),
                'avg_daily_spend': df['total_marketing_spend'].mean(),
            },
            'missing_values': df.isnull().sum().to_dict()
        }
        
        # Channel-specific stats
        summary['channel_stats'] = {}
        for channel in self.config.data.channels:
            spend_col = f'{channel}_spend'
            if spend_col in df.columns:
                summary['channel_stats'][channel] = {
                    'total_spend': df[spend_col].sum(),
                    'avg_daily_spend': df[spend_col].mean(),
                    'spend_share': df[spend_col].sum() / df['total_marketing_spend'].sum()
                }
        
        return summary
