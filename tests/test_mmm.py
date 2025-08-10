"""
Test suite for Marketing Mix Model package.

This module contains unit tests for all major components of the MMM analysis package.
Run with: python -m pytest tests/
"""

import unittest
import pandas as pd
import numpy as np
import tempfile
import shutil
from pathlib import Path
import sys
import os

# Add src to path for testing
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from src.utils.config import Config, ModelConfig, DataConfig
from src.data.data_loader import DataLoader
from src.features.feature_engineering import FeatureEngineer

class TestConfig(unittest.TestCase):
    """Test configuration management."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.temp_dir = tempfile.mkdtemp()
        self.config_path = Path(self.temp_dir) / "test_config.yaml"
        
    def tearDown(self):
        """Clean up test fixtures."""
        shutil.rmtree(self.temp_dir)
    
    def test_config_initialization(self):
        """Test config initialization with default values."""
        config = Config()
        
        # Test default values
        self.assertIsInstance(config.model, ModelConfig)
        self.assertIsInstance(config.data, DataConfig)
        self.assertEqual(config.model.random_state, 42)
        self.assertIn('google_ads', config.data.channels)
        
    def test_config_directories_creation(self):
        """Test that config creates necessary directories."""
        config = Config()
        config.create_output_directories()
        
        # Check that output directory and subdirectories exist
        self.assertTrue(config.output_dir.exists())
        self.assertTrue((config.output_dir / "figures").exists())
        self.assertTrue((config.output_dir / "tables").exists())
        
    def test_channel_colors(self):
        """Test channel color mapping."""
        config = Config()
        colors = config.get_channel_colors()
        
        self.assertIsInstance(colors, dict)
        self.assertIn('google_ads', colors)
        self.assertEqual(len(colors), len(config.data.channels))


class TestDataLoader(unittest.TestCase):
    """Test data loading and preprocessing."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.temp_dir = tempfile.mkdtemp()
        
        # Create a mock config
        class MockConfig:
            def __init__(self):
                self.raw_data_dir = Path(self.temp_dir) / "raw"
                self.processed_data_dir = Path(self.temp_dir) / "processed"
                self.data = DataConfig()
                
        self.config = MockConfig()
        self.config.raw_data_dir.mkdir(parents=True, exist_ok=True)
        self.config.processed_data_dir.mkdir(parents=True, exist_ok=True)
        
        self.data_loader = DataLoader(self.config)
        
    def tearDown(self):
        """Clean up test fixtures."""
        shutil.rmtree(self.temp_dir)
    
    def test_synthetic_data_generation(self):
        """Test synthetic data generation."""
        # Test sales data generation
        sales_df = self.data_loader._generate_synthetic_sales_data()
        
        self.assertIsInstance(sales_df, pd.DataFrame)
        self.assertIn('date', sales_df.columns)
        self.assertIn('sales', sales_df.columns)
        self.assertTrue(len(sales_df) > 0)
        self.assertTrue((sales_df['sales'] >= 0).all())
        
        # Test marketing data generation
        marketing_df = self.data_loader._generate_synthetic_marketing_data()
        
        self.assertIsInstance(marketing_df, pd.DataFrame)
        self.assertIn('date', marketing_df.columns)
        self.assertTrue(any(col.endswith('_spend') for col in marketing_df.columns))
    
    def test_data_preprocessing(self):
        """Test data preprocessing pipeline."""
        # Create mock datasets
        dates = pd.date_range('2022-01-01', '2022-01-31', freq='D')
        
        sales_data = pd.DataFrame({
            'date': dates,
            'sales': np.random.normal(50000, 5000, len(dates))
        })
        
        marketing_data = pd.DataFrame({
            'date': dates,
            'google_ads_spend': np.random.normal(1000, 200, len(dates)),
            'meta_ads_spend': np.random.normal(800, 150, len(dates))
        })
        
        external_data = pd.DataFrame({
            'date': dates,
            'temperature': np.random.normal(20, 5, len(dates)),
            'holiday_flag': np.random.binomial(1, 0.1, len(dates))
        })
        
        datasets = {
            'sales': sales_data,
            'marketing_spend': marketing_data,
            'external': external_data
        }
        
        # Test preprocessing
        processed_df = self.data_loader.preprocess_data(datasets)
        
        self.assertIsInstance(processed_df, pd.DataFrame)
        self.assertEqual(len(processed_df), len(dates))
        self.assertIn('total_marketing_spend', processed_df.columns)
        self.assertIn('is_weekend', processed_df.columns)
    
    def test_data_summary(self):
        """Test data summary generation."""
        # Create sample data
        df = pd.DataFrame({
            'date': pd.date_range('2022-01-01', '2022-01-31'),
            'sales': np.random.normal(50000, 5000, 31),
            'google_ads_spend': np.random.normal(1000, 200, 31),
            'total_marketing_spend': np.random.normal(2000, 400, 31)
        })
        
        summary = self.data_loader.get_data_summary(df)
        
        self.assertIsInstance(summary, dict)
        self.assertIn('shape', summary)
        self.assertIn('date_range', summary)
        self.assertIn('sales_stats', summary)
        self.assertEqual(summary['shape'], df.shape)


class TestFeatureEngineering(unittest.TestCase):
    """Test feature engineering functionality."""
    
    def setUp(self):
        """Set up test fixtures."""
        # Create mock config
        class MockConfig:
            def __init__(self):
                self.data = DataConfig()
                self.model = ModelConfig()
                
        self.config = MockConfig()
        self.feature_engineer = FeatureEngineer(self.config)
        
        # Create sample data
        dates = pd.date_range('2022-01-01', '2022-03-31', freq='D')
        self.sample_df = pd.DataFrame({
            'date': dates,
            'sales': np.random.normal(50000, 5000, len(dates)),
            'google_ads_spend': np.random.normal(1000, 200, len(dates)),
            'meta_ads_spend': np.random.normal(800, 150, len(dates)),
            'month': dates.month,
            'day_of_week': dates.dayofweek
        })
        
    def test_adstock_transformation(self):
        """Test adstock transformation."""
        # Test geometric adstock
        x = np.array([100, 0, 0, 200, 0])
        retention_rate = 0.5
        
        adstocked = self.feature_engineer._apply_geometric_adstock(x, retention_rate)
        
        self.assertEqual(len(adstocked), len(x))
        self.assertGreater(adstocked[1], 0)  # Should have carryover effect
        self.assertLess(adstocked[1], x[0])  # But less than original
        
    def test_saturation_transformation(self):
        """Test saturation transformation."""
        x = np.array([0, 100, 500, 1000, 2000])
        alpha = 0.5
        gamma = 0.7
        
        saturated = self.feature_engineer._apply_hill_saturation(x, alpha, gamma)
        
        self.assertEqual(len(saturated), len(x))
        # Check diminishing returns property
        increments = np.diff(saturated)
        self.assertTrue(all(increments[i] >= increments[i+1] for i in range(len(increments)-1)))
        
    def test_feature_creation_pipeline(self):
        """Test full feature engineering pipeline."""
        features_df = self.feature_engineer.create_features(self.sample_df)
        
        self.assertIsInstance(features_df, pd.DataFrame)
        self.assertGreaterEqual(features_df.shape[1], self.sample_df.shape[1])
        
        # Check for adstock features
        adstock_cols = [col for col in features_df.columns if 'adstock' in col]
        self.assertGreater(len(adstock_cols), 0)
        
        # Check for saturation features
        saturation_cols = [col for col in features_df.columns if 'saturated' in col]
        self.assertGreater(len(saturation_cols), 0)
        
        # Check for trend features
        self.assertIn('linear_trend', features_df.columns)


class TestIntegration(unittest.TestCase):
    """Integration tests for the full pipeline."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.temp_dir = tempfile.mkdtemp()
        
    def tearDown(self):
        """Clean up test fixtures."""
        shutil.rmtree(self.temp_dir)
    
    def test_end_to_end_pipeline(self):
        """Test the complete MMM pipeline."""
        # This test would run the full pipeline but is skipped for now
        # due to dependencies on sklearn and other packages
        pass


class TestDataValidation(unittest.TestCase):
    """Test data validation and quality checks."""
    
    def test_missing_values_detection(self):
        """Test missing values detection."""
        df = pd.DataFrame({
            'sales': [100, 200, None, 400],
            'spend': [10, None, 30, 40]
        })
        
        missing = df.isnull().sum()
        self.assertEqual(missing['sales'], 1)
        self.assertEqual(missing['spend'], 1)
    
    def test_outlier_detection(self):
        """Test outlier detection using IQR method."""
        data = np.array([1, 2, 3, 4, 5, 100])  # 100 is an outlier
        
        Q1 = np.percentile(data, 25)
        Q3 = np.percentile(data, 75)
        IQR = Q3 - Q1
        
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        
        outliers = (data < lower_bound) | (data > upper_bound)
        self.assertTrue(outliers[-1])  # Last element should be detected as outlier
        self.assertFalse(any(outliers[:-1]))  # Others should not be outliers


class TestUtilities(unittest.TestCase):
    """Test utility functions."""
    
    def test_date_range_generation(self):
        """Test date range generation."""
        start_date = pd.Timestamp('2022-01-01')
        end_date = pd.Timestamp('2022-01-31')
        
        date_range = pd.date_range(start=start_date, end=end_date, freq='D')
        
        self.assertEqual(len(date_range), 31)
        self.assertEqual(date_range[0], start_date)
        self.assertEqual(date_range[-1], end_date)
    
    def test_correlation_calculation(self):
        """Test correlation calculation."""
        df = pd.DataFrame({
            'x': [1, 2, 3, 4, 5],
            'y': [2, 4, 6, 8, 10]  # Perfect positive correlation
        })
        
        correlation = df.corr()
        self.assertAlmostEqual(correlation.loc['x', 'y'], 1.0)


if __name__ == '__main__':
    # Run tests
    unittest.main(verbosity=2)
