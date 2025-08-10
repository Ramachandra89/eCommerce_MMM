"""
Marketing Mix Model (MMM) Analysis Package

This package provides comprehensive tools for marketing mix modeling and attribution analysis
for eCommerce businesses. It includes data processing, feature engineering, modeling,
attribution analysis, and optimization capabilities.

Main Components:
- data: Data loading and preprocessing utilities
- features: Feature engineering for MMM (adstock, saturation, etc.)
- models: Marketing Mix Model and Attribution Model implementations
- visualization: Dashboard and reporting tools
- utils: Configuration, logging, and utility functions

Example Usage:
    from src.utils.config import Config
    from src.data.data_loader import DataLoader
    from src.models.mmm_model import MarketingMixModel
    
    # Initialize configuration
    config = Config()
    
    # Load and preprocess data
    data_loader = DataLoader(config)
    data = data_loader.load_all_data()
    processed_data = data_loader.preprocess_data(data)
    
    # Train MMM model
    mmm = MarketingMixModel(config)
    results = mmm.fit(processed_data)
"""

__version__ = "1.0.0"
__author__ = "Data Science Team"
__email__ = "datascience@company.com"

# Package metadata
__title__ = "Marketing Mix Model Analysis"
__description__ = "Comprehensive MMM and attribution analysis for eCommerce marketing"
__url__ = "https://github.com/company/mmm-analysis"
__license__ = "MIT"

# Import main classes for easy access
try:
    from .utils.config import Config
    from .data.data_loader import DataLoader
    from .features.feature_engineering import FeatureEngineer
    from .models.mmm_model import MarketingMixModel
    from .models.attribution_model import AttributionModel
    from .visualization.dashboard import Dashboard
    
    __all__ = [
        'Config',
        'DataLoader', 
        'FeatureEngineer',
        'MarketingMixModel',
        'AttributionModel',
        'Dashboard'
    ]
    
except ImportError:
    # Handle missing dependencies gracefully
    __all__ = []

# Package constants
SUPPORTED_CHANNELS = [
    'google_ads',
    'meta_ads', 
    'tiktok_ads',
    'email',
    'display'
]

DEFAULT_ATTRIBUTION_WINDOWS = [1, 7, 30]

# Utility functions
def get_version():
    """Return the package version."""
    return __version__

def get_supported_channels():
    """Return list of supported marketing channels."""
    return SUPPORTED_CHANNELS.copy()

def validate_channel(channel_name):
    """Validate if a channel name is supported.
    
    Args:
        channel_name (str): Name of the marketing channel
        
    Returns:
        bool: True if channel is supported, False otherwise
    """
    return channel_name in SUPPORTED_CHANNELS
