"""Configuration management for the Marketing Mix Model project."""

import os
import yaml
from pathlib import Path
from typing import Dict, Any
from dataclasses import dataclass
from datetime import datetime

@dataclass
class ModelConfig:
    """Configuration for MMM model parameters."""
    adstock_max_lags: int = 12
    saturation_power: float = 0.5
    train_split: float = 0.8
    validation_split: float = 0.1
    test_split: float = 0.1
    random_state: int = 42

@dataclass
class DataConfig:
    """Configuration for data processing."""
    date_column: str = "date"
    sales_column: str = "sales"
    channels: list = None
    frequency: str = "D"  # Daily frequency
    
    def __post_init__(self):
        if self.channels is None:
            self.channels = ["google_ads", "meta_ads", "tiktok_ads", "email", "display"]

@dataclass
class VisualizationConfig:
    """Configuration for visualizations."""
    color_palette: list = None
    figure_size: tuple = (12, 8)
    dpi: int = 300
    
    def __post_init__(self):
        if self.color_palette is None:
            self.color_palette = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]

class Config:
    """Main configuration class for the MMM project."""
    
    def __init__(self, config_path: str = None):
        """Initialize configuration.
        
        Args:
            config_path: Path to YAML configuration file
        """
        self.project_root = Path(__file__).parent.parent.parent
        self.config_path = config_path or self.project_root / "config" / "config.yaml"
        
        # Set up directories
        self.data_dir = self.project_root / "data"
        self.raw_data_dir = self.data_dir / "raw"
        self.processed_data_dir = self.data_dir / "processed"
        self.external_data_dir = self.data_dir / "external"
        self.reports_dir = self.project_root / "reports"
        self.notebooks_dir = self.project_root / "notebooks"
        self.models_dir = self.project_root / "models"
        
        # Create timestamp for this run
        self.run_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.output_dir = self.reports_dir / f"run_{self.run_timestamp}"
        
        # Load configuration
        self._load_config()
        
        # Initialize sub-configurations
        self.model = ModelConfig()
        self.data = DataConfig()
        self.visualization = VisualizationConfig()
        
    def _load_config(self):
        """Load configuration from YAML file if it exists."""
        if self.config_path.exists():
            with open(self.config_path, 'r') as f:
                config_data = yaml.safe_load(f)
            self._update_from_dict(config_data)
        else:
            self._create_default_config()
    
    def _create_default_config(self):
        """Create default configuration file."""
        default_config = {
            'project': {
                'name': 'Marketing Mix Model Analysis',
                'version': '1.0.0',
                'description': 'eCommerce Marketing Attribution and Budget Optimization'
            },
            'data': {
                'channels': ['google_ads', 'meta_ads', 'tiktok_ads', 'email', 'display'],
                'date_range': {
                    'start_date': '2022-01-01',
                    'end_date': '2024-12-31'
                }
            },
            'model': {
                'adstock_max_lags': 12,
                'saturation_power': 0.5,
                'mcmc_samples': 2000,
                'tune_samples': 1000
            },
            'optimization': {
                'budget_constraint': 1000000,
                'channel_min_spend': {
                    'google_ads': 50000,
                    'meta_ads': 30000,
                    'tiktok_ads': 20000,
                    'email': 5000,
                    'display': 10000
                },
                'channel_max_spend': {
                    'google_ads': 400000,
                    'meta_ads': 300000,
                    'tiktok_ads': 200000,
                    'email': 50000,
                    'display': 100000
                }
            }
        }
        
        # Create config directory if it doesn't exist
        self.config_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Save default configuration
        with open(self.config_path, 'w') as f:
            yaml.dump(default_config, f, default_flow_style=False, indent=2)
    
    def _update_from_dict(self, config_dict: Dict[str, Any]):
        """Update configuration from dictionary."""
        for section, values in config_dict.items():
            setattr(self, section, values)
    
    def create_output_directories(self):
        """Create output directories for this run."""
        directories = [
            self.output_dir,
            self.output_dir / "figures",
            self.output_dir / "tables",
            self.output_dir / "models",
            self.output_dir / "data"
        ]
        
        for directory in directories:
            directory.mkdir(parents=True, exist_ok=True)
    
    def get_channel_colors(self) -> Dict[str, str]:
        """Get color mapping for marketing channels."""
        return dict(zip(self.data.channels, self.visualization.color_palette))
    
    def __repr__(self):
        return f"Config(project_root={self.project_root}, run_timestamp={self.run_timestamp})"
