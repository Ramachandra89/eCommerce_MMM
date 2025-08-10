"""
Main execution script for Marketing Mix Model and Attribution Analysis.

This script orchestrates the complete end-to-end analysis pipeline for
marketing analytics and attribution modeling.
"""

import logging
import sys
from pathlib import Path
from datetime import datetime

# Add src to path for imports
sys.path.append(str(Path(__file__).parent / "src"))

from src.data.data_loader import DataLoader
from src.features.feature_engineering import FeatureEngineer
from src.models.mmm_model import MarketingMixModel
from src.models.attribution_model import AttributionModel
from src.visualization.dashboard import Dashboard
from src.utils.config import Config
from src.utils.logger import setup_logger

def main():
    """Execute the complete MMM and attribution analysis pipeline."""
    
    # Setup logging
    logger = setup_logger(__name__)
    logger.info("Starting Marketing Mix Model and Attribution Analysis Pipeline")
    
    try:
        # Load configuration
        config = Config()
        
        # 1. Data Loading and Preprocessing
        logger.info("Step 1: Loading and preprocessing data")
        data_loader = DataLoader(config)
        raw_data = data_loader.load_all_data()
        cleaned_data = data_loader.preprocess_data(raw_data)
        
        # 2. Feature Engineering
        logger.info("Step 2: Engineering features for MMM")
        feature_engineer = FeatureEngineer(config)
        features = feature_engineer.create_features(cleaned_data)
        
        # 3. Marketing Mix Model
        logger.info("Step 3: Building Marketing Mix Model")
        mmm = MarketingMixModel(config)
        mmm_results = mmm.fit(features)
        mmm_insights = mmm.generate_insights(mmm_results)
        
        # 4. Attribution Analysis
        logger.info("Step 4: Performing Attribution Analysis")
        attribution = AttributionModel(config)
        attribution_results = attribution.analyze(features, mmm_results)
        
        # 5. Generate Reports and Visualizations
        logger.info("Step 5: Generating reports and visualizations")
        dashboard = Dashboard(config)
        dashboard.create_executive_summary(mmm_insights, attribution_results)
        dashboard.create_detailed_analysis(mmm_results, attribution_results)
        
        # 6. Budget Optimization Recommendations
        logger.info("Step 6: Generating budget optimization recommendations")
        recommendations = mmm.optimize_budget(mmm_results, features)
        dashboard.create_optimization_report(recommendations)
        
        logger.info("Pipeline completed successfully!")
        logger.info(f"Results saved to: {config.output_dir}")
        
        return {
            'mmm_results': mmm_results,
            'attribution_results': attribution_results,
            'recommendations': recommendations,
            'status': 'success'
        }
        
    except Exception as e:
        logger.error(f"Pipeline failed with error: {str(e)}")
        raise

if __name__ == "__main__":
    results = main()
    print("\n" + "="*60)
    print("MARKETING MIX MODEL ANALYSIS COMPLETE")
    print("="*60)
    print(f"Status: {results['status'].upper()}")
    print(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Check the 'reports/' directory for detailed analysis results.")
    print("="*60)
