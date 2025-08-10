"""Feature engineering module for Marketing Mix Model."""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
import logging
from scipy import stats

logger = logging.getLogger(__name__)

class FeatureEngineer:
    """Handles feature engineering for Marketing Mix Model including adstock and saturation."""
    
    def __init__(self, config):
        """Initialize FeatureEngineer with configuration.
        
        Args:
            config: Configuration object
        """
        self.config = config
        self.channels = config.data.channels
        self.adstock_max_lags = config.model.adstock_max_lags
    
    def create_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create all features for MMM modeling.
        
        Args:
            df: Input dataframe with raw data
            
        Returns:
            DataFrame with engineered features
        """
        logger.info("Starting feature engineering for MMM")
        
        # Make a copy to avoid modifying original data
        features_df = df.copy()
        
        # 1. Create adstock transformations
        features_df = self._create_adstock_features(features_df)
        
        # 2. Create saturation transformations
        features_df = self._create_saturation_features(features_df)
        
        # 3. Create interaction features
        features_df = self._create_interaction_features(features_df)
        
        # 4. Create trend and seasonality features
        features_df = self._create_trend_seasonality_features(features_df)
        
        # 5. Create lag features for external factors
        features_df = self._create_lag_features(features_df)
        
        # 6. Normalize features
        features_df = self._normalize_features(features_df)
        
        logger.info(f"Feature engineering completed. Final shape: {features_df.shape}")
        
        return features_df
    
    def _create_adstock_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create adstock (carryover) transformations for marketing channels.
        
        Adstock captures the carryover effect of marketing activities.
        """
        logger.info("Creating adstock features")
        
        # Parameters for adstock transformation
        adstock_params = {
            'google_ads': 0.7,    # High retention (search behavior)
            'meta_ads': 0.5,      # Medium retention (social engagement)
            'tiktok_ads': 0.3,    # Lower retention (viral but short-lived)
            'email': 0.8,         # High retention (owned channel)
            'display': 0.4        # Lower retention (passive medium)
        }
        
        for channel in self.channels:
            spend_col = f'{channel}_spend'
            if spend_col in df.columns:
                # Geometric adstock transformation
                adstock_rate = adstock_params.get(channel, 0.5)
                adstock_col = f'{channel}_adstock'
                
                df[adstock_col] = self._apply_geometric_adstock(
                    df[spend_col].values, adstock_rate
                )
                
                # Alternative: Weibull adstock for more flexible decay
                weibull_col = f'{channel}_weibull_adstock'
                df[weibull_col] = self._apply_weibull_adstock(
                    df[spend_col].values, shape=2.0, scale=adstock_rate
                )
        
        return df
    
    def _apply_geometric_adstock(self, x: np.ndarray, retention_rate: float) -> np.ndarray:
        """Apply geometric adstock transformation.
        
        Args:
            x: Input media spend array
            retention_rate: Retention rate between 0 and 1
            
        Returns:
            Adstocked media spend
        """
        adstocked = np.zeros_like(x, dtype=float)
        adstocked[0] = x[0]
        
        for i in range(1, len(x)):
            adstocked[i] = x[i] + retention_rate * adstocked[i-1]
        
        return adstocked
    
    def _apply_weibull_adstock(self, x: np.ndarray, shape: float, scale: float) -> np.ndarray:
        """Apply Weibull adstock transformation for more flexible decay patterns.
        
        Args:
            x: Input media spend array
            shape: Shape parameter of Weibull distribution
            scale: Scale parameter of Weibull distribution
            
        Returns:
            Adstocked media spend
        """
        max_lag = min(self.adstock_max_lags, len(x))
        lags = np.arange(max_lag)
        
        # Weibull distribution for adstock weights
        convolve_func = stats.weibull_min.pdf(lags, shape, scale=scale)
        convolve_func = convolve_func / convolve_func.sum()
        
        # Apply convolution
        adstocked = np.convolve(x, convolve_func, mode='same')
        
        return adstocked
    
    def _create_saturation_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create saturation transformations to capture diminishing returns."""
        logger.info("Creating saturation features")
        
        # Hill saturation parameters
        saturation_params = {
            'google_ads': {'alpha': 0.5, 'gamma': 0.8},
            'meta_ads': {'alpha': 0.3, 'gamma': 0.7},
            'tiktok_ads': {'alpha': 0.4, 'gamma': 0.6},
            'email': {'alpha': 0.6, 'gamma': 0.9},
            'display': {'alpha': 0.3, 'gamma': 0.5}
        }
        
        for channel in self.channels:
            adstock_col = f'{channel}_adstock'
            if adstock_col in df.columns:
                # Hill transformation for saturation
                params = saturation_params.get(channel, {'alpha': 0.5, 'gamma': 0.7})
                saturation_col = f'{channel}_saturated'
                
                df[saturation_col] = self._apply_hill_saturation(
                    df[adstock_col].values,
                    alpha=params['alpha'],
                    gamma=params['gamma']
                )
                
                # Alternative: S-curve transformation
                scurve_col = f'{channel}_scurve'
                df[scurve_col] = self._apply_scurve_saturation(
                    df[adstock_col].values,
                    inflection_point=df[adstock_col].quantile(0.7),
                    steepness=2.0
                )
        
        return df
    
    def _apply_hill_saturation(self, x: np.ndarray, alpha: float, gamma: float) -> np.ndarray:
        """Apply Hill transformation for saturation effect.
        
        Args:
            x: Input adstocked media spend
            alpha: Half-saturation point
            gamma: Shape parameter
            
        Returns:
            Saturated media spend
        """
        # Normalize x to avoid numerical issues
        x_max = x.max()
        if x_max == 0:
            return x
        
        x_norm = x / x_max
        
        # Hill transformation
        numerator = alpha * (x_norm ** gamma)
        denominator = alpha + (x_norm ** gamma)
        
        saturated = numerator / denominator
        
        # Scale back
        return saturated * x_max
    
    def _apply_scurve_saturation(self, x: np.ndarray, inflection_point: float, steepness: float) -> np.ndarray:
        """Apply S-curve transformation for saturation effect.
        
        Args:
            x: Input adstocked media spend
            inflection_point: Point where saturation begins
            steepness: How steep the saturation curve is
            
        Returns:
            Saturated media spend
        """
        if inflection_point == 0:
            return x
        
        # S-curve transformation
        normalized_x = x / inflection_point
        saturated = x * (1 - np.exp(-steepness * normalized_x))
        
        return saturated
    
    def _create_interaction_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create interaction features between marketing channels."""
        logger.info("Creating interaction features")
        
        # Common channel interactions in digital marketing
        interactions = [
            ('google_ads', 'meta_ads'),      # Search + Social synergy
            ('google_ads', 'display'),       # Search + Display synergy
            ('meta_ads', 'tiktok_ads'),      # Social platforms synergy
            ('email', 'google_ads'),         # Email + Search synergy
        ]
        
        for channel1, channel2 in interactions:
            col1 = f'{channel1}_saturated'
            col2 = f'{channel2}_saturated'
            
            if col1 in df.columns and col2 in df.columns:
                # Multiplicative interaction
                interaction_col = f'{channel1}_{channel2}_interaction'
                df[interaction_col] = df[col1] * df[col2]
                
                # Additive interaction with threshold
                additive_col = f'{channel1}_{channel2}_additive'
                min_threshold = 0.1
                df[additive_col] = np.where(
                    (df[col1] > min_threshold) & (df[col2] > min_threshold),
                    df[col1] + df[col2],
                    0
                )
        
        return df
    
    def _create_trend_seasonality_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create trend and seasonality features."""
        logger.info("Creating trend and seasonality features")
        
        # Linear trend
        df['linear_trend'] = np.arange(len(df))
        
        # Polynomial trends
        df['quadratic_trend'] = df['linear_trend'] ** 2
        df['cubic_trend'] = df['linear_trend'] ** 3
        
        # Seasonal features
        df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
        df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)
        
        # Weekly seasonality
        df['day_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
        df['day_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)
        
        # Holiday effects with lead/lag
        if 'holiday_flag' in df.columns:
            # Pre-holiday effect (1-3 days before)
            df['pre_holiday_1'] = df['holiday_flag'].shift(-1).fillna(0)
            df['pre_holiday_2'] = df['holiday_flag'].shift(-2).fillna(0)
            df['pre_holiday_3'] = df['holiday_flag'].shift(-3).fillna(0)
            
            # Post-holiday effect (1-3 days after)
            df['post_holiday_1'] = df['holiday_flag'].shift(1).fillna(0)
            df['post_holiday_2'] = df['holiday_flag'].shift(2).fillna(0)
            df['post_holiday_3'] = df['holiday_flag'].shift(3).fillna(0)
        
        return df
    
    def _create_lag_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create lag features for external factors."""
        logger.info("Creating lag features")
        
        # External factors that might have delayed effects
        external_factors = ['temperature', 'competitor_activity', 'economic_index']
        
        for factor in external_factors:
            if factor in df.columns:
                # Create 1, 3, 7-day lags
                for lag in [1, 3, 7]:
                    lag_col = f'{factor}_lag_{lag}'
                    df[lag_col] = df[factor].shift(lag)
                
                # Create moving averages
                for window in [7, 14, 30]:
                    ma_col = f'{factor}_ma_{window}'
                    df[ma_col] = df[factor].rolling(window=window, min_periods=1).mean()
        
        return df
    
    def _normalize_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Normalize features for better model performance."""
        logger.info("Normalizing features")
        
        # Features to normalize (excluding date, flags, and target)
        exclude_cols = ['date', 'sales', 'revenue', 'units_sold'] + \
                      [col for col in df.columns if 'flag' in col.lower()]
        
        normalize_cols = [col for col in df.columns if col not in exclude_cols]
        
        # Store normalization parameters for inverse transformation
        self.normalization_params = {}
        
        for col in normalize_cols:
            if df[col].dtype in ['int64', 'float64']:
                mean_val = df[col].mean()
                std_val = df[col].std()
                
                if std_val > 0:  # Avoid division by zero
                    df[f'{col}_normalized'] = (df[col] - mean_val) / std_val
                    self.normalization_params[col] = {'mean': mean_val, 'std': std_val}
                else:
                    df[f'{col}_normalized'] = df[col]
                    self.normalization_params[col] = {'mean': mean_val, 'std': 1.0}
        
        return df
    
    def get_feature_importance_candidates(self) -> Dict[str, List[str]]:
        """Get categorized feature lists for model selection."""
        
        feature_categories = {
            'base_media': [f'{channel}_spend' for channel in self.channels],
            'adstock_media': [f'{channel}_adstock' for channel in self.channels],
            'saturated_media': [f'{channel}_saturated' for channel in self.channels],
            'interaction_features': [],  # Will be populated based on created interactions
            'seasonality': ['linear_trend', 'month_sin', 'month_cos', 'day_sin', 'day_cos'],
            'external': ['temperature', 'competitor_activity', 'economic_index'],
            'holiday_effects': ['holiday_flag', 'pre_holiday_1', 'post_holiday_1']
        }
        
        return feature_categories
    
    def create_model_ready_features(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
        """Create final feature set ready for modeling.
        
        Args:
            df: DataFrame with all engineered features
            
        Returns:
            Tuple of (feature_dataframe, feature_names_list)
        """
        logger.info("Creating model-ready feature set")
        
        # Select final features for modeling
        model_features = []
        
        # Core marketing features (saturated and adstocked)
        for channel in self.channels:
            saturated_col = f'{channel}_saturated'
            if saturated_col in df.columns:
                model_features.append(saturated_col)
        
        # Seasonality features
        seasonality_features = ['linear_trend', 'month_sin', 'month_cos', 'day_sin', 'day_cos']
        model_features.extend([f for f in seasonality_features if f in df.columns])
        
        # External factors
        external_features = ['temperature', 'competitor_activity', 'economic_index']
        model_features.extend([f for f in external_features if f in df.columns])
        
        # Holiday effects
        holiday_features = ['holiday_flag', 'promotion_flag']
        model_features.extend([f for f in holiday_features if f in df.columns])
        
        # Interaction features (select most important ones)
        interaction_features = [col for col in df.columns if '_interaction' in col]
        model_features.extend(interaction_features[:5])  # Limit to top 5 interactions
        
        # Create final feature dataframe
        feature_df = df[['date', 'sales'] + model_features].copy()
        
        # Handle any remaining missing values
        feature_df = feature_df.fillna(method='ffill').fillna(method='bfill')
        
        logger.info(f"Final feature set contains {len(model_features)} features")
        logger.info(f"Feature list: {model_features}")
        
        return feature_df, model_features
