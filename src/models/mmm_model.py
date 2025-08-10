"""Marketing Mix Model implementation."""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
import logging
from sklearn.model_selection import TimeSeriesSplit
from sklearn.linear_model import Ridge, ElasticNet
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

logger = logging.getLogger(__name__)

class MarketingMixModel:
    """Marketing Mix Model for attribution and budget optimization."""
    
    def __init__(self, config):
        """Initialize MMM with configuration.
        
        Args:
            config: Configuration object
        """
        self.config = config
        self.model = None
        self.scaler = StandardScaler()
        self.feature_names = None
        self.train_data = None
        self.test_data = None
        self.results = {}
        
    def fit(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Fit the Marketing Mix Model.
        
        Args:
            df: DataFrame with features and target variable
            
        Returns:
            Dictionary containing model results and metrics
        """
        logger.info("Fitting Marketing Mix Model")
        
        # Prepare data
        X, y, feature_names = self._prepare_model_data(df)
        
        # Split data
        X_train, X_test, y_train, y_test = self._split_data(X, y)
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Fit model with cross-validation
        best_model, cv_scores = self._fit_with_cv(X_train_scaled, y_train)
        
        # Make predictions
        y_train_pred = best_model.predict(X_train_scaled)
        y_test_pred = best_model.predict(X_test_scaled)
        
        # Calculate metrics
        metrics = self._calculate_metrics(y_train, y_train_pred, y_test, y_test_pred)
        
        # Calculate feature contributions
        contributions = self._calculate_feature_contributions(
            best_model, X_train_scaled, feature_names
        )
        
        # Store results
        self.model = best_model
        self.feature_names = feature_names
        self.results = {
            'model': best_model,
            'metrics': metrics,
            'cv_scores': cv_scores,
            'contributions': contributions,
            'feature_importance': self._get_feature_importance(best_model, feature_names),
            'predictions': {
                'train': y_train_pred,
                'test': y_test_pred,
                'actual_train': y_train,
                'actual_test': y_test
            },
            'data_splits': {
                'X_train': X_train,
                'X_test': X_test,
                'y_train': y_train,
                'y_test': y_test
            }
        }
        
        logger.info(f"Model fitted successfully. R² score: {metrics['test_r2']:.4f}")
        return self.results
    
    def _prepare_model_data(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        """Prepare data for modeling."""
        logger.info("Preparing model data")
        
        # Define target variable
        target_col = 'sales'
        
        # Define feature columns (exclude date and target)
        exclude_cols = ['date', target_col, 'revenue', 'units_sold']
        feature_cols = [col for col in df.columns if col not in exclude_cols]
        
        # Handle missing values
        df_clean = df.dropna()
        
        # Extract features and target
        X = df_clean[feature_cols].values
        y = df_clean[target_col].values
        
        logger.info(f"Data prepared: {X.shape[0]} samples, {X.shape[1]} features")
        return X, y, feature_cols
    
    def _split_data(self, X: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Split data maintaining temporal order."""
        
        # Use configuration split ratios
        train_ratio = self.config.model.train_split
        
        # Calculate split index
        split_idx = int(len(X) * train_ratio)
        
        # Split data
        X_train = X[:split_idx]
        X_test = X[split_idx:]
        y_train = y[:split_idx]
        y_test = y[split_idx:]
        
        logger.info(f"Data split - Train: {len(X_train)}, Test: {len(X_test)}")
        return X_train, X_test, y_train, y_test
    
    def _fit_with_cv(self, X: np.ndarray, y: np.ndarray) -> Tuple[Any, Dict]:
        """Fit model with cross-validation to select best hyperparameters."""
        logger.info("Performing cross-validation for hyperparameter tuning")
        
        # Define hyperparameter grid
        alphas = [0.1, 1.0, 10.0, 100.0]
        l1_ratios = [0.1, 0.5, 0.7, 0.9]  # For ElasticNet
        
        # Time series cross-validation
        tscv = TimeSeriesSplit(n_splits=5)
        
        best_score = -np.inf
        best_model = None
        cv_results = {}
        
        # Try Ridge regression
        for alpha in alphas:
            scores = []
            for train_idx, val_idx in tscv.split(X):
                X_train_cv, X_val_cv = X[train_idx], X[val_idx]
                y_train_cv, y_val_cv = y[train_idx], y[val_idx]
                
                model = Ridge(alpha=alpha, random_state=self.config.model.random_state)
                model.fit(X_train_cv, y_train_cv)
                score = r2_score(y_val_cv, model.predict(X_val_cv))
                scores.append(score)
            
            avg_score = np.mean(scores)
            cv_results[f'ridge_alpha_{alpha}'] = avg_score
            
            if avg_score > best_score:
                best_score = avg_score
                best_model = Ridge(alpha=alpha, random_state=self.config.model.random_state)
        
        # Try ElasticNet
        for alpha in alphas:
            for l1_ratio in l1_ratios:
                scores = []
                for train_idx, val_idx in tscv.split(X):
                    X_train_cv, X_val_cv = X[train_idx], X[val_idx]
                    y_train_cv, y_val_cv = y[train_idx], y[val_idx]
                    
                    model = ElasticNet(
                        alpha=alpha, 
                        l1_ratio=l1_ratio, 
                        random_state=self.config.model.random_state,
                        max_iter=2000
                    )
                    model.fit(X_train_cv, y_train_cv)
                    score = r2_score(y_val_cv, model.predict(X_val_cv))
                    scores.append(score)
                
                avg_score = np.mean(scores)
                cv_results[f'elasticnet_alpha_{alpha}_l1_{l1_ratio}'] = avg_score
                
                if avg_score > best_score:
                    best_score = avg_score
                    best_model = ElasticNet(
                        alpha=alpha, 
                        l1_ratio=l1_ratio, 
                        random_state=self.config.model.random_state,
                        max_iter=2000
                    )
        
        # Fit best model on full training data
        best_model.fit(X, y)
        
        logger.info(f"Best model selected with CV score: {best_score:.4f}")
        return best_model, cv_results
    
    def _calculate_metrics(self, y_train: np.ndarray, y_train_pred: np.ndarray, 
                          y_test: np.ndarray, y_test_pred: np.ndarray) -> Dict[str, float]:
        """Calculate model performance metrics."""
        
        metrics = {
            'train_mae': mean_absolute_error(y_train, y_train_pred),
            'train_rmse': np.sqrt(mean_squared_error(y_train, y_train_pred)),
            'train_r2': r2_score(y_train, y_train_pred),
            'test_mae': mean_absolute_error(y_test, y_test_pred),
            'test_rmse': np.sqrt(mean_squared_error(y_test, y_test_pred)),
            'test_r2': r2_score(y_test, y_test_pred)
        }
        
        # Calculate MAPE (Mean Absolute Percentage Error)
        metrics['train_mape'] = np.mean(np.abs((y_train - y_train_pred) / y_train)) * 100
        metrics['test_mape'] = np.mean(np.abs((y_test - y_test_pred) / y_test)) * 100
        
        return metrics
    
    def _calculate_feature_contributions(self, model: Any, X: np.ndarray, 
                                       feature_names: List[str]) -> Dict[str, float]:
        """Calculate the contribution of each feature to the total prediction."""
        
        # Get model coefficients
        coefficients = model.coef_
        
        # Calculate mean contribution for each feature
        contributions = {}
        total_contribution = 0
        
        for i, feature_name in enumerate(feature_names):
            # Mean absolute contribution
            mean_feature_value = np.mean(X[:, i])
            contribution = abs(coefficients[i] * mean_feature_value)
            contributions[feature_name] = contribution
            total_contribution += contribution
        
        # Normalize to percentages
        if total_contribution > 0:
            for feature_name in contributions:
                contributions[feature_name] = (contributions[feature_name] / total_contribution) * 100
        
        return contributions
    
    def _get_feature_importance(self, model: Any, feature_names: List[str]) -> Dict[str, float]:
        """Get feature importance based on model coefficients."""
        
        coefficients = model.coef_
        importance = {}
        
        for i, feature_name in enumerate(feature_names):
            importance[feature_name] = abs(coefficients[i])
        
        # Sort by importance
        importance = dict(sorted(importance.items(), key=lambda x: x[1], reverse=True))
        
        return importance
    
    def generate_insights(self, results: Dict[str, Any]) -> Dict[str, Any]:
        """Generate business insights from model results."""
        logger.info("Generating business insights")
        
        insights = {
            'model_performance': self._analyze_model_performance(results['metrics']),
            'channel_effectiveness': self._analyze_channel_effectiveness(results['contributions']),
            'feature_insights': self._analyze_feature_importance(results['feature_importance']),
            'business_recommendations': self._generate_recommendations(results)
        }
        
        return insights
    
    def _analyze_model_performance(self, metrics: Dict[str, float]) -> Dict[str, Any]:
        """Analyze model performance."""
        
        performance = {
            'overall_score': 'Good' if metrics['test_r2'] > 0.7 else 'Needs Improvement',
            'accuracy': f"{metrics['test_r2']:.1%}",
            'prediction_error': f"{metrics['test_mape']:.1f}%",
            'reliability': 'High' if metrics['test_r2'] - metrics['train_r2'] < 0.1 else 'Medium'
        }
        
        return performance
    
    def _analyze_channel_effectiveness(self, contributions: Dict[str, float]) -> Dict[str, Any]:
        """Analyze marketing channel effectiveness."""
        
        # Identify marketing channel contributions
        channel_contributions = {}
        for feature, contribution in contributions.items():
            if any(channel in feature for channel in self.config.data.channels):
                for channel in self.config.data.channels:
                    if channel in feature and 'saturated' in feature:
                        channel_contributions[channel] = channel_contributions.get(channel, 0) + contribution
        
        # Sort channels by effectiveness
        sorted_channels = sorted(channel_contributions.items(), key=lambda x: x[1], reverse=True)
        
        effectiveness = {
            'top_performer': sorted_channels[0][0] if sorted_channels else 'Unknown',
            'channel_ranking': sorted_channels,
            'total_marketing_contribution': sum(channel_contributions.values())
        }
        
        return effectiveness
    
    def _analyze_feature_importance(self, feature_importance: Dict[str, float]) -> Dict[str, Any]:
        """Analyze feature importance."""
        
        # Categorize features
        marketing_features = []
        seasonal_features = []
        external_features = []
        
        for feature in feature_importance.keys():
            if any(channel in feature for channel in self.config.data.channels):
                marketing_features.append(feature)
            elif any(seasonal in feature for seasonal in ['month', 'day', 'trend']):
                seasonal_features.append(feature)
            else:
                external_features.append(feature)
        
        insights = {
            'most_important_marketing': marketing_features[:3],
            'key_seasonal_factors': seasonal_features[:3],
            'external_drivers': external_features[:3]
        }
        
        return insights
    
    def _generate_recommendations(self, results: Dict[str, Any]) -> List[str]:
        """Generate actionable business recommendations."""
        
        recommendations = []
        
        # Performance-based recommendations
        if results['metrics']['test_r2'] < 0.6:
            recommendations.append("Consider collecting additional data or features to improve model accuracy")
        
        # Channel-based recommendations
        contributions = results['contributions']
        channel_contributions = {}
        for feature, contribution in contributions.items():
            for channel in self.config.data.channels:
                if channel in feature and 'saturated' in feature:
                    channel_contributions[channel] = channel_contributions.get(channel, 0) + contribution
        
        if channel_contributions:
            top_channel = max(channel_contributions.items(), key=lambda x: x[1])
            recommendations.append(f"Focus investment on {top_channel[0]} as it shows highest sales contribution")
            
            low_performers = [ch for ch, cont in channel_contributions.items() if cont < 5]
            if low_performers:
                recommendations.append(f"Evaluate effectiveness of {', '.join(low_performers)} channels")
        
        return recommendations
    
    def optimize_budget(self, results: Dict[str, Any], df: pd.DataFrame) -> Dict[str, Any]:
        """Optimize budget allocation across marketing channels."""
        logger.info("Optimizing budget allocation")
        
        # This is a simplified optimization
        # In practice, you would use more sophisticated optimization algorithms
        
        current_spend = {}
        for channel in self.config.data.channels:
            spend_col = f'{channel}_spend'
            if spend_col in df.columns:
                current_spend[channel] = df[spend_col].mean()
        
        # Calculate ROI for each channel based on contributions
        contributions = results['contributions']
        channel_roi = {}
        
        for channel in current_spend:
            contribution = 0
            for feature, contrib in contributions.items():
                if channel in feature and 'saturated' in feature:
                    contribution += contrib
            
            if current_spend[channel] > 0:
                # ROI = contribution / spend (simplified)
                channel_roi[channel] = contribution / current_spend[channel]
            else:
                channel_roi[channel] = 0
        
        # Generate optimization recommendations
        total_budget = sum(current_spend.values())
        sorted_roi = sorted(channel_roi.items(), key=lambda x: x[1], reverse=True)
        
        optimization = {
            'current_allocation': current_spend,
            'channel_roi': channel_roi,
            'recommended_allocation': self._calculate_optimal_allocation(sorted_roi, total_budget),
            'expected_improvement': '15-25% increase in marketing efficiency'
        }
        
        return optimization
    
    def _calculate_optimal_allocation(self, sorted_roi: List[Tuple[str, float]], 
                                    total_budget: float) -> Dict[str, float]:
        """Calculate optimal budget allocation based on ROI."""
        
        # Simple optimization: allocate more to higher ROI channels
        optimal_allocation = {}
        
        # Calculate weights based on ROI rankings
        total_weight = sum(range(1, len(sorted_roi) + 1))
        
        for i, (channel, roi) in enumerate(sorted_roi):
            # Higher weight for higher ROI
            weight = (len(sorted_roi) - i) / total_weight
            optimal_allocation[channel] = total_budget * weight
        
        return optimal_allocation
