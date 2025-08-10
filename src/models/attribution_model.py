"""Attribution modeling for multi-channel marketing analysis."""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
import logging
from datetime import datetime, timedelta

logger = logging.getLogger(__name__)

class AttributionModel:
    """Multi-touch attribution model for marketing channels."""
    
    def __init__(self, config):
        """Initialize Attribution Model with configuration.
        
        Args:
            config: Configuration object
        """
        self.config = config
        self.channels = config.data.channels
        self.attribution_windows = [1, 7, 30]  # 1-day, 7-day, 30-day attribution
        
    def analyze(self, df: pd.DataFrame, mmm_results: Dict[str, Any]) -> Dict[str, Any]:
        """Perform comprehensive attribution analysis.
        
        Args:
            df: DataFrame with marketing and sales data
            mmm_results: Results from Marketing Mix Model
            
        Returns:
            Dictionary containing attribution analysis results
        """
        logger.info("Starting attribution analysis")
        
        # Multi-touch attribution
        mta_results = self._multi_touch_attribution(df)
        
        # Time decay attribution
        time_decay_results = self._time_decay_attribution(df)
        
        # First-touch and last-touch attribution
        simple_attribution = self._simple_attribution(df)
        
        # Compare with MMM results
        model_comparison = self._compare_with_mmm(mta_results, mmm_results)
        
        # Customer journey analysis
        journey_analysis = self._analyze_customer_journey(df)
        
        # Channel interaction effects
        interaction_analysis = self._analyze_channel_interactions(df)
        
        attribution_results = {
            'multi_touch_attribution': mta_results,
            'time_decay_attribution': time_decay_results,
            'simple_attribution': simple_attribution,
            'model_comparison': model_comparison,
            'customer_journey': journey_analysis,
            'channel_interactions': interaction_analysis,
            'summary_insights': self._generate_attribution_insights(mta_results, time_decay_results)
        }
        
        logger.info("Attribution analysis completed")
        return attribution_results
    
    def _multi_touch_attribution(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Perform multi-touch attribution analysis."""
        logger.info("Performing multi-touch attribution")
        
        # Create customer journey touchpoints
        touchpoints = self._create_touchpoint_data(df)
        
        # Calculate attribution weights for each touchpoint
        attribution_weights = {}
        
        for window in self.attribution_windows:
            logger.info(f"Calculating attribution for {window}-day window")
            
            window_attribution = {}
            for channel in self.channels:
                # Calculate contribution based on position and timing
                weight = self._calculate_attribution_weight(touchpoints, channel, window)
                window_attribution[channel] = weight
            
            attribution_weights[f'{window}_day'] = window_attribution
        
        # Calculate incremental lift by channel
        incremental_lift = self._calculate_incremental_lift(df)
        
        return {
            'attribution_weights': attribution_weights,
            'incremental_lift': incremental_lift,
            'total_attributed_sales': self._calculate_total_attributed_sales(df, attribution_weights)
        }
    
    def _create_touchpoint_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create touchpoint data for attribution analysis."""
        
        touchpoints = []
        
        for index, row in df.iterrows():
            date = row['date']
            sales = row['sales']
            
            # Create touchpoints for each active channel
            for channel in self.channels:
                spend_col = f'{channel}_spend'
                if spend_col in df.columns and row[spend_col] > 0:
                    touchpoint = {
                        'date': date,
                        'channel': channel,
                        'spend': row[spend_col],
                        'sales': sales,
                        'touchpoint_order': len(touchpoints) + 1
                    }
                    
                    # Add impression and click data if available
                    impressions_col = f'{channel}_impressions'
                    clicks_col = f'{channel}_clicks'
                    if impressions_col in df.columns:
                        touchpoint['impressions'] = row[impressions_col]
                    if clicks_col in df.columns:
                        touchpoint['clicks'] = row[clicks_col]
                    
                    touchpoints.append(touchpoint)
        
        return pd.DataFrame(touchpoints)
    
    def _calculate_attribution_weight(self, touchpoints: pd.DataFrame, 
                                    channel: str, window_days: int) -> float:
        """Calculate attribution weight for a specific channel and window."""
        
        # Filter touchpoints for the channel
        channel_touchpoints = touchpoints[touchpoints['channel'] == channel]
        
        if len(channel_touchpoints) == 0:
            return 0.0
        
        total_weight = 0.0
        total_sales = touchpoints['sales'].sum()
        
        for _, touchpoint in channel_touchpoints.iterrows():
            # Time decay factor
            days_ago = (touchpoints['date'].max() - touchpoint['date']).days
            if days_ago <= window_days:
                # Exponential decay
                time_decay = np.exp(-days_ago / (window_days / 2))
                
                # Position weight (higher weight for later touchpoints)
                position_weight = touchpoint['touchpoint_order'] / len(channel_touchpoints)
                
                # Spend weight
                spend_weight = touchpoint['spend'] / channel_touchpoints['spend'].sum()
                
                # Combined weight
                weight = time_decay * position_weight * spend_weight * touchpoint['sales']
                total_weight += weight
        
        # Normalize by total sales
        if total_sales > 0:
            return total_weight / total_sales
        else:
            return 0.0
    
    def _time_decay_attribution(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Perform time decay attribution analysis."""
        logger.info("Performing time decay attribution")
        
        time_decay_results = {}
        
        for window in self.attribution_windows:
            channel_attribution = {}
            
            for channel in self.channels:
                spend_col = f'{channel}_spend'
                if spend_col in df.columns:
                    # Calculate time-decayed attribution
                    attribution_score = self._calculate_time_decay_score(
                        df, channel, window
                    )
                    channel_attribution[channel] = attribution_score
            
            time_decay_results[f'{window}_day'] = channel_attribution
        
        return time_decay_results
    
    def _calculate_time_decay_score(self, df: pd.DataFrame, 
                                  channel: str, window_days: int) -> float:
        """Calculate time decay attribution score for a channel."""
        
        spend_col = f'{channel}_spend'
        total_score = 0.0
        
        for i, row in df.iterrows():
            current_sales = row['sales']
            
            # Look back within the attribution window
            start_idx = max(0, i - window_days)
            window_data = df.iloc[start_idx:i+1]
            
            # Calculate decayed influence
            for j, past_row in window_data.iterrows():
                days_ago = i - j
                if past_row[spend_col] > 0:
                    # Exponential decay
                    decay_factor = np.exp(-days_ago / (window_days / 2))
                    influence = past_row[spend_col] * decay_factor
                    total_score += influence * current_sales
        
        return total_score / len(df) if len(df) > 0 else 0.0
    
    def _simple_attribution(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Perform simple first-touch and last-touch attribution."""
        logger.info("Performing simple attribution models")
        
        # First-touch attribution
        first_touch = {}
        last_touch = {}
        
        for channel in self.channels:
            spend_col = f'{channel}_spend'
            if spend_col in df.columns:
                channel_data = df[df[spend_col] > 0]
                
                if len(channel_data) > 0:
                    # First-touch: attribute to earliest activity
                    first_activity = channel_data.iloc[0]
                    first_touch[channel] = first_activity['sales']
                    
                    # Last-touch: attribute to latest activity
                    last_activity = channel_data.iloc[-1]
                    last_touch[channel] = last_activity['sales']
                else:
                    first_touch[channel] = 0.0
                    last_touch[channel] = 0.0
        
        return {
            'first_touch': first_touch,
            'last_touch': last_touch
        }
    
    def _calculate_incremental_lift(self, df: pd.DataFrame) -> Dict[str, float]:
        """Calculate incremental lift for each channel."""
        logger.info("Calculating incremental lift")
        
        incremental_lift = {}
        
        for channel in self.channels:
            spend_col = f'{channel}_spend'
            if spend_col in df.columns:
                # Compare periods with and without spend
                with_spend = df[df[spend_col] > 0]['sales']
                without_spend = df[df[spend_col] == 0]['sales']
                
                if len(with_spend) > 0 and len(without_spend) > 0:
                    lift = (with_spend.mean() - without_spend.mean()) / without_spend.mean()
                    incremental_lift[channel] = lift
                else:
                    incremental_lift[channel] = 0.0
        
        return incremental_lift
    
    def _calculate_total_attributed_sales(self, df: pd.DataFrame, 
                                        attribution_weights: Dict) -> Dict[str, float]:
        """Calculate total attributed sales for each attribution window."""
        
        attributed_sales = {}
        total_sales = df['sales'].sum()
        
        for window, weights in attribution_weights.items():
            window_attributed = {}
            for channel, weight in weights.items():
                window_attributed[channel] = weight * total_sales
            attributed_sales[window] = window_attributed
        
        return attributed_sales
    
    def _compare_with_mmm(self, mta_results: Dict, mmm_results: Dict) -> Dict[str, Any]:
        """Compare attribution results with MMM results."""
        logger.info("Comparing attribution with MMM results")
        
        comparison = {}
        
        # Compare channel contributions
        if 'contributions' in mmm_results:
            mmm_contributions = mmm_results['contributions']
            mta_30day = mta_results['attribution_weights'].get('30_day', {})
            
            channel_comparison = {}
            for channel in self.channels:
                # Get MMM contribution for this channel
                mmm_contrib = 0
                for feature, contrib in mmm_contributions.items():
                    if channel in feature and 'saturated' in feature:
                        mmm_contrib += contrib
                
                # Get MTA contribution
                mta_contrib = mta_30day.get(channel, 0) * 100  # Convert to percentage
                
                channel_comparison[channel] = {
                    'mmm_contribution': mmm_contrib,
                    'mta_contribution': mta_contrib,
                    'difference': abs(mmm_contrib - mta_contrib)
                }
            
            comparison['channel_comparison'] = channel_comparison
        
        return comparison
    
    def _analyze_customer_journey(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Analyze customer journey patterns."""
        logger.info("Analyzing customer journey patterns")
        
        # Calculate journey metrics
        journey_metrics = {}
        
        # Average touchpoints per conversion
        active_channels_per_day = []
        for _, row in df.iterrows():
            active_count = sum(1 for channel in self.channels 
                             if f'{channel}_spend' in df.columns and row[f'{channel}_spend'] > 0)
            active_channels_per_day.append(active_count)
        
        journey_metrics['avg_touchpoints_per_day'] = np.mean(active_channels_per_day)
        
        # Channel sequence patterns
        channel_sequences = self._identify_channel_sequences(df)
        journey_metrics['common_sequences'] = channel_sequences
        
        # Journey length analysis
        journey_lengths = self._calculate_journey_lengths(df)
        journey_metrics['journey_lengths'] = journey_lengths
        
        return journey_metrics
    
    def _identify_channel_sequences(self, df: pd.DataFrame) -> List[str]:
        """Identify common channel sequence patterns."""
        
        sequences = []
        current_sequence = []
        
        for _, row in df.iterrows():
            active_channels = [channel for channel in self.channels 
                             if f'{channel}_spend' in df.columns and row[f'{channel}_spend'] > 0]
            
            if active_channels:
                sequence_str = " -> ".join(sorted(active_channels))
                if sequence_str != (current_sequence[-1] if current_sequence else ""):
                    current_sequence.append(sequence_str)
        
        # Return most common sequences
        from collections import Counter
        sequence_counts = Counter(current_sequence)
        return [seq for seq, count in sequence_counts.most_common(5)]
    
    def _calculate_journey_lengths(self, df: pd.DataFrame) -> Dict[str, float]:
        """Calculate journey length statistics."""
        
        # Simplified journey length calculation
        journey_starts = []
        journey_ends = []
        
        in_journey = False
        journey_start = None
        
        for i, row in df.iterrows():
            has_activity = any(row[f'{channel}_spend'] > 0 for channel in self.channels 
                             if f'{channel}_spend' in df.columns)
            
            if has_activity and not in_journey:
                # Journey starts
                in_journey = True
                journey_start = i
            elif not has_activity and in_journey:
                # Journey ends
                in_journey = False
                if journey_start is not None:
                    journey_length = i - journey_start
                    journey_starts.append(journey_start)
                    journey_ends.append(i)
        
        journey_lengths = [end - start for start, end in zip(journey_starts, journey_ends)]
        
        if journey_lengths:
            return {
                'avg_length': np.mean(journey_lengths),
                'median_length': np.median(journey_lengths),
                'max_length': np.max(journey_lengths)
            }
        else:
            return {'avg_length': 0, 'median_length': 0, 'max_length': 0}
    
    def _analyze_channel_interactions(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Analyze interaction effects between channels."""
        logger.info("Analyzing channel interactions")
        
        interactions = {}
        
        # Calculate correlation between channels
        spend_columns = [f'{channel}_spend' for channel in self.channels 
                        if f'{channel}_spend' in df.columns]
        
        if len(spend_columns) > 1:
            correlation_matrix = df[spend_columns].corr()
            interactions['channel_correlations'] = correlation_matrix.to_dict()
        
        # Synergy analysis
        synergy_effects = self._calculate_synergy_effects(df)
        interactions['synergy_effects'] = synergy_effects
        
        return interactions
    
    def _calculate_synergy_effects(self, df: pd.DataFrame) -> Dict[str, float]:
        """Calculate synergy effects between channel pairs."""
        
        synergy_effects = {}
        
        # Check all channel pairs
        for i, channel1 in enumerate(self.channels):
            for channel2 in self.channels[i+1:]:
                spend_col1 = f'{channel1}_spend'
                spend_col2 = f'{channel2}_spend'
                
                if spend_col1 in df.columns and spend_col2 in df.columns:
                    # Calculate synergy
                    both_active = df[(df[spend_col1] > 0) & (df[spend_col2] > 0)]['sales']
                    only_first = df[(df[spend_col1] > 0) & (df[spend_col2] == 0)]['sales']
                    only_second = df[(df[spend_col1] == 0) & (df[spend_col2] > 0)]['sales']
                    
                    if len(both_active) > 0 and len(only_first) > 0 and len(only_second) > 0:
                        expected = (only_first.mean() + only_second.mean()) / 2
                        actual = both_active.mean()
                        synergy = (actual - expected) / expected if expected > 0 else 0
                        
                        synergy_effects[f'{channel1}_{channel2}'] = synergy
        
        return synergy_effects
    
    def _generate_attribution_insights(self, mta_results: Dict, 
                                     time_decay_results: Dict) -> Dict[str, Any]:
        """Generate actionable insights from attribution analysis."""
        
        insights = {
            'top_performing_channels': [],
            'attribution_consistency': {},
            'optimization_opportunities': []
        }
        
        # Identify top performing channels across different models
        attribution_30day = mta_results['attribution_weights'].get('30_day', {})
        time_decay_30day = time_decay_results.get('30_day', {})
        
        # Combine and rank channels
        combined_scores = {}
        for channel in self.channels:
            mta_score = attribution_30day.get(channel, 0)
            td_score = time_decay_30day.get(channel, 0)
            combined_scores[channel] = (mta_score + td_score) / 2
        
        # Sort by performance
        sorted_channels = sorted(combined_scores.items(), key=lambda x: x[1], reverse=True)
        insights['top_performing_channels'] = [ch for ch, score in sorted_channels[:3]]
        
        # Check consistency across models
        for channel in self.channels:
            mta_score = attribution_30day.get(channel, 0)
            td_score = time_decay_30day.get(channel, 0)
            
            if mta_score > 0 and td_score > 0:
                consistency = 1 - abs(mta_score - td_score) / max(mta_score, td_score)
                insights['attribution_consistency'][channel] = consistency
        
        # Generate optimization opportunities
        if sorted_channels:
            top_channel = sorted_channels[0][0]
            insights['optimization_opportunities'].append(
                f"Increase investment in {top_channel} for highest attribution impact"
            )
            
            if len(sorted_channels) > 1:
                bottom_channel = sorted_channels[-1][0]
                insights['optimization_opportunities'].append(
                    f"Review effectiveness of {bottom_channel} channel"
                )
        
        return insights
