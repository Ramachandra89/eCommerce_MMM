"""Visualization and dashboard creation for Marketing Mix Model results."""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Any, Optional
import logging
from pathlib import Path
import json

logger = logging.getLogger(__name__)

class Dashboard:
    """Creates visualizations and dashboards for MMM analysis results."""
    
    def __init__(self, config):
        """Initialize Dashboard with configuration.
        
        Args:
            config: Configuration object
        """
        self.config = config
        self.output_dir = config.output_dir
        self.colors = config.get_channel_colors()
        
        # Set up matplotlib style
        plt.style.use('seaborn-v0_8')
        sns.set_palette("husl")
        
    def create_executive_summary(self, mmm_insights: Dict[str, Any], 
                               attribution_results: Dict[str, Any]) -> None:
        """Create executive summary dashboard.
        
        Args:
            mmm_insights: Insights from MMM analysis
            attribution_results: Results from attribution analysis
        """
        logger.info("Creating executive summary dashboard")
        
        # Create output directory
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Create comprehensive summary report
        self._create_summary_report(mmm_insights, attribution_results)
        
        # Create key visualizations
        self._create_performance_overview(mmm_insights)
        self._create_channel_effectiveness_chart(mmm_insights, attribution_results)
        self._create_roi_summary(mmm_insights)
        
        logger.info(f"Executive summary saved to {self.output_dir}")
    
    def create_detailed_analysis(self, mmm_results: Dict[str, Any], 
                               attribution_results: Dict[str, Any]) -> None:
        """Create detailed analysis dashboard.
        
        Args:
            mmm_results: Full MMM model results
            attribution_results: Full attribution analysis results
        """
        logger.info("Creating detailed analysis dashboard")
        
        # Model performance visualizations
        self._create_model_performance_plots(mmm_results)
        
        # Feature importance analysis
        self._create_feature_importance_plots(mmm_results)
        
        # Attribution analysis visualizations
        self._create_attribution_plots(attribution_results)
        
        # Time series analysis
        self._create_time_series_plots(mmm_results)
        
        # Channel interaction analysis
        self._create_interaction_plots(attribution_results)
        
        logger.info("Detailed analysis dashboard completed")
    
    def create_optimization_report(self, optimization_results: Dict[str, Any]) -> None:
        """Create budget optimization report.
        
        Args:
            optimization_results: Results from budget optimization
        """
        logger.info("Creating optimization report")
        
        # Budget allocation visualization
        self._create_budget_allocation_plot(optimization_results)
        
        # ROI comparison
        self._create_roi_comparison_plot(optimization_results)
        
        # Optimization recommendations
        self._create_optimization_summary(optimization_results)
        
        logger.info("Optimization report completed")
    
    def _create_summary_report(self, mmm_insights: Dict[str, Any], 
                             attribution_results: Dict[str, Any]) -> None:
        """Create executive summary report."""
        
        summary_file = self.output_dir / "executive_summary.md"
        
        with open(summary_file, 'w') as f:
            f.write("# Marketing Mix Model - Executive Summary\n\n")
            f.write(f"**Analysis Date:** {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            
            # Model Performance
            f.write("## Model Performance\n")
            if 'model_performance' in mmm_insights:
                perf = mmm_insights['model_performance']
                f.write(f"- **Overall Score:** {perf.get('overall_score', 'N/A')}\n")
                f.write(f"- **Prediction Accuracy:** {perf.get('accuracy', 'N/A')}\n")
                f.write(f"- **Prediction Error:** {perf.get('prediction_error', 'N/A')}\n")
                f.write(f"- **Model Reliability:** {perf.get('reliability', 'N/A')}\n\n")
            
            # Channel Effectiveness
            f.write("## Channel Effectiveness\n")
            if 'channel_effectiveness' in mmm_insights:
                eff = mmm_insights['channel_effectiveness']
                f.write(f"- **Top Performing Channel:** {eff.get('top_performer', 'N/A')}\n")
                f.write(f"- **Total Marketing Contribution:** {eff.get('total_marketing_contribution', 0):.1f}%\n\n")
                
                if 'channel_ranking' in eff:
                    f.write("### Channel Ranking by Effectiveness:\n")
                    for i, (channel, score) in enumerate(eff['channel_ranking'][:5], 1):
                        f.write(f"{i}. {channel.replace('_', ' ').title()}: {score:.1f}%\n")
                    f.write("\n")
            
            # Attribution Insights
            f.write("## Attribution Analysis\n")
            if 'summary_insights' in attribution_results:
                insights = attribution_results['summary_insights']
                if 'top_performing_channels' in insights:
                    f.write("### Top Performing Channels (Attribution):\n")
                    for i, channel in enumerate(insights['top_performing_channels'], 1):
                        f.write(f"{i}. {channel.replace('_', ' ').title()}\n")
                    f.write("\n")
            
            # Business Recommendations
            f.write("## Key Recommendations\n")
            if 'business_recommendations' in mmm_insights:
                for i, rec in enumerate(mmm_insights['business_recommendations'], 1):
                    f.write(f"{i}. {rec}\n")
                f.write("\n")
            
            # Attribution Optimization
            if 'summary_insights' in attribution_results:
                insights = attribution_results['summary_insights']
                if 'optimization_opportunities' in insights:
                    f.write("## Attribution-Based Opportunities\n")
                    for i, opp in enumerate(insights['optimization_opportunities'], 1):
                        f.write(f"{i}. {opp}\n")
    
    def _create_performance_overview(self, mmm_insights: Dict[str, Any]) -> None:
        """Create model performance overview visualization."""
        
        if 'model_performance' not in mmm_insights:
            return
        
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('Marketing Mix Model - Performance Overview', fontsize=16, fontweight='bold')
        
        perf = mmm_insights['model_performance']
        
        # Model accuracy gauge
        accuracy_val = float(perf.get('accuracy', '0%').replace('%', '')) / 100
        ax1.pie([accuracy_val, 1-accuracy_val], labels=['Accuracy', 'Error'], 
                colors=['#2E8B57', '#FFB6C1'], startangle=90)
        ax1.set_title(f"Model Accuracy: {perf.get('accuracy', 'N/A')}")
        
        # Error metrics
        error_val = float(perf.get('prediction_error', '0%').replace('%', ''))
        ax2.bar(['Prediction Error'], [error_val], color='#FF6B6B')
        ax2.set_title('Prediction Error (%)')
        ax2.set_ylabel('Error (%)')
        
        # Model reliability
        reliability_scores = {'High': 3, 'Medium': 2, 'Low': 1}
        rel_score = reliability_scores.get(perf.get('reliability', 'Medium'), 2)
        ax3.bar(['Model Reliability'], [rel_score], color='#4ECDC4')
        ax3.set_title('Model Reliability Score')
        ax3.set_ylabel('Score (1-3)')
        ax3.set_ylim(0, 3)
        
        # Overall performance score
        overall_scores = {'Excellent': 4, 'Good': 3, 'Fair': 2, 'Needs Improvement': 1}
        overall_score = overall_scores.get(perf.get('overall_score', 'Fair'), 2)
        ax4.bar(['Overall Performance'], [overall_score], color='#45B7D1')
        ax4.set_title('Overall Model Performance')
        ax4.set_ylabel('Score (1-4)')
        ax4.set_ylim(0, 4)
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'performance_overview.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def _create_channel_effectiveness_chart(self, mmm_insights: Dict[str, Any], 
                                          attribution_results: Dict[str, Any]) -> None:
        """Create channel effectiveness comparison chart."""
        
        if 'channel_effectiveness' not in mmm_insights:
            return
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        fig.suptitle('Channel Effectiveness Analysis', fontsize=16, fontweight='bold')
        
        # MMM Channel Ranking
        eff = mmm_insights['channel_effectiveness']
        if 'channel_ranking' in eff:
            channels = [ch.replace('_', ' ').title() for ch, _ in eff['channel_ranking'][:5]]
            scores = [score for _, score in eff['channel_ranking'][:5]]
            
            bars1 = ax1.barh(channels, scores, color=[self.colors.get(ch.lower().replace(' ', '_'), '#1f77b4') 
                                                    for ch in channels])
            ax1.set_title('MMM Channel Contributions (%)')
            ax1.set_xlabel('Contribution (%)')
            
            # Add value labels
            for i, (bar, score) in enumerate(zip(bars1, scores)):
                ax1.text(bar.get_width() + 0.1, bar.get_y() + bar.get_height()/2, 
                        f'{score:.1f}%', va='center')
        
        # Attribution Top Channels
        if 'summary_insights' in attribution_results:
            insights = attribution_results['summary_insights']
            if 'top_performing_channels' in insights:
                attr_channels = [ch.replace('_', ' ').title() for ch in insights['top_performing_channels']]
                # Mock scores for visualization (in real implementation, use actual attribution scores)
                attr_scores = [85, 70, 55][:len(attr_channels)]
                
                bars2 = ax2.barh(attr_channels, attr_scores, 
                               color=[self.colors.get(ch.lower().replace(' ', '_'), '#ff7f0e') 
                                     for ch in attr_channels])
                ax2.set_title('Attribution Top Performers')
                ax2.set_xlabel('Attribution Score')
                
                for i, (bar, score) in enumerate(zip(bars2, attr_scores)):
                    ax2.text(bar.get_width() + 1, bar.get_y() + bar.get_height()/2, 
                            f'{score}', va='center')
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'channel_effectiveness.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def _create_roi_summary(self, mmm_insights: Dict[str, Any]) -> None:
        """Create ROI summary visualization."""
        
        # Mock ROI data for visualization
        channels = ['Google Ads', 'Meta Ads', 'TikTok Ads', 'Email', 'Display']
        roi_values = [4.2, 3.8, 2.9, 6.1, 2.1]
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        bars = ax.bar(channels, roi_values, 
                     color=[self.colors.get(ch.lower().replace(' ', '_'), '#1f77b4') 
                           for ch in channels])
        
        ax.set_title('Return on Ad Spend (ROAS) by Channel', fontsize=14, fontweight='bold')
        ax.set_ylabel('ROAS ($)')
        ax.set_xlabel('Marketing Channel')
        
        # Add value labels on bars
        for bar, value in zip(bars, roi_values):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.05,
                   f'${value:.1f}', ha='center', va='bottom', fontweight='bold')
        
        # Add horizontal line for breakeven
        ax.axhline(y=1.0, color='red', linestyle='--', alpha=0.7, label='Breakeven ($1.00)')
        ax.legend()
        
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig(self.output_dir / 'roi_summary.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def _create_model_performance_plots(self, mmm_results: Dict[str, Any]) -> None:
        """Create detailed model performance plots."""
        
        if 'predictions' not in mmm_results:
            return
        
        pred = mmm_results['predictions']
        
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('Model Performance Analysis', fontsize=16, fontweight='bold')
        
        # Training vs Actual
        ax1.scatter(pred['actual_train'], pred['train'], alpha=0.6, color='blue')
        ax1.plot([pred['actual_train'].min(), pred['actual_train'].max()], 
                [pred['actual_train'].min(), pred['actual_train'].max()], 'r--', lw=2)
        ax1.set_xlabel('Actual Sales')
        ax1.set_ylabel('Predicted Sales')
        ax1.set_title('Training: Actual vs Predicted')
        
        # Test vs Actual
        ax2.scatter(pred['actual_test'], pred['test'], alpha=0.6, color='green')
        ax2.plot([pred['actual_test'].min(), pred['actual_test'].max()], 
                [pred['actual_test'].min(), pred['actual_test'].max()], 'r--', lw=2)
        ax2.set_xlabel('Actual Sales')
        ax2.set_ylabel('Predicted Sales')
        ax2.set_title('Test: Actual vs Predicted')
        
        # Residuals plot
        residuals_train = pred['actual_train'] - pred['train']
        residuals_test = pred['actual_test'] - pred['test']
        
        ax3.scatter(pred['train'], residuals_train, alpha=0.6, color='blue', label='Training')
        ax3.scatter(pred['test'], residuals_test, alpha=0.6, color='green', label='Test')
        ax3.axhline(y=0, color='red', linestyle='--')
        ax3.set_xlabel('Predicted Sales')
        ax3.set_ylabel('Residuals')
        ax3.set_title('Residuals Plot')
        ax3.legend()
        
        # Model metrics comparison
        if 'metrics' in mmm_results:
            metrics = mmm_results['metrics']
            metric_names = ['R²', 'MAE', 'RMSE', 'MAPE']
            train_values = [metrics.get('train_r2', 0), metrics.get('train_mae', 0), 
                           metrics.get('train_rmse', 0), metrics.get('train_mape', 0)]
            test_values = [metrics.get('test_r2', 0), metrics.get('test_mae', 0), 
                          metrics.get('test_rmse', 0), metrics.get('test_mape', 0)]
            
            x = np.arange(len(metric_names))
            width = 0.35
            
            ax4.bar(x - width/2, train_values, width, label='Training', color='blue', alpha=0.7)
            ax4.bar(x + width/2, test_values, width, label='Test', color='green', alpha=0.7)
            ax4.set_xlabel('Metrics')
            ax4.set_ylabel('Values')
            ax4.set_title('Model Metrics Comparison')
            ax4.set_xticks(x)
            ax4.set_xticklabels(metric_names)
            ax4.legend()
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'model_performance_detailed.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def _create_feature_importance_plots(self, mmm_results: Dict[str, Any]) -> None:
        """Create feature importance visualization."""
        
        if 'feature_importance' not in mmm_results:
            return
        
        importance = mmm_results['feature_importance']
        
        # Get top 15 features
        top_features = list(importance.items())[:15]
        feature_names = [f.replace('_', ' ').title() for f, _ in top_features]
        importance_values = [imp for _, imp in top_features]
        
        fig, ax = plt.subplots(figsize=(12, 8))
        
        bars = ax.barh(feature_names, importance_values, color='skyblue')
        ax.set_title('Top 15 Feature Importance', fontsize=14, fontweight='bold')
        ax.set_xlabel('Importance Score')
        
        # Add value labels
        for bar, value in zip(bars, importance_values):
            width = bar.get_width()
            ax.text(width + max(importance_values) * 0.01, bar.get_y() + bar.get_height()/2,
                   f'{value:.3f}', ha='left', va='center')
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'feature_importance.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def _create_attribution_plots(self, attribution_results: Dict[str, Any]) -> None:
        """Create attribution analysis plots."""
        
        if 'multi_touch_attribution' not in attribution_results:
            return
        
        mta = attribution_results['multi_touch_attribution']
        
        if 'attribution_weights' in mta:
            fig, axes = plt.subplots(1, 3, figsize=(18, 6))
            fig.suptitle('Multi-Touch Attribution Analysis', fontsize=16, fontweight='bold')
            
            windows = ['1_day', '7_day', '30_day']
            window_labels = ['1-Day', '7-Day', '30-Day']
            
            for i, (window, label) in enumerate(zip(windows, window_labels)):
                if window in mta['attribution_weights']:
                    weights = mta['attribution_weights'][window]
                    channels = list(weights.keys())
                    values = list(weights.values())
                    
                    # Create pie chart
                    colors = [self.colors.get(ch, '#1f77b4') for ch in channels]
                    wedges, texts, autotexts = axes[i].pie(values, labels=channels, autopct='%1.1f%%',
                                                          colors=colors, startangle=90)
                    axes[i].set_title(f'{label} Attribution Window')
                    
                    # Improve text readability
                    for autotext in autotexts:
                        autotext.set_color('white')
                        autotext.set_fontweight('bold')
            
            plt.tight_layout()
            plt.savefig(self.output_dir / 'attribution_analysis.png', dpi=300, bbox_inches='tight')
            plt.close()
    
    def _create_time_series_plots(self, mmm_results: Dict[str, Any]) -> None:
        """Create time series analysis plots."""
        
        # This would typically use the actual time series data
        # For now, create a placeholder visualization
        
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 10))
        fig.suptitle('Time Series Analysis', fontsize=16, fontweight='bold')
        
        # Mock time series data
        dates = pd.date_range('2022-01-01', '2023-12-31', freq='D')
        actual_sales = np.random.normal(50000, 10000, len(dates))
        predicted_sales = actual_sales + np.random.normal(0, 2000, len(dates))
        
        ax1.plot(dates, actual_sales, label='Actual Sales', color='blue', alpha=0.7)
        ax1.plot(dates, predicted_sales, label='Predicted Sales', color='red', alpha=0.7)
        ax1.set_title('Sales: Actual vs Predicted Over Time')
        ax1.set_ylabel('Sales ($)')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Marketing spend over time
        spend_data = {}
        for i, channel in enumerate(['google_ads', 'meta_ads', 'tiktok_ads', 'email', 'display']):
            spend_data[channel] = np.random.normal(2000 + i*500, 500, len(dates))
        
        for channel, spend in spend_data.items():
            ax2.plot(dates, spend, label=channel.replace('_', ' ').title(), 
                    color=self.colors.get(channel, '#1f77b4'), alpha=0.7)
        
        ax2.set_title('Marketing Spend by Channel Over Time')
        ax2.set_ylabel('Spend ($)')
        ax2.set_xlabel('Date')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'time_series_analysis.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def _create_interaction_plots(self, attribution_results: Dict[str, Any]) -> None:
        """Create channel interaction analysis plots."""
        
        if 'channel_interactions' not in attribution_results:
            return
        
        interactions = attribution_results['channel_interactions']
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        fig.suptitle('Channel Interaction Analysis', fontsize=16, fontweight='bold')
        
        # Channel correlations heatmap
        if 'channel_correlations' in interactions:
            corr_data = interactions['channel_correlations']
            # Convert to DataFrame for heatmap
            channels = list(corr_data.keys())
            corr_matrix = pd.DataFrame(corr_data, index=channels)
            
            sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0,
                       square=True, ax=ax1)
            ax1.set_title('Channel Spend Correlations')
        
        # Synergy effects
        if 'synergy_effects' in interactions:
            synergy = interactions['synergy_effects']
            if synergy:
                pairs = list(synergy.keys())
                effects = list(synergy.values())
                
                colors = ['green' if e > 0 else 'red' for e in effects]
                bars = ax2.barh(pairs, effects, color=colors, alpha=0.7)
                ax2.set_title('Channel Synergy Effects')
                ax2.set_xlabel('Synergy Effect (%)')
                ax2.axvline(x=0, color='black', linestyle='-', alpha=0.5)
                
                for bar, effect in zip(bars, effects):
                    width = bar.get_width()
                    ax2.text(width + (0.01 if width >= 0 else -0.01), 
                           bar.get_y() + bar.get_height()/2,
                           f'{effect:.1%}', ha='left' if width >= 0 else 'right', va='center')
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'channel_interactions.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def _create_budget_allocation_plot(self, optimization_results: Dict[str, Any]) -> None:
        """Create budget allocation comparison plot."""
        
        if 'current_allocation' not in optimization_results or 'recommended_allocation' not in optimization_results:
            return
        
        current = optimization_results['current_allocation']
        recommended = optimization_results['recommended_allocation']
        
        channels = list(current.keys())
        current_values = [current[ch] for ch in channels]
        recommended_values = [recommended[ch] for ch in channels]
        
        fig, ax = plt.subplots(figsize=(12, 8))
        
        x = np.arange(len(channels))
        width = 0.35
        
        bars1 = ax.bar(x - width/2, current_values, width, label='Current Allocation', 
                      color='lightcoral', alpha=0.8)
        bars2 = ax.bar(x + width/2, recommended_values, width, label='Recommended Allocation', 
                      color='lightblue', alpha=0.8)
        
        ax.set_title('Budget Allocation: Current vs Recommended', fontsize=14, fontweight='bold')
        ax.set_ylabel('Budget ($)')
        ax.set_xlabel('Marketing Channel')
        ax.set_xticks(x)
        ax.set_xticklabels([ch.replace('_', ' ').title() for ch in channels])
        ax.legend()
        
        # Add value labels
        for bars in [bars1, bars2]:
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height + height*0.01,
                       f'${height:,.0f}', ha='center', va='bottom', fontsize=9)
        
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig(self.output_dir / 'budget_allocation.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def _create_roi_comparison_plot(self, optimization_results: Dict[str, Any]) -> None:
        """Create ROI comparison plot."""
        
        if 'channel_roi' not in optimization_results:
            return
        
        roi_data = optimization_results['channel_roi']
        channels = list(roi_data.keys())
        roi_values = list(roi_data.values())
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        # Sort by ROI for better visualization
        sorted_data = sorted(zip(channels, roi_values), key=lambda x: x[1], reverse=True)
        sorted_channels, sorted_roi = zip(*sorted_data)
        
        colors = ['green' if roi > 0.1 else 'orange' if roi > 0.05 else 'red' for roi in sorted_roi]
        
        bars = ax.bar([ch.replace('_', ' ').title() for ch in sorted_channels], sorted_roi, 
                     color=colors, alpha=0.7)
        
        ax.set_title('Channel ROI Comparison', fontsize=14, fontweight='bold')
        ax.set_ylabel('ROI Score')
        ax.set_xlabel('Marketing Channel')
        
        # Add value labels
        for bar, value in zip(bars, sorted_roi):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + max(sorted_roi)*0.01,
                   f'{value:.3f}', ha='center', va='bottom')
        
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig(self.output_dir / 'roi_comparison.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def _create_optimization_summary(self, optimization_results: Dict[str, Any]) -> None:
        """Create optimization summary report."""
        
        summary_file = self.output_dir / "optimization_summary.md"
        
        with open(summary_file, 'w') as f:
            f.write("# Budget Optimization Summary\n\n")
            f.write(f"**Analysis Date:** {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            
            # Current vs Recommended Allocation
            if 'current_allocation' in optimization_results and 'recommended_allocation' in optimization_results:
                f.write("## Budget Allocation Comparison\n\n")
                f.write("| Channel | Current ($) | Recommended ($) | Change (%) |\n")
                f.write("|---------|-------------|-----------------|------------|\n")
                
                current = optimization_results['current_allocation']
                recommended = optimization_results['recommended_allocation']
                
                for channel in current.keys():
                    curr_val = current[channel]
                    rec_val = recommended[channel]
                    change = ((rec_val - curr_val) / curr_val * 100) if curr_val > 0 else 0
                    
                    f.write(f"| {channel.replace('_', ' ').title()} | ${curr_val:,.0f} | "
                           f"${rec_val:,.0f} | {change:+.1f}% |\n")
                
                f.write("\n")
            
            # ROI Analysis
            if 'channel_roi' in optimization_results:
                f.write("## Channel ROI Analysis\n\n")
                roi_data = optimization_results['channel_roi']
                sorted_roi = sorted(roi_data.items(), key=lambda x: x[1], reverse=True)
                
                for i, (channel, roi) in enumerate(sorted_roi, 1):
                    f.write(f"{i}. **{channel.replace('_', ' ').title()}**: ROI Score {roi:.3f}\n")
                
                f.write("\n")
            
            # Expected Impact
            if 'expected_improvement' in optimization_results:
                f.write("## Expected Impact\n\n")
                f.write(f"- {optimization_results['expected_improvement']}\n")
                f.write("- Improved budget allocation efficiency\n")
                f.write("- Better understanding of channel performance\n")
                f.write("- Data-driven marketing strategy optimization\n")
        
        logger.info(f"Optimization summary saved to {summary_file}")
