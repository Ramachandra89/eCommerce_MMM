<!-- Use this file to provide workspace-specific custom instructions to Copilot. For more details, visit https://code.visualstudio.com/docs/copilot/copilot-customization#_use-a-githubcopilotinstructionsmd-file -->

# Marketing Analytics and Attribution Modeling Project

## Context
This is a comprehensive Marketing Mix Modeling (MMM) and attribution analysis project for an eCommerce brand. The project focuses on quantifying the impact of digital marketing channels (Google, Meta, TikTok) on sales performance.

## Key Technologies and Libraries
- **Data Science Stack**: pandas, numpy, scikit-learn, statsmodels
- **Visualization**: matplotlib, seaborn, plotly
- **Marketing Mix Modeling**: pymc, arviz for Bayesian modeling
- **Time Series**: pmdarima for forecasting
- **Database**: sqlalchemy for data connections

## Project Conventions

### Code Style
- Follow PEP 8 for Python code formatting
- Use type hints for function parameters and return values
- Include comprehensive docstrings for all functions and classes
- Use descriptive variable names that reflect marketing terminology

### Data Analysis Patterns
- Always include exploratory data analysis before modeling
- Implement proper train/validation/test splits for time series data
- Use cross-validation appropriate for time series (TimeSeriesSplit)
- Include statistical significance testing for marketing lift analysis

### Marketing-Specific Guidelines
- **Adstock Transformation**: Implement geometric and Weibull adstock functions
- **Saturation Curves**: Use Hill transformation for diminishing returns modeling
- **Attribution Windows**: Consider 1-day, 7-day, and 30-day attribution windows
- **Seasonality**: Always account for weekly, monthly, and holiday patterns
- **Control Variables**: Include macro-economic factors and competitive activity

### File Organization
- Keep raw data immutable in `data/raw/`
- Save all processed datasets with clear naming conventions (date_process_description.csv)
- Store model artifacts in versioned subdirectories
- Generate reproducible reports with timestamps

### Model Development
- Always establish baseline models before complex implementations
- Use Bayesian approaches for uncertainty quantification in MMM
- Implement proper hyperparameter tuning with marketing domain constraints
- Validate models with holdout periods and business logic checks

### Visualization Standards
- Create publication-ready plots with proper titles, labels, and legends
- Use consistent color schemes for marketing channels across all visualizations
- Include confidence intervals and statistical significance indicators
- Generate both static reports and interactive dashboards

### Business Context
- Always translate statistical results into business impact (revenue, ROI, efficiency)
- Provide actionable recommendations with specific budget allocation guidance
- Include scenario analysis and sensitivity testing
- Consider practical implementation constraints in recommendations

When generating code, prioritize:
1. Statistical rigor and proper methodology
2. Clear business interpretation of results
3. Reproducible and well-documented analysis
4. Scalable code that can handle larger datasets
5. Integration capabilities with common marketing analytics tools
