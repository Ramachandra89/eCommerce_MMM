"""Logging utilities for the Marketing Mix Model project."""

import logging
import sys
from pathlib import Path
from datetime import datetime
from typing import Optional

def setup_logger(
    name: str, 
    log_file: Optional[str] = None, 
    level: int = logging.INFO
) -> logging.Logger:
    """Set up a logger with console and file handlers.
    
    Args:
        name: Name of the logger
        log_file: Path to log file (optional)
        level: Logging level
        
    Returns:
        Configured logger instance
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)
    
    # Clear any existing handlers
    logger.handlers.clear()
    
    # Create formatter
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    # File handler (if log_file is provided)
    if log_file:
        # Create logs directory if it doesn't exist
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    
    return logger

def get_default_log_file() -> str:
    """Get default log file path with timestamp."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    project_root = Path(__file__).parent.parent.parent
    logs_dir = project_root / "logs"
    return str(logs_dir / f"mmm_analysis_{timestamp}.log")

class MMModelLogger:
    """Context manager for MMM analysis logging."""
    
    def __init__(self, name: str = "MMM_Analysis", log_to_file: bool = True):
        """Initialize the logger context.
        
        Args:
            name: Logger name
            log_to_file: Whether to log to file
        """
        self.name = name
        self.log_to_file = log_to_file
        self.logger = None
    
    def __enter__(self) -> logging.Logger:
        """Enter the logging context."""
        log_file = get_default_log_file() if self.log_to_file else None
        self.logger = setup_logger(self.name, log_file)
        return self.logger
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Exit the logging context."""
        if exc_type is not None:
            self.logger.error(f"Error occurred: {exc_val}")
        else:
            self.logger.info("Analysis completed successfully")

# Example usage function
def log_model_performance(logger: logging.Logger, model_name: str, metrics: dict):
    """Log model performance metrics.
    
    Args:
        logger: Logger instance
        model_name: Name of the model
        metrics: Dictionary of performance metrics
    """
    logger.info(f"Model Performance: {model_name}")
    for metric, value in metrics.items():
        logger.info(f"  {metric}: {value:.4f}")
