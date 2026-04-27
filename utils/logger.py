import logging
import os
from pathlib import Path
from typing import Optional, Dict, Any
from collections import defaultdict


def get_logger(
    name: str = 'srgan',
    log_dir: Optional[str] = None,
    log_level: int = logging.INFO
) -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(log_level)
    
    if logger.handlers:
        return logger
    
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    console_handler = logging.StreamHandler()
    console_handler.setLevel(log_level)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    if log_dir is not None:
        log_dir = Path(log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
        
        file_handler = logging.FileHandler(log_dir / 'train.log')
        file_handler.setLevel(log_level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    
    return logger


class AverageMeter:
    def __init__(self):
        self.reset()
    
    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0
    
    def update(self, val: float, n: int = 1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count
    
    def __str__(self):
        return f'{self.val:.4f} ({self.avg:.4f})'


class MetricTracker:
    def __init__(self):
        self.metrics = defaultdict(AverageMeter)
    
    def update(self, metrics_dict: Dict[str, float], n: int = 1):
        for key, value in metrics_dict.items():
            self.metrics[key].update(value, n)
    
    def reset(self):
        for meter in self.metrics.values():
            meter.reset()
    
    def get_averages(self) -> Dict[str, float]:
        return {key: meter.avg for key, meter in self.metrics.items()}
    
    def __str__(self):
        return ', '.join([f'{k}: {v.avg:.4f}' for k, v in self.metrics.items()])
