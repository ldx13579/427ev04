import os
import yaml
from typing import Dict, Any, Optional
from pathlib import Path


class Config:
    def __init__(self, config_dict: Dict[str, Any]):
        self._config = config_dict
        self._init_attrs()
    
    def _init_attrs(self):
        for key, value in self._config.items():
            if isinstance(value, dict):
                setattr(self, key, Config(value))
            else:
                setattr(self, key, value)
    
    def to_dict(self) -> Dict[str, Any]:
        return self._config
    
    def __getattr__(self, name: str) -> Any:
        if name in self._config:
            value = self._config[name]
            if isinstance(value, dict):
                return Config(value)
            return value
        raise AttributeError(f"'Config' object has no attribute '{name}'")
    
    def __repr__(self) -> str:
        return f"Config({self._config})"


def get_config(config_path: Optional[str] = None) -> Config:
    if config_path is None:
        config_path = Path(__file__).parent / "config.yaml"
    
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    
    with open(config_path, 'r', encoding='utf-8') as f:
        config_dict = yaml.safe_load(f)
    
    return Config(config_dict)


def update_config(config: Config, updates: Dict[str, Any]) -> Config:
    def update_dict(d: Dict[str, Any], u: Dict[str, Any]) -> Dict[str, Any]:
        for key, value in u.items():
            if isinstance(value, dict) and key in d and isinstance(d[key], dict):
                d[key] = update_dict(d[key], value)
            else:
                d[key] = value
        return d
    
    config_dict = config.to_dict()
    updated_dict = update_dict(config_dict, updates)
    return Config(updated_dict)
