"""
Configuration utilities for the ML Classification System.
Handles saving/loading configuration and model metadata.
"""

import json
import os
from dataclasses import dataclass, asdict, field
from typing import List, Optional, Dict, Any


@dataclass
class ModelConfig:
    """Configuration for a trained model."""
    name: str
    feature_columns: List[str]
    target_column: str
    model_type: str
    preprocessing: Dict[str, Any] = field(default_factory=dict)
    metrics: Dict[str, Any] = field(default_factory=dict)
    created_at: str = ""
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary."""
        return asdict(self)
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'ModelConfig':
        """Create config from dictionary."""
        return cls(**data)


def save_config(config: ModelConfig, path: str) -> None:
    """
    Save configuration to a JSON file.
    
    Args:
        config: ModelConfig object to save
        path: File path to save to
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(config.to_dict(), f, indent=2)


def load_config(path: str) -> ModelConfig:
    """
    Load configuration from a JSON file.
    
    Args:
        path: File path to load from
        
    Returns:
        ModelConfig object
    """
    with open(path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return ModelConfig.from_dict(data)


def get_models_dir() -> str:
    """Get the models directory path, creating it if needed."""
    models_dir = os.path.join(os.path.dirname(__file__), 'models')
    os.makedirs(models_dir, exist_ok=True)
    return models_dir
