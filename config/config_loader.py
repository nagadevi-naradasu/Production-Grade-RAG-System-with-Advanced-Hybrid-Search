"""Configuration loader with environment variable override support."""

import os
import yaml
from pathlib import Path
from typing import Any, Dict, Optional
from dotenv import load_dotenv

# Load environment variables
load_dotenv()


class Config:
    """Singleton configuration class."""
    
    _instance: Optional['Config'] = None
    _config: Dict[str, Any] = {}
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance
    
    def __init__(self):
        if not self._config:
            self.load_config()
    
    def load_config(self, config_path: Optional[str] = None):
        """Load configuration from YAML file with environment variable overrides."""
        if config_path is None:
            # Default to config.yaml in config directory
            config_path = Path(__file__).parent / "config.yaml"
        
        with open(config_path, 'r') as f:
            self._config = yaml.safe_load(f)
        
        # Apply environment variable overrides
        self._apply_env_overrides()
    
    def _apply_env_overrides(self):
        """Apply environment variable overrides to configuration."""
        # Model overrides
        if os.getenv("EMBEDDING_MODEL"):
            self._config["models"]["embedding_model"] = os.getenv("EMBEDDING_MODEL")
        if os.getenv("CROSS_ENCODER_MODEL"):
            self._config["models"]["cross_encoder_model"] = os.getenv("CROSS_ENCODER_MODEL")
        if os.getenv("QUERY_TRANSFORMER_MODEL"):
            self._config["models"]["query_transformer_model"] = os.getenv("QUERY_TRANSFORMER_MODEL")
        
        # Retrieval overrides
        if os.getenv("DENSE_TOP_K"):
            self._config["retrieval"]["dense_top_k"] = int(os.getenv("DENSE_TOP_K"))
        if os.getenv("SPARSE_TOP_K"):
            self._config["retrieval"]["sparse_top_k"] = int(os.getenv("SPARSE_TOP_K"))
        if os.getenv("RRF_CONSTANT"):
            self._config["retrieval"]["rrf_constant"] = int(os.getenv("RRF_CONSTANT"))
        
        # Feature flags
        if os.getenv("RERANKING_ENABLED"):
            self._config["reranking"]["enabled"] = os.getenv("RERANKING_ENABLED").lower() == "true"
        if os.getenv("QUERY_TRANSFORMATION_ENABLED"):
            self._config["query_transformation"]["enabled"] = os.getenv("QUERY_TRANSFORMATION_ENABLED").lower() == "true"
        
        # API overrides
        if os.getenv("API_HOST"):
            self._config["api"]["host"] = os.getenv("API_HOST")
        if os.getenv("API_PORT"):
            self._config["api"]["port"] = int(os.getenv("API_PORT"))
    
    def get(self, key_path: str, default: Any = None) -> Any:
        """
        Get configuration value using dot notation.
        
        Args:
            key_path: Dot-separated path to config value (e.g., "models.embedding_model")
            default: Default value if key not found
            
        Returns:
            Configuration value
        """
        keys = key_path.split('.')
        value = self._config
        
        for key in keys:
            if isinstance(value, dict) and key in value:
                value = value[key]
            else:
                return default
        
        return value
    
    def get_all(self) -> Dict[str, Any]:
        """Get entire configuration dictionary."""
        return self._config.copy()
    
    def update(self, key_path: str, value: Any):
        """
        Update configuration value using dot notation.
        
        Args:
            key_path: Dot-separated path to config value
            value: New value to set
        """
        keys = key_path.split('.')
        config = self._config
        
        for key in keys[:-1]:
            if key not in config:
                config[key] = {}
            config = config[key]
        
        config[keys[-1]] = value


# Global configuration instance
config = Config()


def get_config() -> Config:
    """Get global configuration instance."""
    return config


if __name__ == "__main__":
    # Test configuration loading
    cfg = get_config()
    print("Configuration loaded successfully!")
    print(f"Embedding model: {cfg.get('models.embedding_model')}")
    print(f"Dense top-k: {cfg.get('retrieval.dense_top_k')}")
    print(f"Re-ranking enabled: {cfg.get('reranking.enabled')}")
