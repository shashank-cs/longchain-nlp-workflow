"""
Configuration management utilities
"""
import yaml
import os
from pathlib import Path
from typing import Dict, Any
from dotenv import load_dotenv

class ConfigManager:
    """Manages configuration loading and environment variables"""

    def __init__(self, config_path: str = "config/config.yaml"):
        self.config_path = Path(config_path)
        self.config = self._load_config()
        load_dotenv()

    def _load_config(self) -> Dict[str, Any]:
        """Load configuration from YAML file"""
        try:
            with open(self.config_path, 'r') as file:
                return yaml.safe_load(file)
        except FileNotFoundError:
            print(f"Config file not found: {self.config_path}")
            return {}

    def get(self, key: str, default: Any = None) -> Any:
        """Get configuration value using dot notation"""
        keys = key.split('.')
        value = self.config

        for k in keys:
            if isinstance(value, dict) and k in value:
                value = value[k]
            else:
                return default

        return value

    def get_api_key(self, service: str) -> str:
        """Get API key from environment variables"""
        key_mapping = {
            'openai': 'OPENAI_API_KEY',
            'langchain': 'LANGCHAIN_API_KEY'
        }

        env_key = key_mapping.get(service.lower())
        if env_key:
            return os.getenv(env_key, "")

        return ""
