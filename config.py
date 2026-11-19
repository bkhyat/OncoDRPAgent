"""
Centralized Configuration Manager for Multi-Agent Precision Oncology Framework.
Loads settings with the following priority:
1. Runtime overrides explicitly passed in code / CLI.
2. config.yaml file in project root.
3. .env file in project root.
4. OS environment variables.
5. Default fallback values.
"""

import os
import yaml
import logging
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
CONFIG_YAML_PATH = os.path.join(PROJECT_ROOT, "config.yaml")
DOTENV_PATH = os.path.join(PROJECT_ROOT, ".env")


def _parse_dotenv(dotenv_path: str) -> Dict[str, str]:
    """Lightweight .env parser without requiring external python-dotenv package."""
    env_vars = {}
    if not os.path.isfile(dotenv_path):
        return env_vars

    try:
        with open(dotenv_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                if "=" in line:
                    key, val = line.split("=", 1)
                    key = key.strip()
                    val = val.strip().strip("'\"")
                    if key:
                        env_vars[key] = val
    except Exception as e:
        logger.warning(f"Could not read .env at {dotenv_path}: {e}")
    return env_vars


class Config:
    """Singleton configuration manager providing easy dot-notation and dict-like access."""

    def __init__(self, yaml_path: Optional[str] = None, env_path: Optional[str] = None):
        self.yaml_path = yaml_path or CONFIG_YAML_PATH
        self.env_path = env_path or DOTENV_PATH
        self._raw_yaml: Dict[str, Any] = {}
        self._dotenv_vars: Dict[str, str] = {}
        self.reload()

    def reload(self) -> None:
        """Reloads settings from .env and config.yaml files."""
        # 1. Load .env
        self._dotenv_vars = _parse_dotenv(self.env_path)
        # Populate os.environ if not already present
        for k, v in self._dotenv_vars.items():
            if k not in os.environ and v:
                os.environ[k] = v

        # 2. Load config.yaml
        if os.path.isfile(self.yaml_path):
            try:
                with open(self.yaml_path, "r", encoding="utf-8") as f:
                    data = yaml.safe_load(f)
                    self._raw_yaml = data if isinstance(data, dict) else {}
            except Exception as e:
                logger.warning(f"Could not load config.yaml from {self.yaml_path}: {e}")
                self._raw_yaml = {}
        else:
            self._raw_yaml = {}

    def get(self, key_path: str, default: Any = None) -> Any:
        """
        Retrieves a nested configuration value using dot notation (e.g. 'llm.ollama.model').
        Checks:
        1. config.yaml nested dictionary
        2. Uppercase environment variable representation (e.g. 'LLM_OLLAMA_MODEL' or mapping)
        3. Default fallback
        """
        parts = key_path.split(".")
        val: Any = self._raw_yaml
        found_in_yaml = True

        for part in parts:
            if isinstance(val, dict) and part in val:
                val = val[part]
            else:
                found_in_yaml = False
                break

        if found_in_yaml and val is not None:
            return val

        # Check .env / os.environ mapping
        env_key = "_".join(parts).upper()
        if env_key in os.environ:
            return self._cast_bool(os.environ[env_key])
        if env_key in self._dotenv_vars:
            return self._cast_bool(self._dotenv_vars[env_key])

        return default

    @staticmethod
    def _cast_bool(val: Any) -> Any:
        if isinstance(val, str):
            if val.strip().lower() in ("true", "1", "yes", "on"):
                return True
            if val.strip().lower() in ("false", "0", "no", "off"):
                return False
        return val

    # Convenience properties for common settings
    @property
    def verbose(self) -> bool:
        """Verbose mode flag. Default: False. If True, prints prompts & responses in LLM calls."""
        # Check runtime.verbose, then verbose in YAML, then VERBOSE in env
        val = self.get("runtime.verbose", None)
        if val is None:
            val = self.get("verbose", None)
        if val is None:
            val = os.getenv("VERBOSE", "false")
        return bool(self._cast_bool(val))

    @property
    def provider(self) -> str:
        """LLM provider: 'ollama' or 'gemini'."""
        val = os.getenv("LLM_PROVIDER") or self.get("llm.provider", "ollama")
        return str(val).strip().lower()

    @property
    def temperature(self) -> float:
        """LLM temperature."""
        try:
            return float(self.get("llm.temperature", 0.2))
        except (ValueError, TypeError):
            return 0.2

    @property
    def ollama_base_url(self) -> str:
        """Ollama server base URL."""
        return os.getenv("OLLAMA_BASE_URL") or self.get("llm.ollama.base_url", "http://localhost:11434")

    @property
    def ollama_model(self) -> str:
        """Ollama model name."""
        return os.getenv("OLLAMA_MODEL") or self.get("llm.ollama.model", "llama3.2:1b")

    @property
    def gemini_api_key(self) -> str:
        """Google Gemini API Key."""
        return os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or self.get("llm.gemini.api_key", "")

    @property
    def gemini_model(self) -> str:
        """Google Gemini model name."""
        return os.getenv("GEMINI_MODEL") or self.get("llm.gemini.model", "gemini-1.5-flash")

    def set_verbose(self, enabled: bool) -> None:
        """Dynamically toggles verbose mode."""
        if "runtime" not in self._raw_yaml:
            self._raw_yaml["runtime"] = {}
        self._raw_yaml["runtime"]["verbose"] = bool(enabled)
        os.environ["VERBOSE"] = str(bool(enabled)).lower()

    def set_provider(self, provider: str) -> None:
        """Sets active LLM provider."""
        p = str(provider).strip().lower()
        if "llm" not in self._raw_yaml:
            self._raw_yaml["llm"] = {}
        self._raw_yaml["llm"]["provider"] = p
        os.environ["LLM_PROVIDER"] = p

    def set_ollama_model(self, model_name: str) -> None:
        """Sets active Ollama model."""
        m = str(model_name).strip()
        if "llm" not in self._raw_yaml:
            self._raw_yaml["llm"] = {}
        if "ollama" not in self._raw_yaml["llm"]:
            self._raw_yaml["llm"]["ollama"] = {}
        self._raw_yaml["llm"]["ollama"]["model"] = m
        os.environ["OLLAMA_MODEL"] = m

    def set_gemini_api_key(self, api_key: str) -> None:
        """Sets Gemini API Key."""
        key = str(api_key).strip()
        if "llm" not in self._raw_yaml:
            self._raw_yaml["llm"] = {}
        if "gemini" not in self._raw_yaml["llm"]:
            self._raw_yaml["llm"]["gemini"] = {}
        self._raw_yaml["llm"]["gemini"]["api_key"] = key
        os.environ["GEMINI_API_KEY"] = key

    def to_dict(self) -> Dict[str, Any]:
        """Returns consolidated configuration dictionary."""
        return {
            "provider": self.provider,
            "verbose": self.verbose,
            "temperature": self.temperature,
            "ollama": {
                "base_url": self.ollama_base_url,
                "model": self.ollama_model
            },
            "gemini": {
                "model": self.gemini_model,
                "api_key_set": bool(self.gemini_api_key)
            }
        }


# Global singleton instance
config = Config()


def get_config() -> Config:
    """Returns the global configuration singleton."""
    return config
