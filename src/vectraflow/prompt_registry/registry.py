"""
Prompt registry for loading and managing YAML-based prompt configurations.
"""

import yaml
import pathlib
from typing import Dict, Any, Optional


class PromptRegistry:
    """
    Registry for loading and managing prompt configurations from YAML files.
    
    Supports versioning, default modes, and category-based prompt retrieval.
    """
    
    def __init__(self, path: str):
        """
        Initialize the prompt registry from a YAML configuration file.
        
        Args:
            path: Path to the YAML configuration file
        """
        self._cfg = yaml.safe_load(pathlib.Path(path).read_text())
        self._by_name = {c["name"].lower(): c for c in self._cfg["categories"]}
    
    @property
    def version(self) -> str:
        """Get the version of the prompt configuration."""
        return self._cfg.get("version", "0.0.0")
    
    @property
    def default_mode(self) -> str:
        """Get the default mode for prompt composition."""
        return self._cfg.get("default_mode", "balanced")
    
    @property
    def modes(self) -> Dict[str, str]:
        """Get the available modes configuration."""
        return self._cfg.get("modes", {})
    
    @property
    def categories(self) -> Dict[str, Any]:
        """Get all categories configuration."""
        return self._by_name
    
    def get_prompt(self, category: str) -> str:
        """
        Get the base prompt for a specific category.
        
        Args:
            category: Name of the category (case-insensitive)
            
        Returns:
            The prompt string for the category
            
        Raises:
            KeyError: If the category is not found
        """
        return self._by_name[category.lower()]["prompt"]
    
    def get_category_config(self, category: str) -> Dict[str, Any]:
        """
        Get the full configuration for a specific category.
        
        Args:
            category: Name of the category (case-insensitive)
            
        Returns:
            The category configuration dictionary
            
        Raises:
            KeyError: If the category is not found
        """
        return self._by_name[category.lower()]
    
    def get_mode(self, category: str) -> str:
        """
        Get the mode for a specific category, falling back to default if not specified.
        
        Args:
            category: Name of the category (case-insensitive)
            
        Returns:
            The mode string for the category
        """
        category_cfg = self.get_category_config(category)
        return category_cfg.get("mode", self.default_mode)
    
    def get_output_contract(self, category: str) -> str:
        """
        Get the output contract for a specific category.
        
        Args:
            category: Name of the category (case-insensitive)
            
        Returns:
            The output contract string
        """
        category_cfg = self.get_category_config(category)
        return category_cfg.get("output_contract", "TEXT")
    
    def list_categories(self) -> list:
        """
        Get a list of all available category names.
        
        Returns:
            List of category names
        """
        return list(self._by_name.keys())
    
    def has_category(self, category: str) -> bool:
        """
        Check if a category exists in the registry.
        
        Args:
            category: Name of the category (case-insensitive)
            
        Returns:
            True if the category exists, False otherwise
        """
        return category.lower() in self._by_name
