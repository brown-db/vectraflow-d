"""
Prompt composition utilities for runtime prompt generation.
"""

from typing import Dict, Any, Optional


def compose_prompt(category_cfg: Dict[str, Any], modes_cfg: Dict[str, str], selected_mode: str) -> str:
    """
    Compose a complete prompt by combining category prompt with mode-specific strictness hint.
    
    Args:
        category_cfg: Category configuration dictionary containing the base prompt
        modes_cfg: Modes configuration dictionary mapping mode names to strictness hints
        selected_mode: The mode to use for composition
        
    Returns:
        The composed prompt string
        
    Raises:
        KeyError: If the selected mode is not found in modes_cfg
    """
    if selected_mode not in modes_cfg:
        raise KeyError(f"Mode '{selected_mode}' not found in modes configuration")
    
    base_prompt = category_cfg["prompt"]
    strictness_hint = modes_cfg[selected_mode]
    
    # Compose by appending the strictness hint to the base prompt
    parts = [base_prompt, strictness_hint]
    return "\n".join(parts)


def compose_prompt_from_registry(registry, category: str, mode: Optional[str] = None) -> str:
    """
    Compose a prompt using a PromptRegistry instance.
    
    Args:
        registry: PromptRegistry instance
        category: Name of the category (case-insensitive)
        mode: Mode to use (if None, uses category's default mode)
        
    Returns:
        The composed prompt string
        
    Raises:
        KeyError: If the category or mode is not found
    """
    category_cfg = registry.get_category_config(category)
    
    if mode is None:
        mode = registry.get_mode(category)
    
    return compose_prompt(category_cfg, registry.modes, mode)
