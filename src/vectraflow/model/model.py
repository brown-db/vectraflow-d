from abc import ABC, abstractmethod
from enum import Enum
from typing import List, Dict, Any, Optional


class ModelClient(ABC):
    @abstractmethod
    async def complete(
        self, system_prompt: str, user_prompt: str, output_schema: Optional[Dict] = None, array_size: Optional[int] = None, **kwargs
    ) -> List[str]:
        """Method to generate a completion based on the given prompts."""
        pass

    @abstractmethod
    async def complete_batch(
        self, system_prompts: List[str], user_prompts: List[str], output_schema: Optional[Dict] = None, array_sizes: Optional[List[int]] = None, **kwargs
    ) -> List[List[str]]:
        pass


class ModelType(Enum):
    OPEN_AI = "open-ai"
    OLLAMA = "ollama"
    VLLM = "vllm"
    VLLM_JEV = "vllm-jev"
    TRANSFORMER = "Qwen/Qwen2.5-7B-Instruct"
    #TRANSFORMER = "gpt2" # Comment out for testing with Qwen on hakusho, comment in Qwen
    MOCK = "mock"
