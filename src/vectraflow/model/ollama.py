import asyncio
from typing import List, Dict, Any, Optional
from ollama import AsyncClient

from vectraflow.constants import DEFAULT_OLLAMA_URL
from vectraflow.model import ModelClient
from vectraflow.model.schema_formatter import OllamaSchemaFormatter


class OllamaClient(ModelClient):
    def __init__(
        self,
        model_name: str,
        base_url: str = DEFAULT_OLLAMA_URL,
    ) -> None:
        self.client = AsyncClient(host=base_url)
        self.model = model_name
        self.schema_formatter = OllamaSchemaFormatter()
        self.default_params = {
            "model": model_name,
            "stream": False,
            "temperature": 0.0,
        }

    async def complete(
        self, system_prompt: str, user_prompt: str, output_schema: Optional[Dict] = None, array_size: Optional[int] = None, **kwargs
    ) -> List[str]:
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": user_prompt})

        # Format schema based on whether it's an array or single object
        if output_schema is not None:
            if array_size is not None and array_size > 1:
                format_schema = self.schema_formatter.format_array_schema(output_schema, array_size)
            else:
                format_schema = self.schema_formatter.format_schema(output_schema)
        else:
            format_schema = None
        
        try:
            response = await self.client.chat(
                model=self.model,
                messages=messages,
                format=format_schema,
                **kwargs
            )
            return [response['message']['content']]
        except Exception as e:
            print(f"An error occurred: {e}. Retrying...")
            raise

    async def complete_batch(
        self, system_prompts: List[str], user_prompts: List[str], output_schema: Optional[Dict] = None, array_sizes: Optional[List[int]] = None, **kwargs
    ) -> List[List[str]]:
        # If array_sizes is provided, use it for per-prompt array sizing
        if array_sizes is not None and len(array_sizes) != len(system_prompts):
            raise ValueError("array_sizes length must match number of prompts")
        
        tasks = []
        for i, (system_prompt, user_prompt) in enumerate(zip(system_prompts, user_prompts)):
            array_size = array_sizes[i] if array_sizes else None
            tasks.append(self.complete(system_prompt, user_prompt, output_schema, array_size))
        
        responses = await asyncio.gather(*tasks)
        return responses 