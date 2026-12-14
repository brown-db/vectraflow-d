import asyncio
from typing import List, Dict, Any, Optional

from openai import AsyncOpenAI

from vectraflow.model import ModelClient
from vectraflow.utils import resolve_env_var
from vectraflow.model.schema_formatter import OpenAISchemaFormatter
from vectraflow.constants import USE_STRUCTURED_OUTPUT


class OpenAIClient(ModelClient):
    def __init__(
        self,
        completion_model: str,
    ) -> None:
        api_key = resolve_env_var("OPENAI_API_KEY")
        self.client = AsyncOpenAI(api_key=api_key)
        self.completion_model = completion_model
        # Per-request timeout: prevents one stuck call from blocking the whole pipeline (e.g. fused map_topk)
        self.timeout: float = 120.0
        self.max_retries: int = 3
        self.default_params = {
            "model": completion_model,
            "seed": 42,          # best-effort reproducibility
            "max_completion_tokens": 2048,
        }
        # gpt-5.x rejects temperature other than the default (1).
        if completion_model.startswith("gpt-5"):
            self.default_params["reasoning_effort"] = "low"
        else:
            self.default_params["temperature"] = 0.0
        self.schema_formatter = OpenAISchemaFormatter()

    async def complete(
        self, system_prompt: str, user_prompt: str, output_schema: Optional[Dict] = None, array_size: Optional[int] = None, **kwargs
    ) -> tuple[List[str], Dict[str, int]]:
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": user_prompt})
        
        params = {**self.default_params}
        
        # Structured output: use the wrapped {"results": [...]} array schema
        # whenever array_size is set (including 1). Financial prompts ask for a
        # JSON array; forcing a bare object makes mini/Qwen emit '[' then stall.
        if output_schema is not None and USE_STRUCTURED_OUTPUT:
            if array_size is not None:
                formatted_schema = self.schema_formatter.format_array_schema(output_schema, array_size)
            else:
                formatted_schema = self.schema_formatter.format_schema(output_schema)
            
            params["response_format"] = {
                "type": "json_schema",
                "json_schema": formatted_schema
            }
        params.update(kwargs)
        
        last_error = None
        for attempt in range(self.max_retries):
            try:
                response = await self.client.chat.completions.create(
                    messages=messages,
                    timeout=self.timeout,
                    **params,
                )
                
                # Extract token usage information
                token_usage = {}
                if hasattr(response, 'usage') and response.usage:
                    token_usage = {
                        'prompt_tokens': getattr(response.usage, 'prompt_tokens', 0),
                        'completion_tokens': getattr(response.usage, 'completion_tokens', 0),
                        'total_tokens': getattr(response.usage, 'total_tokens', 0)
                    }
                
                responses = [c.message.content for c in response.choices]
                return responses, token_usage
            except Exception as e:
                last_error = e
                if attempt < self.max_retries - 1:
                    print(f"An error occurred: {e}. Retrying ({attempt + 1}/{self.max_retries})...")
                else:
                    print(f"An error occurred: {e}. Max retries ({self.max_retries}) reached.")
                    raise last_error

    async def complete_batch(
        self, system_prompts: List[str], user_prompts: List[str], output_schema: Optional[Dict] = None, array_sizes: Optional[List[int]] = None, **kwargs
    ) -> tuple[List[List[str]], List[Dict[str, int]]]:
        # If array_sizes is provided, use it for per-prompt array sizing
        if array_sizes is not None and len(array_sizes) != len(system_prompts):
            raise ValueError("array_sizes length must match number of prompts")
        
        tasks = []
        for i, (system_prompt, user_prompt) in enumerate(zip(system_prompts, user_prompts)):
            array_size = array_sizes[i] if array_sizes else None
            tasks.append(self.complete(system_prompt, user_prompt, output_schema, array_size))
        
        responses = await asyncio.gather(*tasks)
        
        # Separate completions and token usage
        completions = [response[0] for response in responses]
        token_usage = [response[1] for response in responses]
        
        return completions, token_usage
