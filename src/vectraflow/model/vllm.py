import asyncio
import json
from typing import List, Dict, Any, Optional, Tuple

import httpx
from openai import AsyncOpenAI

from vectraflow.model import ModelClient
from vectraflow.model.schema_formatter import VLLMSchemaFormatter
from vectraflow.constants import DEFAULT_VLLM_URL, USE_STRUCTURED_OUTPUT


class VLLMClient(ModelClient):
    def __init__(
        self,
        model_name: str,
        base_url: str = DEFAULT_VLLM_URL,
        *,
        request_timeout_s: float = 120.0,
        max_connections: int = 64,
        max_keepalive_connections: int = 64,
    ) -> None:
        self.base_url = base_url
        # Single pooled HTTP client (keep-alive) reused across all calls
        self._http_client = httpx.AsyncClient(
            timeout=httpx.Timeout(request_timeout_s),
            limits=httpx.Limits(
                max_connections=max_connections,
                max_keepalive_connections=max_keepalive_connections,
            ),
            headers={"Connection": "keep-alive"},
            http2=False,  # keep simple; vLLM HTTP/1.1 is typical
        )

        # OpenAI client reusing the pooled httpx client
        self.client = AsyncOpenAI(
            base_url=base_url,
            api_key="token-abc123",
            http_client=self._http_client,
        )

        self.model = model_name
        self.schema_formatter = VLLMSchemaFormatter()
        self.default_params = {
            "model": model_name,
            "stream": False,
            "temperature": 0.0,
            "max_tokens": 512,  # Increased for better structured output generation
        }

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        await self.close()

    async def close(self) -> None:
        """Close the OpenAI client and underlying HTTP pool to free sockets/FDs."""
        try:
            await self.client.close()
        except RuntimeError as exc:
            if "Event loop is closed" not in str(exc):
                raise
        except Exception:
            # Let http client close attempt handle remaining cleanup
            pass

        try:
            await self._http_client.aclose()
        except RuntimeError as exc:
            if "Event loop is closed" not in str(exc):
                raise
        except Exception:
            pass

    def _chat_messages(self, system_prompt: str, user_prompt: str) -> List[Dict[str, str]]:
        """Build OpenAI-style messages for vLLM chat/completions.

        Gemma 2 (and some other templates) reject role=system when applying the HF
        chat template on the server — merge instructions into the user turn.
        """
        model_id = (self.model or "").lower()
        if "gemma" in model_id:
            if system_prompt and system_prompt.strip():
                user_text = f"{system_prompt.strip()}\n\n{user_prompt}"
            else:
                user_text = user_prompt
            return [{"role": "user", "content": user_text}]
        messages: List[Dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": user_prompt})
        return messages

    async def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        output_schema: Optional[Dict] = None,
        array_size: Optional[int] = None,
        **kwargs
    ) -> Tuple[List[str], Dict[str, int]]:
        messages = self._chat_messages(system_prompt, user_prompt)

        params = {**self.default_params, "messages": messages}

        # Add structured output schema if provided and enabled
        if output_schema is not None and USE_STRUCTURED_OUTPUT:
            if array_size is not None:
                # ALWAYS use array schema for experimental consistency (even when array_size=1)
                formatted_schema = self.schema_formatter.format_array_schema(output_schema, array_size)
            else:
                # Use single object schema only when no array_size specified
                formatted_schema = self.schema_formatter.format_schema(output_schema)

            if formatted_schema is not None:
                params["response_format"] = formatted_schema

        params.update(kwargs)
        if "qwen3" in (self.model or "").lower():
            extra = dict(params.get("extra_body") or {})
            extra["chat_template_kwargs"] = {"enable_thinking": False}
            params["extra_body"] = extra

        try:
            # Use chat completions endpoint instead of legacy completions
            response = await self.client.chat.completions.create(**params)

            # Extract token usage information
            token_usage = {}
            if hasattr(response, 'usage') and response.usage:
                token_usage = {
                    'prompt_tokens': getattr(response.usage, 'prompt_tokens', 0),
                    'completion_tokens': getattr(response.usage, 'completion_tokens', 0),
                    'total_tokens': getattr(response.usage, 'total_tokens', 0)
                }

            responses = [choice.message.content for choice in response.choices]
            return responses, token_usage
        except Exception as e:
            print(f"An error occurred with VLLM at {self.base_url} model={self.model}: {str(e)}")
            raise

    async def complete_batch(
        self,
        system_prompts: List[str],
        user_prompts: List[str],
        output_schema: Optional[Dict] = None,
        array_sizes: Optional[List[int]] = None,
        **kwargs
    ) -> Tuple[List[List[str]], List[Dict[str, int]]]:
        # If array_sizes is provided, use it for per-prompt array sizing
        if array_sizes is not None and len(array_sizes) != len(system_prompts):
            raise ValueError("array_sizes length must match number of prompts")

        # Remove array_size from kwargs if present to avoid duplicate argument error
        kwargs_cleaned = {k: v for k, v in kwargs.items() if k != 'array_size'}

        tasks = []
        for i, (system_prompt, user_prompt) in enumerate(zip(system_prompts, user_prompts)):
            array_size = array_sizes[i] if array_sizes else kwargs.get('array_size')
            tasks.append(self.complete(system_prompt, user_prompt, output_schema, array_size, **kwargs_cleaned))

        # NOTE: this runs all tasks you schedule here; consider chunking if you ever hit memory pressure.
        responses = await asyncio.gather(*tasks)

        # Separate completions and token usage
        completions = [response[0] for response in responses]
        token_usage = [response[1] for response in responses]

        return completions, token_usage
