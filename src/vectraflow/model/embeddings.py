import asyncio
import os
from abc import ABC, abstractmethod
from enum import Enum
from typing import List, Optional

# Must be set before tokenizers is imported. SentenceTransformer.encode()
# can fork workers; without this, HuggingFace prints a deadlock warning.
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from openai import AsyncOpenAI
from sentence_transformers import SentenceTransformer

from vectraflow.constants import DEFAULT_OPENAI_EMBEDDING_MODEL, DEFAULT_VLLM_URL, DEFAULT_VLLM_EMBEDDING_URL
from vectraflow.utils import resolve_env_var


class Embedding(ABC):

    @abstractmethod
    async def get_embeddings(self, texts: List[str]) -> List[List[float]]:
        """Retrieve embeddings for a list of input texts."""
        pass

    async def close(self) -> None:
        """Optional async cleanup hook."""
        return None


class EmbeddingType(Enum):
    OPEN_AI = "open-ai"
    SENTENCE_TRANSFORMERS = "sentence_transformers"
    VLLM = "vllm"


class OpenAIEmbedding(Embedding):
    def __init__(self, model_name: Optional[str] = None) -> None:
        api_key = resolve_env_var("OPENAI_API_KEY")
        self.client = AsyncOpenAI(api_key=api_key)
        self.model_name = model_name if model_name else DEFAULT_OPENAI_EMBEDDING_MODEL

    async def get_embeddings(self, texts: List[str]) -> List[List[float]]:
        while True:
            try:
                embeddings = await self.client.embeddings.create(
                    input=texts, model=self.model_name
                )
                return [d.embedding for d in embeddings.data]
            except Exception as e:
                print(f"An error occurred: {e}. Retrying...")

    async def close(self) -> None:
        try:
            await self.client.close()
        except RuntimeError as exc:
            if "Event loop is closed" not in str(exc):
                raise
        except Exception:
            pass


def load_sentence_transformer(model_name: str) -> SentenceTransformer:
    """Load a sentence-transformers model, preferring the local cache.

    Even with the weights already cached, transformers reaches the Hub for
    optional metadata during load, which fails outright on compute nodes that
    have no DNS. Try the cache first and only fall back to a networked load when
    the model genuinely isn't there yet.
    """
    # CPU: the GPUs are occupied by the vLLM completion servers (gpu-memory
    # 0.90). SentenceTransformer would otherwise place MiniLM on CUDA and OOM.
    try:
        return SentenceTransformer(model_name, device="cpu", local_files_only=True)
    except Exception:
        return SentenceTransformer(model_name, device="cpu")


class SentenceTransformerEmbedding(Embedding):
    """Local sentence-transformers encoder. Inference never leaves the machine."""

    def __init__(self, model_name: str) -> None:
        self.model = load_sentence_transformer(model_name)

    async def get_embeddings(self, texts: List[str]) -> List[List[float]]:
        embeddings = self.model.encode(
            texts,
            convert_to_numpy=False,
            show_progress_bar=False,
        )
        # Convert to Python lists of floats
        if hasattr(embeddings, 'tolist'):
            return embeddings.tolist()
        elif hasattr(embeddings, '__iter__'):
            # Handle torch.Tensor or other iterable types
            return [emb.tolist() if hasattr(emb, 'tolist') else list(emb) for emb in embeddings]
        else:
            return embeddings


class VLLMEmbedding(Embedding):
    """vLLM-based embedding client using OpenAI-compatible embeddings API"""

    # e5-base-v2 is BERT-based: hard 512-token limit.
    # Reserve 2 tokens for [CLS] / [SEP], so cap content at 510.
    _MAX_TOKENS = 510

    def __init__(
        self, 
        model_name: Optional[str] = None,
        base_url: str = None,
        *,
        http_client=None,
        request_timeout_s: Optional[float] = None,
        truncate_inputs: bool = True,
        strict_output: bool = False,
    ) -> None:
        # Default to dedicated embedding server URL
        if base_url is None:
            base_url = DEFAULT_VLLM_EMBEDDING_URL
        
        self.client = AsyncOpenAI(
            base_url=base_url,
            api_key="token-abc123",  # vLLM doesn't require real API key
            http_client=http_client,
            **({"timeout": request_timeout_s} if request_timeout_s is not None else {}),
            max_retries=0 if strict_output else 2,
        )
        self.truncate_inputs = truncate_inputs
        self.strict_output = strict_output
        self.model_name = model_name if model_name else "intfloat/e5-base-v2"
        self._tokenizer = None  # lazy-loaded

    def _get_tokenizer(self):
        """Lazy-load the tokenizer once and cache it."""
        if self._tokenizer is None:
            try:
                from transformers import AutoTokenizer
                self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            except Exception:
                self._tokenizer = False  # mark as unavailable
        return self._tokenizer if self._tokenizer is not False else None

    def _truncate(self, texts: List[str]) -> List[str]:
        """Truncate texts to ≤ _MAX_TOKENS using the actual tokenizer.
        Falls back to a conservative char limit if the tokenizer is unavailable."""
        tokenizer = self._get_tokenizer()
        if tokenizer is not None:
            truncated = []
            for text in texts:
                # truncation=True + max_length suppresses the HuggingFace
                # sequence-length warning and clips in one pass.
                ids = tokenizer.encode(
                    text,
                    add_special_tokens=False,
                    truncation=True,
                    max_length=self._MAX_TOKENS,
                )
                # Decode back only if the text was actually clipped
                truncated.append(
                    tokenizer.decode(ids, skip_special_tokens=True)
                    if len(ids) == self._MAX_TOKENS else text
                )
            return truncated
        # Fallback: ~3 chars/token is conservative for financial/technical text
        char_limit = self._MAX_TOKENS * 3
        return [t[:char_limit] for t in texts]

    async def get_embeddings(self, texts: List[str]) -> List[List[float]]:
        """Get embeddings from vLLM server using embeddings API"""
        try:
            response = await self.client.embeddings.create(
                input=self._truncate(texts) if self.truncate_inputs else texts,
                model=self.model_name
            )
            if self.strict_output and [d.index for d in response.data] != list(range(len(texts))):
                raise ValueError("Embedding response order/cardinality mismatch")
            return [d.embedding for d in response.data]
        except Exception as e:
            if not self.strict_output:
                print(f"Error getting vLLM embeddings: {e}")
            raise

    async def close(self) -> None:
        try:
            await self.client.close()
        except RuntimeError as exc:
            if "Event loop is closed" not in str(exc):
                raise
        except Exception:
            pass


class EmbeddingFactory:
    @staticmethod
    def create_client(
        model_type: EmbeddingType,
        embedding_model: Optional[str] = None,
        base_url: Optional[str] = None,
    ) -> Embedding:
        if model_type == EmbeddingType.OPEN_AI:
            return OpenAIEmbedding(embedding_model)
        elif model_type == EmbeddingType.SENTENCE_TRANSFORMERS:
            return SentenceTransformerEmbedding(embedding_model)
        elif model_type == EmbeddingType.VLLM:
            return VLLMEmbedding(embedding_model, base_url)

        raise ValueError(f"Unsupported model type: {model_type}")
