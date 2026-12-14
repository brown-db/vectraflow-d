import os
from enum import Enum

# name of generated id column
DEFAULT_ID_COL = "__id__"
# number of prompts sent to LLM together
DEFAULT_PROMPT_BATCH_SIZE = 1
# number of input tuples merged into one prompt
DEFAULT_TUPLE_BATCH_SIZE = 1
# operator output queue size limit
DEFAULT_QUEUE_SIZE = 1500  # Increased to handle datasets + termination signals
# execution timeout in seconds
DEFAULT_EXECUTION_TIMEOUT = 300.0

# default OPENAI settings
DEFAULT_OPENAI_COMPLETION_MODEL = "gpt-4o-mini"
# DEFAULT_OPENAI_COMPLETION_MODEL = "gpt-4o"
# default OLLAMA settings
DEFAULT_OLLAMA_COMPLETION_MODEL = "gemma2:2b"
DEFAULT_OLLAMA_URL = "http://localhost:11434"
# default VLLM settings
DEFAULT_VLLM_COMPLETION_MODEL = "Qwen/Qwen2.5-7B-Instruct"
# DEFAULT_VLLM_COMPLETION_MODEL = "mistralai/Mistral-7B-Instruct-v0.1"
# DEFAULT_VLLM_COMPLETION_MODEL = "Qwen/Qwen2.5-14B-Instruct-AWQ"
# HuggingFace ids served by `vllm/server.sh --multi`, in port order
# (8000, 8001, 8002). Qwen2.5-7B shares its GPU with Open-Jev-2B.
VLLM_COMPLETION_MODELS = (
    "Qwen/Qwen2.5-7B-Instruct",
    "Qwen/Qwen2.5-14B-Instruct-AWQ",
    # Ungated Instruct mirror of Llama-3.1-8B (official meta-llama/* is gated).
    "unsloth/Meta-Llama-3.1-8B-Instruct",
)
# default MOCK model
DEFAULT_MOCK_MODEL = "mock"
DEFAULT_VLLM_URL = "http://localhost:8000/v1"
# vLLM Jev decision server (POST /v1/systemone). Override: VLLM_JEV_BASE_URL=http://host:8795
DEFAULT_VLLM_JEV_URL = "http://localhost:8795"
DEFAULT_VLLM_JEV_MODEL = "ZefanCai/Open-Jev-2B"
# Legacy: vLLM-based embedding server (used by MIDE experiments).
# Financial pipeline uses local sentence-transformers instead.
DEFAULT_VLLM_EMBEDDING_URL = "http://localhost:8001/v1"
# Override at runtime: export VLLM_BASE_URL=http://host:port/v1
# Must include /v1 so requests hit .../v1/chat/completions (OpenAI-compatible API).
# DEFAULT_VLLM_URL = "http://10.116.52.7:8000/v1"
# default embedding models
DEFAULT_OPENAI_EMBEDDING_MODEL = "text-embedding-ada-002"
DEFAULT_SENTENCE_TRANSFORMER_EMBEDDING_MODEL = "all-MiniLM-L6-v2"
# whether to use structured output (constraint decoding)
USE_STRUCTURED_OUTPUT = True

DEFAULT_MOCK_TIME_PER_CALL = 0.100 # 100 ms, default time for mocking LLM call

class OpType(str, Enum):
    AGG = "aggregate"
    FILTER = "filter"
    FORWARD = "forward"
    GROUPBY = "group_by"
    MAP = "map"
    SCAN = "scan"
    SOURCE = "source"
    TOPK = "topk"
    FUSED = "fused"

class BatchingStrategy(str, Enum):
    STRICT = "strict"          # Process prompts in fixed size batches
    GREEDY = "greedy"         # Adaptively process maximum available prompts to optimize GPU utilization

# Global batching strategy for all operators
BATCHING_STRATEGY = BatchingStrategy.STRICT

class TupleBatchingMode(str, Enum):
    ORIGINAL = "original"      # Standard tuple batching: send T tuples in one LLM call
    OSB = "osb"                # Online Similarity-aware Batching: cluster T tuples by
                               # semantic similarity, send one LLM call per sub-group

DEFAULT_TUPLE_BATCHING_MODE = TupleBatchingMode.OSB

# OSB hyperparameters
DEFAULT_OSB_TAU_PERCENTILE = 0.2   # Percentile of pairwise cosine distances for cluster threshold
DEFAULT_OSB_MIN_CLUSTER_SIZE = 5   # Minimum tuples per LLM call (clusters below this are merged)
# Maximum number of concurrent LLM requests to prevent resource exhaustion
MAX_REQUESTS = 50

class ExecutionMode(str, Enum):
    SEQUENTIAL = "sequential"  # Operators run one after another
    PIPELINED = "pipelined"   # Operators run concurrently with data flowing through