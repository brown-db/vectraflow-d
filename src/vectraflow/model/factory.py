import atexit
import json
import logging
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Dict, Iterable, List, Optional

import vectraflow.constants as constants

logger = logging.getLogger(__name__)
from vectraflow.model.model import ModelClient, ModelType
from vectraflow.model.open_ai import OpenAIClient
from vectraflow.model.ollama import OllamaClient
from vectraflow.model.vllm import VLLMClient
from vectraflow.model.jev import create_jev_client
from vectraflow.model.mock import MockClient
from vectraflow.model.transformer import TransformerClient


_VLLM_ENV_FILE = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "vllm", ".env"
)


def _load_vllm_env_file() -> None:
    """Copy routing written by ``server.sh --multi`` into the process env."""
    try:
        with open(_VLLM_ENV_FILE) as fh:
            for line in fh:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, value = line.split("=", 1)
                key = key.strip()
                value = value.strip().strip('"').strip("'")
                if key in {"VLLM_MODEL_URLS", "VLLM_JEV_BASE_URL"} and value and not os.environ.get(key):
                    os.environ[key] = value
    except FileNotFoundError:
        return


# Server roots whose /reset_prefix_cache returned 404. Later probes skip them.
_PREFIX_RESET_UNSUPPORTED: set = set()


def _vllm_server_root(url: str) -> str:
    root = (url or "").strip().rstrip("/")
    if root.endswith("/v1"):
        root = root[:-3]
    return root


def reset_vllm_prefix_caches(
    urls: Optional[Iterable[str]] = None,
    timeout: float = 10.0,
) -> Dict[str, bool]:
    """POST ``/reset_prefix_cache`` on each vLLM server root.

    OpenAI base URLs may end in ``/v1``; the dev endpoint is on the server
    root and requires ``VLLM_SERVER_DEV_MODE=1``. Duplicate URLs hit a server
    once. A 404 is remembered so later probes do not retry it. Connection
    failures return False and are not cached.
    """
    if urls is None:
        urls = list(parse_vllm_model_urls().values())
    roots: List[str] = []
    seen = set()
    for url in urls:
        root = _vllm_server_root(url)
        if not root or root in seen:
            continue
        seen.add(root)
        roots.append(root)

    results: Dict[str, bool] = {}
    for root in roots:
        if root in _PREFIX_RESET_UNSUPPORTED:
            results[root] = False
            continue
        endpoint = root + "/reset_prefix_cache"
        try:
            req = urllib.request.Request(endpoint, data=b"", method="POST")
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                results[root] = 200 <= getattr(resp, "status", 200) < 300
        except urllib.error.HTTPError as exc:
            results[root] = False
            if exc.code == 404 and root not in _PREFIX_RESET_UNSUPPORTED:
                _PREFIX_RESET_UNSUPPORTED.add(root)
                print(
                    f"vLLM at {root} has no /reset_prefix_cache. "
                    "Start the server with VLLM_SERVER_DEV_MODE=1."
                )
        except (urllib.error.URLError, TimeoutError, OSError):
            results[root] = False
    return results


def _read_env_file() -> str:
    """Read ``VLLM_MODEL_URLS`` from the env file written by ``server.sh``."""
    try:
        with open(_VLLM_ENV_FILE) as fh:
            for line in fh:
                line = line.strip()
                if line.startswith("VLLM_MODEL_URLS="):
                    return line.split("=", 1)[1].strip().strip('"').strip("'")
    except FileNotFoundError:
        pass
    return ""


def parse_vllm_model_urls(spec: Optional[str] = None) -> Dict[str, str]:
    """Parse ``VLLM_MODEL_URLS``: ``model=url,model=url``.

    Sources (first non-empty wins):
      1. Explicit ``spec`` argument
      2. ``VLLM_MODEL_URLS`` environment variable
      3. ``vllm/.env`` file written by ``server.sh --multi``
    """
    if spec is not None:
        raw = spec
    else:
        raw = os.environ.get("VLLM_MODEL_URLS", "") or _read_env_file()
    mapping: Dict[str, str] = {}
    for part in raw.split(","):
        part = part.strip()
        if not part or "=" not in part:
            continue
        model, url = part.split("=", 1)
        model = model.strip()
        url = url.strip()
        if model and url:
            mapping[model] = url
    return mapping


def _is_local_vllm_url(url: str) -> bool:
    host = (urllib.parse.urlparse(url).hostname or "").lower()
    return host in {"localhost", "127.0.0.1", "::1"}


def _local_server_for_model(model: str) -> Optional[str]:
    """URL of a localhost vLLM that is actually serving ``model``."""
    n_models = max(len(constants.VLLM_COMPLETION_MODELS), 1)
    discovered = _discover_local_vllm_urls(8000, n_models)
    for served_id, url in discovered.items():
        if _vllm_serves_model(model, [served_id]):
            return url
    return None


def resolve_vllm_base_url(completion_model: Optional[str] = None) -> str:
    """Resolve the vLLM base URL for a completion model.

    Precedence:
      1. ``VLLM_MODEL_URLS`` entry for this model
      2. ``VLLM_BASE_URL`` (existing single-server override)
      3. ``DEFAULT_VLLM_URL``

    A localhost candidate that is up but serving a different model is not
    used. Sending the request there is a 404 (``The model does not exist``)
    and the probe records zero throughput. The call is sent to whichever
    local server actually has this model.
    """
    model = completion_model or constants.DEFAULT_VLLM_COMPLETION_MODEL
    model_urls = parse_vllm_model_urls()
    mapped = model_urls.get(model)
    if mapped:
        candidate = mapped
    else:
        if model_urls:
            logger.warning(
                "Model %r not in VLLM_MODEL_URLS; using default URL. Known: %s",
                model,
                ", ".join(model_urls.keys()),
            )
        candidate = os.environ.get("VLLM_BASE_URL", constants.DEFAULT_VLLM_URL)

    if not _is_local_vllm_url(candidate):
        return candidate
    served = _vllm_models_at_url(candidate, timeout=0.5)
    if served is None or _vllm_serves_model(model, served):
        return candidate
    found = _local_server_for_model(model)
    if found and found.rstrip("/") != candidate.rstrip("/"):
        print(
            f"   vLLM at {candidate} serves {served}, not {model}; using {found}"
        )
        return found
    return candidate


def plan_vllm_instances(
    models: Optional[Iterable[str]] = None,
    start_port: int = 8000,
    skip_ports: Optional[Iterable[int]] = None,
    gpu_ids: Optional[List[int]] = None,
) -> List[dict]:
    """Plan one vLLM process per unique model (not per operator).

    Operators that share a model share the instance. Distinct models get
    distinct ports and GPUs so they can run concurrently. Embeddings use
    local sentence-transformers (CPU), so all GPUs are available for
    completion models.
    """
    if models is None:
        ordered = list(constants.VLLM_COMPLETION_MODELS)
    else:
        ordered = []
        for model in models:
            if model and model not in ordered:
                ordered.append(model)

    skip = set(skip_ports) if skip_ports is not None else set()
    if gpu_ids is None:
        gpu_ids = list(range(max(len(ordered), 1)))

    port = start_port
    plan: List[dict] = []
    for i, model in enumerate(ordered):
        while port in skip:
            port += 1
        gpu = gpu_ids[i] if i < len(gpu_ids) else gpu_ids[-1]
        plan.append({
            "model": model,
            "port": port,
            "gpu": gpu,
            "url": f"http://localhost:{port}/v1",
        })
        port += 1
    return plan


def format_vllm_model_urls(plan: List[dict]) -> str:
    return ",".join(f"{item['model']}={item['url']}" for item in plan)


def format_vllm_plan_lines(plan: List[dict]) -> str:
    """One ``model|port|gpu|url`` line per instance, for ``server.sh``."""
    return "\n".join(
        f"{item['model']}|{item['port']}|{item['gpu']}|{item['url']}" for item in plan
    )


_STARTED_VLLM_PROCS: List[subprocess.Popen] = []


def _dtype_for_vllm_model(model: str) -> str:
    if "gemma" in model.lower():
        return "bfloat16"
    return "float16"


def _vllm_models_at_url(base_url: str, timeout: float = 5.0) -> Optional[List[str]]:
    url = f"{base_url.rstrip('/')}/models"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            data = json.loads(resp.read())
            return [m["id"] for m in data.get("data", [])]
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError):
        return None


def _vllm_serves_model(expected: str, served_ids: List[str]) -> bool:
    if expected in served_ids:
        return True
    expected_tail = expected.rsplit("/", 1)[-1]
    return any(s.rsplit("/", 1)[-1] == expected_tail for s in served_ids)


def _tcp_port_open(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.5)
        return sock.connect_ex((host, port)) == 0


def _discover_local_vllm_urls(
    start_port: int,
    n_models: int,
    extra_ports: int = 4,
) -> Dict[str, str]:
    """Map served model id → OpenAI base URL for reachable localhost servers."""
    found: Dict[str, str] = {}
    last_port = start_port + n_models + extra_ports
    for port in range(start_port, last_port):
        base_url = f"http://localhost:{port}/v1"
        served = _vllm_models_at_url(base_url)
        if not served:
            continue
        for model_id in served:
            found[model_id] = base_url
    return found


def _write_vllm_env(urls_spec: str) -> None:
    os.environ["VLLM_MODEL_URLS"] = urls_spec
    try:
        with open(_VLLM_ENV_FILE, "w") as fh:
            fh.write(f"VLLM_MODEL_URLS={urls_spec}\n")
        print(f"   Wrote {_VLLM_ENV_FILE} (client routing)")
    except OSError as exc:
        logger.warning("Could not write %s: %s", _VLLM_ENV_FILE, exc)


def _terminate_started_vllm() -> None:
    for proc in _STARTED_VLLM_PROCS:
        if proc.poll() is None:
            proc.terminate()
    for proc in _STARTED_VLLM_PROCS:
        if proc.poll() is None:
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()


def _launch_vllm_server(
    model: str,
    port: int,
    gpu: int,
    gpu_memory_utilization: float,
) -> subprocess.Popen:
    log_dir = os.path.join(os.path.dirname(_VLLM_ENV_FILE), "logs")
    os.makedirs(log_dir, exist_ok=True)
    safe_name = model.replace("/", "_")
    log_path = os.path.join(log_dir, f"vllm_{safe_name}_gpu{gpu}_p{port}.log")
    log_fh = open(log_path, "a")

    dtype = _dtype_for_vllm_model(model)
    cmd = [
        sys.executable,
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        model,
        "--host",
        "0.0.0.0",
        "--port",
        str(port),
        "--dtype",
        dtype,
        "--gpu-memory-utilization",
        str(gpu_memory_utilization),
        "--tensor-parallel-size",
        "1",
        "--scheduling-policy",
        "fcfs",
        "--enable-prefix-caching",
        "--max-num-batched-tokens",
        "16384",
        "--max-model-len",
        "8192",
        "--max-num-seqs",
        "250",
        "--long-prefill-token-threshold",
        "2048",
    ]
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    env["VLLM_NO_USAGE_STATS"] = "1"
    if env.get("VLLM_HF_OFFLINE") == "1":
        env["HF_HUB_OFFLINE"] = "1"
        env["TRANSFORMERS_OFFLINE"] = "1"

    print(f"   Launching GPU {gpu} → {model} → port {port} (log: {log_path})")
    proc = subprocess.Popen(
        cmd,
        env=env,
        stdout=log_fh,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    _STARTED_VLLM_PROCS.append(proc)
    return proc


def ensure_vllm_instances(
    models: Optional[List[str]] = None,
    gpu_ids: Optional[List[int]] = None,
    start_port: int = 8000,
    gpu_memory_utilization: float = 0.90,
    memory_utilization_by_model: Optional[Dict[str, float]] = None,
    wait_timeout_s: float = 900.0,
    start_missing: bool = True,
    terminate_on_exit: bool = True,
) -> str:
    """Ensure one reachable vLLM OpenAI server per model; configure routing.

    Consecutive ports, one process per model. ``gpu_ids`` may repeat a GPU
    when ``memory_utilization_by_model`` keeps the fractions from summing
    past what that card has free (vLLM requires free memory >= total * util
    at startup). Reuses servers that already respond. Optionally launches
    missing instances (tracked in ``_STARTED_VLLM_PROCS``). Those processes
    are terminated on exit unless ``terminate_on_exit`` is false.

    Returns the ``VLLM_MODEL_URLS`` comma-separated spec.
    """
    if models is None:
        models = list(constants.VLLM_COMPLETION_MODELS)
    if gpu_ids is None:
        raw = os.environ.get("VLLM_GPUS", "")
        if raw.strip():
            gpu_ids = [int(x.strip()) for x in raw.split(",") if x.strip()]
        else:
            gpu_ids = list(range(max(len(models), 1)))

    plan = plan_vllm_instances(models=models, start_port=start_port, gpu_ids=gpu_ids)
    if not plan:
        raise RuntimeError("ensure_vllm_instances: empty model plan")

    if start_missing and terminate_on_exit and not _STARTED_VLLM_PROCS:
        atexit.register(_terminate_started_vllm)

    discovered = _discover_local_vllm_urls(start_port, len(plan))

    for item in plan:
        model = item["model"]
        base_url = item["url"]
        port = item["port"]
        gpu = item["gpu"]

        found_url: Optional[str] = None
        for served_id, url in discovered.items():
            if _vllm_serves_model(model, [served_id]):
                found_url = url
                break

        if found_url:
            if found_url != base_url:
                print(f"   vLLM for {model} found at {found_url} (planned {base_url})")
                item["url"] = found_url
            else:
                print(f"   vLLM already up at {base_url}")
            continue

        served = _vllm_models_at_url(base_url)
        if served and _vllm_serves_model(model, served):
            print(f"   vLLM already up at {base_url}: {served}")
            continue

        if served and not _vllm_serves_model(model, served):
            raise RuntimeError(
                f"Port {port} ({base_url}) serves {served}, expected {model}. "
                "Free the port or adjust the plan."
            )

        if not start_missing:
            continue

        if _tcp_port_open("127.0.0.1", port):
            raise RuntimeError(
                f"Port {port} is in use but vLLM /models did not respond for {model}."
            )

        mem = gpu_memory_utilization
        if memory_utilization_by_model and model in memory_utilization_by_model:
            mem = memory_utilization_by_model[model]
        proc = _launch_vllm_server(model, port, gpu, mem)
        deadline = time.time() + wait_timeout_s
        while time.time() < deadline:
            if proc.poll() is not None:
                raise RuntimeError(
                    f"vLLM for {model} on GPU {gpu} port {port} exited early "
                    f"(code {proc.returncode}). Check vllm/logs/."
                )
            served = _vllm_models_at_url(base_url, timeout=5.0)
            if served and _vllm_serves_model(model, served):
                print(f"   vLLM ready at {base_url}: {served}")
                break
            remaining = deadline - time.time()
            print(f"   Waiting for {model} on port {port} ({remaining:.0f}s left)...")
            time.sleep(min(15.0, max(1.0, remaining)))
        else:
            raise RuntimeError(
                f"Timed out after {wait_timeout_s:.0f}s waiting for {model} at {base_url}"
            )

    urls_spec = format_vllm_model_urls(plan)
    _write_vllm_env(urls_spec)
    print("   Multi-instance vLLM routing:")
    for item in plan:
        mem = gpu_memory_utilization
        if memory_utilization_by_model and item["model"] in memory_utilization_by_model:
            mem = memory_utilization_by_model[item["model"]]
        print(
            f"      GPU {item['gpu']}  util {mem:.2f}  "
            f"{item['model']}  →  {item['url']}"
        )
    return urls_spec


def detect_and_set_vllm_model() -> str:
    """Query running vLLM servers and set ``DEFAULT_VLLM_COMPLETION_MODEL``.

    In multi-instance mode (``VLLM_MODEL_URLS`` is set), validates that every
    configured server is reachable and reports each model. The default
    completion model is set to the first responding server's model.

    In single-instance mode, queries ``DEFAULT_VLLM_URL/models`` (port 8000).
    """
    _load_vllm_env_file()
    model_urls = parse_vllm_model_urls()

    if model_urls:
        first_model = None
        for model, base_url in model_urls.items():
            url = f"{base_url}/models"
            try:
                with urllib.request.urlopen(url, timeout=5) as resp:
                    data = json.loads(resp.read())
                    served = [m["id"] for m in data.get("data", [])]
                    print(f"   vLLM instance {base_url}: serving {served}")
                    if served and first_model is None:
                        first_model = served[0]
            except Exception as e:
                logger.warning(
                    "vLLM instance for %s at %s is not reachable: %s",
                    model, base_url, e,
                )
                print(f"   WARNING: vLLM instance for {model} at {base_url} unreachable: {e}")
        if first_model:
            constants.DEFAULT_VLLM_COMPLETION_MODEL = first_model
            print(f"   Default vLLM model set to: {first_model}")
            return first_model
        print("   WARNING: No multi-instance vLLM servers responded, using default")
        return constants.DEFAULT_VLLM_COMPLETION_MODEL

    url = f"{constants.DEFAULT_VLLM_URL}/models"
    try:
        with urllib.request.urlopen(url, timeout=5) as resp:
            data = json.loads(resp.read())
            models = [m["id"] for m in data.get("data", [])]
            if models:
                constants.DEFAULT_VLLM_COMPLETION_MODEL = models[0]
                # Pin this process. A vllm/.env written later by another job
                # must not send this model to a server that does not have it.
                os.environ["VLLM_MODEL_URLS"] = (
                    f"{models[0]}={constants.DEFAULT_VLLM_URL}"
                )
                print(f"   Auto-detected vLLM model: {models[0]}")
                return models[0]
    except Exception as e:
        print(
            f"   Could not detect vLLM model ({e}), "
            f"using default: {constants.DEFAULT_VLLM_COMPLETION_MODEL}"
        )
    return constants.DEFAULT_VLLM_COMPLETION_MODEL


class ModelClientFactory:
    @staticmethod
    def create_client(
        model_type: ModelType,
        completion_model: str = None,
    ) -> ModelClient:
        if model_type == ModelType.OPEN_AI:
            model = completion_model or constants.DEFAULT_OPENAI_COMPLETION_MODEL
            return OpenAIClient(model)
        elif model_type == ModelType.OLLAMA:
            model = completion_model or constants.DEFAULT_OLLAMA_COMPLETION_MODEL
            return OllamaClient(model, constants.DEFAULT_OLLAMA_URL)
        elif model_type == ModelType.VLLM:
            model = completion_model or constants.DEFAULT_VLLM_COMPLETION_MODEL
            base_url = resolve_vllm_base_url(model)
            return VLLMClient(model, base_url)
        elif model_type == ModelType.VLLM_JEV:
            return create_jev_client(completion_model)
        elif model_type == ModelType.TRANSFORMER:
            model = completion_model or constants.DEFAULT_VLLM_COMPLETION_MODEL
            return TransformerClient(model)
        elif model_type == ModelType.MOCK:
            return MockClient()

        raise ValueError(f"Unsupported model type: {model_type}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Print vLLM multi-instance plan")
    parser.add_argument("--print-plan", action="store_true", help="Print instance plan as JSON")
    parser.add_argument(
        "--models",
        default=os.environ.get("VLLM_MULTI_MODELS", ""),
        help="Comma-separated HuggingFace ids (default: VLLM_COMPLETION_MODELS)",
    )
    parser.add_argument(
        "--gpus",
        default=os.environ.get("VLLM_GPUS", ""),
        help="Comma-separated GPU ids (default: 0..N-1)",
    )
    args = parser.parse_args()
    models = [m.strip() for m in args.models.split(",") if m.strip()] or None
    gpus = [int(x) for x in args.gpus.split(",") if x.strip()] or None
    plan = plan_vllm_instances(models=models, gpu_ids=gpus)
    payload = {"plan": plan, "VLLM_MODEL_URLS": format_vllm_model_urls(plan)}
    print(json.dumps(payload, indent=2))
