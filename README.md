# VectraFlow Studio

A local workbench for authoring, validating and observing semantic streaming
pipelines. Studio validates `pipeline.v2` into an execution plan, runs maintained
VectraFlow operators through `ExecutionGraph`, and displays their actual events.

The initial release runs from a **source checkout**, using the requirements files
below. Python package distribution and PyPI publication are future improvements.

## Citation

The whitepaper, [Decision Models for Continuous Semantic Queries in
VectraFlow-D](https://arxiv.org/abs/2612.25349), describes the system and supported
functionality. Use the [BibTeX citation](CITATION.bib) when citing this work.

## Clone and install

Use **Python 3.12 on Linux x86-64** with CPU PyTorch. Other platforms have not
been verified. Clone the [GitHub repository](https://github.com/brown-db/vectraflow-d):

```bash
git clone https://github.com/brown-db/vectraflow-d.git
cd vectraflow-d
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install 'pip>=26.2.2'
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.7.1
python -m pip install -r requirements-studio.txt
python -m pip check
export PYTHONPATH="$PWD/src:$PWD"
```

`requirements-studio.txt` includes the API dependencies in
`requirements-watchlist.txt`; install the Studio file for the full application.
`requirements-dev.txt` is only needed for tests and browser verification.
The runtime imports CPU ML libraries even when inference is fake. Installation
downloads Python dependencies, but fake execution needs no GPU, model checkpoint,
API key or external inference service.

Run commands from the checkout root. In a new terminal, return there, activate
`.venv`, and set `PYTHONPATH` again. Use the requirements-file route above for
this release; `pyproject.toml` currently contains test settings, not an installable
package definition.

## Launch Studio

```bash
python -m vectraflow.pipeline.studio --port 8081
```

Open **http://127.0.0.1:8081** to inspect the authoring profiles, configure a feed
or import a pipeline. Studio starts without any external datasets. To run the
W2E or MiDe22 profiles, first [obtain and supply your own inputs](docs/datasets.md).
Fake inference replaces model decisions; it does not supply dataset content.

The existing profiles in `examples/pipelines/` retain their operator parameters,
questions and logical step IDs. News and MiDe22 replay profiles require local
text. RSS/arXiv and Jetstream profiles do not require those datasets; they require
their configured feed and model services. Unsupported inputs and missing model
services fail explicitly. Validate after each edit before running.

For an installation smoke check without datasets, feeds or model downloads:

```bash
python tools/verify_install.py
```

This checker generates temporary authored test inputs, runs the existing filter
profile through the actual launcher and HTTP API with explicit fake decisions,
and verifies counts and cleanup. It does not reconstruct or simulate a research
recording. Stop a manually launched server with Ctrl+C.

Studio binds to loopback and is intended for local use. On Oscar, tests and
servers require an approved Slurm job; follow `/oscar/AGENTS.md`.

## Configure inference backends

Studio is a client of separately running model services. Set endpoints in the
**terminal that launches the Studio backend**, then restart Studio:

```bash
# Decision service: server root, without /v1.
export WATCHLIST_JEV_URL="http://127.0.0.1:8080"

# Structured generation service: include the /v1 base path.
export STUDIO_GENERATIVE_URL="http://127.0.0.1:8000/v1"

# Embedding service: include the /v1 base path.
export STUDIO_EMBEDDING_URL="http://127.0.0.1:8002/v1"

python -m vectraflow.pipeline.studio --port 8081
```

Set only the variables for services you actually run; the example URLs do not
start servers. This repository does not bundle or launch a model-serving stack.

| Capability | Required service protocol |
| --- | --- |
| Filter, ranking and semantic window decisions | Jev-compatible `/v1/systemone` plus `/v1/models` identity metadata. Chat completions alone are insufficient. Optional authentication uses `WATCHLIST_JEV_API_KEY` in the backend environment. |
| Structured map, summaries, group labels and retrieval templates | Compatible structured generation through the OpenAI-style `/v1` API, with `/models` metadata. |
| Finite embedding join | Compatible `/v1/embeddings`, with `/models` metadata. |

Import or select the appropriate example and set its `models` profile to the
actual model ID advertised by your service. Generative and embedding identities
must match uniquely. Jev profiles default to checkpoint verification; where
explicitly selected, `model_identity` verifies the served ID without attesting
the model weights. A declared checkpoint must match server metadata.

Check a configuration before running it, for example:

```bash
python -m vectraflow.pipeline.studio --check examples/pipelines/w2e_map.json
```

`--check` validates the configuration, constructs its runtime and checks model
metadata without scoring inputs. A successful check does not prove inference
compatibility; follow it with a small bounded run. Endpoints and credentials stay
server-side, outside pipeline JSON and Git. No automatic fake or paid-provider
fallback is enabled.

## Distribution of data and recordings

This release intentionally **does not distribute W2E article content or hydrated
MiDe22 tweet content**. This applies to repository files, Git history, source
archives, website assets, fixtures and recorded executions. The original datasets
and model recordings remain in the private research workspace. This is the
release policy, rather than a pending permissions notice.

- `examples/pipelines/` retains all authoring configurations.
- [Dataset setup](docs/datasets.md) describes upstream sources, expected input
  formats and the server-side paths used by the maintained loaders.
- Studio supports locally supplied recordings through `STUDIO_RECORDINGS_DIR`;
  the public recording selector is empty until you provide recordings yourself.
- Tests author synthetic protocol fixtures; they contain no hydrated source text.
- The website retains the research monitor using arXiv descriptive metadata,
  available under CC0, and excludes the W2E/MiDe22 demos and downloads.

See [release hygiene](docs/release_hygiene.md) for the history boundary and checks.
The site builds from `web/site/`; authoring remains in `web/studio/`.

## Troubleshooting

- **Dataset unavailable:** supply your own inputs using [dataset setup](docs/datasets.md). No automatic download or hydration occurs.

- **`No module named vectraflow`:** activate `.venv`, return to the checkout root
  and run `export PYTHONPATH="$PWD/src:$PWD"`.
- **Missing runtime dependency:** install `requirements-studio.txt` in the active
  environment and run `python -m pip check`; the API-only requirements are insufficient.
- **Run disabled after an edit:** validate the current draft again. A live example
  also needs the appropriate server-side endpoint configured before Studio starts.
- **Model metadata check fails:** check the endpoint base path, advertised model
  ID and checkpoint policy. Do not substitute fake inference to mask the error.
- **Port already in use:** choose another `--port` and open that loopback URL.

## Development and verification

See [local development](docs/local_development.md) for architecture and test commands.
The earlier release verification used bundled research text. For this data-free
release, run the installation checker, backend tests and browser checks described
in [local development](docs/local_development.md); verification artifacts remain
local and are not release assets.

The upstream MIT [license](LICENSE) covers the software. Users obtain third-party
data separately and comply with its applicable source and platform terms.
