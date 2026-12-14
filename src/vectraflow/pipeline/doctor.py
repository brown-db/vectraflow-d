"""Preflight a pipeline using the runtime's real metadata checks, without running it."""
from pathlib import Path


async def check_configuration(path, *, settings=None):
    """Return public diagnostics only; never print settings or provider exceptions."""
    result = {"ok": False, "source_opened": False, "inference_requests": 0,
              "inference_compatibility": "not_probed"}
    try:
        text = Path(path).read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        return {**result, "code": "configuration_unreadable"}
    try:
        from .spec import PipelineSpec
        from pydantic import ValidationError
        try:
            spec = PipelineSpec.model_validate_json(text)
        except ValidationError as exc:
            return {**result, "code": "invalid_pipeline", "errors": [
                {"path": ".".join(map(str, item["loc"])), "message": item["msg"]}
                for item in exc.errors(include_input=False, include_url=False)]}
        from vectraflow.watchlist.engine import Settings
        settings = settings or Settings.from_env()
        endpoints = {"jev": (settings.jev_url, "WATCHLIST_JEV_URL"),
                     "generative": (settings.generative_url, "STUDIO_GENERATIVE_URL"),
                     "embedding": (settings.embedding_url, "STUDIO_EMBEDDING_URL")}
        missing = [{"profile": name, "backend": model.backend, "variable": endpoints[model.backend][1]}
                   for name, model in spec.models.items()
                   if model.backend in endpoints and not endpoints[model.backend][0]]
        if missing:
            return {**result, "code": "backend_not_configured", "missing": missing}
        from .runtime import materialize
        run = None
        try:
            run = await materialize(spec, settings=settings)
            provenance = await run.verify_models()
            models = {name: {key: value for key, value in entry.items() if key in {
                "execution", "mode", "model", "checkpoint", "checkpoint_verified",
                "model_identity_verified", "verification", "synthetic_decisions", "synthetic"}}
                for name, entry in provenance.items()}
            result = {**result, "ok": True, "code": "metadata_checks_passed", "models": models,
                      "next": "Run a bounded pipeline to test inference and source arrivals. This check makes no scoring requests."}
        except ModuleNotFoundError:
            raise
        except Exception as exc:
            from vectraflow.watchlist.engine import RunFailure
            public = {"checkpoint_mismatch", "model_verification_failed", "generative_identity_failed",
                      "embedding_identity_failed", "cleanup_failed"}
            result = {**result, "code": str(exc) if isinstance(exc, RunFailure) and str(exc) in public
                      else "runtime_or_source_initialization_failed"}
        finally:
            if run is not None:
                try:
                    await run.close()
                except Exception:
                    result = {**result, "ok": False, "code": "cleanup_failed"}
        return result
    except ModuleNotFoundError as exc:
        return {**result, "code": "runtime_dependency_missing", "module": exc.name,
                "next": "Use the project environment; requirements-watchlist.txt alone is not a full Studio installation."}
    except Exception:
        return {**result, "code": "runtime_initialization_failed"}
