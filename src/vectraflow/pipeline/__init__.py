"""Validated linear pipeline contracts. Runtime imports are deliberately lazy."""

from .spec import PipelineSpec, executable_plan

__all__ = ["PipelineSpec", "executable_plan"]
