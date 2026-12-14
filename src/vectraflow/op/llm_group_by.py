from typing import List, Optional, Dict, Any, Union
import ast

from vectraflow.constants import DEFAULT_ID_COL, OpType, DEFAULT_PROMPT_BATCH_SIZE
from vectraflow.generator import Generator, GeneratorConfig
from vectraflow.model.embeddings import EmbeddingType
from vectraflow.model.model import ModelType
from vectraflow.op import Op
from vectraflow.op.group_by_impl.group_by_variant import GroupByVariant
from vectraflow.op.group_by_impl.static_llm_group_by_impl import StaticLLMGroupByImpl
from vectraflow.op.group_by_impl.dynamic_llm_group_by import DynamicLLMGroupByImpl
from vectraflow.op.group_by_impl.dynamic_jev_group_by import DynamicJevGroupByImpl
from vectraflow.op.group_by_impl.static_jev_group_by import StaticJevGroupByImpl
from vectraflow.op.group_by_impl.dynamic_group_by_embedding import (
    DynamicGroupByEmbeddingImpl,
    DynamicGroupByEmbeddingRefinedImpl,
)


class LLMGroupByOp(Op):
    """Group-by facade; ``variant`` picks one of the implementations in ``GroupByVariant``."""

    def __init__(
        self,
        input_schema: dict,
        output_schema: dict,
        model_type: ModelType,
        group_by_instruction_section: str,
        group_id: Optional[str] = None,
        values: Optional[List[str]] = None,
        in_context_examples: Optional[List[dict]] = None,
        tuple_batch_size: Optional[int] = None,
        prompt_batch_size: Optional[int] = None,
        enable_metrics: bool = True,
        instance_name: Optional[str] = None,
        ground_truth_data: Optional[Any] = None,
        variant: Union[GroupByVariant, str] = GroupByVariant.STATIC,
        # Dynamic variants
        group_name_field: str = "group_name",
        group_description_field: str = "group_description",
        # DYNAMIC_LLM / DYNAMIC_LLM_REFINED / DYNAMIC_JEV
        max_groups: Optional[int] = None,
        max_refinement_rounds: int = 3,
        include_existing_categories: bool = True,
        # Embedding variants
        embedding_type: Optional[EmbeddingType] = None,
        embedding_model: Optional[str] = None,
        embedding_base_url: Optional[str] = None,
        max_clusters: Optional[int] = 10,
        # DYNAMIC_EMBEDDING
        new_cluster_distance_threshold: float = 0.15,
        # DYNAMIC_EMBEDDING_REFINED
        min_clusters: int = 2,
        fixed_k: Optional[int] = None,
        centroid_match_distance: float = 0.35,
        name_clusters: bool = True,
        model_client=None,
        strict_output: bool = False,
        history_limit: Optional[int] = None,
    ):
        super().__init__(enable_metrics=enable_metrics, instance_name=instance_name)
        self.op_type = OpType.GROUPBY
        self.input_schema = input_schema
        self.model_type = model_type
        self.group_by_instruction_section = group_by_instruction_section
        self.group_id = group_id
        self.values = values
        self.in_context_examples = in_context_examples
        self.variant = GroupByVariant(variant) if isinstance(variant, str) else variant

        self.embedding_type = embedding_type
        self.embedding_model = embedding_model
        self.embedding_base_url = embedding_base_url

        if self.variant.is_static:
            self.output_schema = output_schema
            self.group_name_field = None
            self.group_description_field = None
        else:
            self.output_schema = {group_name_field: str, group_description_field: str}
            self.group_name_field = group_name_field
            self.group_description_field = group_description_field

        self.generator = Generator(
            model_type,
            self.op_type,
            GeneratorConfig.GEN,
            self.input_schema,
            self.output_schema,
            in_context_examples,
            tuple_batch_size=tuple_batch_size,
            prompt_batch_size=prompt_batch_size,
            enable_metrics=enable_metrics,
            model_client=model_client,
            strict_output=strict_output,
        )
        if ground_truth_data is not None:
            self.generator.ground_truth_data = ground_truth_data

        self._dynamic_llm_kwargs = {
            "model_client": model_client,
            "strict_output": strict_output,
            "history_limit": history_limit,
            "max_groups": max_groups,
            "max_refinement_rounds": max_refinement_rounds,
            "include_existing_categories": include_existing_categories,
        }
        self._online_embedding_kwargs = {
            "max_clusters": max_clusters,
            "new_cluster_distance_threshold": new_cluster_distance_threshold,
        }
        self._refined_embedding_kwargs = {
            "max_clusters": max_clusters,
            "min_clusters": min_clusters,
            "fixed_k": fixed_k,
            "centroid_match_distance": centroid_match_distance,
            "name_clusters": name_clusters,
        }
        self.group_by_impl = self._create_implementation()
        self.prompt_args = {"group_by_instruction_section": group_by_instruction_section}

    @property
    def existing_groups(self):
        return getattr(self.group_by_impl, "existing_groups", [])

    def _embedding_kwargs(self) -> dict:
        """Embedding backend settings, omitting any left at their default."""
        kwargs = {
            "embedding_type": self.embedding_type,
            "embedding_model": self.embedding_model,
            "embedding_base_url": self.embedding_base_url,
        }
        return {key: value for key, value in kwargs.items() if value is not None}

    def _dynamic_impl_kwargs(self) -> dict:
        return {
            "input_schema": self.input_schema,
            "model_name": self.model_type,
            "group_by_instruction_section": self.group_by_instruction_section,
            "group_name_field": self.group_name_field,
            "group_description_field": self.group_description_field,
            "values": self.values,
            "in_context_examples": self.in_context_examples,
            "tuple_batch_size": self.generator.tuple_batch_size,
            "prompt_batch_size": self.generator.prompt_batch_size,
            "enable_metrics": self.generator.enable_metrics,
        }

    def _create_implementation(self):
        variant = self.variant
        if variant == GroupByVariant.STATIC:
            return StaticLLMGroupByImpl(
                generator=self.generator,
                group_by_instruction_section=self.group_by_instruction_section,
                output_schema=self.output_schema,
                values=self.values,
            )
        if variant == GroupByVariant.STATIC_EMBEDDING:
            from vectraflow.op.embeddings_op import StaticGroupByEmbeddingImpl

            return StaticGroupByEmbeddingImpl(
                input_schema=self.input_schema,
                values=self.values,
                **self._embedding_kwargs(),
            )
        if variant == GroupByVariant.STATIC_JEV:
            return StaticJevGroupByImpl(
                input_schema=self.input_schema,
                values=self.values,
                group_by_instruction_section=self.group_by_instruction_section,
                output_schema=self.output_schema,
                generator=self.generator,
                enable_metrics=self.generator.enable_metrics,
            )
        if variant in (GroupByVariant.DYNAMIC_LLM, GroupByVariant.DYNAMIC_LLM_REFINED):
            return DynamicLLMGroupByImpl(
                enable_group_refinement=variant.is_refined,
                **self._dynamic_impl_kwargs(),
                **self._dynamic_llm_kwargs,
            )
        if variant == GroupByVariant.DYNAMIC_JEV:
            return DynamicJevGroupByImpl(
                enable_group_refinement=False,
                **self._dynamic_impl_kwargs(),
                **{k: v for k, v in self._dynamic_llm_kwargs.items() if k not in {"model_client", "strict_output", "history_limit"}},
            )
        if variant == GroupByVariant.DYNAMIC_EMBEDDING:
            return DynamicGroupByEmbeddingImpl(
                **self._dynamic_impl_kwargs(),
                **self._online_embedding_kwargs,
                **self._embedding_kwargs(),
            )
        if variant == GroupByVariant.DYNAMIC_EMBEDDING_REFINED:
            return DynamicGroupByEmbeddingRefinedImpl(
                **self._dynamic_impl_kwargs(),
                **self._refined_embedding_kwargs,
                **self._embedding_kwargs(),
            )
        raise ValueError(f"Unknown variant: {variant}")

    def get_output_schema(self) -> dict:
        return self.output_schema

    def get_generator_metrics_summary(self) -> str:
        return self.generator.get_metrics_summary()

    async def get_group_keys(self, tuples: List[dict]) -> List[str]:
        group_keys = await self.group_by_impl.get_group_keys(tuples)
        return [str(key) for key in group_keys]

    async def process(self, tuples: List[dict]) -> Optional[List[dict]]:
        if not tuples:
            return None
        group_keys = await self.get_group_keys(tuples)
        return [self._with_group_fields(tuple_data, key) for key, tuple_data in zip(group_keys, tuples)]

    def _with_group_fields(self, tuple_data: dict, key: str) -> dict:
        result = tuple_data.copy()
        if self.variant.is_static:
            # LLM keys are the string form of a {field: value} dict; embedding keys are a bare label.
            try:
                key_dict = ast.literal_eval(key)
            except (ValueError, SyntaxError):
                key_dict = None
            if not isinstance(key_dict, dict):
                if len(self.output_schema) == 1:
                    result[next(iter(self.output_schema))] = key
                return result
            for field, value in key_dict.items():
                if field in self.output_schema:
                    result[field] = value
                    if self.group_id and field == self.group_id:
                        result["__group_id__"] = value
            return result

        result[self.group_name_field] = key
        groups = getattr(self.group_by_impl, "existing_groups", None)
        if isinstance(groups, dict):
            result[self.group_description_field] = groups.get(key, "")
        if self.group_id and self.group_id == self.group_name_field:
            result["__group_id__"] = key
        return result
