from typing import List, Optional, Sequence, Union

from vectraflow.generator.generator import GroundTruthData
from vectraflow.model.embeddings import EmbeddingType
from vectraflow.model.model import ModelType
from vectraflow.op.cts_filter.llm import CtsFilterOp
from vectraflow.op.cts_filter.prompts import _unique_kept
from vectraflow.op.cts_filter.route import EmbeddingRouteMixin
from vectraflow.op.embeddings_op.base import DEFAULT_EMBEDDING_BATCH_SIZE

class RoutedCtsFilterOp(CtsFilterOp, EmbeddingRouteMixin):
    """SP-LLM filter with an embedding router in front of the stored prompts.

    Each tuple is embedded once, compared to the topic descriptions, and only
    the routed (tuple, prompt) pairs call the LLM. Unrouted pairs are treated
    as false. The tuple is emitted if any routed prompt returns true.
    """

    def __init__(
        self,
        input_schema: dict,
        values: List[str],
        model_type: ModelType,
        topic_descriptions: Optional[List[str]] = None,
        filter_instruction_template: Union[str, List[str]] = None,
        yaml_path: Optional[str] = None,
        mode: Optional[str] = None,
        in_context_examples: Optional[List[dict]] = None,
        tuple_batch_size: Optional[int] = None,
        prompt_batch_size: Optional[int] = None,
        enable_metrics: bool = True,
        instance_name: Optional[str] = None,
        ground_truth_data: Optional[GroundTruthData] = None,
        embedding_type: EmbeddingType = EmbeddingType.SENTENCE_TRANSFORMERS,
        embedding_model: Optional[str] = None,
        embedding_base_url: Optional[str] = None,
        embedding_batch_size: int = DEFAULT_EMBEDDING_BATCH_SIZE,
        text_fields: Optional[Sequence[str]] = None,
        entity_field: Optional[str] = None,
        route_threshold: float = 0.35,
        route_margin: float = 0.0,
        route_top_m: int = 1,
        always_route_entity: bool = False,
        route_mode: str = "topm",
    ):
        if topic_descriptions is None:
            raise ValueError("topic_descriptions are required for embedding routing")
        if len(values) != len(topic_descriptions):
            raise ValueError(
                f"Number of values ({len(values)}) must match number of "
                f"topic descriptions ({len(topic_descriptions)})"
            )
        super().__init__(
            input_schema=input_schema,
            values=values,
            model_type=model_type,
            filter_instruction_template=filter_instruction_template,
            yaml_path=yaml_path,
            mode=mode,
            in_context_examples=in_context_examples,
            tuple_batch_size=tuple_batch_size,
            prompt_batch_size=prompt_batch_size,
            enable_metrics=enable_metrics,
            instance_name=instance_name,
            ground_truth_data=ground_truth_data,
        )
        self._init_route(
            input_schema=input_schema,
            topic_descriptions=topic_descriptions,
            embedding_type=embedding_type,
            embedding_model=embedding_model,
            embedding_base_url=embedding_base_url,
            embedding_batch_size=embedding_batch_size,
            text_fields=text_fields,
            entity_field=entity_field,
            route_threshold=route_threshold,
            route_margin=route_margin,
            route_top_m=route_top_m,
            always_route_entity=always_route_entity,
            route_mode=route_mode,
        )

    async def process(self, tuples: List[dict]) -> Optional[List[dict]]:
        if not tuples:
            return None
        if not self.prompts:
            print("Warning: No prompts provided, returning all tuples")
            return tuples

        routed_by_prompt = await self._admitted_groups(tuples)
        matched = [False] * len(tuples)
        for prompt_idx, tuple_idxs in routed_by_prompt.items():
            if not tuple_idxs:
                continue
            value = (
                self.values[prompt_idx]
                if prompt_idx < len(self.values)
                else f"prompt_{prompt_idx}"
            )
            subset = [tuples[i] for i in tuple_idxs]
            try:
                gen_outputs = await self.generator.generate_batch(
                    subset, {"filter_instruction_section": self.prompts[prompt_idx]}
                )
                if len(gen_outputs) != len(subset):
                    raise ValueError(
                        "Length mismatch: gen_outputs and tuples must have the same length."
                        f"\ngen_outputs: {gen_outputs}"
                    )
                for local_i, keep in enumerate(gen_outputs):
                    if keep:
                        matched[tuple_idxs[local_i]] = True
            except Exception as e:
                print(f"Warning: Filter generation failed for value '{value}': {e}")
                continue

        return _unique_kept(tuples, matched)

    def clone(self) -> "RoutedCtsFilterOp":
        cloned = RoutedCtsFilterOp(
            input_schema=self.input_schema,
            values=self.values,
            model_type=self.model_type,
            topic_descriptions=self.topic_descriptions,
            filter_instruction_template=self.filter_instruction_template,
            yaml_path=self.yaml_path,
            mode=self.mode,
            in_context_examples=self.in_context_examples,
            tuple_batch_size=self.tuple_batch_size,
            prompt_batch_size=self.prompt_batch_size,
            enable_metrics=self.enable_metrics,
            instance_name=self._instance_name,
            ground_truth_data=self.ground_truth_data,
            embedding_type=self.embedding_type,
            embedding_model=self.embedding_model,
            embedding_base_url=self.embedding_base_url,
            embedding_batch_size=self.embedding_batch_size,
            text_fields=self.text_fields,
            entity_field=self.entity_field,
            route_threshold=self.route_threshold,
            route_margin=self.route_margin,
            route_top_m=self.route_top_m,
            always_route_entity=self.always_route_entity,
            route_mode=self.route_mode,
        )
        cloned.routed_pairs = self.routed_pairs
        cloned.candidate_pairs = self.candidate_pairs
        cloned.route_log = list(self.route_log)
        return cloned
