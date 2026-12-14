from typing import List, Optional

from vectraflow.constants import OpType, DEFAULT_PROMPT_BATCH_SIZE
from vectraflow.generator import Generator, GeneratorConfig
from vectraflow.model.model import ModelType
from vectraflow.op.topk import ScoredTopKOp


class LLMTopKOp(ScoredTopKOp):
    """
    Top-k where an LLM scores each tuple.

    Ranking, grouping and padding come from :class:`ScoredTopKOp`; this class
    only turns a batch of tuples into a batch of scores.
    """

    def __init__(
        self,
        k: int,
        input_schema: dict,
        model_type: ModelType,
        scoring_instruction_section: str,
        reverse: bool = True,
        output_schema: Optional[dict] = None,
        batch_size: int = DEFAULT_PROMPT_BATCH_SIZE,  # Keep for backward compatibility
        tuple_batch_size: Optional[int] = None,
        prompt_batch_size: Optional[int] = None,
        enable_metrics: bool = True,
        custom_prompt: Optional[str] = None,
        instance_name: Optional[str] = None,
        group_id: Optional[str] = None,
    ):
        super().__init__(
            k=k,
            input_schema=input_schema,
            output_schema=output_schema or {"llm_score": int},
            reverse=reverse,
            enable_metrics=enable_metrics,
            instance_name=instance_name,
            group_id=group_id,
        )
        self.model_type = model_type
        self.scoring_instruction_section = scoring_instruction_section

        # Backward compatibility: a lone batch_size sets both dimensions.
        if tuple_batch_size is None and prompt_batch_size is None and batch_size != DEFAULT_PROMPT_BATCH_SIZE:
            tuple_batch_size = batch_size
            prompt_batch_size = batch_size
        self.batch_size = batch_size

        self.generator = Generator(
            model_type=model_type,
            op_type=OpType.TOPK,
            gen_config=GeneratorConfig.GEN,
            input_schema=self.input_schema,
            output_schema=self.output_schema,
            in_context_examples=None,
            tuple_batch_size=tuple_batch_size,
            prompt_batch_size=prompt_batch_size,
            enable_metrics=enable_metrics,
            custom_prompt=custom_prompt,
        )

        # Stored for fusion compatibility
        self.prompt_args = {"scoring_instruction_section": scoring_instruction_section}

    def get_instance_name(self) -> str:
        return self.instance_name or f"llm_topk_{id(self)}"

    def get_generator_metrics_summary(self) -> str:
        return self.generator.get_metrics_summary()

    async def score_tuples(self, tuples: List[dict]) -> List[float]:
        """Score a batch in one generate_batch call.

        The generator chunks into T-batches internally and fires up to P
        prompts concurrently, so the whole batch goes in at once.
        """
        score_results = await self.generator.generate_batch(
            self._strip_internal_fields(tuples), self.prompt_args
        )

        scores = []
        for tuple_data, score_result in zip(tuples, score_results):
            scores.append(self._extract_score(score_result))
            self._attach_extra_fields(tuple_data, score_result)
        return scores

    @staticmethod
    def _extract_score(score_result) -> float:
        if not score_result or "llm_score" not in score_result:
            return 0.0
        try:
            return float(score_result["llm_score"])
        except (TypeError, ValueError):
            return 0.0

    def _attach_extra_fields(self, tuple_data: dict, score_result) -> None:
        """Copy any non-score output-schema fields (sentiment, summaries) onto the tuple."""
        if not isinstance(score_result, dict):
            return
        for key in self.output_schema:
            if key != "llm_score" and key in score_result:
                tuple_data[key] = score_result[key]
