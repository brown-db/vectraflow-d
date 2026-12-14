from typing import Dict, List, Optional, Sequence

from vectraflow.op.cts_filter.jev_scoring import _JevPromptScorer
from vectraflow.op.topk import ScoredTopKOp


class JevTopKOp(_JevPromptScorer, ScoredTopKOp):
    """Top-k scored by one Jev question.

    Same ranking path as :class:`~vectraflow.op.llm_topk.LLMTopKOp`. The score
    is P(yes) in ``[0, 1]``. The instruction should be a yes/no question;
    Jev does not generate a numeric rating.
    """

    def __init__(
        self,
        k: int,
        input_schema: dict,
        scoring_instruction_section: str,
        reverse: bool = True,
        output_schema: Optional[dict] = None,
        model_name: Optional[str] = None,
        base_url: Optional[str] = None,
        question_type: str = "noul",
        criteria: Optional[Dict[str, str]] = None,
        positive_label: Optional[str] = None,
        prompt_batch_size: Optional[int] = None,
        text_fields: Optional[Sequence[str]] = None,
        include_field_names: bool = True,
        enable_metrics: bool = True,
        instance_name: Optional[str] = None,
        group_id: Optional[str] = None,
        request_timeout_s: float = 120.0,
    ):
        ScoredTopKOp.__init__(
            self,
            k=k,
            input_schema=input_schema,
            output_schema=output_schema or {"llm_score": float},
            reverse=reverse,
            enable_metrics=enable_metrics,
            instance_name=instance_name,
            group_id=group_id,
        )
        self._init_jev_scorer(
            input_schema=input_schema,
            model_name=model_name,
            base_url=base_url,
            question_type=question_type,
            criteria=criteria,
            positive_label=positive_label,
            threshold=0.0,
            prompt_batch_size=prompt_batch_size,
            text_fields=text_fields,
            include_field_names=include_field_names,
            enable_metrics=enable_metrics,
            request_timeout_s=request_timeout_s,
        )
        self.scoring_instruction_section = scoring_instruction_section
        self.prompt_args = {"scoring_instruction_section": scoring_instruction_section}

    def get_generator_metrics_summary(self) -> str:
        return self._jev_metrics_summary()

    async def cleanup(self):
        await super().cleanup()
        await self._close_jev()

    async def score_tuples(self, tuples: List[dict]) -> List[float]:
        if not tuples:
            return []
        return await self._jev_scores(
            self._strip_internal_fields(tuples),
            self.scoring_instruction_section,
        )

    def clone(self) -> "JevTopKOp":
        return JevTopKOp(
            k=self.k,
            input_schema=self.input_schema,
            scoring_instruction_section=self.scoring_instruction_section,
            reverse=self.reverse,
            output_schema=self.output_schema,
            model_name=self.model_name,
            base_url=self.base_url,
            question_type=self.question_type,
            criteria=self.criteria,
            positive_label=self.positive_label,
            prompt_batch_size=self.prompt_batch_size,
            text_fields=self.text_fields,
            include_field_names=self.include_field_names,
            enable_metrics=self.enable_metrics,
            instance_name=self._instance_name,
            group_id=self.group_id,
            request_timeout_s=self.request_timeout_s,
        )
