from typing import Dict, List, Optional, Sequence, Union

from vectraflow.constants import OpType
from vectraflow.op import Op
from vectraflow.op.cts_filter.jev_scoring import _JevPromptScorer
from vectraflow.op.cts_filter.prompts import (
    _unique_kept,
    resolve_standing_prompts,
    standing_prompt_info,
)

class CtsJevFilterOp(_JevPromptScorer, Op):
    """SP-JEV filter: one standing question per stored prompt.

    A tuple is emitted when any prompt's P(yes) is at least ``threshold``.
    Jev scores decisions and does not generate text, so this operator does not
    use ``Generator``.
    """

    def __init__(
        self,
        input_schema: dict,
        values: List[str],
        filter_instruction_template: Union[str, List[str]] = None,
        yaml_path: Optional[str] = None,
        mode: Optional[str] = None,
        model_name: Optional[str] = None,
        base_url: Optional[str] = None,
        question_type: str = "noul",
        criteria: Optional[Dict[str, str]] = None,
        positive_label: Optional[str] = None,
        threshold: float = 0.5,
        prompt_batch_size: Optional[int] = None,
        text_fields: Optional[Sequence[str]] = None,
        include_field_names: bool = True,
        enable_metrics: bool = True,
        instance_name: Optional[str] = None,
        request_timeout_s: float = 120.0,
        model_client=None,
        strict_errors: bool = False,
    ):
        super().__init__(enable_metrics=enable_metrics, instance_name=instance_name)
        self.op_type = OpType.FILTER
        self.input_schema = input_schema
        self.output_schema = input_schema
        self.values = list(values)
        self.yaml_path = yaml_path
        self.mode = mode
        self.filter_instruction_template = filter_instruction_template
        self.prompts, self.prompt_registry = resolve_standing_prompts(
            self.values, filter_instruction_template, yaml_path, mode
        )
        self._init_jev_scorer(
            input_schema=input_schema,
            model_name=model_name,
            base_url=base_url,
            question_type=question_type,
            criteria=criteria,
            positive_label=positive_label,
            threshold=threshold,
            prompt_batch_size=prompt_batch_size,
            text_fields=text_fields,
            include_field_names=include_field_names,
            enable_metrics=enable_metrics,
            request_timeout_s=request_timeout_s,
            model_client=model_client,
            strict_errors=strict_errors,
        )

    def get_output_schema(self) -> dict:
        return self.input_schema

    def get_prompt_info(self) -> Dict:
        return standing_prompt_info(self)

    def get_generator_metrics_summary(self) -> str:
        return self._jev_metrics_summary()

    def _get_batching_size(self) -> int:
        # No LLM generator. The graph should hand this operator enough tuples
        # for ``prompt_batch_size`` concurrent Jev requests to stay busy.
        return self.prompt_batch_size

    def _get_tuple_batch_size(self) -> int:
        return 1

    async def cleanup(self):
        await self._close_jev()

    async def process(self, tuples: List[dict]) -> Optional[List[dict]]:
        if not tuples:
            return None
        if not self.prompts:
            print("Warning: No prompts provided, returning all tuples")
            return tuples

        matched = [False] * len(tuples)
        for i, prompt in enumerate(self.prompts):
            value = self.values[i] if i < len(self.values) else f"prompt_{i}"
            try:
                flags = await self._jev_keep_flags(tuples, prompt)
            except Exception as e:
                if self.strict_errors:
                    raise
                print(f"Warning: Jev filter failed for value '{value}': {e}")
                continue
            for j, keep in enumerate(flags):
                if keep:
                    matched[j] = True
        return _unique_kept(tuples, matched)

    def clone(self) -> "CtsJevFilterOp":
        return CtsJevFilterOp(
            input_schema=self.input_schema,
            values=self.values,
            filter_instruction_template=self.filter_instruction_template,
            yaml_path=self.yaml_path,
            mode=self.mode,
            model_name=self.model_name,
            base_url=self.base_url,
            question_type=self.question_type,
            criteria=self.criteria,
            positive_label=self.positive_label,
            threshold=self.threshold,
            prompt_batch_size=self.prompt_batch_size,
            text_fields=self.text_fields,
            include_field_names=self.include_field_names,
            enable_metrics=self.enable_metrics,
            instance_name=self._instance_name,
            request_timeout_s=self.request_timeout_s,
            model_client=self._injected_model_client,
            strict_errors=self.strict_errors,
        )
