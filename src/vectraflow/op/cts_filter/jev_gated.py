from typing import Dict, List, Optional, Sequence, Union

from vectraflow.generator.generator import GroundTruthData
from vectraflow.model.model import ModelType
from vectraflow.op.cts_filter.jev_scoring import _JevPromptScorer
from vectraflow.op.cts_filter.llm import CtsFilterOp
from vectraflow.op.cts_filter.prompts import _tuple_log_id, _unique_kept

class JevGatedCtsFilterOp(_JevPromptScorer, CtsFilterOp):
    """Cascade: Jev gate, then the LLM on admitted (tuple, prompt) pairs.

    Every standing prompt is scored by Jev. Pairs with P(yes) at least
    ``threshold`` are sent to the LLM. Unadmitted pairs are false, and a tuple
    is emitted when any admitted prompt's LLM answer is true.
    """

    def __init__(
        self,
        input_schema: dict,
        values: List[str],
        model_type: ModelType,
        filter_instruction_template: Union[str, List[str]] = None,
        yaml_path: Optional[str] = None,
        mode: Optional[str] = None,
        in_context_examples: Optional[List[dict]] = None,
        tuple_batch_size: Optional[int] = None,
        prompt_batch_size: Optional[int] = None,
        enable_metrics: bool = True,
        instance_name: Optional[str] = None,
        ground_truth_data: Optional[GroundTruthData] = None,
        model_name: Optional[str] = None,
        base_url: Optional[str] = None,
        question_type: str = "noul",
        criteria: Optional[Dict[str, str]] = None,
        positive_label: Optional[str] = None,
        threshold: float = 0.5,
        text_fields: Optional[Sequence[str]] = None,
        include_field_names: bool = True,
        request_timeout_s: float = 120.0,
    ):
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
        )
        self.routed_pairs = 0
        self.candidate_pairs = 0
        self.route_log: List[dict] = []

    def get_generator_metrics_summary(self) -> str:
        return f"{super().get_generator_metrics_summary()}\n{self._jev_metrics_summary()}"

    async def cleanup(self):
        await super().cleanup()
        await self._close_jev()

    async def process(self, tuples: List[dict]) -> Optional[List[dict]]:
        if not tuples:
            return None
        if not self.prompts:
            print("Warning: No prompts provided, returning all tuples")
            return tuples

        matched = [False] * len(tuples)
        admitted_by_tuple: List[List[str]] = [[] for _ in tuples]
        n_prompts = len(self.prompts)
        for prompt_idx, prompt in enumerate(self.prompts):
            value = (
                self.values[prompt_idx]
                if prompt_idx < len(self.values)
                else f"prompt_{prompt_idx}"
            )
            try:
                flags = await self._jev_keep_flags(tuples, prompt)
            except Exception as e:
                print(f"Warning: Jev filter failed for value '{value}': {e}")
                continue
            admitted = [j for j, keep in enumerate(flags) if keep]
            self.candidate_pairs += len(tuples)
            self.routed_pairs += len(admitted)
            for tuple_idx in admitted:
                admitted_by_tuple[tuple_idx].append(str(value))
            if not admitted:
                continue
            subset = [tuples[j] for j in admitted]
            try:
                gen_outputs = await self.generator.generate_batch(
                    subset, {"filter_instruction_section": prompt}
                )
                if len(gen_outputs) != len(subset):
                    raise ValueError(
                        "Length mismatch: gen_outputs and tuples must have the same length."
                        f"\ngen_outputs: {gen_outputs}"
                    )
                for local_i, keep in enumerate(gen_outputs):
                    if keep:
                        matched[admitted[local_i]] = True
            except Exception as e:
                print(f"Warning: Filter generation failed for value '{value}': {e}")
                continue

        for tuple_data, admitted_values in zip(tuples, admitted_by_tuple):
            self.route_log.append(
                {
                    "id": _tuple_log_id(tuple_data),
                    "entity": "",
                    "routed": admitted_values,
                }
            )
        return _unique_kept(tuples, matched)

    def clone(self) -> "JevGatedCtsFilterOp":
        cloned = JevGatedCtsFilterOp(
            input_schema=self.input_schema,
            values=self.values,
            model_type=self.model_type,
            filter_instruction_template=self.filter_instruction_template,
            yaml_path=self.yaml_path,
            mode=self.mode,
            in_context_examples=self.in_context_examples,
            tuple_batch_size=self.tuple_batch_size,
            prompt_batch_size=self.prompt_batch_size,
            enable_metrics=self.enable_metrics,
            instance_name=self._instance_name,
            ground_truth_data=self.ground_truth_data,
            model_name=self.model_name,
            base_url=self.base_url,
            question_type=self.question_type,
            criteria=self.criteria,
            positive_label=self.positive_label,
            threshold=self.threshold,
            text_fields=self.text_fields,
            include_field_names=self.include_field_names,
            request_timeout_s=self.request_timeout_s,
        )
        cloned.routed_pairs = self.routed_pairs
        cloned.candidate_pairs = self.candidate_pairs
        cloned.route_log = list(self.route_log)
        return cloned
