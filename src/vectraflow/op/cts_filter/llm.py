from typing import Dict, List, Optional, Union

from vectraflow.constants import OpType
from vectraflow.generator import Generator, GeneratorConfig
from vectraflow.generator.generator import GroundTruthData
from vectraflow.model.model import ModelType
from vectraflow.op import Op
from vectraflow.op.cts_filter.prompts import (
    _unique_kept,
    resolve_standing_prompts,
    standing_prompt_info,
)

class CtsFilterOp(Op):
    """
    Continuous filter: one standing query per stored prompt, emit if any is true.

    Prompt structure is UP vs SP. A single unified prompt (one value, one
    instruction covering every entity) is UP; a template or list with one
    prompt per entity is SP. Each prompt returns a boolean and the tuple is
    emitted if any is true.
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
    ):
        super().__init__(enable_metrics=enable_metrics, instance_name=instance_name)
        self.op_type = OpType.FILTER
        self.input_schema = input_schema
        self.output_schema = input_schema
        self.values = list(values)
        self.model_type = model_type
        self.yaml_path = yaml_path
        self.mode = mode
        self.filter_instruction_template = filter_instruction_template
        self.in_context_examples = in_context_examples
        self.tuple_batch_size = tuple_batch_size
        self.prompt_batch_size = prompt_batch_size
        self.ground_truth_data = ground_truth_data

        self.prompts, self.prompt_registry = resolve_standing_prompts(
            self.values, filter_instruction_template, yaml_path, mode
        )

        self.generator = Generator(
            model_type=self.model_type,
            op_type=OpType.FILTER,
            gen_config=GeneratorConfig.BOOL,
            input_schema=self.input_schema,
            output_schema={"should_keep": "bool"},
            in_context_examples=in_context_examples,
            tuple_batch_size=tuple_batch_size,
            prompt_batch_size=prompt_batch_size,
            enable_metrics=enable_metrics,
            ground_truth_data=ground_truth_data,
        )

    def get_output_schema(self) -> dict:
        return self.input_schema

    def get_generator_metrics_summary(self) -> str:
        return self.generator.get_metrics_summary()

    def get_prompt_info(self) -> Dict:
        return standing_prompt_info(self)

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
                gen_outputs = await self.generator.generate_batch(
                    tuples, {"filter_instruction_section": prompt}
                )
                if len(gen_outputs) != len(tuples):
                    raise ValueError(
                        "Length mismatch: gen_outputs and tuples must have the same length."
                        f"\ngen_outputs: {gen_outputs}"
                    )
                for j, keep in enumerate(gen_outputs):
                    if keep:
                        matched[j] = True
            except Exception as e:
                print(f"Warning: Filter generation failed for value '{value}': {e}")
                continue

        return _unique_kept(tuples, matched)

    def clone(self) -> "CtsFilterOp":
        return CtsFilterOp(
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
        )
