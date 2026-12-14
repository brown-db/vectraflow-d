from typing import List, Optional, Any

from vectraflow.constants import OpType
from vectraflow.generator import Generator, GeneratorConfig
from vectraflow.model.model import ModelType
from vectraflow.op import Op


class MapOp(Op):
    """
    uses llm to perform map according to input/output schema
    """

    def __init__(
        self,
        input_schema: dict,
        output_schema: dict,
        model_type: ModelType,
        map_instruction_section: str,
        in_context_examples: Optional[list[dict]] = None,
        tuple_batch_size: Optional[int] = None,
        prompt_batch_size: Optional[int] = None,
        enable_metrics: bool = True,
        custom_prompt: Optional[str] = None,
        ground_truth_data: Optional[Any] = None,
        instance_name: Optional[str] = None,
        model_client=None,
        strict_output: bool = False,
    ):
        super().__init__(enable_metrics=enable_metrics, instance_name=instance_name)
        self.input_schema = input_schema
        self.output_schema = output_schema
        self.model_type = model_type
        self.op_type = OpType.MAP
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
            custom_prompt=custom_prompt,
            ground_truth_data=ground_truth_data,
            model_client=model_client,
            strict_output=strict_output,
        )
        self.prompt_args = {"map_instruction_section": map_instruction_section}

    def get_output_schema(self) -> dict:
        return self.output_schema

    def get_generator_metrics_summary(self) -> str:
        """Get performance metrics summary from the generator"""
        return self.generator.get_metrics_summary()

    async def process(self, tuples: List[dict]) -> Optional[List[dict]]:
        gen_outputs = await self.generator.generate_batch(tuples, self.prompt_args)

        if len(gen_outputs) != len(tuples):
            raise ValueError(
                f"Length mismatch: gen_outputs and tuples must have the same length.\ngen_outputs: {gen_outputs}"
            )

        return gen_outputs
