import asyncio
from typing import List, Optional, TYPE_CHECKING

from vectraflow.constants import OpType
from vectraflow.generator import Generator, GeneratorConfig
from vectraflow.model.model import ModelType
from vectraflow.op import Op

if TYPE_CHECKING:
    from vectraflow.generator.generator import GroundTruthData


class FilterOp(Op):
    """
    performs filter using llm
    """

    def __init__(
        self,
        input_schema: dict,
        model_type: ModelType,
        filter_instruction_section: str,
        in_context_examples: Optional[list[dict]] = None,
        tuple_batch_size: Optional[int] = None,
        prompt_batch_size: Optional[int] = None,
        enable_metrics: bool = True,
        custom_prompt: Optional[str] = None,
        output_schema: Optional[dict] = None,
        instance_name: Optional[str] = None,
        ground_truth_data: Optional['GroundTruthData'] = None,
    ):
        super().__init__(enable_metrics=enable_metrics, instance_name=instance_name)
        self.input_schema = input_schema
        # Use provided output schema or default to just the boolean field
        self.output_schema = output_schema if output_schema is not None else {"bool": bool}
        self.model_type = model_type
        self.op_type = OpType.FILTER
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
        )
        self.prompt_args = {"filter_instruction_section": filter_instruction_section}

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


        # Filter based on the boolean field in the generated outputs
        filtered_tuples = []
        for i, gen_output in enumerate(gen_outputs):
            if gen_output.get("bool", False):
                # Create result tuple with original input
                result_tuple = tuples[i].copy()  # Start with original tuple
                
                # Add all non-bool fields from the generated output
                for key, value in gen_output.items():
                    if key != "bool" and key in self.output_schema:
                        result_tuple[key] = value
                
                filtered_tuples.append(result_tuple)
        
        return filtered_tuples

