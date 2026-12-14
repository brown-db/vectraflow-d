from typing import List, Optional

from vectraflow.constants import OpType
from vectraflow.core import Table
from vectraflow.generator import Generator, GeneratorConfig
from vectraflow.op.agg_impl import AggImpl


class LLMAggImplBase(AggImpl):
    """
    baseline version of LLM AGG
    no incremental processing
    """

    def __init__(
        self,
        input_schema: dict,
        output_schema: dict,
        model_name: str,
        agg_instruction_section: str,
        in_context_examples: Optional[List[dict]] = None,
        tuple_batch_size: Optional[int] = None,
        prompt_batch_size: Optional[int] = None,
        enable_metrics: bool = True,
        model_client=None,
        strict_output: bool = False,
    ):
        self.op_type = OpType.AGG
        self.input_schema = dict(input_schema)
        self.output_schema = output_schema
        self.model_name = model_name
        self.agg_instruction_section = agg_instruction_section
        self.in_context_examples = in_context_examples
        self.model_client = model_client
        self.generator = Generator(
            model_name,
            self.op_type,
            GeneratorConfig.AGG,
            self.input_schema,
            self.output_schema,
            in_context_examples,
            tuple_batch_size=tuple_batch_size,
            prompt_batch_size=prompt_batch_size,
            enable_metrics=enable_metrics,
            model_client=model_client,
            strict_output=strict_output,
        )
        # state simply stores tuple to aggregate
        # Table adds its internal ID column; keep it out of the model projection.
        self.state = Table(dict(self.input_schema))

    def get_output_schema(self) -> dict:
        return self.output_schema

    async def process_tuples(self, tuples: List[dict]) -> Optional[dict]:
        for tuple in tuples:
            self.state.insert_record(tuple)
        return None

    async def finalize(self) -> dict:
        df = self.state.get_dataframe()
        input_tuples = df.to_dict(orient="records")
        result = await self.generator.generate_one(
            input_tuples, {"agg_instruction_section": self.agg_instruction_section}
        )
        return result

    def clone(self) -> "LLMAggImplBase":
        return LLMAggImplBase(
            self.input_schema,
            self.output_schema,
            self.model_name,
            self.agg_instruction_section,
            self.in_context_examples,
            tuple_batch_size=self.generator.tuple_batch_size,
            prompt_batch_size=self.generator.prompt_batch_size,
            enable_metrics=self.generator.enable_metrics if hasattr(self.generator, 'enable_metrics') else True,
            model_client=self.model_client,
            strict_output=self.generator.strict_output,
        )
