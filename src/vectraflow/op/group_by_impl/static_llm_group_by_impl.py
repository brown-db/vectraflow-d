"""
Static LLM Group-By Implementation (adapter for original LLMGroupByOp behavior)
"""
from typing import Hashable, List, Optional

from vectraflow.constants import DEFAULT_ID_COL, OpType
from vectraflow.generator import Generator, GeneratorConfig
from vectraflow.model.model import ModelType
from vectraflow.op.group_by_impl.group_by_impl import StaticGroupByImpl


class StaticLLMGroupByImpl(StaticGroupByImpl):
    """
    Static group-by that asks an LLM to classify each tuple into one of the
    predefined ``values``.
    """

    def __init__(
        self,
        generator,
        group_by_instruction_section: str,
        output_schema: dict,
        values: Optional[List[str]] = None,
    ):
        super().__init__(values=values)
        self.generator = generator
        self.group_by_instruction_section = group_by_instruction_section
        self.output_schema = output_schema

    def _build_prompt_args(self) -> dict:
        if self.values:
            existing_categories = str(self.values)
        else:
            existing_categories = str(self.existing_groups) if self.existing_groups else "None"

        prompt_args = {
            "group_by_instruction_section": self.group_by_instruction_section,
            "existing_categories_section": existing_categories,
        }
        if self.values:
            prompt_args["values"] = f"{', '.join(sorted(self.values))}"
        return prompt_args

    async def assign_groups(self, tuples: List[dict]) -> List[Hashable]:
        gen_outputs = await self.generator.generate_batch(
            self.strip_id_column(tuples), self._build_prompt_args()
        )

        # Without predefined values the LLM is free-forming labels, so remember
        # what it has produced to keep later batches consistent.
        if not self.values:
            for gen_output in gen_outputs:
                gen_output_copy = gen_output.copy()
                gen_output_copy.pop(DEFAULT_ID_COL, None)
                if gen_output_copy not in self.existing_groups:
                    self.existing_groups.append(gen_output_copy)

        # Convert to strings since dict is unhashable
        return [str(gen_output) for gen_output in gen_outputs]

    def clone(self) -> 'StaticLLMGroupByImpl':
        """Create a new instance with same configuration"""
        cloned = StaticLLMGroupByImpl(
            generator=self.generator,
            group_by_instruction_section=self.group_by_instruction_section,
            output_schema=self.output_schema,
            values=self.values,
        )
        cloned.existing_groups = self.existing_groups.copy()
        return cloned


class LLMGroupByImplBase(StaticLLMGroupByImpl):
    """
    Convenience wrapper around :class:`StaticLLMGroupByImpl` that builds its own
    generator, for use with GroupByAggOp and window functions.

    For use as an operator, use LLMGroupByOp from vectraflow.op.llm_group_by instead.
    """

    def __init__(
        self,
        input_schema: dict,
        output_schema: dict,
        model_name: ModelType,
        group_by_instruction_section: str,
        values: Optional[List[str]] = None,
        in_context_examples: Optional[List[dict]] = None,
        tuple_batch_size: Optional[int] = None,
        prompt_batch_size: Optional[int] = None,
        enable_metrics: bool = True,
    ):
        # assign_groups strips __id__ before calling the generator, so the
        # generator schema must match the tuples it actually receives.
        llm_input_schema = {
            k: v for k, v in input_schema.items() if k != DEFAULT_ID_COL
        }
        super().__init__(
            generator=Generator(
                model_name,
                OpType.GROUPBY,
                GeneratorConfig.GEN,
                llm_input_schema,
                output_schema,
                in_context_examples,
                tuple_batch_size=tuple_batch_size,
                prompt_batch_size=prompt_batch_size,
                enable_metrics=enable_metrics,
            ),
            group_by_instruction_section=group_by_instruction_section,
            output_schema=output_schema,
            values=values,
        )
        self.model_name = model_name  # Store for clone

    def clone(self) -> 'LLMGroupByImplBase':
        """Create a new instance with same configuration"""
        cloned = LLMGroupByImplBase(
            input_schema=self.generator.input_schema,
            output_schema=self.output_schema,
            model_name=self.model_name,
            group_by_instruction_section=self.group_by_instruction_section,
            values=self.values,
            in_context_examples=self.generator.in_context_examples,
            tuple_batch_size=self.generator.tuple_batch_size,
            prompt_batch_size=self.generator.prompt_batch_size,
            enable_metrics=self.generator.enable_metrics,
        )
        cloned.existing_groups = self.existing_groups.copy()
        return cloned
