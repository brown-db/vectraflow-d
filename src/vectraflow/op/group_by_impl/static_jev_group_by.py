"""Static group-by that assigns each tuple with one JEV choice.

The label set is fixed. Each tuple is a multiple-choice question whose options
are those labels. There is no "new group" option: a closed classification has
to land on one of ``values``.
"""

from typing import Dict, Hashable, List, Optional

from vectraflow.constants import DEFAULT_ID_COL
from vectraflow.model.jev import create_jev_client
from vectraflow.op.group_by_impl.group_by_impl import StaticGroupByImpl
from vectraflow.op.jev_filter import JevFilterMetrics


class StaticJevGroupByImpl(StaticGroupByImpl):
    """One JEV choice over the predefined labels per tuple."""

    def __init__(
        self,
        input_schema: dict,
        values: List[str],
        group_by_instruction_section: str,
        output_schema: dict,
        generator=None,
        jev_model_name: Optional[str] = None,
        jev_base_url: Optional[str] = None,
        enable_metrics: bool = True,
    ):
        if not values:
            raise ValueError("StaticJevGroupByImpl requires at least one group value.")
        super().__init__(values=values)
        self.input_schema = input_schema
        self.group_by_instruction_section = group_by_instruction_section
        self.output_schema = output_schema
        self.generator = generator
        self.jev_model_name = jev_model_name
        self.jev_base_url = jev_base_url
        self.jev_client = create_jev_client(jev_model_name, jev_base_url)
        self.jev_metrics = JevFilterMetrics() if enable_metrics else None
        self.jev_decisions = 0
        self.jev_errors = 0

    def _concurrency(self) -> int:
        size = getattr(self.generator, "prompt_batch_size", None) or 1
        return max(int(size), 1)

    def _state(self, tuple_data: dict) -> str:
        parts = []
        for name in self.input_schema:
            if name == DEFAULT_ID_COL:
                continue
            value = tuple_data.get(name)
            if value is None:
                continue
            text = str(value).strip()
            if not text:
                continue
            parts.append(text if len(self.input_schema) == 1 else f"{name}: {text}")
        return "\n".join(parts)

    def _instructions(self) -> str:
        text = (self.group_by_instruction_section or "").strip()
        for marker in ("Output format", "OUTPUT FORMAT", "Examples"):
            index = text.find(marker)
            if index > 0:
                text = text[:index].strip()
        if not text:
            text = "Choose the single label this input belongs to."
        labels = ", ".join(self.values)
        return (
            f"{text}\n"
            f"Choose exactly one of: {labels}."
        )

    def _criteria(self) -> Dict[str, str]:
        return {
            value: f"The input belongs to {value}."
            for value in self.values
        }

    def _lookup(self, choice: Optional[str]) -> Optional[str]:
        if not choice:
            return None
        if choice in self.values:
            return choice
        target = choice.strip().lower()
        for value in self.values:
            if value.lower() == target:
                return value
        return None

    async def assign_groups(self, tuples: List[dict]) -> List[Hashable]:
        criteria = self._criteria()
        decisions = await self.jev_client.decide_batch(
            [self._state(tuple_data) for tuple_data in tuples],
            self._instructions(),
            question_type="choice",
            criteria=criteria,
            max_concurrency=self._concurrency(),
        )
        labels = []
        for decision in decisions:
            self.jev_decisions += 1
            if self.jev_metrics is not None:
                self.jev_metrics.add([decision])
            label = self._lookup(decision.choice)
            if decision.error or label is None:
                self.jev_errors += 1
                label = self.values[0]
            labels.append(label)
        return labels

    def clone(self) -> "StaticJevGroupByImpl":
        return StaticJevGroupByImpl(
            input_schema=self.input_schema,
            values=list(self.values),
            group_by_instruction_section=self.group_by_instruction_section,
            output_schema=self.output_schema,
            generator=self.generator,
            jev_model_name=self.jev_model_name,
            jev_base_url=self.jev_base_url,
            enable_metrics=self.jev_metrics is not None,
        )
