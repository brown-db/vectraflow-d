from abc import ABC, abstractmethod
from typing import List, Sequence

from vectraflow.core import Table


class BatchJoinImpl(ABC):
    @abstractmethod
    async def finalize(self, left_table: Table, right_table: Table) -> List[dict]:
        pass

    def get_output_schema(self) -> dict:
        return self.output_schema


class KeyedBatchJoinImpl(BatchJoinImpl):
    """
    Master class for batch joins that pair left rows with right rows on join keys.

    Materializing both sides, walking the pairs and projecting the output tuple
    are the same regardless of how "matching" is defined, so subclasses only
    implement :meth:`match_indices` — which right-hand rows a given left row
    joins with.
    """

    def __init__(
        self,
        left_join_keys: List[str],
        right_join_keys: List[str],
        output_schema: dict,
    ):
        if not left_join_keys:
            raise ValueError("At least one left join key is required.")
        if not right_join_keys:
            raise ValueError("At least one right join key is required.")
        if len(left_join_keys) != len(right_join_keys):
            raise ValueError(
                f"Join key counts must match: {len(left_join_keys)} left vs "
                f"{len(right_join_keys)} right."
            )

        self.left_join_keys = list(left_join_keys)
        self.right_join_keys = list(right_join_keys)
        self.output_schema = output_schema

    @abstractmethod
    async def match_indices(
        self,
        left_tuples: List[dict],
        right_tuples: List[dict],
    ) -> List[List[int]]:
        """For each left row, the indices of the right rows it joins with."""

    def validate_keys(self, tuples: Sequence[dict], keys: Sequence[str]) -> None:
        for tuple_data in tuples:
            missing = [key for key in keys if key not in tuple_data]
            if missing:
                raise KeyError(f"Join key(s) {missing} missing from tuple {tuple_data}.")

    def build_output_tuple(
        self,
        left_tuple: dict,
        right_tuple: dict,
        left_index: int,
        right_index: int,
    ) -> dict:
        """Project a matched pair onto the output schema.

        The indices are passed through so implementations can annotate the
        result with something about the match itself, such as its score.
        """
        return {
            key: (left_tuple[key] if key in left_tuple else right_tuple[key])
            for key in self.output_schema.keys()
            if key in left_tuple or key in right_tuple
        }

    async def finalize(self, left_table: Table, right_table: Table) -> List[dict]:
        left_tuples = left_table.get_dataframe().to_dict("records")
        right_tuples = right_table.get_dataframe().to_dict("records")
        if not left_tuples or not right_tuples:
            return []

        self.validate_keys(left_tuples, self.left_join_keys)
        self.validate_keys(right_tuples, self.right_join_keys)

        matches = await self.match_indices(left_tuples, right_tuples)
        output = []
        for left_index, right_indices in enumerate(matches):
            for right_index in right_indices:
                output.append(
                    self.build_output_tuple(
                        left_tuples[left_index],
                        right_tuples[right_index],
                        left_index,
                        right_index,
                    )
                )
        return output


class NestedLoopBatchJoinImpl(KeyedBatchJoinImpl):
    """Join rows whose join-key values are equal."""

    async def match_indices(
        self,
        left_tuples: List[dict],
        right_tuples: List[dict],
    ) -> List[List[int]]:
        right_index_by_key = {}
        for index, right_tuple in enumerate(right_tuples):
            key = tuple(right_tuple[k] for k in self.right_join_keys)
            right_index_by_key.setdefault(key, []).append(index)

        return [
            right_index_by_key.get(tuple(left_tuple[k] for k in self.left_join_keys), [])
            for left_tuple in left_tuples
        ]

    def clone(self) -> "NestedLoopBatchJoinImpl":
        return NestedLoopBatchJoinImpl(
            left_join_keys=self.left_join_keys,
            right_join_keys=self.right_join_keys,
            output_schema=self.output_schema,
        )
