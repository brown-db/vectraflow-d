from abc import ABC, abstractmethod
from typing import Any, Dict, Hashable, List, Optional, Sequence

from vectraflow.constants import DEFAULT_ID_COL


class GroupByImpl(ABC):
    @abstractmethod
    async def get_group_keys(self, tuples: List[dict]) -> List[Hashable]:
        pass

    @abstractmethod
    def clone(self) -> 'GroupByImpl':
        """Create a new instance of this group-by implementation"""
        pass


class GroupByImplBase(GroupByImpl):
    def __init__(self, group_by_keys: List[str]):
        self.group_by_keys = group_by_keys

    async def get_group_keys(self, tuples: List[dict]) -> List[Hashable]:
        # group-key: tuple
        return [tuple(t[key] for key in self.group_by_keys) for t in tuples]

    def clone(self) -> 'GroupByImplBase':
        return GroupByImplBase(self.group_by_keys)


class StaticGroupByImpl(GroupByImpl):
    """
    Master class for group-by over a fixed, predefined set of groups.

    The group labels are known up front, so grouping is a classification
    problem: every tuple is assigned to one of ``values``. Subclasses decide
    how that assignment is made (an LLM call, nearest embedding, ...) by
    implementing :meth:`assign_groups`.
    """

    def __init__(self, values: Optional[Sequence[str]] = None):
        self.values = list(values) if values else []
        self.existing_groups: List[Any] = []

    @abstractmethod
    async def assign_groups(self, tuples: List[dict]) -> List[Hashable]:
        """Return the group key for each tuple, in order."""

    @staticmethod
    def strip_id_column(tuples: List[dict]) -> List[dict]:
        """Drop the internal id column before handing tuples to a model."""
        return [
            {k: v for k, v in tuple_data.items() if k != DEFAULT_ID_COL}
            for tuple_data in tuples
        ]

    async def get_group_keys(self, tuples: List[dict]) -> List[Hashable]:
        if not tuples:
            return []
        return await self.assign_groups(tuples)


class DynamicGroupByImpl(GroupByImpl):
    """
    Master class for group-by that discovers its groups from the data.

    Subclasses share the group registry and the per-tuple history used for
    evaluation. The simple ones only implement :meth:`assign_groups`; ones that
    refine groups after the fact (renaming, merging) override
    :meth:`get_group_keys` and drive :meth:`track_history` themselves.
    """

    def __init__(
        self,
        group_name_field: str = "group_name",
        group_description_field: str = "group_description",
    ):
        self.group_name_field = group_name_field
        self.group_description_field = group_description_field
        self.existing_groups: Dict[str, str] = {}
        self.history_records: List[Dict[str, Any]] = []
        self._history_tuples: List[Dict[str, Any]] = []
        self._history_group_keys: List[str] = []

    async def assign_groups(self, tuples: List[dict]) -> List[Hashable]:
        """Return the group key for each tuple, in order."""
        raise NotImplementedError(
            f"{type(self).__name__} must implement assign_groups or override get_group_keys."
        )

    def get_existing_groups(self) -> dict:
        """Return the current groups and their descriptions"""
        return self.existing_groups.copy()

    def get_group_count(self) -> int:
        """Return the number of unique groups created"""
        return len(self.existing_groups)

    def record_group(self, group_name: str, group_description: str = "") -> None:
        if group_name not in self.existing_groups:
            self.existing_groups[group_name] = group_description

    @staticmethod
    def sanitize_tuple(tuple_data: dict) -> Dict[str, Any]:
        """Remove internal columns from tuple data for history tracking."""
        return {k: v for k, v in tuple_data.items() if not k.startswith("__")}

    def track_history(self, tuples: List[dict], group_keys: Sequence[str]) -> None:
        """Remember which group each tuple landed in, for later evaluation."""
        if not tuples or len(group_keys) != len(tuples):
            return
        self._history_tuples.extend(self.sanitize_tuple(t) for t in tuples)
        self._history_group_keys.extend(group_keys)
        self._rebuild_history_records()

    def _rebuild_history_records(self) -> None:
        """Rebuild cached history records from stored tuples and group assignments.

        Descriptions are resolved at rebuild time so records pick up names that
        were only described after the tuple was assigned.
        """
        rebuilt: List[Dict[str, Any]] = []
        for tuple_data, group_name in zip(self._history_tuples, self._history_group_keys):
            record = dict(tuple_data)
            record[self.group_name_field] = group_name
            record[self.group_description_field] = self.existing_groups.get(group_name, "")
            rebuilt.append(record)
        self.history_records = rebuilt

    def get_cluster_results(self) -> List[Dict[str, Any]]:
        """Return aggregated grouping results for all processed tuples."""
        return [dict(record) for record in self.history_records]

    async def get_group_keys(self, tuples: List[dict]) -> List[Hashable]:
        if not tuples:
            return []
        group_keys = await self.assign_groups(tuples)
        self.track_history(tuples, group_keys)
        return group_keys
