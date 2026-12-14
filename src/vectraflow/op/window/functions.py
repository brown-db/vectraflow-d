from abc import ABC, abstractmethod
from typing import List, Optional, Dict
import pandas as pd
import ast

from vectraflow.op.group_by_impl.group_by_impl import GroupByImpl
from vectraflow.core import Table
from vectraflow.op.agg_impl.llm_agg_impl import LLMAggImplBase


class WindowFunction(ABC):
    """Base class for window functions that process windowed data"""
    @abstractmethod
    async def process(self, tuples: List[dict]) -> Optional[List[dict]]:
        """Process tuples in a window and return results"""
        pass

    @abstractmethod
    def get_output_schema(self) -> dict:
        """Get the output schema for this window function"""
        pass

    @abstractmethod
    def clone(self) -> 'WindowFunction':
        """Create a new instance of this window function"""
        pass

# LLM Window Functions
class LLMAggWindowFunction(WindowFunction):
    """Window function that uses LLM for aggregation"""
    def __init__(self, llm_agg_impl: LLMAggImplBase, group_id: Optional[str] = None):
        self.llm_agg_impl = llm_agg_impl
        self.group_id = group_id

    async def process(self, tuples: List[dict]) -> Optional[List[dict]]:
        if not tuples:
            return None
            
        if self.group_id:
            # Group tuples by group_id
            groups = {}
            for t in tuples:
                group_key = str(t.get(self.group_id, "default"))
                if group_key not in groups:
                    groups[group_key] = []
                groups[group_key].append(t)
                
            # Process each group with LLM aggregation
            results = []
            for group_tuples in groups.values():
                window_agg = self.llm_agg_impl.clone()
                await window_agg.process_tuples(group_tuples)
                result = await window_agg.finalize()
                if result:
                    results.append(result)
                    
            return results if results else None
        else:
            # Original single aggregation behavior
            window_agg = self.llm_agg_impl.clone()
            await window_agg.process_tuples(tuples)
            result = await window_agg.finalize()
            return [result] if result else None

    def get_output_schema(self) -> dict:
        return self.llm_agg_impl.get_output_schema()

    def clone(self) -> 'LLMAggWindowFunction':
        cloned = LLMAggWindowFunction(self.llm_agg_impl, self.group_id)
        # Copy batch sizes and instance name if they exist
        if hasattr(self, 'tuple_batch_size'):
            cloned.tuple_batch_size = self.tuple_batch_size
        if hasattr(self, 'prompt_batch_size'):
            cloned.prompt_batch_size = self.prompt_batch_size
        if hasattr(self, 'enable_metrics'):
            cloned.enable_metrics = self.enable_metrics
        if hasattr(self, '_instance_name'):
            cloned._instance_name = self._instance_name
        return cloned

# LLM GroupBy Window Functions
class LLMGroupByWindowFunction(WindowFunction):
    """Window function that uses LLM for grouping and aggregation"""
    def __init__(self, llm_group_by_op, agg_function: WindowFunction):
        """
        Args:
            llm_group_by_op: LLMGroupByOp instance from vectraflow.op.llm_group_by
            agg_function: WindowFunction for aggregation
        """
        self.llm_group_by_op = llm_group_by_op
        self.agg_function = agg_function

    async def process(self, tuples: List[dict]) -> Optional[List[dict]]:
        if not tuples:
            return None

        # Get LLM-generated group keys using the LLMGroupByOp from vectraflow.op.llm_group_by
        group_keys = await self.llm_group_by_op.get_group_keys(tuples)

        # Group tuples by key
        groups = {}
        for t, key in zip(tuples, group_keys):
            if key not in groups:
                groups[key] = []
            groups[key].append(t)

        # Process each group with aggregation function
        results = []
        for group_tuples in groups.values():
            group_results = await self.agg_function.process(group_tuples)
            if group_results:
                results.extend(group_results)

        return results

    def get_output_schema(self) -> dict:
        return self.agg_function.get_output_schema()

    def clone(self) -> 'LLMGroupByWindowFunction':
        return LLMGroupByWindowFunction(
            self.llm_group_by_op,  # Share the same LLMGroupByOp instance
            self.agg_function.clone()
        )

# GroupBy Window Functions
class GroupByWindowFunction(WindowFunction):
    """Window function that performs grouping and aggregation"""
    def __init__(self, group_by_impl: GroupByImpl, agg_function: WindowFunction):
        self.group_by_impl = group_by_impl
        self.agg_function = agg_function

    async def process(self, tuples: List[dict]) -> Optional[List[dict]]:
        if not tuples:
            return None

        # Create new instance for each window to avoid state mixing
        window_group_by = self.group_by_impl.clone()

        # Get group keys for each tuple
        group_keys = await window_group_by.get_group_keys(tuples)

        # Group tuples by key
        groups = {}
        for t, key in zip(tuples, group_keys):
            if key not in groups:
                groups[key] = []
            groups[key].append(t)

        # Process each group with aggregation function
        results = []
        for group_tuples in groups.values():
            group_results = await self.agg_function.process(group_tuples)
            if group_results:
                results.extend(group_results)

        return results

    def get_output_schema(self) -> dict:
        return self.agg_function.get_output_schema()

    def clone(self) -> 'GroupByWindowFunction':
        return GroupByWindowFunction(
            self.group_by_impl,
            self.agg_function.clone()
        )


# Simple aggregation functions
class SumWindowFunction(WindowFunction):
    """Window function that calculates sum of specified fields"""
    def __init__(self, sum_fields: List[str]):
        self.sum_fields = sum_fields

    async def process(self, tuples: List[dict]) -> Optional[List[dict]]:
        if not tuples:
            return None
        result = {}
        for field in self.sum_fields:
            result[f"sum_{field}"] = sum(t[field] for t in tuples)
        return [result]

    def get_output_schema(self) -> dict:
        return {f"sum_{field}": "float" for field in self.sum_fields}

    def clone(self) -> 'SumWindowFunction':
        return SumWindowFunction(self.sum_fields)


class CountWindowFunction(WindowFunction):
    """Window function that counts tuples"""
    async def process(self, tuples: List[dict]) -> Optional[List[dict]]:
        return [{"count": len(tuples)}] if tuples else None

    def get_output_schema(self) -> dict:
        return {"count": "int"}

    def clone(self) -> 'CountWindowFunction':
        return CountWindowFunction()


class AverageWindowFunction(WindowFunction):
    """Window function that calculates average of specified fields"""
    def __init__(self, avg_fields: List[str]):
        self.avg_fields = avg_fields

    async def process(self, tuples: List[dict]) -> Optional[List[dict]]:
        if not tuples:
            return None
        result = {}
        for field in self.avg_fields:
            values = [t[field] for t in tuples]
            result[f"avg_{field}"] = sum(values) / len(values)
        return [result]

    def get_output_schema(self) -> dict:
        return {f"avg_{field}": "float" for field in self.avg_fields}

    def clone(self) -> 'AverageWindowFunction':
        return AverageWindowFunction(self.avg_fields)


class TopKWindowFunction(WindowFunction):
    """Window function that selects top K tuples based on a score field within each group"""
    def __init__(self, k: int, score_field: str, group_id: Optional[str] = None, reverse: bool = True, output_schema: Optional[dict] = None):
        self.k = k
        self.score_field = score_field
        self.group_id = group_id
        self.reverse = reverse
        self._output_schema = output_schema

    async def process(self, tuples: List[dict]) -> Optional[List[dict]]:
        if not tuples:
            return None
            
        if not self.group_id:
            # Sort all tuples by score if no group_id
            sorted_tuples = sorted(
                tuples,
                key=lambda x: x.get(self.score_field, 0),
                reverse=self.reverse
            )
            return sorted_tuples[:self.k]
        
        # Group tuples by group_id
        groups = {}
        for t in tuples:
            group_key = t.get(self.group_id)
            if group_key not in groups:
                groups[group_key] = []
            groups[group_key].append(t)
            
        # Get top k for each group
        results = []
        for group_tuples in groups.values():
            sorted_group = sorted(
                group_tuples,
                key=lambda x: x.get(self.score_field, 0),
                reverse=self.reverse
            )
            results.extend(sorted_group[:self.k])
            
        return results

    def get_output_schema(self) -> dict:
        return self._output_schema if self._output_schema else {}

    def clone(self) -> 'TopKWindowFunction':
        return TopKWindowFunction(
            k=self.k,
            score_field=self.score_field,
            group_id=self.group_id,
            reverse=self.reverse,
            output_schema=self._output_schema
        )

class StandaloneGroupByWindowFunction(WindowFunction):
    """Window function that performs grouping without requiring aggregation"""
    def __init__(self, group_by_impl: GroupByImpl, output_schema: dict):
        self.group_by_impl = group_by_impl
        self._output_schema = output_schema

    async def process(self, tuples: List[dict]) -> Optional[List[dict]]:
        if not tuples:
            return None

        # Create new instance for each window to avoid state mixing
        window_group_by = self.group_by_impl.clone()

        # Get group keys for each tuple
        group_keys = await window_group_by.get_group_keys(tuples)

        # Add group key fields to tuples
        result = []
        for tuple_data, key in zip(tuples, group_keys):
            # For LLM group by, the key is a string representation of a dict
            if hasattr(self.group_by_impl, "get_output_schema"):
                # Parse the key string back into a dict
                key_dict = ast.literal_eval(key)
                # Add group key fields to the tuple
                for field, value in key_dict.items():
                    if field in self._output_schema:
                        tuple_data[field] = value
            result.append(tuple_data)

        return result

    def get_output_schema(self) -> dict:
        return self._output_schema

    def clone(self) -> 'StandaloneGroupByWindowFunction':
        return StandaloneGroupByWindowFunction(
            self.group_by_impl.clone(),
            self._output_schema
        )

class IdentityWindowFunction(WindowFunction):
    """Window function that returns tuples as-is without any processing"""
    
    def get_output_schema(self) -> dict:
        return {}
    
    async def process(self, tuples: List[dict]) -> Optional[List[dict]]:
        return tuples
    
    def clone(self) -> 'IdentityWindowFunction':
        return IdentityWindowFunction()