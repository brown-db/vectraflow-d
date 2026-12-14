from typing import List, Optional, Any, Dict, Tuple
import heapq
import time
from abc import abstractmethod
from collections import defaultdict
import json
from vectraflow.op import Op


class ScoredTopKOp(Op):
    """
    Top-k over a stream where a subclass decides how tuples are scored.

    Grouping, buffering, ranking, padding to k, and the evaluation records are
    the same no matter where the scores come from, so they live here and each
    implementation only supplies :meth:`score_tuples`. Scoring happens as
    batches arrive; only the ranking waits for the end of the stream.
    """

    def __init__(
        self,
        k: int,
        input_schema: dict,
        output_schema: Optional[dict] = None,
        reverse: bool = True,
        enable_metrics: bool = True,
        instance_name: Optional[str] = None,
        group_id: Optional[str] = None,
    ):
        super().__init__(enable_metrics=enable_metrics, instance_name=instance_name)
        from vectraflow.constants import OpType

        self.op_type = OpType.TOPK
        self.k = k
        self.input_schema = input_schema
        self.output_schema = output_schema or {"llm_score": int}
        self.reverse = reverse
        self.group_id = group_id
        self.group_items: Dict[Any, List[Tuple[float, int, dict]]] = defaultdict(list)
        self.counter = 0

    @abstractmethod
    async def score_tuples(self, tuples: List[dict]) -> List[float]:
        """Score each tuple, in order.

        Receives the original tuples so implementations can annotate them in
        place with any extra fields their output schema declares. Use
        :meth:`_strip_internal_fields` before handing them to a model.
        """

    @property
    def score_field(self) -> str:
        """Name the evaluation records use for the score."""
        return "llm_score"

    def get_output_schema(self) -> dict:
        return self.output_schema or {}

    def reset(self):
        """Drop buffered state so the operator can be reused for a new window."""
        self.group_items.clear()
        self.counter = 0
        self._actual_results.clear()

    @staticmethod
    def _strip_internal_fields(tuples: List[dict]) -> List[dict]:
        return [
            {k: v for k, v in tuple_data.items() if not k.startswith("__")}
            for tuple_data in tuples
        ]

    async def process(self, tuples: List[dict]) -> Optional[List[dict]]:
        """Score a batch and buffer it. Nothing is emitted until the stream ends."""
        if not tuples:
            return None

        start_time = time.time()
        try:
            scores = await self.score_tuples(tuples)
            if len(scores) != len(tuples):
                raise ValueError(
                    f"score_tuples returned {len(scores)} scores for {len(tuples)} tuples."
                )
        except Exception as exc:
            print(f"Warning: {type(self).__name__} scoring failed for batch: {exc}")
            scores = [0.0] * len(tuples)

        # Charged here rather than in run() so the window-function path, which
        # calls process() directly, records the same metrics.
        if self.enable_metrics and self.metrics:
            self.metrics.add_batch_metrics(
                batch_size=len(tuples),
                processing_latency=time.time() - start_time,
                queue_wait_time=getattr(self, "_current_queue_wait_time", 0.0),
                output_size=0,
            )

        for tuple_data, score in zip(tuples, scores):
            self._buffer(tuple_data, score)
        return None

    def _group_key(self, tuple_data: dict) -> Any:
        """Prefer an explicit ``__group_id__``, then the configured group field."""
        if "__group_id__" in tuple_data and tuple_data["__group_id__"] is not None:
            return tuple_data["__group_id__"]
        if self.group_id:
            return str(tuple_data.get(self.group_id, "default"))
        return "default"

    def _buffer(self, tuple_data: dict, score: float, group_key: Optional[Any] = None) -> None:
        if group_key is None:
            group_key = self._group_key(tuple_data)
        self.counter += 1
        self.group_items[group_key].append((float(score), self.counter, tuple_data))

    def ranked_groups(self) -> Dict[Any, List[Tuple[float, int, dict]]]:
        """Buffered tuples per group, best first."""
        return {
            group_key: sorted(items, key=lambda item: (item[0], item[1]), reverse=self.reverse)
            for group_key, items in self.group_items.items()
        }

    def collect_results(self, window_id: Optional[str] = None) -> Tuple[List[dict], List[dict]]:
        """Split the buffer into the top-k output and the full evaluation record set.

        Every scored tuple lands in the evaluation records, not just the top-k,
        because accuracy is measured against the whole ranking.
        """
        output: List[dict] = []
        evaluation_records: List[dict] = []

        for group_key, sorted_items in self.ranked_groups().items():
            for score, _, tuple_data in sorted_items:
                record = tuple_data.copy()
                record.pop("__group_id__", None)
                record[self.score_field] = score
                record["__group_id__"] = group_key
                if window_id is not None:
                    record["__window_id__"] = window_id
                evaluation_records.append(record)

            top_k = sorted_items[: self.k]
            for _, _, tuple_data in top_k:
                clean_tuple = tuple_data.copy()
                clean_tuple.pop("__group_id__", None)
                output.append(clean_tuple)

            # Pad so every group always emits exactly k tuples.
            for _ in range(self.k - len(top_k)):
                empty_tuple = {field: None for field in self.output_schema.keys()}
                output.append(empty_tuple)
                empty_record = empty_tuple.copy()
                empty_record[self.score_field] = None
                evaluation_records.append(empty_record)

        return output, evaluation_records

    async def finalize_and_get_results(self) -> List[dict]:
        """Rank the buffer and return the top-k, recording evaluation data."""
        output, evaluation_records = self.collect_results()
        self._actual_results.extend(evaluation_records)
        return output

    async def _finalize_with_metrics(self) -> List[dict]:
        """Finalize, charging the emitted tuples so selectivity is observable.

        ``process`` emits nothing, so without this the operator would report
        zero output tuples and the optimizer would read its selectivity as 0.
        """
        if not self.enable_metrics or not self.metrics:
            return await self.finalize_and_get_results()

        start_time = time.time()
        results = await self.finalize_and_get_results()
        # batch_size=0: the inputs were already counted while scoring.
        self.metrics.add_batch_metrics(
            batch_size=0,
            processing_latency=time.time() - start_time,
            queue_wait_time=0.0,
            output_size=len(results),
        )
        return results

    async def run(self):
        try:
            while True:
                tuples = await self._get_input_batch()
                if tuples is None:
                    results = await self._finalize_with_metrics()
                    if results:
                        await self._put_output_batch(results)
                    break
                await self.process(tuples)
        except Exception as exc:
            self._print_exception_info(exc)
        finally:
            if self.output_queue:
                await self.output_queue.put(None)


class TopKOp(Op):
    """
    Maintains a priority queue to select top k elements from a stream based on a score field.
    The operator will buffer elements until the stream ends, then output the top k per group.
    """

    def __init__(
        self,
        k: int,
        score_field: str,
        reverse: bool = True,
        output_schema: Optional[dict] = None
    ):
        super().__init__()
        self.k = k
        self.score_field = score_field
        self.reverse = reverse
        self.output_schema = output_schema
        self.group_heaps = defaultdict(list)  # group -> heap
        self.counter = 0  # Unique counter for tiebreaking

    def _format_debug_output(self, data: Any, max_length: int = 200) -> str:
        """
        Format data for debug output with length limiting and proper handling of different types.
        
        Args:
            data: Data to format (can be dict, list, or heap entries)
            max_length: Maximum length for the output string
            
        Returns:
            Formatted string representation of the data
        """
        try:
            if isinstance(data, (list, dict)):
                # For lists and dicts, use json for consistent formatting
                formatted = json.dumps(data, ensure_ascii=False)
            else:
                # For heap entries, format tuple components separately
                formatted = str(data)
            
            if len(formatted) > max_length:
                # If too long, truncate and indicate truncation
                return formatted[:max_length] + "..."
            return formatted
        except Exception as e:
            return f"<Error formatting debug output: {str(e)}>"

    def get_output_schema(self) -> dict:
        # Return the specified output schema or an empty dict if none provided
        return self.output_schema or {}

    async def process(self, tuples: List[dict]) -> Optional[List[dict]]:
        for tuple_data in tuples:
            # Get score and convert to float, defaulting to 0 if not found
            try:
                score = float(tuple_data.get(self.score_field, 0))
            except (ValueError, TypeError):
                score = 0.0
            
            # For max heap (reverse=True), negate the score since heapq is a min heap
            heap_score = -score if self.reverse else score
            
            # Use counter for tiebreaking to maintain stable ordering
            self.counter += 1
            
            # Get group key from __group_id__ field
            group_key = tuple_data.get('__group_id__', 'default')
            
            heap = self.group_heaps[group_key]
            
            if len(heap) < self.k:
                # Heap not full, add new element
                heapq.heappush(heap, (heap_score, self.counter, tuple_data))
            else:
                # If this score is better than the worst in heap
                if heap_score < heap[0][0]:
                    # Remove worst and add new
                    heapq.heapreplace(heap, (heap_score, self.counter, tuple_data))
        return None

    async def run(self):
        try:
            while True:
                tuples = await self._get_input_batch()  # Process available tuples for TopK
                if tuples is None:
                    # End of stream, output the top k for each group separately
                    for group_key, group_heap in self.group_heaps.items():
                        group_result = []
                        while group_heap:
                            _, _, tuple_data = heapq.heappop(group_heap)
                            # Remove internal __group_id__ field before output
                            tuple_data.pop('__group_id__', None)
                            group_result.append(tuple_data)
                        
                        # Reverse to get correct order (highest to lowest for reverse=True)
                        if self.reverse:
                            group_result.reverse()
                        
                        # Output each group separately
                        if group_result:
                            await self._put_output_batch(group_result)
                    break
                
                await self.process(tuples)
                
        except Exception as e:
            self._print_exception_info(e)
        finally:
            if self.output_queue:
                await self.output_queue.put(None) 