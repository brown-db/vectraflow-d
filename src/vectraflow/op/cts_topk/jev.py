import asyncio
import time
from typing import Dict, List, Optional, Sequence, Tuple, Union

from vectraflow.constants import OpType
from vectraflow.op import Op
from vectraflow.op.cts_filter.jev_scoring import _JevPromptScorer
from vectraflow.op.cts_filter.prompts import resolve_standing_prompts, standing_prompt_info
from vectraflow.op.cts_topk.heaps import PromptMinHeaps, collect_prompt_heap_results


class CtsJevTopKOp(_JevPromptScorer, Op):
    """Continuous top-k scored by one Jev question per stored prompt.

    Each prompt's P(yes) is the relevance score. A size-k min-heap is kept
    per prompt, same as :class:`~vectraflow.op.cts_topk.llm.CtsTopKOp`. The
    instruction should be a yes/no question about that value. Jev does not
    generate text, so this operator does not use ``Generator``.
    """

    def __init__(
        self,
        k: int,
        input_schema: dict,
        values: List[str],
        scoring_instruction_template: Union[str, List[str]] = None,
        yaml_path: Optional[str] = None,
        mode: Optional[str] = None,
        reverse: bool = True,
        output_schema: Optional[dict] = None,
        model_name: Optional[str] = None,
        base_url: Optional[str] = None,
        question_type: str = "noul",
        criteria: Optional[Dict[str, str]] = None,
        positive_label: Optional[str] = None,
        prompt_batch_size: Optional[int] = None,
        text_fields: Optional[Sequence[str]] = None,
        include_field_names: bool = True,
        enable_metrics: bool = True,
        instance_name: Optional[str] = None,
        request_timeout_s: float = 120.0,
        model_client=None,
        strict_errors: bool = False,
    ):
        super().__init__(enable_metrics=enable_metrics, instance_name=instance_name)
        self.op_type = OpType.TOPK
        self.k = k
        self.input_schema = input_schema
        self.output_schema = output_schema or {"llm_score": float, "matched_value": str}
        self.values = list(values)
        self.scoring_instruction_template = scoring_instruction_template
        self.yaml_path = yaml_path
        self.mode = mode
        self.reverse = reverse
        self.score_field = "llm_score"
        self.prompts, self.prompt_registry = resolve_standing_prompts(
            self.values,
            scoring_instruction_template,
            yaml_path,
            mode,
            kind="scoring",
        )
        self._init_jev_scorer(
            input_schema=input_schema,
            model_name=model_name,
            base_url=base_url,
            question_type=question_type,
            criteria=criteria,
            positive_label=positive_label,
            threshold=0.0,
            prompt_batch_size=prompt_batch_size,
            text_fields=text_fields,
            include_field_names=include_field_names,
            enable_metrics=enable_metrics,
            request_timeout_s=request_timeout_s,
            model_client=model_client,
            strict_errors=strict_errors,
        )
        self.heaps = PromptMinHeaps(k, len(self.values), reverse=reverse)
        self._eval_records: List[dict] = []

    def get_output_schema(self) -> dict:
        return self.output_schema or {}

    def get_generator_metrics_summary(self) -> str:
        return self._jev_metrics_summary()

    def get_prompt_info(self) -> Dict:
        info = standing_prompt_info(self)
        info["k"] = self.k
        return info

    def _get_batching_size(self) -> int:
        return self.prompt_batch_size

    def _get_tuple_batch_size(self) -> int:
        return 1

    def ranked_groups(self) -> Dict[str, List[Tuple[float, int, dict]]]:
        grouped: Dict[str, List[Tuple[float, int, dict]]] = {}
        for value, items in zip(self.values, self.heaps.ranked()):
            grouped[value] = [
                (score, index, dict(tuple_data))
                for index, (score, tuple_data) in enumerate(items)
            ]
        return grouped

    def reset(self):
        self.heaps.reset()
        self._eval_records.clear()
        self._actual_results.clear()

    def _record_scores(
        self,
        tuples: Sequence[dict],
        prompt_index: int,
        scores: Sequence[float],
    ) -> None:
        value = (
            self.values[prompt_index]
            if prompt_index < len(self.values)
            else f"prompt_{prompt_index}"
        )
        for tuple_data, score in zip(tuples, scores):
            self.heaps.admit(prompt_index, score, tuple_data)
            record = dict(tuple_data)
            record[self.score_field] = float(score)
            record["matched_value"] = value
            self._eval_records.append(record)

    def _concurrency_for(self, n_prompts: int) -> int:
        # Parallel prompts share the configured in-flight budget.
        return max(1, self.prompt_batch_size // max(n_prompts, 1))

    async def _score_prompt(
        self,
        tuples: List[dict],
        prompt: str,
        *,
        max_concurrency: int,
    ) -> List[float]:
        if not tuples:
            return []
        try:
            return await self._jev_scores(tuples, prompt, max_concurrency=max_concurrency)
        except Exception as exc:
            if self.strict_errors:
                raise
            print(f"Warning: {type(self).__name__} Jev scoring failed: {exc}")
            return [0.0] * len(tuples)

    async def _scores_by_prompt(
        self,
        tuples: List[dict],
        admitted: Dict[int, List[int]],
    ) -> List[List[float]]:
        """Score admitted ``(tuple, prompt)`` pairs. Unlisted pairs stay 0."""
        n = len(tuples)
        scores_by_prompt = [[0.0] * n for _ in self.prompts]
        active = [idx for idx, rows in admitted.items() if rows]
        limit = self._concurrency_for(len(active))

        async def _one(prompt_idx: int) -> Tuple[int, List[Tuple[int, float]]]:
            row_idxs = admitted.get(prompt_idx) or []
            if not row_idxs:
                return prompt_idx, []
            subset = [tuples[i] for i in row_idxs]
            scores = await self._score_prompt(
                subset, self.prompts[prompt_idx], max_concurrency=limit
            )
            return prompt_idx, list(zip(row_idxs, scores))

        scored = await asyncio.gather(*[_one(idx) for idx in range(len(self.prompts))])
        for prompt_idx, pairs in scored:
            for row_idx, score in pairs:
                scores_by_prompt[prompt_idx][row_idx] = score
        return scores_by_prompt

    async def process(self, tuples: List[dict]) -> Optional[List[dict]]:
        if not tuples or not self.prompts:
            return None
        start_time = time.time()
        admitted = {idx: list(range(len(tuples))) for idx in range(len(self.prompts))}
        scores_by_prompt = await self._scores_by_prompt(tuples, admitted)
        for prompt_idx, scores in enumerate(scores_by_prompt):
            self._record_scores(tuples, prompt_idx, scores)
        if self.enable_metrics and self.metrics:
            self.metrics.add_batch_metrics(
                batch_size=len(tuples),
                processing_latency=time.time() - start_time,
                queue_wait_time=getattr(self, "_current_queue_wait_time", 0.0),
                output_size=0,
            )
        return None

    def collect_results(self, window_id: Optional[str] = None):
        return collect_prompt_heap_results(
            self.heaps,
            self.values,
            self._eval_records,
            self.output_schema,
            self.score_field,
            window_id=window_id,
        )

    async def finalize_and_get_results(self) -> List[dict]:
        output, evaluation_records = self.collect_results()
        self._actual_results.extend(evaluation_records)
        return output

    async def _finalize_with_metrics(self) -> List[dict]:
        if not self.enable_metrics or not self.metrics:
            return await self.finalize_and_get_results()
        start_time = time.time()
        results = await self.finalize_and_get_results()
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

    async def cleanup(self):
        await super().cleanup()
        await self._close_jev()

    def clone(self) -> "CtsJevTopKOp":
        return CtsJevTopKOp(
            k=self.k,
            input_schema=self.input_schema,
            values=self.values,
            scoring_instruction_template=self.scoring_instruction_template,
            yaml_path=self.yaml_path,
            mode=self.mode,
            reverse=self.reverse,
            output_schema=self.output_schema,
            model_name=self.model_name,
            base_url=self.base_url,
            question_type=self.question_type,
            criteria=self.criteria,
            positive_label=self.positive_label,
            prompt_batch_size=self.prompt_batch_size,
            text_fields=self.text_fields,
            include_field_names=self.include_field_names,
            enable_metrics=self.enable_metrics,
            instance_name=self._instance_name,
            request_timeout_s=self.request_timeout_s,
            model_client=self._injected_model_client,
            strict_errors=self.strict_errors,
        )
