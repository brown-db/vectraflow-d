import asyncio
import time
from typing import Awaitable, Dict, List, Optional, Sequence, Tuple, TypeVar, Union

from vectraflow.constants import MAX_REQUESTS, OpType
from vectraflow.generator import Generator, GeneratorConfig
from vectraflow.generator.generator import GroundTruthData
from vectraflow.model.model import ModelType
from vectraflow.op import Op
from vectraflow.op.cts_filter.prompts import expand_prompt_template
from vectraflow.op.cts_topk.heaps import (
    PromptMinHeaps,
    collect_prompt_heap_results,
    parse_holding_scores,
)
from vectraflow.op.topk import ScoredTopKOp

T = TypeVar("T")

class CtsTopKOp(Op):
    """
    Continuous top-k scored by an LLM against one or more standing queries.

    Each prompt produces a relevance score. A size-k min-heap is maintained
    per prompt; a tuple is admitted when its score exceeds that heap's
    minimum. Heaps are emitted by :meth:`collect_results` when the window
    (or stream) closes.
    """

    def __init__(
        self,
        k: int,
        input_schema: dict,
        values: List[str],
        model_type: ModelType,
        scoring_instruction_template: Union[str, List[str]] = None,
        yaml_path: Optional[str] = None,
        mode: Optional[str] = None,
        unified: bool = False,
        reverse: bool = True,
        output_schema: Optional[dict] = None,
        in_context_examples: Optional[List[dict]] = None,
        tuple_batch_size: Optional[int] = None,
        prompt_batch_size: Optional[int] = None,
        enable_metrics: bool = True,
        instance_name: Optional[str] = None,
        ground_truth_data: Optional[GroundTruthData] = None,
        completion_model: Optional[str] = None,
        llm_concurrency: Optional[int] = None,
    ):
        super().__init__(enable_metrics=enable_metrics, instance_name=instance_name)
        self.op_type = OpType.TOPK
        self.k = k
        self.input_schema = input_schema
        self.output_schema = output_schema or {"llm_score": int, "matched_value": str}
        self.values = list(values)
        self.model_type = model_type
        self.scoring_instruction_template = scoring_instruction_template
        self.yaml_path = yaml_path
        self.mode = mode
        self.unified = unified
        self.reverse = reverse
        self.in_context_examples = in_context_examples
        self.tuple_batch_size = tuple_batch_size
        self.prompt_batch_size = prompt_batch_size
        self.ground_truth_data = ground_truth_data
        self.completion_model = completion_model
        self.llm_concurrency = max(1, min(llm_concurrency or MAX_REQUESTS, MAX_REQUESTS))
        self._llm_sem = asyncio.Semaphore(self.llm_concurrency)
        self.score_field = "llm_score"

        self.prompts: List[str] = []
        if yaml_path:
            self._setup_yaml_prompts()
        elif scoring_instruction_template is not None:
            if unified:
                if not isinstance(scoring_instruction_template, str):
                    raise ValueError("unified scoring requires a single prompt string")
                self.prompts = [scoring_instruction_template]
            else:
                self.prompts = expand_prompt_template(
                    self.values, scoring_instruction_template, kind="scoring"
                )
        else:
            raise ValueError(
                "Either yaml_path or scoring_instruction_template must be provided"
            )

        self.heaps = PromptMinHeaps(k, len(self.values), reverse=reverse)
        self._eval_records: List[dict] = []

        self.generator = Generator(
            model_type=model_type,
            op_type=OpType.TOPK,
            # SP subprompts use JSON {"llm_score": ...} via TOPK/GEN; unified uses ranking text.
            gen_config=GeneratorConfig.GEN,
            input_schema=self.input_schema,
            output_schema={"ranking": str} if unified else {"llm_score": int},
            in_context_examples=in_context_examples,
            tuple_batch_size=tuple_batch_size,
            prompt_batch_size=prompt_batch_size,
            enable_metrics=enable_metrics,
            ground_truth_data=ground_truth_data,
            completion_model=completion_model,
        )

    def _setup_yaml_prompts(self):
        try:
            from vectraflow.prompt_registry.registry import PromptRegistry
            from vectraflow.prompt_registry.composer import compose_prompt_from_registry

            registry = PromptRegistry(self.yaml_path)
            for value in self.values:
                if not registry.has_category(value):
                    raise ValueError(f"Category '{value}' not found in YAML configuration")
                self.prompts.append(compose_prompt_from_registry(registry, value, self.mode))
        except ImportError:
            raise ImportError(
                "YAML support requires vectraflow.prompt_registry module. "
                "Install required dependencies."
            )
        except ValueError:
            raise
        except Exception as e:
            raise ValueError(f"Failed to load YAML configuration from '{self.yaml_path}': {e}")

    def get_output_schema(self) -> dict:
        return self.output_schema or {}

    def get_instance_name(self) -> str:
        return self.instance_name or f"cts_topk_{id(self)}"

    def get_generator_metrics_summary(self) -> str:
        return self.generator.get_metrics_summary()

    def get_prompt_info(self) -> Dict:
        info = {
            "values": self.values,
            "prompt_count": len(self.prompts),
            "unified": self.unified,
            "k": self.k,
            "source": "yaml" if self.yaml_path else "template",
        }
        if self.yaml_path:
            info["yaml_path"] = self.yaml_path
            info["mode"] = self.mode or "category_default"
        return info

    def ranked_groups(self) -> Dict[str, List[Tuple[float, int, dict]]]:
        """Per-value heap contents, best first, as ``(score, order, tuple)``.

        Same shape as :meth:`vectraflow.op.topk.ScoredTopKOp.ranked_groups`, so
        callers can read one ranking per stored prompt.
        """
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

    @staticmethod
    def _strip_internal_fields(tuples: List[dict]) -> List[dict]:
        return ScoredTopKOp._strip_internal_fields(tuples)

    @staticmethod
    def _extract_score(score_result) -> float:
        if not score_result or "llm_score" not in score_result:
            return 0.0
        try:
            return float(score_result["llm_score"])
        except (TypeError, ValueError):
            return 0.0

    async def _score_one_against_prompt(self, tuple_data: dict, prompt: str) -> float:
        score_results = await self.generator.generate_batch(
            self._strip_internal_fields([tuple_data]),
            {"scoring_instruction_section": prompt},
        )
        return self._extract_score(score_results[0])

    async def score_against_prompt(self, tuples: List[dict], prompt: str) -> List[float]:
        stripped = self._strip_internal_fields(tuples)
        scores = await self._run_bounded(
            [self._score_one_against_prompt(tuple_data, prompt) for tuple_data in stripped]
        )
        return list(scores)

    @staticmethod
    def _ranking_text(score_result) -> str:
        if score_result is None:
            return ""
        if isinstance(score_result, str):
            return score_result
        if isinstance(score_result, dict):
            for key in ("ranking", "llm_score"):
                if key in score_result and score_result[key] is not None:
                    return str(score_result[key])
            return str(score_result)
        return str(score_result)

    async def score_unified(self, tuples: List[dict]) -> List[Dict[str, float]]:
        """One LLM call per tuple; each result is a score map keyed by holding."""
        score_results = await self.generator.generate_batch(
            self._strip_internal_fields(tuples),
            {"scoring_instruction_section": self.prompts[0]},
        )
        return [
            parse_holding_scores(self._ranking_text(result), self.values)
            for result in score_results
        ]

    async def _run_bounded(self, coros: Sequence[Awaitable[T]]) -> List[T]:
        async def _one(coro: Awaitable[T]) -> T:
            async with self._llm_sem:
                return await coro

        return await asyncio.gather(*[_one(coro) for coro in coros])

    def _record_scores(
        self,
        tuples: Sequence[dict],
        prompt_index: int,
        scores: Sequence[float],
    ) -> None:
        value = self.values[prompt_index] if prompt_index < len(self.values) else f"prompt_{prompt_index}"
        for tuple_data, score in zip(tuples, scores):
            self.heaps.admit(prompt_index, score, tuple_data)
            record = dict(tuple_data)
            record[self.score_field] = float(score)
            record["matched_value"] = value
            self._eval_records.append(record)

    async def process(self, tuples: List[dict]) -> Optional[List[dict]]:
        """Score a batch against every stored prompt and admit into the heaps."""
        if not tuples:
            return None
        if not self.prompts:
            return None

        start_time = time.time()
        if self.unified:
            try:
                per_tuple = await self._run_bounded(
                    [self.score_unified([tuple_data]) for tuple_data in tuples]
                )
                per_tuple = [maps[0] for maps in per_tuple]
                if len(per_tuple) != len(tuples):
                    raise ValueError(
                        f"score_unified returned {len(per_tuple)} maps "
                        f"for {len(tuples)} tuples."
                    )
            except Exception as exc:
                print(f"Warning: {type(self).__name__} unified scoring failed: {exc}")
                per_tuple = [{value: 0.0 for value in self.values} for _ in tuples]
            for prompt_index, value in enumerate(self.values):
                self._record_scores(
                    tuples, prompt_index, [scores.get(value, 0.0) for scores in per_tuple]
                )
        else:
            stripped = self._strip_internal_fields(tuples)
            n_prompts = len(self.prompts)
            scores_by_prompt: List[List[float]] = [[0.0] * len(stripped) for _ in range(n_prompts)]

            async def _score_cell(
                prompt_idx: int, prompt: str, tuple_idx: int, tuple_data: dict
            ) -> Tuple[int, int, float]:
                value = (
                    self.values[prompt_idx]
                    if prompt_idx < len(self.values)
                    else f"prompt_{prompt_idx}"
                )
                try:
                    score = await self._score_one_against_prompt(tuple_data, prompt)
                except Exception as exc:
                    print(
                        f"Warning: {type(self).__name__} scoring failed "
                        f"for value '{value}': {exc}"
                    )
                    score = 0.0
                return prompt_idx, tuple_idx, score

            cells = await self._run_bounded(
                [
                    _score_cell(prompt_idx, prompt, tuple_idx, tuple_data)
                    for prompt_idx, prompt in enumerate(self.prompts)
                    for tuple_idx, tuple_data in enumerate(stripped)
                ]
            )
            for prompt_idx, tuple_idx, score in cells:
                scores_by_prompt[prompt_idx][tuple_idx] = score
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

    def collect_results(self, window_id: Optional[str] = None) -> Tuple[List[dict], List[dict]]:
        """Emit heap contents per prompt (padded to k) and the full score log."""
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

    def clone(self) -> "CtsTopKOp":
        return CtsTopKOp(
            k=self.k,
            input_schema=self.input_schema,
            values=self.values,
            model_type=self.model_type,
            scoring_instruction_template=self.scoring_instruction_template,
            yaml_path=self.yaml_path,
            mode=self.mode,
            unified=self.unified,
            reverse=self.reverse,
            output_schema=self.output_schema,
            in_context_examples=self.in_context_examples,
            tuple_batch_size=self.tuple_batch_size,
            prompt_batch_size=self.prompt_batch_size,
            enable_metrics=self.enable_metrics,
            instance_name=self._instance_name,
            ground_truth_data=self.ground_truth_data,
            completion_model=self.completion_model,
            llm_concurrency=self.llm_concurrency,
        )
