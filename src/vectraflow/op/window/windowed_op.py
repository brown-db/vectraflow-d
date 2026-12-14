"""
Windowed operator.

Following Flink, windowing and window processing are separate concerns:

* the :class:`~vectraflow.op.window.assigners.WindowAssigner` decides which
  window a tuple belongs to and when a window is complete,
* the :class:`~vectraflow.op.window.context.StatelessWindowFunction` decides what
  a completed window computes,
* :class:`WindowedOp` is the engine that drives the two and moves stream time
  forward.

Legacy :class:`~vectraflow.op.window.functions.WindowFunction` implementations
(without a :class:`~vectraflow.op.window.context.WindowContext`) are wrapped
automatically at construction time.
"""
from typing import Any, Dict, List, Optional
import asyncio
import time
from collections import defaultdict

from vectraflow.op.op import Op
from vectraflow.op.window.assigners import Window, WindowAssigner
from vectraflow.op.window.context import (
    LegacyWindowFunctionAdapter,
    StatelessWindowFunction,
    WindowContext,
    WindowMetadata,
)


def _is_topk_function(window_function) -> bool:
    """Whether this window function computes a top-k."""
    return hasattr(window_function, 'topk_op') or 'TopK' in type(window_function).__name__


def _coerce_window_function(window_function) -> StatelessWindowFunction:
    if isinstance(window_function, StatelessWindowFunction):
        return window_function
    from vectraflow.op.window.functions import WindowFunction

    if isinstance(window_function, WindowFunction):
        return LegacyWindowFunctionAdapter(window_function)
    raise TypeError(
        f"window_function must be StatelessWindowFunction or WindowFunction, "
        f"got {type(window_function)!r}"
    )


class WindowedOp(Op):
    """Assigns tuples to windows and runs the window function over each completed one."""

    def __init__(self, window_assigner: WindowAssigner, window_function):
        window_function = _coerce_window_function(window_function)

        self.window_function = window_function
        self._function_reports_own_results = getattr(window_function, 'reports_own_results', False)

        super().__init__(
            window_assigner=window_assigner,
            enable_metrics=getattr(window_function, 'enable_metrics', True),
            instance_name=getattr(window_function, '_instance_name', None),
        )

        from vectraflow.constants import OpType
        self.op_type = OpType.TOPK if _is_topk_function(window_function) else OpType.AGG

        self.current_time = 0.0

        self.tuple_batch_size = getattr(window_function, 'tuple_batch_size', None)
        self.prompt_batch_size = getattr(window_function, 'prompt_batch_size', None)

        self.debug_windows = False
        self.window_info: List[Dict[str, Any]] = []
        self.error: Optional[Exception] = None

    @property
    def metrics(self):
        if self._function_reports_own_results:
            delegate = getattr(self.window_function, 'topk_op', None)
            return delegate.metrics if delegate is not None else None
        return self._own_metrics

    @metrics.setter
    def metrics(self, value):
        self._own_metrics = value

    def _advance_clock(self, tuple_data: dict) -> float:
        timestamp = tuple_data.get('timestamp')
        if isinstance(timestamp, (int, float)) and not isinstance(timestamp, bool):
            self.current_time = max(self.current_time, float(timestamp))
        return self.current_time

    async def process(self, tuples: List[dict]) -> Optional[List[dict]]:
        if not tuples:
            return None

        for tuple_data in tuples:
            assign_async = getattr(self.window_assigner, "assign_windows_async", None)
            args = (tuple_data, self.tuple_count, self._advance_clock(tuple_data))
            if assign_async is not None:
                await assign_async(*args)
            else:
                self.window_assigner.assign_windows(*args)
            self.tuple_count += 1

        completed = self.window_assigner.get_windows(self.tuple_count, self.current_time)
        return await self._run_windows(completed)

    async def finalize(self) -> Optional[List[dict]]:
        final = self.window_assigner.get_windows(self.tuple_count, float('inf'))
        return await self._run_windows(final)

    async def _run_windows(self, windows: List[Window]) -> Optional[List[dict]]:
        for window in windows:
            self._record_window(window)
        score_together = getattr(self.window_function, "process_windows", None)
        if score_together is not None and len(windows) > 1:
            results = await score_together(
                [(window.tuples, self._context_for(window)) for window in windows]
            )
            return results or None

        results: List[dict] = []
        for window in windows:
            window_results = await self.window_function.process(
                window.tuples, self._context_for(window)
            )
            if window_results:
                results.extend(window_results)
        return results or None

    def _context_for(self, window: Window) -> WindowContext:
        metadata = WindowMetadata(
            window_id=window.window_id,
            start_time=window.start,
            end_time=window.end,
            tuple_count=len(window.tuples),
            group_key=self._extract_group_key(window.tuples),
        )
        return WindowContext(metadata=metadata, parent_operator=self)

    def _extract_group_key(self, tuples: List[dict]) -> Optional[str]:
        if not tuples:
            return None

        first_tuple = tuples[0]
        if '__group_id__' in first_tuple:
            return str(first_tuple['__group_id__'])

        for source in (self.window_assigner, self.window_function):
            field = getattr(source, 'group_id', None)
            if field and field in first_tuple:
                return str(first_tuple[field])
        return None

    def _get_batching_size(self) -> int:
        if self.tuple_batch_size is None and self.prompt_batch_size is None:
            return super()._get_batching_size()
        return (self.tuple_batch_size or 1) * (self.prompt_batch_size or 1)

    async def run(self):
        try:
            while True:
                if hasattr(self.window_assigner, "assign_windows_async"):
                    # Online semantic state is sequential. Emit each cut before
                    # considering the next queued tuple, even under a backlog.
                    tuples = await self._get_input_batch_hard_constraint(1)
                else:
                    tuples = await self._get_input_batch()
                end_of_stream = tuples is None

                started = time.time()
                results = await (self.finalize() if end_of_stream else self.process(tuples))
                self._charge(
                    inputs=0 if end_of_stream else len(tuples),
                    outputs=len(results) if results else 0,
                    latency=time.time() - started,
                )

                if results:
                    await self._emit(results)
                if end_of_stream:
                    break

        except Exception as e:
            self.error = e
            self._print_exception_info(e)
        finally:
            if self.output_queue:
                await self.output_queue.put(None)

    async def cleanup(self):
        await super().cleanup()
        decider = getattr(self.window_assigner, "decider", None)
        if decider is not None and hasattr(decider, "aclose"):
            await decider.aclose()
        topk = getattr(self.window_function, "_topk_instance", None)
        if topk is not None:
            await topk.cleanup()

    def _charge(self, inputs: int, outputs: int, latency: float) -> None:
        if self._function_reports_own_results or self._own_metrics is None:
            return
        self._own_metrics.add_batch_metrics(
            batch_size=inputs,
            processing_latency=latency,
            queue_wait_time=getattr(self, '_current_queue_wait_time', 0.0),
            output_size=outputs,
        )

    async def _emit(self, results: List[dict]) -> None:
        if self._function_reports_own_results:
            await asyncio.gather(*(self.output_queue.put(item) for item in results))
        else:
            await self._put_output_batch(results)

    def get_output_schema(self) -> dict:
        return self.window_function.get_output_schema()

    @property
    def input_schema(self) -> dict:
        return getattr(self.window_function, 'input_schema', {})

    def get_ground_truth_data(self):
        if hasattr(self.window_function, 'get_ground_truth_data'):
            return self.window_function.get_ground_truth_data()
        return None

    def apply_batch_sizes(self, tuple_batch_size: Optional[int] = None, prompt_batch_size: Optional[int] = None):
        if tuple_batch_size is not None:
            self.tuple_batch_size = tuple_batch_size
        if prompt_batch_size is not None:
            self.prompt_batch_size = prompt_batch_size

        if hasattr(self.window_function, 'apply_batch_sizes'):
            self.window_function.apply_batch_sizes(tuple_batch_size, prompt_batch_size)

    def clone(self) -> 'WindowedOp':
        return type(self)(
            window_assigner=self.window_assigner.clone(),
            window_function=self.window_function.clone(),
        )

    def _record_window(self, window: Window) -> None:
        if not self.debug_windows:
            return
        self.window_info.append({
            'window_id': window.window_id,
            'tuple_count': len(window.tuples),
            'group': self._extract_group_key(window.tuples),
            'tweets': [t.get('text', '') for t in window.tuples],
        })

    def print_window_structure(self):
        if not self.window_info:
            print("\n⚠️  No window information collected (debug_windows may be disabled)")
            return

        print("\n" + "=" * 80)
        print("📊 FINAL WINDOW STRUCTURE")
        print("=" * 80)

        windows_by_group = defaultdict(list)
        for window in self.window_info:
            windows_by_group[window.get('group') or 'default'].append(window)

        print(f"\n📈 Summary:")
        print(f"  Total Windows: {len(self.window_info)}")
        print(f"  Total Tuples: {sum(w['tuple_count'] for w in self.window_info)}")
        print(f"  Groups: {len(windows_by_group)}")

        for group, windows in sorted(windows_by_group.items()):
            print(f"\n🏷️  Group: {group}")
            print(f"  Windows: {len(windows)}")
            print(f"  Total Tuples: {sum(w['tuple_count'] for w in windows)}")

            for i, window in enumerate(windows, 1):
                print(f"\n  📦 Window {i} ({window['window_id']}):")
                print(f"     Tuple Count: {window['tuple_count']}")
                texts = [text for text in window.get('tweets', []) if text]
                if not texts:
                    print("     ⚠️  No text content available")
                    continue
                print("     Contents:")
                for j, text in enumerate(texts, 1):
                    preview = text[:100] + "..." if len(text) > 100 else text
                    print(f"       {j}. {preview}")

        print("\n" + "=" * 80)
