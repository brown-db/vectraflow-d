import asyncio
import traceback
import time
from collections import defaultdict, deque
from typing import Dict, List, Set, Optional, Any

from vectraflow.constants import DEFAULT_QUEUE_SIZE, DEFAULT_EXECUTION_TIMEOUT, ExecutionMode
from vectraflow.op import Op
from vectraflow.op.join import JoinOp
from vectraflow.evaluation import (
    collect_operator_data,
    evaluate_all_operators,
    calculate_end_to_end_accuracy
)


class ExecutionGraph:
    def __init__(self, execution_mode: ExecutionMode = ExecutionMode.PIPELINED, *, idle_timeout_s=DEFAULT_EXECUTION_TIMEOUT, retain_results=True):
        self.idle_timeout_s = idle_timeout_s
        self.retain_results = retain_results
        self.nodes: Set[Op] = set()
        self.edges: Dict[Op, List[Op]] = defaultdict(list)
        self.input_counts: Dict[Op, int] = defaultdict(int)
        self.op_ids: Dict[Op, str] = {}
        self.sorted_ops: List[Op] = []
        self.execution_mode = execution_mode
        self.accuracy_summary: str = ""
        self.e2e_accuracy: Optional[float] = None
        self.total_time: float = 0.0

    def add_edge(self, from_op: Op, to_op: Op):
        """Adds a downstream operator."""
        # Check for duplicate edges
        if to_op not in self.edges[from_op]:
            self.edges[from_op].append(to_op)
            self.input_counts[to_op] += 1
        self.nodes.update([from_op, to_op])
        if not to_op.output_queue:
            to_op.output_queue = asyncio.Queue(DEFAULT_QUEUE_SIZE)
        to_op.input_queue = from_op.output_queue

    def add_node(self, op: Op):
        """Adds a source operator."""
        self.nodes.add(op)
        if not op.output_queue:
            op.output_queue = asyncio.Queue(DEFAULT_QUEUE_SIZE)

    def add_join_node(self, left_op: Op, right_op: Op, join_op: JoinOp):
        self.edges[left_op].append(join_op)
        self.edges[right_op].append(join_op)
        self.input_counts[join_op] += 2
        self.nodes.update([left_op, right_op, join_op])
        if not join_op.output_queue:
            join_op.output_queue = asyncio.Queue(DEFAULT_QUEUE_SIZE)
        join_op.left_input_queue = left_op.output_queue
        join_op.right_input_queue = right_op.output_queue

    def get_total_time(self) -> float:
        """Get the total execution time of the pipeline"""
        return self.total_time
    
    def get_e2e_accuracy(self) -> Optional[float]:
        """Get the end-to-end accuracy of the pipeline"""
        return self.e2e_accuracy
    
    @property
    def execution_time(self) -> float:
        """Property to access total execution time"""
        return self.total_time

    def topological_sort(self):
        """Performs topological sorting and assigns IDs."""
        queue = deque([op for op in self.nodes if self.input_counts[op] == 0])
        self.sorted_ops = []

        while queue:
            op = queue.popleft()
            self.sorted_ops.append(op)

            for child in self.edges[op]:
                self.input_counts[child] -= 1
                if self.input_counts[child] == 0:
                    queue.append(child)

        for idx, op in enumerate(self.sorted_ops, start=1):
            id_str = f"{idx:04d}"
            self.op_ids[op] = id_str
            op.set_id(id_str)

    def get_operator_by_id(self, op_id: str) -> Optional[Op]:
        """Get operator by its ID"""
        for op, id_str in self.op_ids.items():
            if id_str == op_id:
                return op
        return None

    async def execute(self):
        """Execute the graph using the configured execution mode"""
        # Always ensure the graph is sorted before execution
        self.topological_sort()
        
        # Start timing execution
        start_time = time.time()
            
        if self.execution_mode == ExecutionMode.SEQUENTIAL:
            results = await self._execute_sequential()
        else:
            results = await self._execute_pipelined()
        
        # Record total execution time (BEFORE evaluation to exclude evaluation overhead)
        end_time = time.time()
        self.total_time = end_time - start_time
        
        # Evaluate operators and calculate accuracy metrics AFTER timing
        processing_ops = [op for op in self.sorted_ops if op.__class__.__name__ != 'SourceOp']
        evaluate_all_operators(processing_ops)        
        operator_results, total_operators, operators_with_accuracy = collect_operator_data(
            processing_ops, self.op_ids
        )
        
        # Calculate and store E2E accuracy directly
        if operators_with_accuracy >= 1:
            self.e2e_accuracy = calculate_end_to_end_accuracy(operator_results)
        else:
            self.e2e_accuracy = None
            
        # Create simple accuracy summary
        self.accuracy_summary = self._create_simple_accuracy_summary(operator_results, len(processing_ops))
        self.operator_results = operator_results  # Store for cost estimator access
        
        return results

    async def _execute_sequential(self):
        """Sequential execution: operators run one after another"""
        # Topological sort already done in execute() method

        sink_ops = [op for op in self.nodes if not self.edges[op]]
        results = {self.op_ids[op]: [] for op in sink_ops}
        none_counts = {op: 0 for op in sink_ops}

        try:
            for op in self.sorted_ops:
                # print(f"Running Operator {op.__class__.__name__}-{self.op_ids[op]}")
                await op.run()

            while True:
                items = await asyncio.gather(*[op.output_queue.get() for op in sink_ops])
                for op, item in zip(sink_ops, items):
                    op_id = self.op_ids[op]
                    if item is None:
                        none_counts[op] += 1
                    else:
                        results[op_id].append(item)

                if all(none_counts[op] > 0 for op in sink_ops):
                    break

        except Exception as e:
            if "JSON parsing failed" in str(e):
                raise e
        

        return results

    async def _execute_pipelined(self):
        """Pipelined execution: operators run concurrently with data flowing through"""
        # Topological sort already done in execute() method

        tasks = []
        failed_ops = set()
                
        # Start all operators concurrently
        for op in self.sorted_ops:
            try:
                op_id = self.op_ids[op]
                op.start()
                task = asyncio.create_task(
                    self._monitor_operator(op), 
                    name=f"op-{op_id}-{op.__class__.__name__}"
                )
                tasks.append(task)
            except Exception as e:
                op_id = self.op_ids.get(op, 'unknown')
                print(f"❌ Error starting {op.__class__.__name__}-{op_id}: {e}")
                failed_ops.add(op)

        if failed_ops:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            raise RuntimeError(f"Failed to start operators: {[self.op_ids[op] for op in failed_ops]}")

        sink_ops = [op for op in self.nodes if not self.edges[op] and op not in failed_ops]
        results = {self.op_ids[op]: [] for op in sink_ops}
        none_counts = {op: 0 for op in sink_ops}
        cancelled = False

        try:
            # Collect results from sink operators
            while True:
                try:
                    items = await asyncio.wait_for(
                        asyncio.gather(*[op.output_queue.get() for op in sink_ops]),
                        timeout=self.idle_timeout_s,
                    )
                    for op, item in zip(sink_ops, items):
                        op_id = self.op_ids[op]
                        if item is None:
                            none_counts[op] += 1
                            # print(f"🔚 {op.__class__.__name__}-{op_id} sent termination signal (count: {none_counts[op]})")
                        elif self.retain_results:
                            results[op_id].append(item)
                    # Check if all sink operators have signaled completion
                    if all(none_counts[op] > 0 for op in sink_ops):
                        break
                except TimeoutError:
                    print("Pipeline execution timed out. Current state:")
                    for op in sink_ops:
                        print(f"- {op.__class__.__name__}-{self.op_ids[op]}: {none_counts[op]} None received")
                    raise
        except asyncio.CancelledError:
            # Ctrl+C or task cancellation: consume so inner wait_for/gather exception is retrieved, then cleanup in finally
            cancelled = True
        except Exception as e:
            # Re-raise JSON parsing failures to skip the entire experiment
            if "JSON parsing failed" in str(e):
                raise e
            # Don't print error messages here - let cost estimator handle it

        finally:
            for task in tasks:
                if not task.done():
                    task.cancel()
            # Wait for all tasks to complete or be cancelled (consume their exceptions so no "never retrieved" warning)
            await asyncio.gather(*tasks, return_exceptions=True)

        if cancelled:
            raise asyncio.CancelledError()
        return results

    async def cleanup(self):
        """Clean up resources for all operators in the execution graph"""
        for op in self.sorted_ops:
            await op.cleanup()

    def _create_simple_accuracy_summary(self, operator_results: Dict[str, Dict], total_operators: int) -> str:
        """Create a simple accuracy summary without calling calculate_end_to_end_accuracy again"""
        if not operator_results:
            return "No accuracy metrics available"
        
        summary_parts = []
        operators_with_metrics = 0
        
        for op_id, op_data in operator_results.items():
            metrics = op_data['metrics']
            if metrics:
                operators_with_metrics += 1
                op_name = op_data['op'].__class__.__name__
                
                if 'f1' in metrics and metrics['f1'] is not None:
                    summary_parts.append(f"{op_name}-{op_id}: F1={metrics['f1']:.3f}")
                elif 'bert_f1' in metrics and metrics['bert_f1'] is not None:
                    summary_parts.append(f"{op_name}-{op_id}: BERT-F1={metrics['bert_f1']:.3f}")
                elif 'accuracy' in metrics and metrics['accuracy'] is not None:
                    summary_parts.append(f"{op_name}-{op_id}: Acc={metrics['accuracy']:.3f}")
        
        if not summary_parts:
            return "No accuracy metrics available"
        
        summary = " | ".join(summary_parts)
        
        # Add E2E accuracy if multiple operators and we have it calculated
        if operators_with_metrics > 1 and self.e2e_accuracy is not None:
            summary += f"\nEnd-to-End Accuracy: {self.e2e_accuracy:.3f}"
        
        return summary

    async def _monitor_operator(self, op: Op):
        """Monitor an individual operator and handle errors gracefully"""
        try:
            await op.wait_for_completion()
            # print(f"Operator {op.__class__.__name__}-{self.op_ids[op]} completed successfully")
        except Exception as e:
            # Re-raise JSON parsing failures to skip the entire experiment
            if "JSON parsing failed" in str(e):
                raise e
            # Don't print error messages here - let cost estimator handle it
            if op.output_queue:
                try:
                    await op.output_queue.put(None)
                except Exception:
                    pass  # Queue might be closed
            raise
