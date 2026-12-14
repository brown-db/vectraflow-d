import asyncio
import traceback
import time
import inspect
from abc import ABC, abstractmethod
from typing import List, Optional, Dict, Any, Tuple
from collections import defaultdict

from vectraflow.constants import DEFAULT_PROMPT_BATCH_SIZE, BatchingStrategy, BATCHING_STRATEGY, DEFAULT_TUPLE_BATCH_SIZE, MAX_REQUESTS
from vectraflow.op.window.assigners import WindowAssigner


class PerformanceMetrics:
    """Simple performance metrics tracker for operators"""
    
    def __init__(self):
        self.reset()
    
    def reset(self):
        self.total_batches = 0
        self.total_tuples = 0  # Input tuples
        self.total_output_tuples = 0  # Output tuples (for selectivity calculation)
        self.total_processing_time = 0.0
        self.total_queue_wait_time = 0.0
        self.batch_sizes = []
        self.batch_latencies = []
        self.queue_wait_times = []
    
    def add_batch_metrics(self, batch_size: int, processing_latency: float, queue_wait_time: float = 0.0, output_size: int = None):
        self.total_batches += 1
        self.total_tuples += batch_size
        self.total_processing_time += processing_latency
        self.total_queue_wait_time += queue_wait_time
        self.batch_sizes.append(batch_size)
        self.batch_latencies.append(processing_latency)
        self.queue_wait_times.append(queue_wait_time)
        
        # Track output tuples if provided (for selectivity calculation)
        if output_size is not None:
            self.total_output_tuples += output_size
        else:
            # Default: assume no filtering (output = input for non-filter ops)
            self.total_output_tuples += batch_size
    
    def get_summary(self, operator_name: str) -> str:
        if self.total_batches == 0:
            return f"📊 [{operator_name}] No batches processed"
        
        avg_batch_size = self.total_tuples / self.total_batches
        avg_latency = self.total_processing_time / self.total_batches
        throughput = self.total_tuples / self.total_processing_time if self.total_processing_time > 0 else 0
        avg_queue_wait = self.total_queue_wait_time / self.total_batches if self.total_queue_wait_time > 0 else 0
        
        return (f"📊 [{operator_name}] # of batches: {self.total_batches}, "
                f"# of tuples: {self.total_tuples}, "
                f"avg batch size: {avg_batch_size:.1f}, "
                f"avg latency: {avg_latency:.3f}s, "
                f"throughput: {throughput:.1f} tuples/s"
                + (f", avg queue wait: {avg_queue_wait:.3f}s" if avg_queue_wait > 0 else ""))
    
    def get_avg_batch_latency(self) -> float:
        """Get the average batch latency"""
        if self.total_batches == 0:
            return 0.0
        return self.total_processing_time / self.total_batches

    def full_wave_throughput(
        self, nominal_wave_size: int,
    ) -> Optional[Tuple[float, int, int]]:
        """Sustainable rate over full waves only: (throughput, n_full, n_partial).

        One recorded batch is a wave of P concurrent prompts, each carrying T
        tuples, so a full wave has ``nominal_wave_size = P * T`` tuples. On a
        finite stream the trailing partial wave inflates latency per tuple;
        excluding it yields the rate the operator would sustain on an endless
        stream.
        """
        if not self.batch_latencies or not nominal_wave_size or nominal_wave_size <= 0:
            return None
        waves = list(zip(self.batch_sizes, self.batch_latencies))
        full = [(n, lat) for n, lat in waves if n >= nominal_wave_size and lat > 0]
        if not full:
            return None
        tuples = sum(n for n, _ in full)
        elapsed = sum(lat for _, lat in full)
        if elapsed <= 0:
            return None
        return tuples / elapsed, len(full), len(waves) - len(full)


class Op(ABC):
    def __init__(self, window_assigner: Optional[WindowAssigner] = None, enable_metrics: bool = True, instance_name: Optional[str] = None):
        self.id: str = None
        self.input_queue: asyncio.Queue = None
        self.output_queue: asyncio.Queue = None
        self.window_assigner = window_assigner
        self.tuple_count = 0
        self.start_time = time.time()
        self.enable_metrics = enable_metrics
        self.metrics = PerformanceMetrics() if enable_metrics else None
        
        # Store the instance name if provided, otherwise use None (no automatic detection)
        self._instance_name = instance_name
        
        # Store accuracy metrics for this operator
        self.accuracy_metrics: Optional[Dict[str, Any]] = None
        
        # Store actual results for evaluation (collected as they're produced)
        self._actual_results: List[dict] = []
        
    @property
    def instance_name(self) -> Optional[str]:
        """Get the instance name of this operator"""
        return self._instance_name

    def _get_batching_size(self) -> int:
        """
        Calculate the appropriate batch size for this operator based on batching strategy.
        - STRICT mode: prompt_batch_size * tuple_batch_size (for operators that support tuple batching)
                      or just prompt_batch_size (for operators that don't)
        - GREEDY mode: Just tuple_batch_size (we'll adaptively process all available tuples)
        """
        # Check if this operator has a generator that supports tuple batching
        if hasattr(self, 'generator'):
            from vectraflow.generator import GeneratorConfig
            if hasattr(self.generator, 'gen_config'):
                if self.generator.gen_config in [GeneratorConfig.GEN, GeneratorConfig.BOOL]:
                    # This generator supports tuple batching
                    tuple_batch_size, prompt_batch_size = self.generator.get_batch_sizes()
                    if BATCHING_STRATEGY == BatchingStrategy.STRICT:
                        return prompt_batch_size * tuple_batch_size
                    else:
                        return tuple_batch_size
                else:
                    # Generator doesn't support tuple batching - use generator's prompt batch size
                    _, prompt_batch_size = self.generator.get_batch_sizes()
                    return prompt_batch_size
        
        # Default to global prompt batch size for operators without generators
        return DEFAULT_PROMPT_BATCH_SIZE

    def _get_tuple_batch_size(self) -> int:
        """Get the tuple batch size for this operator."""
        if hasattr(self, 'generator'):
            tuple_batch_size, _ = self.generator.get_batch_sizes()
            return tuple_batch_size
        return DEFAULT_TUPLE_BATCH_SIZE
    
    
    def get_accuracy_metrics(self) -> Optional[Dict[str, Any]]:
        """Get accuracy metrics for this operator"""
        return self.accuracy_metrics

    def get_instance_name(self) -> str:
        if hasattr(self, '_instance_name') and self._instance_name:
            return self._instance_name
        
        # Fallback: use id if available, otherwise class name
        if self.id:
            return self.id
        else:
            return f"{self.__class__.__name__}_unknown"


    def set_id(self, id: str):
        self.id = id

    def set_instance_name(self, name: str):
        """Set the instance name for this operator"""
        self._instance_name = name

    def get_operator_identifier(self) -> str:
        """Get the best identifier for this operator (instance name if available, otherwise id)"""
        instance_name = self.get_instance_name()
        if instance_name and not instance_name.startswith(f"{self.__class__.__name__}_"):
            return instance_name
        elif self.id:
            return self.id
        else:
            return f"{self.__class__.__name__}_unknown"

    async def _get_input_batch(self) -> Optional[List[dict]]:
        """
        Fetch elements from the queue based on batching strategy.
        In STRICT mode: waits for exactly _get_batching_size() elements.
        In GREEDY mode: adaptively gets all available tuples from queue.
        Only returns fewer elements if end of stream is encountered.
        """
        queue_wait_start = time.time() if self.enable_metrics else 0
        
        if BATCHING_STRATEGY == BatchingStrategy.STRICT:
            # In strict mode, get the calculated batch size (prompt_batch_size * tuple_batch_size for tuple batching ops)
            batch_size = self._get_batching_size()
            result = await self._get_input_batch_hard_constraint(batch_size)
        else:
            # In greedy mode, get all available tuples
            tuple_batch_size = self._get_tuple_batch_size()
            result = await self._get_input_batch_greedy(tuple_batch_size)
        
        if self.enable_metrics and result and hasattr(self, '_current_queue_wait_time'):
            queue_wait_time = time.time() - queue_wait_start
            self._current_queue_wait_time = queue_wait_time
        
        return result

    async def _get_input_batch_hard_constraint(self, batch_size: int) -> Optional[List[dict]]:
        """
        Fetch exactly batch_size elements, waiting if necessary.
        Only returns fewer elements if end of stream is encountered.
        """
        batch = []
        
        for i in range(batch_size):
            item = await self.input_queue.get()
            if not item:
                # End of stream - put None back for next iteration to detect
                await self.input_queue.put(None)
                
                if batch:
                    return batch
                else:
                    return None
            batch.append(item)
            
        return batch

    async def _get_input_batch_greedy(self, tuple_batch_size: int) -> Optional[List[dict]]:
        """
        Greedy (adaptive) batching - gets all available tuples from the queue up to the limit.
        First waits for at least tuple_batch_size tuples, then adaptively processes as many 
        additional tuples as possible to maximize GPU utilization, but ensures all processed
        tuples are in multiples of tuple_batch_size for consistent prompt structure.
        
        Args:
            tuple_batch_size: Number of tuples per prompt (ensures consistent prompt structure)
        """
        batch = []
        max_tuples = tuple_batch_size * MAX_REQUESTS
        
        # Phase 1: Wait (blocking) for at least tuple_batch_size tuples
        for i in range(tuple_batch_size):
            item = await self.input_queue.get()
            if not item:
                # End of stream - put None back for next iteration to detect
                await self.input_queue.put(None)
                if batch:
                    return batch  # Return partial batch if we have some tuples
                else:
                    return None
            batch.append(item)
        
        # Phase 2: Opportunistically get more complete groups of tuple_batch_size
        # Continue until we can't form another complete group or hit max_tuples
        while len(batch) + tuple_batch_size <= max_tuples:
            # Try to collect a complete group of tuple_batch_size tuples
            temp_group = []
            for i in range(tuple_batch_size):
                try:
                    item = self.input_queue.get_nowait()
                    if not item:
                        # Found end of stream marker
                        await self.input_queue.put(None)
                        # This is the last batch - process all remaining tuples
                        if temp_group:
                            batch.extend(temp_group)
                        return batch
                    temp_group.append(item)
                except asyncio.QueueEmpty:
                    # Not enough items for a complete group, only process complete groups
                    # Put back the partial group for next iteration
                    if temp_group:
                        for temp_item in reversed(temp_group):
                            await self.input_queue.put(temp_item)
                    return batch
            
            # We successfully collected a complete group, add it to batch
            batch.extend(temp_group)
        
        # If we hit max_tuples exactly, we need to check if this is the end
        if len(batch) == max_tuples:
            try:
                item = self.input_queue.get_nowait()
                if item:
                    # More items exist, put this one back
                    await self.input_queue.put(item)
                else:
                    # End of stream marker, put it back
                    await self.input_queue.put(None)
            except asyncio.QueueEmpty:
                pass
        
        return batch

    async def _put_output_batch(self, items: List[dict]):
        """
        Puts all items onto the queue, waiting until all are enqueued
        Also collects items for accuracy evaluation
        """
        # Collect items for accuracy evaluation
        self._actual_results.extend(items)
        
        # Put items on the output queue
        await asyncio.gather(*(self.output_queue.put(item) for item in items))

    def _print_exception_info(self, e: Exception):
        tb = traceback.extract_tb(e.__traceback__)[-1]
        filename, lineno, func, __text = tb
        print(f"Error: {self.__class__.__name__} ({filename}:{lineno} in {func}): {e}")
        print("Full stack trace:")
        print(traceback.format_exc())

    @abstractmethod
    def get_output_schema(self) -> dict:
        pass

    @abstractmethod
    async def process(self, tuples: List[dict]) -> Optional[List[dict]]:
        pass

    def set_id(self, id: str):
        self.id = id

    async def _process_windows(self, tuple_data: dict) -> List[dict]:
        """Process tuple through windows if windowing is enabled"""

        current_time = float(tuple_data.get('timestamp', time.time() - self.start_time))
        
        # Assign tuple to windows
        self.window_assigner.assign_windows(tuple_data, self.tuple_count, current_time)
        self.tuple_count += 1
        
        # Get completed windows
        completed_windows = self.window_assigner.get_windows(self.tuple_count, current_time)
        
        # Process each completed window
        results = []
        for window in completed_windows:
            window_results = await self.process(window.tuples)
            if window_results:
                results.extend(window_results)
                
        return results

    async def _process_with_metrics(self, tuples: List[dict]) -> Optional[List[dict]]:
        """Wrapper around process method that tracks performance metrics"""
        if not self.enable_metrics:
            result = await self.process(tuples)
            return result
        
        batch_start_time = time.time()
        queue_wait_time = getattr(self, '_current_queue_wait_time', 0.0)
        
        # Process the batch
        result = await self.process(tuples)
        
        # Calculate metrics
        batch_end_time = time.time()
        processing_latency = batch_end_time - batch_start_time
        batch_size = len(tuples)
        output_size = len(result) if result else 0
        
        # Record metrics
        self.metrics.add_batch_metrics(batch_size, processing_latency, queue_wait_time, output_size)
        
        return result

    async def run(self):
        """
        Main loop for consuming input and producing output.
        Uses batching strategy to determine how many tuples to process at once.
        Processes tuples in chunks to respect MAX_OPPORTUNISTIC_REQUESTS.
        """
        try:
            while True:
                tuples = await self._get_input_batch()
                if tuples is None:
                    break
                    
                if self.window_assigner:
                    # Process each tuple through windows
                    results = []
                    for tuple_data in tuples:
                        window_results = await self._process_windows(tuple_data)
                        if window_results:
                            results.extend(window_results)
                
                    if results:
                        await self._put_output_batch(results)
                else:
                    result = await self._process_with_metrics(tuples)
                    if result is not None:
                        await self._put_output_batch(result)
                    
        except Exception as e:
            self._print_exception_info(e)
        finally:
            # send termination signal
            if self.output_queue and not asyncio.current_task().cancelling():
                await self.output_queue.put(None)
    
    def start(self):
        self._task = asyncio.create_task(self.run())

    async def wait_for_completion(self):
        if self._task:
            await self._task

    def get_ground_truth_data(self) -> Optional[Any]:
        if hasattr(self, 'generator') and self.generator:
            return self.generator.ground_truth_data
        # For operators without generators (like embedding filters), check for direct attribute
        if hasattr(self, '_ground_truth_data'):
            return self._ground_truth_data
        return None

    async def cleanup(self):
        """Clean up resources including generator"""
        if hasattr(self, 'generator') and self.generator:
            await self.generator.cleanup()

    def clone(self) -> 'Op':
        """
        Generic clone method that creates a new instance with the same configuration.
        This method uses introspection to automatically clone any operator type.
        """
        # Get the class of the current instance
        cls = self.__class__
        
        # Get the constructor signature
        import inspect
        sig = inspect.signature(cls.__init__)
        
        # Build arguments for the constructor
        init_args = {}
        
        # Common attributes that most operators have
        common_attrs = [
            'input_schema', 'output_schema', 'model_type', 'tuple_batch_size', 
            'prompt_batch_size', 'enable_metrics', 'instance_name', 'ground_truth_data'
        ]
        
        # Try to extract common attributes
        for attr in common_attrs:
            if hasattr(self, attr):
                init_args[attr] = getattr(self, attr)
        
        # Handle special cases for different operator types
        if hasattr(self, 'op_type'):
            op_type = self.op_type.value
            
            if op_type == 'source':
                # SourceOp specific attributes
                if hasattr(self, 'data') and self.data is not None:
                    init_args['data'] = self.data
                elif hasattr(self, 'csv_path'):
                    init_args['csv_path'] = self.csv_path
                if hasattr(self, 'input_schema'):
                    init_args['schema'] = self.input_schema
                    
            elif op_type == 'map':
                # MapOp specific attributes
                if hasattr(self, 'prompt_args') and 'map_instruction_section' in self.prompt_args:
                    init_args['map_instruction_section'] = self.prompt_args['map_instruction_section']
                    
            elif op_type == 'filter':
                # FilterOp specific attributes
                if hasattr(self, 'prompt_args') and 'filter_instruction_section' in self.prompt_args:
                    init_args['filter_instruction_section'] = self.prompt_args['filter_instruction_section']
                    
            elif op_type == 'topk':
                # LLMTopKOp / CtsTopKOp specific attributes
                if hasattr(self, 'k'):
                    init_args['k'] = self.k
                if hasattr(self, 'reverse'):
                    init_args['reverse'] = self.reverse
                if hasattr(self, 'group_id'):
                    init_args['group_id'] = self.group_id
                if hasattr(self, 'values'):
                    init_args['values'] = self.values
                if hasattr(self, 'scoring_instruction_template'):
                    init_args['scoring_instruction_template'] = self.scoring_instruction_template
                if hasattr(self, 'yaml_path'):
                    init_args['yaml_path'] = self.yaml_path
                if hasattr(self, 'topic_description'):
                    init_args['topic_description'] = self.topic_description
                if hasattr(self, 'topic_descriptions'):
                    init_args['topic_descriptions'] = self.topic_descriptions
                if hasattr(self, 'prompt_args') and 'scoring_instruction_section' in self.prompt_args:
                    init_args['scoring_instruction_section'] = self.prompt_args['scoring_instruction_section']
                    
            elif op_type == 'group_by':
                # LLMGroupByOp specific attributes
                if hasattr(self, 'prompt_args') and 'group_by_instruction_section' in self.prompt_args:
                    init_args['group_by_instruction_section'] = self.prompt_args['group_by_instruction_section']
                if hasattr(self, 'group_id'):
                    init_args['group_id'] = self.group_id
                if hasattr(self, 'values'):
                    init_args['values'] = self.values
                    
            elif op_type == 'fused':
                # FusedOp specific attributes
                if hasattr(self, 'steps'):
                    init_args['steps'] = self.steps
                if hasattr(self, 'custom_prompt'):
                    init_args['custom_prompt'] = self.custom_prompt
        
        # Extract generator-related attributes
        if hasattr(self, 'generator') and self.generator:
            if hasattr(self.generator, 'tuple_batch_size'):
                init_args['tuple_batch_size'] = self.generator.tuple_batch_size
            if hasattr(self.generator, 'prompt_batch_size'):
                init_args['prompt_batch_size'] = self.generator.prompt_batch_size
            if hasattr(self.generator, 'enable_metrics'):
                init_args['enable_metrics'] = self.generator.enable_metrics
            if hasattr(self.generator, 'ground_truth_data'):
                init_args['ground_truth_data'] = self.generator.ground_truth_data
        
        # Extract instance name
        if hasattr(self, '_instance_name') and self._instance_name:
            init_args['instance_name'] = self._instance_name
        
        # Filter out None values and attributes that don't exist in the constructor
        filtered_args = {}
        for param_name in sig.parameters:
            if param_name == 'self':
                continue
            if param_name in init_args and init_args[param_name] is not None:
                filtered_args[param_name] = init_args[param_name]
        
        # Create new instance
        try:
            return cls(**filtered_args)
        except Exception as e:
            print(f"Warning: Failed to clone {cls.__name__}: {e}")
            # Fallback: try with minimal arguments
            try:
                minimal_args = {}
                for param_name in sig.parameters:
                    if param_name == 'self':
                        continue
                    param = sig.parameters[param_name]
                    if param.default != inspect.Parameter.empty:
                        minimal_args[param_name] = param.default
                    elif param_name in init_args:
                        minimal_args[param_name] = init_args[param_name]
                return cls(**minimal_args)
            except Exception as e2:
                print(f"Error: Cannot clone {cls.__name__}: {e2}")
                return None
