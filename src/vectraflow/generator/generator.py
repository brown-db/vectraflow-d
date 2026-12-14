import asyncio
import json
import uuid
import time
from enum import Enum
from typing import List, Optional, Union, Dict, Any
from dataclasses import dataclass

from vectraflow import prompts
from vectraflow.constants import (
    DEFAULT_ID_COL, DEFAULT_TUPLE_BATCH_SIZE, DEFAULT_PROMPT_BATCH_SIZE, 
    BATCHING_STRATEGY, OpType, BatchingStrategy,
    TupleBatchingMode, DEFAULT_TUPLE_BATCHING_MODE,
)
from vectraflow.model.factory import ModelClientFactory
from vectraflow.model.model import ModelType
from vectraflow.evaluation import GroundTruthData
from vectraflow.utils import parse_json_gracefully, parse_json


class GeneratorConfig(Enum):
    GEN = "generate"  # GEN: one-to-one, llm generates json-dict, with columns diff(out_schema - in_schema)
    BOOL = "bool"  # BOOL: llm generates either "true" or "false"
    AGG = "agg"  # AGG: many-to-one
    CTS_FILTER = "cts_filter"  # CTS_FILTER: one tuple against multiple prompts, returns true if any prompt matches
    CTS_SCORE = "cts_score"  # CTS_SCORE: one tuple, system rubric + user text, returns 0-3 digit score


def _strict_records(raw_output, output_schema, count):
    """Required fields and exact cardinality, without salvage or padding."""
    parsed = json.loads(raw_output)
    if isinstance(parsed, dict) and set(parsed) == {"results"} and isinstance(parsed["results"], list):
        parsed = parsed["results"]
    parsed = parsed if isinstance(parsed, list) else [parsed]
    if len(parsed) != count or any(not isinstance(row, dict) or set(row) != set(output_schema) for row in parsed):
        raise ValueError("Structured output fields or cardinality mismatch")
    return parsed


class GeneratorMetrics:
    """Performance metrics tracker for LLM generation"""
    
    def __init__(self):
        self.reset()
    
    def reset(self):
        self.total_llm_calls = 0
        self.total_prompts = 0
        self.total_input_tuples = 0
        self.total_llm_time = 0.0
        self.llm_call_latencies = []
        self.prompt_counts_per_call = []
        self.tuple_counts_per_call = []
        # Token tracking
        self.total_input_tokens = 0
        self.total_generation_tokens = 0
        self.input_token_counts_per_call = []
        self.generation_token_counts_per_call = []
        # Wall-clock [start, end] of each call. Busy time is the union of these.
        self.llm_call_intervals = []
    
    def add_llm_call_metrics(self, num_prompts: int, num_input_tuples: int, llm_latency: float, 
                            input_tokens: int = 0, generation_tokens: int = 0,
                            start_time: float = None, end_time: float = None):
        self.total_llm_calls += 1
        self.total_prompts += num_prompts
        self.total_input_tuples += num_input_tuples
        self.total_llm_time += llm_latency
        self.llm_call_latencies.append(llm_latency)
        self.prompt_counts_per_call.append(num_prompts)
        self.tuple_counts_per_call.append(num_input_tuples)
        # Token tracking
        self.total_input_tokens += input_tokens
        self.total_generation_tokens += generation_tokens
        self.input_token_counts_per_call.append(input_tokens)
        self.generation_token_counts_per_call.append(generation_tokens)
        if start_time is not None and end_time is not None:
            self.llm_call_intervals.append((float(start_time), float(end_time)))

    def per_call_throughput(self) -> Optional[float]:
        """Mean tuples/s across individual LLM requests: ``tuples_i / latency_i``.

        Each request packs ``T`` (or fewer, on a trailing partial) tuples into one
        prompt and is timed independently, even when ``P`` requests run
        concurrently. For uniform ``T``, this is ``mean(T / latency_i)``.
        """
        rates = []
        for n_tuples, latency in zip(self.tuple_counts_per_call, self.llm_call_latencies):
            if latency > 0 and n_tuples > 0:
                rates.append(n_tuples / latency)
        if not rates:
            return None
        return sum(rates) / len(rates)

    def get_summary(self, generator_type: str) -> str:
        if self.total_llm_calls == 0:
            return f"🤖 [{generator_type}] No LLM calls made"
        
        avg_llm_latency = self.total_llm_time / self.total_llm_calls
        avg_prompts_per_call = self.total_prompts / self.total_llm_calls
        avg_tuples_per_call = self.total_input_tuples / self.total_llm_calls
        llm_throughput = self.total_input_tuples / self.total_llm_time if self.total_llm_time > 0 else 0
        
        # Token averages
        avg_input_tokens_per_call = self.total_input_tokens / self.total_llm_calls if self.total_llm_calls > 0 else 0
        avg_generation_tokens_per_call = self.total_generation_tokens / self.total_llm_calls if self.total_llm_calls > 0 else 0
        
        return (f"🤖 [{generator_type}] LLM calls: {self.total_llm_calls}, "
                f"Total prompts: {self.total_prompts}, "
                f"Total tuples: {self.total_input_tuples}, "
                f"Avg LLM latency: {avg_llm_latency:.3f}s, "
                f"Avg prompts/call: {avg_prompts_per_call:.1f}, "
                f"Avg tuples/call: {avg_tuples_per_call:.1f}, "
                f"LLM throughput: {llm_throughput:.1f} tuples/s, "
                f"Avg input tokens/call: {avg_input_tokens_per_call:.1f}, "
                f"Avg generation tokens/call: {avg_generation_tokens_per_call:.1f}")


def _parse_score_digit(text: str) -> float:
    body = (text or "").strip()
    for token in body.replace(":", " ").split():
        try:
            score = float(token)
        except ValueError:
            continue
        if 0.0 <= score <= 3.0:
            return score
    return 0.0


class Generator:
    def __init__(
        self,
        model_type: ModelType,
        op_type: OpType,
        gen_config: GeneratorConfig,
        input_schema: dict,
        output_schema: dict,
        in_context_examples: Optional[List[dict]] = None,
        tuple_batch_size: Optional[int] = None,
        prompt_batch_size: Optional[int] = None,
        enable_metrics: bool = True,
        custom_prompt: Optional[str] = None,
        prefix_caching: bool = True,
        ground_truth_data: Optional[GroundTruthData] = None,
        batching_mode: Optional[TupleBatchingMode] = None,
        completion_model: Optional[str] = None,
        model_client=None,
        strict_output: bool = False,
    ):
        self.op_type = op_type
        self.gen_config = gen_config
        self.input_schema = input_schema
        self.output_schema = output_schema
        self.model = model_client if model_client is not None else ModelClientFactory.create_client(model_type, completion_model)
        self.strict_output = strict_output
        self.enable_metrics = enable_metrics
        self.metrics = GeneratorMetrics() if enable_metrics else None
        self.custom_prompt = custom_prompt  # Store custom prompt for later use
        self.prefix_caching = prefix_caching # Store prefix_caching parameter
        # Shared prefix for every prompt in one probe cell. Same salt ⇒ P
        # sequences still share a prefix (production-like). Different salt
        # per cell ⇒ vLLM prefix cache cannot reuse prior cells.
        self.prompt_prefix = ""
        self.ground_truth_data = ground_truth_data
        
        # Initialize incremental counter for cache-breaking custom prompts
        self.cache_breaker_counter = 0
        
        # Use operator-specific batch sizes or fall back to global defaults
        self.tuple_batch_size = tuple_batch_size if tuple_batch_size is not None else DEFAULT_TUPLE_BATCH_SIZE
        self.prompt_batch_size = prompt_batch_size if prompt_batch_size is not None else DEFAULT_PROMPT_BATCH_SIZE
        
        self.batching_mode = batching_mode if batching_mode is not None else TupleBatchingMode.ORIGINAL

        # Use custom prompt if provided, otherwise use default templates
        if custom_prompt is not None:
            self.prompt = custom_prompt
        elif self.op_type == OpType.GROUPBY:
            self.prompt = prompts.GROUP_BY_PROMPT
        elif self.op_type == OpType.MAP:
            self.prompt = prompts.MAP_PROMPT
        elif self.op_type == OpType.FILTER:
            self.prompt = prompts.FILTER_PROMPT
        elif self.op_type == OpType.AGG:
            self.prompt = prompts.AGG_PROMPT
        elif self.op_type == OpType.TOPK:
            self.prompt = prompts.TOPK_PROMPT
        elif self.op_type == OpType.FUSED:
            self.prompt = prompts.FUSED_PROMPT
        else:
            self.prompt = None
        self.in_context_examples = in_context_examples

    def _decorate_prompt(self, prompt: str) -> str:
        """Apply per-cell salt, then the per-call cache breaker if caching is off."""
        if self.prompt_prefix:
            prompt = f"{self.prompt_prefix}{prompt}"
        if not self.prefix_caching:
            self.cache_breaker_counter += 1
            prompt = f"#{self.cache_breaker_counter} {prompt}"
        return prompt

    def get_batch_sizes(self) -> tuple[int, int]:
        """
        Returns the current batch sizes used by this generator.
        
        Returns:
            tuple: (tuple_batch_size, prompt_batch_size)
        """
        return (self.tuple_batch_size, self.prompt_batch_size)

    def get_metrics_summary(self) -> str:
        """Get performance metrics summary for this generator"""
        if self.enable_metrics and self.metrics:
            return self.metrics.get_summary(f"{self.gen_config.value}")
        return "Metrics disabled"
    
    def get_ground_truth_data(self) -> Optional[GroundTruthData]:
        """Get ground truth data for this generator"""
        return self.ground_truth_data

    async def cleanup(self):
        """Clean up resources including model client"""
        if hasattr(self.model, 'close'):
            await self.model.close()

    async def _make_llm_call_with_metrics(self, prompts: List[str], suffixes: List[str], **kwargs) -> List[List[str]]:
        """Wrapper around LLM calls that tracks performance metrics"""
        if not self.enable_metrics:
            result = await self.model.complete_batch(prompts, suffixes, **kwargs)
            # Handle both old and new return formats
            if isinstance(result, tuple):
                return result[0]  # Return just the completions
            return result
        
        # Calculate input tuple count for this call
        array_sizes = kwargs.get('array_sizes', [1] * len(prompts))
        num_input_tuples = sum(array_sizes)
        
        # Make the LLM call with timing
        llm_start_time = time.time()
        result = await self.model.complete_batch(prompts, suffixes, **kwargs)
        llm_end_time = time.time()
        
        # Handle both old and new return formats
        completions = result
        token_usage_list = []
        
        if isinstance(result, tuple):
            completions, token_usage_list = result
        
        # Calculate total token usage across all calls in this batch
        total_input_tokens = 0
        total_generation_tokens = 0
        
        for token_usage in token_usage_list:
            total_input_tokens += token_usage.get('prompt_tokens', 0)
            total_generation_tokens += token_usage.get('completion_tokens', 0)
        
        # Record metrics
        llm_latency = llm_end_time - llm_start_time
        self.metrics.add_llm_call_metrics(
            len(prompts), 
            num_input_tuples, 
            llm_latency,
            input_tokens=total_input_tokens,
            generation_tokens=total_generation_tokens,
            start_time=llm_start_time,
            end_time=llm_end_time,
        )
        
        return completions

    def __format_examples(in_context_examples: Optional[List[dict]]) -> str:
        return (
            "### **Examples:**\n"
            + "\n".join(str(example) for example in in_context_examples)
            if in_context_examples
            else ""
        )

    def __json_to_example(schema: dict) -> str:
        """Sample JSON for the prompt. String placeholders stay inside one pair of quotes.

        An extra quote layer rendered as ``""<group_name>""``. Guided decoding then
        copied a one-letter name instead of a real label.
        """
        parts = []
        for key, value in schema.items():
            if value == str:
                rendered = json.dumps(f"<{key}>")
            elif value == bool:
                rendered = json.dumps("<True/False>")
            elif value in (int, float):
                rendered = f"<{key}>"
            else:
                rendered = json.dumps("")
            parts.append(f"{json.dumps(key)}: {rendered}")
        return "{" + ", ".join(parts) + "}"

    async def generate_one(self, inputs: List[dict], prompt_args: dict) -> dict:
        if self.gen_config == GeneratorConfig.AGG:
            # many to one
            input_projected = [
                {key: input[key] for key in self.input_schema.keys()}
                for input in inputs
            ]
            input_section = str(input_projected)
            examples_section = Generator.__format_examples(self.in_context_examples)
            output_format_section = Generator.__json_to_example(self.output_schema)
            prompt = self.prompt.format(
                input_section=input_section,
                examples_section=examples_section,
                output_format_section=output_format_section,
                **prompt_args,
            )
            
            prompt = self._decorate_prompt(prompt)
            
            raw_output = (await self._make_llm_call_with_metrics([prompt], [""], output_schema=self.output_schema, array_size=1))[0]
            output_parsed = (_strict_records(raw_output[0], self.output_schema, 1)[0] if self.strict_output else
                             parse_json_gracefully(raw_output[0], self.output_schema, 1))
            # For aggregation, parse_json_gracefully returns a list, extract the single dict
            if isinstance(output_parsed, list) and len(output_parsed) > 0:
                output_parsed = output_parsed[0]
            output_parsed[DEFAULT_ID_COL] = str(uuid.uuid4())
            return output_parsed
        elif self.gen_config == GeneratorConfig.CTS_FILTER:
            # One tuple against a custom prompt, returns boolean
            if not inputs or len(inputs) != 1:
                raise ValueError("CTS_FILTER requires exactly one input tuple")
            
            input_projected = {key: inputs[0][key] for key in self.input_schema.keys()}
            input_section = str(input_projected)
            examples_section = Generator.__format_examples(self.in_context_examples)
            
            # Use the provided filter instruction from prompt_args
            if "filter_instruction_section" not in prompt_args:
                raise ValueError("CTS_FILTER requires filter_instruction_section in prompt_args")
                
            prompt = prompts.FILTER_PROMPT.format(
                input_section=input_section,
                examples_section=examples_section,
                filter_instruction_section=prompt_args["filter_instruction_section"]
            )
            
            prompt = self._decorate_prompt(prompt)
            
            # Get raw boolean response
            raw_output = (await self._make_llm_call_with_metrics([prompt], [""]))[0]
            result = "true" in raw_output[0].lower()
            return result
        else:
            raise ValueError(
                f"Unsupported GenConfig for gen_one(): {self.gen_config}. Supported GenConfig: [AGG, CTS_FILTER]."
            )

    def _osb_rebatch(self, inputs: List[dict]):
        """Rebatch inputs using OSB (Online Similarity-aware Batching).

        Windows inputs into groups of ``tuple_batch_size``, then within each
        window clusters inputs by semantic similarity and returns one sub-batch
        per cluster.

        Returns
        -------
        sub_batches : list[list[dict]]
            Each element is a cluster of inputs to be sent as one LLM call.
        original_indices : list[list[int]]
            Parallel structure to *sub_batches*; each inner list holds the
            original positions in *inputs* so outputs can be reordered.
        """
        from vectraflow.osb import OSBatcher

        sub_batches: List[List[dict]] = []
        original_indices: List[List[int]] = []

        for win_start in range(0, len(inputs), self.tuple_batch_size):
            win_end = min(win_start + self.tuple_batch_size, len(inputs))
            window = inputs[win_start:win_end]
            window_global = list(range(win_start, win_end))

            if len(window) <= 1:
                sub_batches.append(window)
                original_indices.append(window_global)
                continue

            groups = OSBatcher.cluster_inputs(window, self.input_schema)

            for group_local in groups:
                sub_batches.append([window[j] for j in group_local])
                original_indices.append([window_global[j] for j in group_local])

        return sub_batches, original_indices

    @staticmethod
    def _reorder_by_indices(items: list, original_indices: List[List[int]], total: int) -> list:
        """Reassemble *items* (flat, aligned with flattened sub-batches) back
        into the original input order given by *original_indices*."""
        reordered = [None] * total
        flat_idx = 0
        for batch_indices in original_indices:
            for orig_idx in batch_indices:
                reordered[orig_idx] = items[flat_idx]
                flat_idx += 1
        return reordered

    async def generate_batch(
        self, inputs: List[dict], prompt_args: dict
    ) -> Union[dict, bool]:
        # format prompt, call llm, parse outputs, based on `GeneratorConfig`
        if self.gen_config == GeneratorConfig.GEN:
            # one to one with tuple batching
            prompts = []
            user_prompts = []
            array_sizes = []  # Track expected array size for each prompt
            llm_output_schema = {
                k: v
                for k, v in self.output_schema.items()
                if k not in self.input_schema and k != DEFAULT_ID_COL
            }
            output_format_section = Generator.__json_to_example(llm_output_schema)
            examples_section = Generator.__format_examples(self.in_context_examples)
            
            # Group inputs into batches — OSB clusters within each window,
            # standard mode uses fixed-size chunks.
            osb_indices = None
            if (
                self.batching_mode == TupleBatchingMode.OSB
                and self.tuple_batch_size > 1
            ):
                input_batches, osb_indices = self._osb_rebatch(inputs)
            else:
                input_batches = []
                for i in range(0, len(inputs), self.tuple_batch_size):
                    input_batches.append(inputs[i:i + self.tuple_batch_size])
            
            for input_batch in input_batches:
                if len(input_batch) == 1:
                    # Single input - use original format
                    input_projected = {key: input_batch[0][key] for key in self.input_schema.keys()}
                    input_section = str(input_projected)
                    
                    # Check if using custom prompt vs template
                    if self.custom_prompt is not None:
                        # Replace all sections consistently
                        prompt = self.prompt
                        prompt = prompt.replace("{input_section}", input_section)
                        if "{examples_section}" in prompt:
                            prompt = prompt.replace("{examples_section}", examples_section)
                        if "{output_format_section}" in prompt:
                            prompt = prompt.replace("{output_format_section}", output_format_section)
                    else:
                        # Standard template formatting
                        prompt = self.prompt.format(
                            input_section=input_section,
                            examples_section=examples_section,
                            output_format_section=output_format_section,
                            **prompt_args,
                        )
                    
                    prompt = self._decorate_prompt(prompt)
                    user_text = input_section
                    
                    # Single object expected
                    array_sizes.append(1)
                else:
                    # Multiple inputs - batch them together
                    input_sections = []
                    for input in input_batch:
                        input_projected = {key: input[key] for key in self.input_schema.keys()}
                        input_sections.append(str(input_projected))
                    
                    # Check if using custom prompt vs template
                    if self.custom_prompt is not None:
                        # Replace all sections consistently
                        prompt = self.prompt
                        input_section_str = "\n".join(input_sections)
                        prompt = prompt.replace("{input_section}", input_section_str)
                        if "{examples_section}" in prompt:
                            prompt = prompt.replace("{examples_section}", examples_section)
                        if "{output_format_section}" in prompt:
                            array_format = "[\n" + ",\n".join([output_format_section] * len(input_batch)) + "\n]"
                            prompt = prompt.replace("{output_format_section}", array_format)
                    else:
                        # Standard template formatting
                        prompt = self.prompt.format(
                            input_section="\n".join(input_sections),  # Join all inputs with newlines
                            examples_section=examples_section,
                            output_format_section="[\n" + ",\n".join([output_format_section] * len(input_batch)) + "\n]",  # Expect array of responses
                            **prompt_args,
                        )
                    
                    prompt = self._decorate_prompt(prompt)
                    user_text = "\n".join(input_sections)
                    
                    # Array of objects expected
                    array_sizes.append(len(input_batch))
                
                # Empty user turns make Qwen name the group "user" instead of the article.
                if self.op_type == OpType.GROUPBY:
                    user_prompts.append(user_text)
                else:
                    user_prompts.append("")
                prompts.append(prompt)
            
            # Process prompts based on enforcement setting
            all_model_outputs = []
            
            if BATCHING_STRATEGY == BatchingStrategy.STRICT:
                # Process in fixed size batches of prompt_batch_size
                # Note len(prompts) does not always equal len(input_batches) because the last batch may be smaller
                for batch_start in range(0, len(prompts), self.prompt_batch_size):
                    batch_end = min(batch_start + self.prompt_batch_size, len(prompts))
                    current_batch_prompts = prompts[batch_start:batch_end]
                    current_batch_array_sizes = array_sizes[batch_start:batch_end]
                    
                    # Create concurrent tasks for this batch
                    tasks = []
                    for i, prompt in enumerate(current_batch_prompts):
                        task = self._make_llm_call_with_metrics(
                            [prompt],
                            [user_prompts[batch_start + i]],
                            output_schema=llm_output_schema,
                            array_sizes=[current_batch_array_sizes[i]]
                        )
                        tasks.append(task)
                    
                    # Execute all tasks in this batch concurrently
                    batch_outputs = await asyncio.gather(*tasks)
                    
                    # Flatten results
                    for batch_output in batch_outputs:
                        all_model_outputs.extend(batch_output)
            else:
                # Process all prompts concurrently
                tasks = []
                for i, prompt in enumerate(prompts):
                    task = self._make_llm_call_with_metrics(
                        [prompt],
                        [user_prompts[i]],
                        output_schema=llm_output_schema,
                        array_sizes=[array_sizes[i]]
                    )
                    tasks.append(task)
                
                # Execute all tasks concurrently
                print(f"🚀 Processing {len(tasks)} LLM calls in {'strict' if BATCHING_STRATEGY == BatchingStrategy.STRICT else 'greedy'} mode")
                batch_outputs = await asyncio.gather(*tasks)
                for batch_output in batch_outputs:
                    all_model_outputs.extend(batch_output)
            
            # Use the combined outputs (same processing as before)
            model_outputs = all_model_outputs
            
            # Parse outputs - if any JSON parsing fails, skip entire experiment
            model_outputs_parsed = []
            
            for i, output in enumerate(model_outputs):
                batch_size = len(input_batches[i])
                raw_output = output[0]
                
                try:
                    if self.strict_output:
                        model_outputs_parsed.extend(_strict_records(raw_output, llm_output_schema, batch_size))
                    elif batch_size == 1:
                        # Single response. OpenAI structured output still wraps
                        # one item as {"results": [...]} when array_size is set.
                        parsed_output = parse_json(raw_output, llm_output_schema, batch_size)
                        if isinstance(parsed_output, dict) and "results" in parsed_output:
                            parsed_output = parsed_output["results"]
                        if isinstance(parsed_output, list):
                            parsed_output = parsed_output[0] if parsed_output else {}
                        
                        model_outputs_parsed.append(parsed_output)
                    else:
                        # Array response
                        parsed_outputs = parse_json(raw_output, llm_output_schema, batch_size)
                        
                        # Handle OpenAI's wrapped array format
                        if isinstance(parsed_outputs, dict) and "results" in parsed_outputs:
                            parsed_outputs = parsed_outputs["results"]
                        
                        if isinstance(parsed_outputs, list):
                            if len(parsed_outputs) < batch_size:
                                # Model returned fewer items than expected; pad with last item or empty dict
                                pad_value = parsed_outputs[-1] if parsed_outputs else {}
                                parsed_outputs.extend([pad_value] * (batch_size - len(parsed_outputs)))
                            model_outputs_parsed.extend(parsed_outputs[:batch_size])
                        else:
                            model_outputs_parsed.extend([parsed_outputs] * batch_size)
                            
                except ValueError as e:
                    # Real issue: API returned content that parse_json could not parse (often truncated:
                    # "Unterminated string at column N"). MapOp has no other path—it always uses
                    # generate_batch; the fix is either larger max_tokens on the client or salvage in parse_json.
                    raw_str = raw_output if isinstance(raw_output, str) else str(raw_output)
                    print(
                        f"[generator] JSON parse failed for batch_size={batch_size}. "
                        f"raw_output length={len(raw_str)}. "
                        f"First 1000 chars: {raw_str[:1000]!r}. "
                        f"Last 500 chars: {raw_str[-500:]!r}",
                        flush=True,
                    )
                    raise ValueError(f"JSON parsing failed for batch size {batch_size} - skipping experiment")
            
            # OSB: reorder parsed outputs back to original input order
            if osb_indices is not None:
                model_outputs_parsed = self._reorder_by_indices(
                    model_outputs_parsed, osb_indices, len(inputs)
                )

            # retain input fields and combine with output, retain id
            model_outputs_projected = []
            for input, output in zip(inputs, model_outputs_parsed):
                result = {}
                
                # ALWAYS preserve all input fields first
                for key in input.keys():
                    if key != DEFAULT_ID_COL:  # Handle __id__ separately
                        result[key] = input[key]
                
                # Then add/override with output fields from output_schema
                for key in self.output_schema.keys():
                    if key == DEFAULT_ID_COL:
                        continue  # Handle __id__ separately below
                    if key in output:
                        # Use LLM-generated value (overrides input if same key)
                        result[key] = output[key]
                        
                # Handle __id__ separately - preserve from input or generate new one
                if DEFAULT_ID_COL in input:
                    result[DEFAULT_ID_COL] = input[DEFAULT_ID_COL]
                elif DEFAULT_ID_COL in self.output_schema:
                    result[DEFAULT_ID_COL] = str(uuid.uuid4())
                    
                model_outputs_projected.append(result)
            return model_outputs_projected
        elif self.gen_config == GeneratorConfig.BOOL:
            # one to one bool with tuple batching support
            prompts = []
            examples_section = Generator.__format_examples(self.in_context_examples)
            
            # Group inputs into batches — OSB or standard
            osb_indices = None
            if (
                self.batching_mode == TupleBatchingMode.OSB
                and self.tuple_batch_size > 1
            ):
                input_batches, osb_indices = self._osb_rebatch(inputs)
            else:
                input_batches = []
                for i in range(0, len(inputs), self.tuple_batch_size):
                    input_batches.append(inputs[i:i + self.tuple_batch_size])
            
            for input_batch in input_batches:
                if len(input_batch) == 1:
                    # Single input - use original format
                    input_projected = {key: input_batch[0][key] for key in self.input_schema.keys()}
                    input_section = str(input_projected)
                else:
                    # Multiple inputs - batch them together
                    input_sections = []
                    for input in input_batch:
                        input_projected = {key: input[key] for key in self.input_schema.keys()}
                        input_sections.append(str(input_projected))
                    
                    # Create single prompt with all inputs
                    input_section = "\n".join(input_sections)
                
                prompt = self.prompt.format(
                    input_section=input_section,
                    examples_section=examples_section,
                    **prompt_args,
                )
                
                prompt = self._decorate_prompt(prompt)
                
                prompts.append(prompt)
            
            # Process prompts based on enforcement setting
            all_model_outputs = []
            
            if BATCHING_STRATEGY == BatchingStrategy.STRICT:
                # Process in fixed size batches of prompt_batch_size
                for batch_start in range(0, len(prompts), self.prompt_batch_size):
                    batch_end = min(batch_start + self.prompt_batch_size, len(prompts))
                    current_batch_prompts = prompts[batch_start:batch_end]
                    
                    # Process this batch of prompts
                    tasks = []
                    for prompt in current_batch_prompts:
                        task = self._make_llm_call_with_metrics([prompt], [""])
                        tasks.append(task)
                    
                    # Execute all tasks in this batch concurrently
                    batch_outputs = await asyncio.gather(*tasks)
                    all_model_outputs.extend(batch_outputs)
            else:
                # Process all prompts concurrently
                tasks = []
                for prompt in prompts:
                    task = self._make_llm_call_with_metrics([prompt], [""])
                    tasks.append(task)
                
                # Execute all tasks concurrently
                # print(f"🚀 Processing {len(tasks)} LLM calls in {'strict' if BATCHING_STRATEGY == BatchingStrategy.STRICT else 'greedy'} mode")
                batch_outputs = await asyncio.gather(*tasks)
                all_model_outputs.extend(batch_outputs)
            
            # Parse the outputs
            model_outputs_parsed = []
            
            for i, model_output in enumerate(all_model_outputs):
                batch_size = len(input_batches[i])
                # Handle the nested list structure - model_output is [[string]]
                if isinstance(model_output, list) and len(model_output) > 0:
                    if isinstance(model_output[0], list) and len(model_output[0]) > 0:
                        # Double nested list: [[completion]]
                        raw_output = model_output[0][0].lower()
                    else:
                        # Single nested list: [completion]
                        raw_output = model_output[0].lower()
                else:
                    print(f"WARNING: Unexpected model_output structure: {model_output}")
                    raw_output = str(model_output).lower()
                
                if batch_size == 1:
                    # Single tuple - parse one boolean
                    if "true" in raw_output:
                        model_outputs_parsed.append(True)
                    elif "false" in raw_output:
                        model_outputs_parsed.append(False)
                    else:
                        raise ValueError(f"Model returned non-boolean value {raw_output}")
                else:
                    # Multiple tuples - parse multiple booleans from the response
                    if "true" in raw_output and "false" not in raw_output:
                        # All true
                        model_outputs_parsed.extend([True] * batch_size)
                    elif "false" in raw_output and "true" not in raw_output:
                        # All false
                        model_outputs_parsed.extend([False] * batch_size)
                    else:
                        # Mixed or complex response - for now default to all true
                        model_outputs_parsed.extend([True] * batch_size)

            # OSB: reorder parsed outputs back to original input order
            if osb_indices is not None:
                model_outputs_parsed = self._reorder_by_indices(
                    model_outputs_parsed, osb_indices, len(inputs)
                )

            return model_outputs_parsed
        elif self.gen_config == GeneratorConfig.CTS_SCORE:
            if "scoring_instruction_section" not in prompt_args:
                raise ValueError(
                    "CTS_SCORE requires scoring_instruction_section in prompt_args"
                )
            system_prompt = self._decorate_prompt(prompt_args["scoring_instruction_section"])
            llm_output_schema = {
                k: v
                for k, v in self.output_schema.items()
                if k not in self.input_schema and k != DEFAULT_ID_COL
            }
            score_field = next(iter(llm_output_schema.keys()), "llm_score")

            async def score_one(input_tuple: dict) -> dict:
                user_prompt = str(input_tuple.get("text") or "").strip()
                if not user_prompt:
                    projected = {
                        key: input_tuple[key]
                        for key in self.input_schema.keys()
                        if key in input_tuple
                    }
                    user_prompt = str(projected)
                completions = await self._make_llm_call_with_metrics(
                    [system_prompt],
                    [user_prompt],
                    output_schema=None,
                )
                raw = completions[0][0] if completions and completions[0] else ""
                result = dict(input_tuple)
                result[score_field] = _parse_score_digit(raw)
                return result

            return await asyncio.gather(*[score_one(row) for row in inputs])
        else:
            raise ValueError(
                f"Unsupported GenConfig for gen_batch(): {self.gen_config}. "
                "Supported GenConfig: [GEN, BOOL, CTS_SCORE]"
            )
