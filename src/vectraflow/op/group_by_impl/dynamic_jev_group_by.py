"""Dynamic group-by that assigns with a JEV choice and names with an LLM.

Each tuple is a multiple-choice question whose options are the groups that
exist so far, plus None. An existing label is the assignment. None means the
tuple starts a new group, and only then does an LLM name it. A wave shares one
group list; the next wave sees the names that wave created.
"""

import asyncio
from typing import Dict, List, Optional

from vectraflow.model.jev import create_jev_client
from vectraflow.op.group_by_impl.dynamic_llm_group_by import DynamicLLMGroupByImpl
from vectraflow.op.jev_filter import JevFilterMetrics


class DynamicJevGroupByImpl(DynamicLLMGroupByImpl):
    """JEV membership over the live group list; LLM only to name a new group.

    ``tuple_batch_size`` stays 1, one choice per input, matching the LLM
    assigner. ``prompt_batch_size`` is how many of those choices, and how many
    naming calls, run at once. The wave shares one group list.
    """

    NONE_LABEL = "None"
    _SAME_GROUP = (
        "Same event or ongoing story, including a different headline, reply, or fact-check."
    )

    def __init__(self, *args, jev_model_name: Optional[str] = None, jev_base_url: Optional[str] = None, **kwargs):
        kwargs["tuple_batch_size"] = 1
        super().__init__(*args, **kwargs)
        self.jev_model_name = jev_model_name
        self.jev_base_url = jev_base_url
        self.jev_client = create_jev_client(jev_model_name, jev_base_url)
        enable_metrics = getattr(self.generator, "enable_metrics", True)
        self.jev_metrics = JevFilterMetrics() if enable_metrics else None
        self.jev_decisions = 0
        self.jev_errors = 0
        self.llm_name_calls = 0

    def _state(self, tuple_data: dict) -> str:
        """Fields the LLM namer sees. Extra columns, including labels, stay out."""
        parts = []
        for name in self.input_schema:
            value = tuple_data.get(name)
            if value is None:
                continue
            text = str(value).strip()
            if not text:
                continue
            parts.append(text if len(self.input_schema) == 1 else f"{name}: {text}")
        return "\n".join(parts)

    def _none_label(self) -> str:
        label = self.NONE_LABEL
        taken = {name.lower() for name in self.existing_groups}
        while label.lower() in taken:
            label += "_"
        return label

    def _choice_criteria(self) -> tuple[Dict[str, str], str]:
        none_label = self._none_label()
        criteria = {}
        for name, description in self.existing_groups.items():
            detail = (description or name).strip() or name
            criteria[name] = f"{self._SAME_GROUP} {detail}"
        criteria[none_label] = (
            "A different event or story. A new headline, reply, or fact-check "
            "of a group above is not a new group."
        )
        return criteria, none_label

    def _choice_instructions(self, none_label: str) -> str:
        # The namer prompt is for writing a name. Putting it here tells JEV
        # that every input already belongs somewhere, and None stops winning.
        return (
            "Choose the existing group this input belongs to. "
            "A different wording, a later headline, a reply, or a fact-check of that "
            "same event or story still belongs to it. "
            f"Choose {none_label} only when it is a different event or story."
        )

    def _lookup_group(self, name: str) -> Optional[str]:
        if name in self.existing_groups:
            return name
        target = name.strip().lower()
        for existing in self.existing_groups:
            if existing.lower() == target:
                return existing
        return None

    async def _match_existing(self, tuple_data: dict) -> Optional[str]:
        """Return the chosen group, or None when JEV says the tuple is new."""
        if not self.existing_groups:
            return None
        criteria, none_label = self._choice_criteria()
        decision = await self.jev_client.decide(
            self._state(tuple_data),
            self._choice_instructions(none_label),
            question_type="choice",
            criteria=criteria,
        )
        self.jev_decisions += 1
        if self.jev_metrics is not None:
            self.jev_metrics.add([decision])
        if decision.error or not decision.choice or decision.choice == none_label:
            if decision.error:
                self.jev_errors += 1
            return None
        return self._lookup_group(decision.choice)

    async def _match_wave(self, wave: List[dict]) -> List[Optional[str]]:
        """Choice over one shared group list. No groups means every item is new."""
        if not wave:
            return []
        if not self.existing_groups:
            return [None] * len(wave)
        concurrency = max(1, self.generator.prompt_batch_size or 1)
        sem = asyncio.Semaphore(concurrency)

        async def one(tuple_data: dict) -> Optional[str]:
            async with sem:
                return await self._match_existing(tuple_data)

        return list(await asyncio.gather(*(one(item) for item in wave)))

    async def _name_new_groups(self, tuples: List[dict]) -> List[str]:
        """Name every new tuple in this wave. They share the pre-wave group list."""
        if not tuples:
            return []
        prompt_args = self._assignment_prompt_args()
        if self.existing_groups:
            prompt_args["existing_categories_section"] = (
                f"{prompt_args.get('existing_categories_section', '').rstrip()}\n"
                "This input matches none of the groups above. "
                "Create a new group. Do not copy an existing name."
            )
        outputs = await self.generator.generate_batch(tuples, prompt_args)
        self.llm_name_calls += len(tuples)
        return self._record_wave_assignments(outputs, len(tuples))

    async def get_group_keys(self, tuples):
        if not tuples:
            return []

        processed = []
        group_keys = []
        history_mutated = False
        n_tuples = len(tuples)
        wave_size = self._assignment_wave_size()
        for wave_start in range(0, n_tuples, wave_size):
            wave = list(tuples[wave_start:wave_start + wave_size])
            processed.extend(self.sanitize_tuple(tuple_data) for tuple_data in wave)
            matched = await self._match_wave(wave)
            pending = [item for item, group in zip(wave, matched) if group is None]
            named = iter(await self._name_new_groups(pending))
            group_keys.extend(next(named) if group is None else group for group in matched)
            done = wave_start + len(wave)
            if done == len(wave) or done % 25 == 0 or done == n_tuples:
                print(
                    f"  assigned {done}/{n_tuples}  groups={len(self.existing_groups)}  "
                    f"jev={self.jev_decisions}  new={self.llm_name_calls}",
                    flush=True,
                )
            if self._refinement_due_for_wave(wave_start, len(wave), n_tuples):
                group_keys, changed = await self._refine_history(processed, group_keys)
                history_mutated = history_mutated or changed

        if self.name_merge_distance > 0 and len(self.existing_groups) > 1:
            full_keys = self._history_group_keys + group_keys
            merged_keys, n_merged = self._merge_group_names(full_keys)
            if n_merged:
                self._rewrite_group_registry(full_keys, merged_keys)
                history_len = len(self._history_group_keys)
                self._history_group_keys = merged_keys[:history_len]
                group_keys = merged_keys[history_len:]
                history_mutated = True

        if processed:
            self._history_tuples.extend(processed)
            if len(group_keys) == len(processed):
                self._history_group_keys.extend(group_keys)
        if history_mutated or processed:
            self._rebuild_history_records()
        return group_keys

    def _refinement_due_for_wave(self, wave_start: int, wave_len: int, n_tuples: int) -> bool:
        if not self.enable_group_refinement or len(self.existing_groups) < 2:
            return False
        done = wave_start + wave_len
        if done == n_tuples:
            return True
        interval = self.refinement_interval
        return any((wave_start + offset + 1) % interval == 0 for offset in range(wave_len))

    async def _refine_history(self, processed, group_keys):
        full_tuples = self._history_tuples + processed
        full_keys = self._history_group_keys + group_keys
        updated = await self.refine_groups(full_tuples, full_keys)
        if updated == full_keys:
            return group_keys, False
        history_len = len(self._history_group_keys)
        self._history_group_keys = updated[:history_len]
        return updated[history_len:], True

    def clone(self) -> "DynamicJevGroupByImpl":
        cloned = type(self)(
            input_schema=self.input_schema,
            model_name=self.model_name,
            group_by_instruction_section=self.group_by_instruction_section,
            group_name_field=self.group_name_field,
            group_description_field=self.group_description_field,
            values=self.values,
            in_context_examples=self.in_context_examples,
            tuple_batch_size=self.generator.tuple_batch_size,
            prompt_batch_size=self.generator.prompt_batch_size,
            enable_metrics=getattr(self.generator, "enable_metrics", True),
            enable_group_refinement=self.enable_group_refinement,
            include_existing_categories=self.include_existing_categories,
            max_groups=self.max_groups,
            max_refinement_rounds=self.max_refinement_rounds,
            refinement_interval=self.refinement_interval,
            collapse_similar_names=self.collapse_similar_names,
            completion_model=self.completion_model,
            reuse_guidance=self.reuse_guidance,
            refinement_instruction=self.refinement_instruction,
            max_label_words=self.max_label_words,
            name_merge_distance=self.name_merge_distance,
            fold_onto_existing=self.fold_onto_existing,
            jev_model_name=self.jev_model_name,
            jev_base_url=self.jev_base_url,
        )
        cloned.jev_decisions = self.jev_decisions
        cloned.jev_errors = self.jev_errors
        cloned.llm_name_calls = self.llm_name_calls
        cloned.refinement_calls = self.refinement_calls
        cloned.group_evolution = self.group_evolution.copy()
        cloned.existing_groups = self.existing_groups.copy()
        cloned.history_records = [dict(record) for record in self.history_records]
        cloned._history_tuples = [dict(item) for item in self._history_tuples]
        cloned._history_group_keys = list(self._history_group_keys)
        return cloned
