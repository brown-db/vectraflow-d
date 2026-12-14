import json
import asyncio
import re
from collections import Counter, defaultdict
from typing import List, Optional, Dict, Set, Hashable, Any

import numpy as np
import pandas as pd

from vectraflow.constants import DEFAULT_ID_COL, OpType
from vectraflow.core import Table
from vectraflow.generator import Generator, GeneratorConfig
from vectraflow.model.model import ModelType
from vectraflow.op.group_by_impl.group_by_impl import DynamicGroupByImpl


# Tokens that are wording, not the event. Dropped before near-duplicate matching.
_MATCH_GENERIC = frozenset(
    "claims claim myths myth misinformation crisis conflict war wars data "
    "description descriptions news update report group category issue issues "
    "policy policies and the of in on for to with from by at as or anti".split()
)
_MATCH_SYNONYMS = {
    "antivax": "vaccine",
    "antivaccine": "vaccine",
    "vaccines": "vaccine",
    "vaccination": "vaccine",
    "vax": "vaccine",
}


def labels_match(left: str, right: str) -> bool:
    """True when two labels are wording variants of one name, not two topics.

    A label matches a longer one when its content stems are a subset of the
    other label's stems. Shared filler such as "war" or "claims" does not count,
    so "Trade War" does not match "Ukraine War".
    """
    if str(left).strip().lower() == str(right).strip().lower():
        return True
    left_stems = _content_stems(left)
    right_stems = _content_stems(right)
    if not left_stems or not right_stems:
        return False
    return left_stems <= right_stems or right_stems <= left_stems


def _content_stems(name: str) -> Set[str]:
    text = str(name or "").lower().replace("_", " ").replace("-", " ")
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    stems: Set[str] = set()
    for token in text.split():
        token = _MATCH_SYNONYMS.get(token, token)
        if token in _MATCH_GENERIC or len(token) < 3:
            continue
        if token.isdigit():
            stems.add(token)
            continue
        stems.add(token[:5])
    return stems


class GroupCapacityError(ValueError):
    """A hard catalog bound was reached; no assignment was committed."""


class DynamicLLMGroupByImpl(DynamicGroupByImpl):
    """
    Dynamic LLM-based group-by implementation that follows the original LLMGroupByImplBase design
    but generates the output schema dynamically based on group_name_field and group_description_field.
    
    Key differences from LLMGroupByImplBase:
    - Output schema is generated dynamically (no need to predefine it)
    - Uses configurable field names for group name and description
    - Otherwise follows the exact same design pattern as the original
    """
    
    def __init__(
        self,
        input_schema: dict,
        model_name: ModelType,
        group_by_instruction_section: str,
        group_name_field: str = "group_name",
        group_description_field: str = "group_description", 
        values: Optional[List[str]] = None,
        in_context_examples: Optional[List[dict]] = None,
        tuple_batch_size: Optional[int] = None,
        prompt_batch_size: Optional[int] = None,
        enable_metrics: bool = True,
        enable_group_refinement: bool = True,
        include_existing_categories: bool = True,
        max_groups: Optional[int] = None,
        max_refinement_rounds: int = 3,
        refinement_interval: int = 5,
        collapse_similar_names: bool = False,
        completion_model: Optional[str] = None,
        reuse_guidance: Optional[str] = None,
        refinement_instruction: Optional[str] = None,
        max_label_words: int = 3,
        name_merge_distance: float = 0.0,
        fold_onto_existing: bool = False,
        model_client=None,
        strict_output: bool = False,
        history_limit: Optional[int] = None,
    ):
        super().__init__(
            group_name_field=group_name_field,
            group_description_field=group_description_field,
        )
        if history_limit is not None and (history_limit < 1 or enable_group_refinement):
            raise ValueError("bounded history requires a positive limit and refinement disabled")
        self.history_limit = history_limit
        self.strict_output = strict_output
        self.op_type = OpType.GROUPBY
        self.input_schema = input_schema
        self.model_name = model_name
        self.group_by_instruction_section = group_by_instruction_section
        self.values = values
        self.in_context_examples = in_context_examples
        self.enable_group_refinement = enable_group_refinement
        self.include_existing_categories = include_existing_categories
        self.max_groups = max_groups
        self.max_refinement_rounds = max(1, max_refinement_rounds)
        # Refine after every N assigned tuples (and once more on the final wave).
        # At prompt_batch_size=1 this is exactly every N articles.
        self.refinement_interval = max(1, int(refinement_interval))
        self.refinement_calls = 0
        self.collapse_similar_names = collapse_similar_names
        self.completion_model = completion_model
        self.reuse_guidance = reuse_guidance or (
            "Prefer an existing group whenever the input is even loosely related. "
            "Create a new label ONLY if it is clearly a different broad theme."
        )
        self.refinement_instruction = refinement_instruction
        self.max_label_words = max(1, int(max_label_words))
        # Cheap paraphrase merge of group names, run before an LLM refinement
        # call. 0 disables it. Cosine distance on the names, not the tweets.
        self.name_merge_distance = max(0.0, float(name_merge_distance))
        # When set, a refinement mapping may only fold a name onto one that
        # already exists and has at least as many members.
        self.fold_onto_existing = bool(fold_onto_existing)
        self._name_encoder = None
        self.name_merges = 0
        
        # Output schema for LLM to generate group names and descriptions
        dynamic_output_schema = {
            group_name_field: str,
            group_description_field: str
        }
        
        # Initialize generator (following original design)
        self.generator = Generator(
            model_name,  # This should be ModelType, not a string
            self.op_type,
            GeneratorConfig.GEN,
            self.input_schema,
            dynamic_output_schema,
            in_context_examples,
            tuple_batch_size=tuple_batch_size,
            prompt_batch_size=prompt_batch_size,
            enable_metrics=enable_metrics,
            completion_model=completion_model,
            model_client=model_client,
            strict_output=strict_output,
        )
        self.output_schema = dynamic_output_schema
        
        # Track group evolution over time: list of snapshots after each batch
        self.group_evolution = []

    def get_output_schema(self) -> dict:
        """Return the dynamic output schema"""
        return self.output_schema
    
    def get_group_evolution(self) -> List[dict]:
        """Return the group evolution history"""
        return self.group_evolution.copy()
    
    def _capture_group_snapshot(self, tuple_index: int, group_keys: List[str], refinement_applied: bool = False) -> None:
        """Capture a snapshot of current groups for evolution tracking"""
        from collections import Counter
        
        # Count group members
        group_counts = Counter(group_keys)
        
        # Create snapshot
        snapshot = {
            'tuple_index': tuple_index,
            'total_tuples_processed': len(group_keys),
            'total_groups': len(self.existing_groups),
            'groups': {},
            'group_counts': dict(group_counts),
            'refinement_applied': refinement_applied,
            'timestamp': pd.Timestamp.now().isoformat() if 'pd' in globals() else None
        }
        
        # Add group details
        for group_name, group_desc in self.existing_groups.items():
            count = group_counts.get(group_name, 0)
            snapshot['groups'][group_name] = {
                'description': group_desc,
                'member_count': count,
                'active': count > 0
            }
        
        # Add to evolution history
        self.group_evolution.append(snapshot)
        
        # Retain evolution data silently (logging removed)
    
    async def refine_groups(self, sample_tuples: List[dict], group_keys: List[str]) -> List[str]:
        """
        Periodically refine groups via LLM merge/collapse only.

        ``max_groups`` is optional soft guidance in the prompt (fewer is fine).
        There is no deterministic force-collapse — that path hurt quality.
        """
        if not self.enable_group_refinement or len(self.existing_groups) < 2:
            return group_keys

        try:
            before = len(self.existing_groups)
            self.refinement_calls += 1
            group_keys = await self._run_refinement_round(sample_tuples, group_keys)

            # Extra LLM rounds only while clearly over a soft cap and still improving
            rounds = 1
            while (
                rounds < self.max_refinement_rounds
                and self.max_groups is not None
                and len(self.existing_groups) > self.max_groups
            ):
                prev_count = len(self.existing_groups)
                self.refinement_calls += 1
                group_keys = await self._run_refinement_round(sample_tuples, group_keys)
                rounds += 1
                if len(self.existing_groups) >= prev_count:
                    break

            after = len(self.existing_groups)
            if after != before:
                print(
                    f"  [refine] groups {before} → {after}"
                    + (f" (soft max={self.max_groups})" if self.max_groups else "")
                )
        except Exception as e:
            print(f"  [refine] failed: {type(e).__name__}: {e}")

        return group_keys

    @staticmethod
    def _parse_jsonish(value: Any) -> Any:
        """Parse LLM fields that may already be objects, JSON, or Python literals."""
        import ast
        import json

        if value is None:
            return None
        if isinstance(value, (dict, list)):
            return value
        if not isinstance(value, str):
            return None
        text = value.strip()
        if not text or text.lower() in {"null", "none"}:
            return None
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            try:
                return ast.literal_eval(text)
            except Exception:
                return None

    async def _run_refinement_round(
        self, sample_tuples: List[dict], group_keys: List[str]
    ) -> List[str]:
        """One LLM refinement call + apply suggestions."""
        from collections import Counter
        import json

        group_counts = Counter(group_keys)
        n_groups = len(self.existing_groups)
        current_names = sorted(self.existing_groups.keys())
        names_json = json.dumps(current_names)

        budget_line = ""
        if self.max_groups is not None:
            budget_line = (
                f"- Prefer at most {self.max_groups} unique labels; "
                f"fewer is better. Do NOT pad up to {self.max_groups}.\n"
            )

        if self.refinement_instruction:
            intro_and_rules = self.refinement_instruction.strip()
            if budget_line:
                intro_and_rules = f"{intro_and_rules}\n{budget_line.rstrip()}"
        else:
            intro_and_rules = f"""You refine over-segmented group labels by merging near-duplicates into broader themes.

Rules:
- Return group_mapping covering EVERY name above.
- Values should be short (1–3 words), broader theme labels.
- Merge near-duplicates that share a theme (do not keep Policy/Issues/Misconceptions variants separate).
{budget_line}- Prefer merging over splitting. Leave split_suggestions empty.
- Keep truly unrelated themes separate."""

        custom_refinement_prompt = f"""
{intro_and_rules}

Current groups ({n_groups}):
{self._format_groups_for_refinement(group_counts)}

Exact group names (use these strings as keys):
{names_json}

One exemplar tweet per current group (the member closest to that label, not a global sample):
{self._format_group_exemplars(sample_tuples, group_keys)}

Return ONLY JSON:
{{
  "group_mapping": {{
    "Exact Old Name A": "Name to keep",
    "Exact Old Name B": "Name to keep"
  }},
  "collapse_groups": [],
  "merge_suggestions": [],
  "split_suggestions": [],
  "rename_suggestions": []
}}
"""

        refinement_output_schema = {
            "group_mapping": "dict",
            "collapse_groups": "list",
            "merge_suggestions": "list",
            "split_suggestions": "list",
            "rename_suggestions": "list",
        }

        refinement_generator = Generator(
            self.model_name,
            self.op_type,
            GeneratorConfig.GEN,
            {"sample_data": "str"},
            refinement_output_schema,
            enable_metrics=False,
            custom_prompt=custom_refinement_prompt,
            completion_model=self.completion_model,
        )
        # The mapping lists every current group. gpt-5 spends the default
        # budget on reasoning and then returns an empty body.
        if hasattr(refinement_generator.model, "default_params"):
            refinement_generator.model.default_params["max_completion_tokens"] = 8192

        if self.refinement_instruction:
            refinement_task = "Merge only labels that name the same specific claim"
        else:
            refinement_task = "Merge near-duplicate group labels into broader themes"
        refinement_input = [{"sample_data": refinement_task}]
        refinement_outputs = await refinement_generator.generate_batch(refinement_input, {})
        if refinement_outputs:
            group_keys = await self._apply_refinement_suggestions(
                refinement_outputs[0], group_keys, sample_tuples
            )
        return group_keys

    async def _apply_refinement_suggestions(self, suggestions: dict, group_keys: List[str], sample_tuples: List[dict]) -> List[str]:
        """Apply refinement suggestions to the existing groups and update group_keys"""
        try:
            group_mapping = self._parse_jsonish(suggestions.get('group_mapping', {}))
            collapse_groups = self._parse_jsonish(suggestions.get('collapse_groups', []))
            merge_suggestions = self._parse_jsonish(suggestions.get('merge_suggestions', []))
            split_suggestions = self._parse_jsonish(suggestions.get('split_suggestions', []))
            rename_suggestions = self._parse_jsonish(suggestions.get('rename_suggestions', []))

            # Fall back to raw dict/list if parse returned None but value was already structured
            if group_mapping is None and isinstance(suggestions.get('group_mapping'), dict):
                group_mapping = suggestions.get('group_mapping')
            if collapse_groups is None and isinstance(suggestions.get('collapse_groups'), list):
                collapse_groups = suggestions.get('collapse_groups')
            if merge_suggestions is None and isinstance(suggestions.get('merge_suggestions'), list):
                merge_suggestions = suggestions.get('merge_suggestions')
            if split_suggestions is None and isinstance(suggestions.get('split_suggestions'), list):
                split_suggestions = suggestions.get('split_suggestions')
            if rename_suggestions is None and isinstance(suggestions.get('rename_suggestions'), list):
                rename_suggestions = suggestions.get('rename_suggestions')

            groups_to_remove = set()

            if isinstance(group_mapping, dict) and group_mapping:
                group_keys = self._apply_group_mapping(group_mapping, group_keys)

            if isinstance(collapse_groups, list) and collapse_groups:
                import json
                group_keys = self._apply_collapse_groups(json.dumps(collapse_groups), group_keys)
            elif isinstance(collapse_groups, dict) and collapse_groups:
                # Sometimes models return mapping-shaped collapse payloads
                group_keys = self._apply_group_mapping(collapse_groups, group_keys)

            if isinstance(merge_suggestions, list) and merge_suggestions:
                import json
                group_keys, removed = self._apply_merge_suggestions(
                    json.dumps(merge_suggestions), group_keys
                )
                groups_to_remove.update(removed)

            if isinstance(split_suggestions, list) and split_suggestions:
                import json
                group_keys, removed = await self._apply_split_suggestions(
                    json.dumps(split_suggestions), group_keys, sample_tuples
                )
                groups_to_remove.update(removed)

            if isinstance(rename_suggestions, list) and rename_suggestions:
                import json
                group_keys = self._apply_rename_suggestions(
                    json.dumps(rename_suggestions), group_keys, groups_to_remove
                )

            return group_keys

        except Exception as e:
            print(f"  [refine] apply failed: {type(e).__name__}: {e}")
            return group_keys

    def _apply_group_mapping(self, mapping: Dict[str, Any], group_keys: List[str]) -> List[str]:
        """Apply flat old_name → new_name mapping from the LLM."""
        if not isinstance(mapping, dict) or not mapping:
            return group_keys

        lower_to_actual = {name.lower(): name for name in self.existing_groups.keys()}
        remap: Dict[str, str] = {}
        new_registry: Dict[str, str] = {}

        counts = Counter(group_keys)
        first_seen: Dict[str, int] = {}
        for index, key in enumerate(group_keys):
            first_seen.setdefault(key, index)
        proposals = []
        for old_name, new_name in mapping.items():
            if not isinstance(old_name, str) or not isinstance(new_name, str):
                continue
            actual = lower_to_actual.get(old_name.strip().lower())
            if actual is None:
                continue
            collapsed = " ".join(new_name.strip().split()[: self.max_label_words]).strip()
            if not collapsed:
                continue
            if self.fold_onto_existing:
                canonical = lower_to_actual.get(collapsed.lower())
                if canonical is None or canonical == actual:
                    continue
                if counts[canonical] < counts[actual]:
                    continue
                if counts[canonical] == counts[actual] and first_seen.get(canonical, 0) > first_seen.get(actual, 0):
                    continue
                proposals.append((actual, canonical))
                continue
            remap[actual] = collapsed
            prev_desc = self.existing_groups.get(actual, "")
            if collapsed not in new_registry or not new_registry[collapsed]:
                new_registry[collapsed] = prev_desc or f"Merged theme: {collapsed}"

        if self.fold_onto_existing:
            for actual, target in proposals:
                remap[actual] = target
                new_registry.setdefault(target, self.existing_groups.get(target, ""))
            if not remap:
                return group_keys

        if not remap:
            return group_keys

        for name, desc in self.existing_groups.items():
            if name not in remap:
                remap[name] = name
                new_registry.setdefault(name, desc)

        # If still over budget after LLM mapping, leave deterministic pass to finish
        self.existing_groups = new_registry
        return [remap.get(key, key) for key in group_keys]

    def _apply_collapse_groups(self, collapse_groups: str, group_keys: List[str]) -> List[str]:
        """Remap many old group names onto few short broad names.

        Expected format:
        [{"new_name": "Broad", "old_names": ["A", "B"], "reason": "..."}, ...]
        """
        try:
            import json
            suggestions = json.loads(collapse_groups)
            if not isinstance(suggestions, list) or not suggestions:
                return group_keys

            # Build case-insensitive lookup from current registry
            lower_to_actual = {name.lower(): name for name in self.existing_groups.keys()}
            remap: Dict[str, str] = {}
            new_registry: Dict[str, str] = {}

            for suggestion in suggestions:
                if not isinstance(suggestion, dict):
                    continue
                new_name = (suggestion.get("new_name") or "").strip()
                old_names = suggestion.get("old_names") or []
                if not new_name or not isinstance(old_names, list):
                    continue
                # Enforce short names (≤ 3 words)
                words = new_name.split()
                if len(words) > 3:
                    new_name = " ".join(words[:3])
                reason = suggestion.get("reason") or f"Collapsed into {new_name}"
                new_registry[new_name] = reason
                for old in old_names:
                    if not isinstance(old, str):
                        continue
                    actual = lower_to_actual.get(old.lower())
                    if actual is None:
                        continue
                    remap[actual] = new_name

            if not remap:
                return group_keys

            # Keep any groups the LLM forgot to mention
            for name, desc in self.existing_groups.items():
                if name not in remap:
                    remap[name] = name
                    new_registry.setdefault(name, desc)

            self.existing_groups = new_registry
            return [remap.get(key, key) for key in group_keys]
        except Exception:
            return group_keys
    def _apply_merge_suggestions(self, merge_suggestions: str, group_keys: List[str]) -> tuple[List[str], set]:
        """Apply merge suggestions to combine similar groups. 
        Expected format: [{"group1": "name1", "group2": "name2", "new_name": "merged", "reason": "..."}]
        Returns updated group_keys and set of removed group names.
        """
        removed_groups = set()
        try:
            # Try to parse as JSON first
            try:
                import json
                suggestions = json.loads(merge_suggestions)
                
                if isinstance(suggestions, list):
                    for suggestion in suggestions:
                        if not isinstance(suggestion, dict):
                            continue
                        
                        if 'group1' not in suggestion or 'group2' not in suggestion:
                            continue
                        
                        group1 = suggestion['group1']
                        group2 = suggestion['group2']
                        new_name = suggestion.get('new_name', '')
                        
                        if not new_name:
                            continue
                        
                        group_keys, removed = self._merge_groups(group1, group2, group_keys, new_name)
                        removed_groups.update(removed)
                        
                elif isinstance(suggestions, dict) and 'group1' in suggestions and 'group2' in suggestions:
                    # Single merge suggestion
                    group1 = suggestions['group1']
                    group2 = suggestions['group2']
                    new_name = suggestions.get('new_name', '')
                    
                    if new_name:
                        group_keys, removed = self._merge_groups(group1, group2, group_keys, new_name)
                        removed_groups.update(removed)
                    
            except json.JSONDecodeError:
                pass
                    
        except Exception:
            pass
        
        return group_keys, removed_groups
    
    async def _apply_split_suggestions(self, split_suggestions: str, group_keys: List[str], sample_tuples: List[dict]) -> tuple[List[str], set]:
        """Apply split suggestions to break down broad groups.
        Expected format: [{"group": "name", "new_groups": ["name1", "name2"], "reason": "..."}]
        Returns updated group_keys and set of removed group names.
        """
        removed_groups = set()
        try:
            # Try to parse as JSON first
            try:
                import json
                suggestions = json.loads(split_suggestions)
                
                if isinstance(suggestions, list):
                    for suggestion in suggestions:
                        if not isinstance(suggestion, dict):
                            continue
                        
                        if 'group' not in suggestion or 'new_groups' not in suggestion:
                            continue
                        
                        group_to_split = suggestion['group']
                        new_groups = suggestion['new_groups']
                        
                        if not isinstance(new_groups, list) or len(new_groups) < 2:
                            continue
                        
                        group_keys, removed = await self._split_group(group_to_split, new_groups[0], new_groups[1], group_keys, sample_tuples)
                        removed_groups.update(removed)
                        
                elif isinstance(suggestions, dict) and 'group' in suggestions and 'new_groups' in suggestions:
                    # Single split suggestion
                    group_to_split = suggestions['group']
                    new_groups = suggestions['new_groups']
                    
                    if isinstance(new_groups, list) and len(new_groups) >= 2:
                        group_keys, removed = await self._split_group(group_to_split, new_groups[0], new_groups[1], group_keys, sample_tuples)
                        removed_groups.update(removed)
                    
            except json.JSONDecodeError:
                pass
                        
        except Exception:
            pass
        
        return group_keys, removed_groups
    
    def _apply_rename_suggestions(self, rename_suggestions: str, group_keys: List[str], groups_to_remove: set = None) -> List[str]:
        """Apply rename suggestions to improve group names.
        Expected format: [{"old_name": "name", "new_name": "new_name", "reason": "..."}]
        Skip if group was already removed. Returns updated group_keys.
        """
        if groups_to_remove is None:
            groups_to_remove = set()
            
        try:
            # Try to parse as JSON first
            try:
                import json
                suggestions = json.loads(rename_suggestions)
                
                if isinstance(suggestions, list):
                    for suggestion in suggestions:
                        if not isinstance(suggestion, dict):
                            continue
                        
                        if 'old_name' not in suggestion or 'new_name' not in suggestion:
                            continue
                        
                        old_name = suggestion['old_name']
                        new_name = suggestion['new_name']
                        
                        # Skip if this group was already removed by merge/split
                        if old_name in groups_to_remove:
                            continue
                        
                        group_keys = self._rename_group(old_name, new_name, group_keys)
                        
                elif isinstance(suggestions, dict) and 'old_name' in suggestions and 'new_name' in suggestions:
                    # Single rename suggestion
                    old_name = suggestions['old_name']
                    new_name = suggestions['new_name']
                    
                    # Skip if this group was already removed by merge/split
                    if old_name not in groups_to_remove:
                        group_keys = self._rename_group(old_name, new_name, group_keys)
                    
            except json.JSONDecodeError:
                pass
                        
        except Exception:
            pass
        
        return group_keys
    
    def _merge_groups(self, group1: str, group2: str, group_keys: List[str], new_name: str = None) -> tuple[List[str], set]:
        """Merge two groups into one. Returns updated group_keys and set of removed group names."""
        # Find the actual group names (case-insensitive)
        actual_group1 = None
        actual_group2 = None
        
        for existing_group in self.existing_groups.keys():
            if existing_group.lower() == group1.lower():
                actual_group1 = existing_group
            if existing_group.lower() == group2.lower():
                actual_group2 = existing_group
        
        if actual_group1 and actual_group2 and actual_group1 != actual_group2:
            # Use LLM-provided new name or create a fallback
            if new_name and new_name.strip():
                merged_name = new_name.strip()
            else:
                # Fallback: create a concise merged name (max 5 words)
                words1 = actual_group1.split()[:3]  # Take first 3 words
                words2 = actual_group2.split()[:2]   # Take first 2 words
                merged_name = " ".join(words1 + words2)[:50]  # Limit total length
            
            merged_desc = f"Merged from {actual_group1} and {actual_group2}"
            
            # Remove old groups and add merged group
            desc1 = self.existing_groups.pop(actual_group1, "")
            desc2 = self.existing_groups.pop(actual_group2, "")
            self.existing_groups[merged_name] = merged_desc
            
            # Update group_keys to use the new merged group name
            updated_group_keys = []
            for key in group_keys:
                if key == actual_group1 or key == actual_group2:
                    updated_group_keys.append(merged_name)
                else:
                    updated_group_keys.append(key)
            
            return updated_group_keys, {actual_group1, actual_group2}
        else:
            return group_keys, set()
    
    async def _split_group(self, group_to_split: str, new_group1: str, new_group2: str, group_keys: List[str], sample_tuples: List[dict]) -> tuple[List[str], set]:
        """Split one group into two using LLM-guided assignment. Returns updated group_keys and set of removed group names."""
        # Find the actual group name (case-insensitive)
        actual_group = None
        for existing_group in self.existing_groups.keys():
            if existing_group.lower() == group_to_split.lower():
                actual_group = existing_group
                break
        
        if not actual_group:
            return group_keys, set()
        
        # Get all members of the group to split
        group_members = []
        for i, (tuple_data, key) in enumerate(zip(sample_tuples, group_keys)):
            if key == actual_group:
                group_members.append((i, tuple_data))
        
        if len(group_members) < 2:
            return group_keys, set()
        
        # Ask LLM to assign members to new groups
        try:
            assignments = await self._get_llm_split_assignments(group_members, new_group1, new_group2)
            
            # Remove original group and add split groups
            original_desc = self.existing_groups.pop(actual_group, "")
            self.existing_groups[new_group1] = f"Split from {actual_group}"
            self.existing_groups[new_group2] = f"Split from {actual_group}"
            
            # Update group_keys based on LLM assignments
            updated_group_keys = group_keys.copy()
            for member_index, assigned_group in assignments.items():
                if member_index < len(updated_group_keys):
                    updated_group_keys[member_index] = assigned_group
            
            return updated_group_keys, {actual_group}
            
        except Exception:
            return group_keys, set()
    
    async def _get_llm_split_assignments(self, group_members: List[tuple], new_group1: str, new_group2: str) -> dict:
        """Ask LLM to assign group members to the two new groups based on content similarity."""
        # Format members for LLM analysis
        members_text = ""
        for i, (member_index, tuple_data) in enumerate(group_members):
            members_text += f"Member {i} (index {member_index}): {tuple_data}\n"
        
        assignment_prompt = f"""
        You are a group splitting expert. Split the following group members into two new groups based on their content similarity and themes.
        
        New group names: '{new_group1}' and '{new_group2}'
        
        Members to assign:
        {members_text}
        
        Analyze the content of each member and assign them to the most appropriate group based on:
        1. Topic similarity
        2. Content themes
        3. Semantic coherence
        
        Return your assignments in JSON format:
        {{
            "assignments": [
                {{"member_index": 0, "new_group": "{new_group1}"}},
                {{"member_index": 1, "new_group": "{new_group2}"}},
                {{"member_index": 2, "new_group": "{new_group1}"}},
                ...
            ]
        }}
        
        Make sure each member is assigned to exactly one group and that both groups have at least one member.
        """
        
        try:
            # Create a temporary generator for assignment
            assignment_generator = Generator(
                self.model_name,
                self.op_type,
                GeneratorConfig.GEN,
                {"members_data": "str"},
                {
                    "assignments": "str"
                },
                enable_metrics=False,
                custom_prompt=assignment_prompt,
                completion_model=self.completion_model,
            )
            
            # Call LLM for assignments
            assignment_input = [{"members_data": "Assign members to groups"}]
            assignment_outputs = await assignment_generator.generate_batch(assignment_input, {})
            
            if assignment_outputs:
                assignment_result = assignment_outputs[0]
                assignments_str = assignment_result.get('assignments', '')
                
                # Parse JSON assignments
                import json
                assignments_data = json.loads(assignments_str)
                assignments_list = assignments_data.get('assignments', [])
                
                # Convert to dictionary mapping member_index to group_name
                assignments_dict = {}
                for assignment in assignments_list:
                    member_index = assignment.get('member_index')
                    new_group = assignment.get('new_group')
                    if member_index is not None and new_group in [new_group1, new_group2]:
                        assignments_dict[member_index] = new_group
                
                # Validate that we have assignments for all members
                if len(assignments_dict) != len(group_members):
                    raise Exception(f"LLM assigned {len(assignments_dict)} members but group has {len(group_members)} members")
                
                # Validate that both groups have at least one member
                assigned_groups = set(assignments_dict.values())
                if len(assigned_groups) < 2:
                    raise Exception(f"LLM assigned all members to one group: {assigned_groups}")
                
                return assignments_dict
            else:
                raise Exception("No assignment output generated from LLM")
                
        except json.JSONDecodeError as e:
            raise Exception(f"Invalid JSON response from LLM: {str(e)}")
        except Exception as e:
            raise e
    
    def _rename_group(self, old_name: str, new_name: str, group_keys: List[str]) -> List[str]:
        """Rename a group. Returns updated group_keys."""
        # Find the actual group name (case-insensitive)
        actual_old_name = None
        for existing_group in self.existing_groups.keys():
            if existing_group.lower() == old_name.lower():
                actual_old_name = existing_group
                break
        
        if actual_old_name:
            # Rename the group
            original_desc = self.existing_groups.pop(actual_old_name, "")
            self.existing_groups[new_name] = f"Renamed from {actual_old_name}"
            
            # Update group_keys to use the new name
            updated_group_keys = [new_name if key == actual_old_name else key for key in group_keys]
            return updated_group_keys
        else:
            return group_keys
    
    def _format_groups_for_refinement(self, group_counts: Optional[Dict[str, int]] = None) -> str:
        """Format existing groups for refinement analysis, including member counts when available."""
        if not self.existing_groups:
            return "No groups yet"
        
        formatted = []
        for name, desc in self.existing_groups.items():
            count = group_counts.get(name, 0) if group_counts else None
            if count is None:
                formatted.append(f"- {name}: {desc}")
            else:
                formatted.append(f"- {name} ({count} members): {desc}")
        return "\n".join(formatted)
    
    def _format_sample_data(self, tuples: List[dict]) -> str:
        """Format sample tuples for refinement analysis"""
        if not tuples:
            return "No sample data"
        
        formatted = []
        for i, tuple_data in enumerate(tuples[:5]):  # Show first 5 samples
            formatted.append(f"Sample {i+1}: {tuple_data}")
        return "\n".join(formatted)

    def _format_group_exemplars(self, tuples: List[dict], group_keys: List[str]) -> str:
        """One tweet per group: the member whose text is closest to that label.

        Replaces a global head sample, which only showed whichever tweets arrived
        first and hid later wording variants of the same incident.
        """
        if not tuples or not group_keys:
            return "No exemplars yet"

        members: Dict[str, List[tuple]] = defaultdict(list)
        for index, (tuple_data, key) in enumerate(zip(tuples, group_keys)):
            members[str(key)].append((index, tuple_data))

        lines = []
        for name in self.existing_groups:
            chosen = self._nearest_exemplar(name, members.get(name, []))
            if chosen is None:
                continue
            lines.append(f"- {name}: {chosen}")
        if not lines:
            return "No exemplars yet"
        return "\n".join(lines)

    def _nearest_exemplar(self, group_name: str, indexed_members: List[tuple]) -> Optional[str]:
        """Pick the member tweet that shares the most content words with the label."""
        if not indexed_members:
            return None
        label_stems = _content_stems(group_name)
        label_stems |= _content_stems(self.existing_groups.get(group_name, ""))

        def rank(item: tuple) -> tuple:
            index, tuple_data = item
            text = " ".join(str((tuple_data or {}).get("text", "")).split())
            overlap = len(_content_stems(text) & label_stems)
            # Higher overlap wins. Ties prefer the shorter tweet, then the earlier one.
            return (overlap, -len(text), -index)

        _, tuple_data = max(indexed_members, key=rank)
        text = " ".join(str((tuple_data or {}).get("text", "")).split())
        if len(text) > 320:
            text = text[:317] + "..."
        return text

    def _assignment_wave_size(self) -> int:
        """How many tuples to assign in one concurrent generate_batch call.

        Each prompt still holds ``tuple_batch_size`` tuples; ``prompt_batch_size``
        of those prompts are in flight at once. After the wave returns, newly
        created groups are merged into ``existing_groups`` for the next wave.
        """
        tuple_batch = max(1, getattr(self.generator, "tuple_batch_size", 1) or 1)
        prompt_batch = max(1, getattr(self.generator, "prompt_batch_size", 1) or 1)
        return tuple_batch * prompt_batch

    def _assignment_prompt_args(self) -> Dict[str, Any]:
        """Build prompt args from the current group snapshot."""
        prompt_args = {
            "group_by_instruction_section": self.group_by_instruction_section,
        }
        if self.include_existing_categories and self.existing_groups:
            existing_groups_text = "Existing groups:\n"
            for group_name, group_desc in self.existing_groups.items():
                existing_groups_text += f"- {group_name}: {group_desc}\n"
            existing_groups_text += f"\n{self.reuse_guidance}"
            prompt_args["existing_categories_section"] = existing_groups_text
        else:
            prompt_args["existing_categories_section"] = "No existing groups yet."
        if self.values:
            prompt_args["values"] = f"{', '.join(sorted(self.values))}"
        return prompt_args

    def _record_wave_assignments(self, gen_outputs: Optional[List[dict]], n_expected: int) -> List[str]:
        """Register LLM assignments for one concurrent wave and return group keys."""
        group_keys: List[str] = []
        outputs = gen_outputs or []
        if self.strict_output:
            if len(outputs) != n_expected:
                raise ValueError("assignment cardinality mismatch")
            names = set(self.existing_groups)
            for row in outputs:
                for field, limit in ((self.group_name_field, 128), (self.group_description_field, 2000)):
                    value = row.get(field)
                    if not isinstance(value, str) or not value.strip() or len(value) > limit:
                        raise ValueError("invalid group label or description")
                names.add(row[self.group_name_field])
            if self.max_groups is not None and len(names) > self.max_groups:
                raise GroupCapacityError("group catalog capacity exceeded")
        for i in range(n_expected):
            if i >= len(outputs) or not outputs[i]:
                group_keys.append("Unknown")
                continue
            gen_output = outputs[i]
            gen_output.pop(DEFAULT_ID_COL, None)
            group_name = gen_output.get(self.group_name_field, "Unknown")
            group_description = gen_output.get(self.group_description_field, "")
            group_name = self._collapse_to_existing(group_name)
            self.record_group(group_name, group_description)
            group_keys.append(group_name)
        return group_keys

    def _collapse_to_existing(self, group_name: str) -> str:
        """Snap a wording variant onto a name already registered in this run."""
        if not self.collapse_similar_names or not group_name:
            return group_name
        for existing in self.existing_groups:
            if labels_match(group_name, existing):
                return existing
        return group_name

    def _merge_group_names(self, group_keys: List[str]) -> tuple[List[str], int]:
        """Average-linkage merge of group names. Does not look at tweet text."""
        unique_names = list(dict.fromkeys(group_keys))
        if self.name_merge_distance <= 0 or len(unique_names) < 2:
            return list(group_keys), 0
        if self._name_encoder is None:
            from sentence_transformers import SentenceTransformer

            self._name_encoder = SentenceTransformer("all-MiniLM-L6-v2")
        matrix = np.asarray(
            self._name_encoder.encode(unique_names, normalize_embeddings=True),
            dtype=np.float64,
        )
        distances = 1.0 - matrix @ matrix.T
        index = {name: i for i, name in enumerate(unique_names)}
        clusters: Dict[str, List[str]] = {name: [name] for name in unique_names}
        counts = Counter(group_keys)
        n_merged = 0

        def cluster_distance(left: str, right: str) -> float:
            left_ix = [index[name] for name in clusters[left]]
            right_ix = [index[name] for name in clusters[right]]
            return float(distances[np.ix_(left_ix, right_ix)].mean())

        while True:
            cluster_ids = list(clusters)
            best = None
            best_distance = self.name_merge_distance
            for i, left in enumerate(cluster_ids):
                for right in cluster_ids[i + 1 :]:
                    distance = cluster_distance(left, right)
                    if distance <= best_distance:
                        best = (left, right)
                        best_distance = distance
            if best is None:
                break
            left, right = best
            clusters[left] = clusters[left] + clusters.pop(right)
            n_merged += 1
            kept = max(clusters[left], key=lambda name: (counts[name], -index[name]))
            if kept != left:
                clusters[kept] = clusters.pop(left)

        root = {name: cluster_id for cluster_id, members in clusters.items() for name in members}
        self.name_merges += n_merged
        return [root[name] for name in group_keys], n_merged

    def _rewrite_group_registry(self, old_keys: List[str], new_keys: List[str]) -> None:
        """Point the live registry at the names left after a name merge."""
        registry: Dict[str, str] = {}
        for old_name, new_name in zip(old_keys, new_keys):
            if new_name in registry:
                continue
            registry[new_name] = self.existing_groups.get(new_name) or self.existing_groups.get(old_name, "")
        self.existing_groups = registry

    async def get_group_keys(self, tuples: List[dict]) -> List[Hashable]:
        """
        Generate group keys for the input tuples. For each tuple, ask the LLM:
        1. If there are existing groups, check if the tuple fits into any existing group
        2. If not, generate a new group name and description
        3. Track all groups and their descriptions
        4. Periodically refine groups (merge/split) based on accumulated data

        Assignment requests are issued in concurrent waves of
        ``prompt_batch_size * tuple_batch_size`` so multiple LLM calls are in
        flight at once. Tuples in the same wave share a snapshot of
        ``existing_groups``; the registry is updated before the next wave.
        
        Args:
            tuples: List of input tuples to group
            
        Returns:
            List of group keys (group names) for each tuple
        """
        if not tuples:
            return []
        
        processed_tuples: List[Dict[str, Any]] = []
        group_keys: List[str] = []
        history_mutated = False
        wave_size = self._assignment_wave_size()
        n_tuples = len(tuples)

        for wave_start in range(0, n_tuples, wave_size):
            wave = tuples[wave_start:wave_start + wave_size]
            processed_tuples.extend(self.sanitize_tuple(tuple_data) for tuple_data in wave)

            gen_outputs = await self.generator.generate_batch(wave, self._assignment_prompt_args())
            group_keys.extend(self._record_wave_assignments(gen_outputs, len(wave)))
            done = wave_start + len(wave)
            if done == len(wave) or done % 25 == 0 or done == n_tuples:
                print(
                    f"  assigned {done}/{n_tuples}  groups={len(self.existing_groups)}",
                    flush=True,
                )

            wave_end_index = wave_start + len(wave) - 1
            interval = self.refinement_interval
            crossed_refine_boundary = any(
                (wave_start + offset + 1) % interval == 0 for offset in range(len(wave))
            )
            is_last_wave = wave_end_index == n_tuples - 1
            # Collapse paraphrase names from this concurrent wave before the
            # next wave, and before LLM refinement. The next wave then copies
            # the kept name instead of inventing another sentence.
            if self.name_merge_distance > 0 and len(self.existing_groups) > 1:
                full_group_keys = self._history_group_keys + group_keys
                merged_keys, n_merged = self._merge_group_names(full_group_keys)
                if n_merged:
                    self._rewrite_group_registry(full_group_keys, merged_keys)
                    history_len = len(self._history_group_keys)
                    self._history_group_keys = merged_keys[:history_len]
                    group_keys = merged_keys[history_len:]
                    history_mutated = True
                    print(
                        f"  [name-merge] {n_merged} merges, "
                        f"groups={len(self.existing_groups)}",
                        flush=True,
                    )
            needs_refinement = self.enable_group_refinement and (
                crossed_refine_boundary
                or (len(self.existing_groups) > 1 and is_last_wave)
            )
            if needs_refinement:
                full_tuples = self._history_tuples + processed_tuples
                full_group_keys = self._history_group_keys + group_keys
                updated_full_group_keys = await self.refine_groups(full_tuples, full_group_keys)
                refinement_applied = updated_full_group_keys != full_group_keys

                if refinement_applied:
                    history_len = len(self._history_group_keys)
                    self._history_group_keys = updated_full_group_keys[:history_len]
                    group_keys = updated_full_group_keys[history_len:]
                    history_mutated = True

                full_group_keys = self._history_group_keys + group_keys
                self._capture_group_snapshot(len(full_group_keys), full_group_keys, refinement_applied)
            elif self.enable_group_refinement and (crossed_refine_boundary or is_last_wave):
                full_group_keys = self._history_group_keys + group_keys
                self._capture_group_snapshot(len(full_group_keys), full_group_keys, False)

        # Always extend history with final (potentially refined) keys
        if processed_tuples:
            self._history_tuples.extend(processed_tuples)
            if group_keys and len(group_keys) == len(processed_tuples):
                self._history_group_keys.extend(group_keys)

        if self.history_limit is not None:
            self._history_tuples = self._history_tuples[-self.history_limit:]
            self._history_group_keys = self._history_group_keys[-self.history_limit:]

        # Rebuild history records if anything changed
        if history_mutated or processed_tuples:
            self._rebuild_history_records()
        
        return group_keys

    def clone(self) -> 'DynamicLLMGroupByImpl':
        """Create a new instance with same configuration and existing groups"""
        cloned = DynamicLLMGroupByImpl(
            input_schema=self.input_schema,
            model_name=self.model_name,
            group_by_instruction_section=self.group_by_instruction_section,
            group_name_field=self.group_name_field,
            group_description_field=self.group_description_field,
            values=self.values,
            in_context_examples=self.in_context_examples,
            tuple_batch_size=self.generator.tuple_batch_size,
            prompt_batch_size=self.generator.prompt_batch_size,
            enable_metrics=self.generator.enable_metrics if hasattr(self.generator, 'enable_metrics') else True,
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
            model_client=self.generator.model,
            strict_output=self.strict_output,
            history_limit=self.history_limit,
        )
        cloned.refinement_calls = self.refinement_calls
        cloned.group_evolution = self.group_evolution.copy()
        cloned.existing_groups = self.existing_groups.copy()
        cloned.history_records = [dict(record) for record in self.history_records]
        cloned._history_tuples = [dict(t) for t in self._history_tuples]
        cloned._history_group_keys = list(self._history_group_keys)
        return cloned
