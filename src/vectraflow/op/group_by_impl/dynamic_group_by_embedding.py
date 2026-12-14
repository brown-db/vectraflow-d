from typing import List, Optional, Dict, Hashable, Tuple, Any
import json
import numpy as np
from collections import defaultdict
import asyncio

from vectraflow.constants import DEFAULT_ID_COL, OpType
from vectraflow.generator import Generator, GeneratorConfig
from vectraflow.model.model import ModelType
from vectraflow.model.embeddings import EmbeddingFactory, EmbeddingType
from vectraflow.op.group_by_impl.group_by_impl import DynamicGroupByImpl


class DynamicGroupByEmbeddingImpl(DynamicGroupByImpl):
    """
    Dynamic group-by implementation using embeddings and online k-means clustering.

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
        min_cluster_size: int = 3,
        max_clusters: int = 10,
        embedding_type: EmbeddingType = EmbeddingType.VLLM,
        embedding_model: Optional[str] = "intfloat/e5-base-v2",
        embedding_base_url: Optional[str] = None,
    ):
        super().__init__(
            group_name_field=group_name_field,
            group_description_field=group_description_field,
        )
        self.op_type = OpType.GROUPBY
        self.input_schema = input_schema
        self.model_name = model_name
        self.group_by_instruction_section = group_by_instruction_section
        self.values = values
        self.in_context_examples = in_context_examples
        self.enable_group_refinement = enable_group_refinement
        self.min_cluster_size = min_cluster_size
        self.max_clusters = max_clusters
        
        # Dynamic output schema
        dynamic_output_schema = {
            group_name_field: str,
            group_description_field: str
        }
        
        # Initialize embedding client (same as CTS filter)
        self.embedding_client = EmbeddingFactory.create_client(
            model_type=embedding_type,
            embedding_model=embedding_model,
            base_url=embedding_base_url
        )
        self.embedding_type = embedding_type
        self.embedding_model = embedding_model
        self.embedding_base_url = embedding_base_url
        
        # Initialize generator
        self.generator = Generator(
            model_name,
            self.op_type,
            GeneratorConfig.GEN,
            self.input_schema,
            dynamic_output_schema,
            in_context_examples,
            tuple_batch_size=tuple_batch_size,
            prompt_batch_size=prompt_batch_size,
            enable_metrics=enable_metrics,
        )
        self.output_schema = dynamic_output_schema
        
        # Legacy compatibility
        self.group_embeddings = {}
        self.group_centroids = {}

        # Online clustering state
        self.centroids: List[np.ndarray] = []
        self.centroid_counts: List[int] = []
        self.cluster_to_group: Dict[int, str] = {}
        self.cluster_samples: Dict[int, List[dict]] = defaultdict(list)
        self.new_cluster_distance_threshold = 0.15  # cosine distance threshold for creating a new cluster

    def get_output_schema(self) -> dict:
        """Return the dynamic output schema"""
        return self.output_schema

    async def assign_groups(self, tuples: List[dict]) -> List[Hashable]:
        """Assign each tuple to an online k-means cluster, naming new clusters lazily."""
        embeddings = await self._generate_simple_embeddings(tuples)

        group_keys: List[str] = []
        for tuple_data, embedding in zip(tuples, embeddings):
            cluster_id = self._assign_to_cluster(embedding, tuple_data)
            group_keys.append(await self._get_or_create_group_name(cluster_id))
        return group_keys

    async def _generate_simple_embeddings(self, tuples: List[dict]) -> List[np.ndarray]:
        """Generate embeddings for input tuples using vLLM embedding model (same as CTS filter)"""
        try:
            # Use vLLM embeddings (same as CTS filter)
            embeddings = await self._generate_vllm_embeddings(tuples)
            return embeddings
        except Exception:
            # Fallback to simple feature extraction
            embeddings = []
            for tuple_data in tuples:
                embedding = self._text_to_simple_features(tuple_data)
                embeddings.append(embedding)
            return embeddings

    async def _generate_vllm_embeddings(self, tuples: List[dict]) -> List[np.ndarray]:
        """Generate embeddings using vLLM embedding model (same as CTS filter)"""
        # Prepare texts for embedding
        texts = []
        for tuple_data in tuples:
            # Combine all text fields
            text = " ".join(str(v) for v in tuple_data.values())
            texts.append(text)
        
        # Generate embeddings using the embedding client
        embedding_lists = await self.embedding_client.get_embeddings(texts)
        
        # Convert to numpy arrays
        embeddings = []
        for embedding_list in embedding_lists:
            embedding = np.array(embedding_list, dtype=np.float32)
            embeddings.append(embedding)
        
        return embeddings

    def _text_to_simple_features(self, tuple_data: dict) -> np.ndarray:
        """Convert tuple data to simple feature vector as fallback when embeddings fail"""
        features = []
        
        # Get all text content
        all_text = " ".join(str(v) for v in tuple_data.values()).lower()
        
        # Text length features
        total_text_length = sum(len(str(v)) for v in tuple_data.values())
        features.append(total_text_length / 1000.0)  # Normalize
        
        # Word count features
        total_words = sum(len(str(v).split()) for v in tuple_data.values())
        features.append(total_words / 100.0)  # Normalize
        
        # Character diversity (unique chars / total chars)
        if len(all_text) > 0:
            char_diversity = len(set(all_text)) / len(all_text)
        else:
            char_diversity = 0
        features.append(char_diversity)
        
        # General field-based features (no hardcoded keywords)
        for key, value in tuple_data.items():
            if isinstance(value, str):
                # String length and word count for each field
                features.append(len(value) / 1000.0)  # Normalize
                features.append(len(value.split()) / 100.0)  # Normalize
                # Character diversity for this field
                if len(value) > 0:
                    field_diversity = len(set(value.lower())) / len(value)
                else:
                    field_diversity = 0
                features.append(field_diversity)
            elif isinstance(value, (int, float)):
                # Numeric values (normalize)
                features.append(float(value) / 1000.0)
            else:
                # Other types
                features.append(0.0)
        
        # Add field count as a feature
        features.append(len(tuple_data) / 10.0)  # Normalize
        
        # Add some randomness to break ties
        import random
        features.append(random.random())
        
        # Convert to numpy array
        embedding = np.array(features, dtype=np.float32)
        
        # Don't normalize too aggressively - keep some magnitude differences
        # Just ensure no NaN or infinite values
        embedding = np.nan_to_num(embedding, nan=0.0, posinf=1.0, neginf=-1.0)
        
        return embedding

    def _assign_to_cluster(self, embedding: np.ndarray, tuple_data: dict) -> int:
        """Assign an embedding to an existing centroid or create a new one incrementally."""
        if not self.centroids:
            cluster_id = 0
            self.centroids.append(embedding.copy())
            self.centroid_counts.append(1)
        else:
            distances = [self._cosine_distance(embedding, centroid) for centroid in self.centroids]
            best_idx = int(np.argmin(distances))
            best_distance = distances[best_idx]

            if len(self.centroids) < self.max_clusters and best_distance > self.new_cluster_distance_threshold:
                cluster_id = len(self.centroids)
                self.centroids.append(embedding.copy())
                self.centroid_counts.append(1)
            else:
                cluster_id = best_idx
                count = self.centroid_counts[cluster_id]
                centroid = self.centroids[cluster_id]
                updated_centroid = centroid + (embedding - centroid) / (count + 1)
                self.centroids[cluster_id] = updated_centroid
                self.centroid_counts[cluster_id] = count + 1

        self.cluster_samples[cluster_id].append(dict(tuple_data))
        self.cluster_samples[cluster_id] = self.cluster_samples[cluster_id][-5:]
        return cluster_id

    async def _get_or_create_group_name(self, cluster_id: int) -> str:
        """Return the group name for the cluster, creating it if necessary."""
        if cluster_id in self.cluster_to_group:
            return self.cluster_to_group[cluster_id]

        sample_tuples = self.cluster_samples.get(cluster_id, [])
        if not sample_tuples:
            sample_tuples = [{}]

        group_name = await self._generate_group_name(sample_tuples)
        self.record_group(
            group_name,
            f"Cluster {cluster_id} with {self.centroid_counts[cluster_id]} members",
        )
        self.cluster_to_group[cluster_id] = group_name
        return group_name

    def _cosine_distance(self, vec_a: np.ndarray, vec_b: np.ndarray) -> float:
        """Compute cosine distance between two vectors."""
        denom = (np.linalg.norm(vec_a) * np.linalg.norm(vec_b)) + 1e-8
        if denom == 0.0:
            return 1.0
        cosine_similarity = float(np.dot(vec_a, vec_b) / denom)
        return 1.0 - cosine_similarity

    async def _generate_group_name(self, cluster_tuples: List[dict]) -> str:
        """Generate group name using LLM"""
        try:
            # Create a representative sample for the cluster
            sample_size = min(3, len(cluster_tuples))
            sample_tuples = cluster_tuples[:sample_size]
            prompt_args = {
                "group_by_instruction_section": self.group_by_instruction_section,
                "existing_categories_section": "No existing groups yet.",
            }
            
            if self.values:
                prompt_args["values"] = ', '.join(sorted(self.values))
            
            # Generate group name for the cluster
            gen_outputs = await self.generator.generate_batch(sample_tuples, prompt_args)
            
            if gen_outputs:
                gen_output = gen_outputs[0]
                gen_output.pop(DEFAULT_ID_COL, None)
                group_name = gen_output.get(self.group_name_field, f"Cluster_{len(self.existing_groups)}")
                group_description = gen_output.get(self.group_description_field, "")
                
                # Update group description
                self.existing_groups[group_name] = group_description
                
                return group_name
            else:
                return f"Cluster_{len(self.existing_groups)}"
                
        except Exception:
            return f"Cluster_{len(self.existing_groups)}"



    def get_cluster_statistics(self) -> Dict[str, any]:
        """Return comprehensive cluster statistics"""
        return {
            'total_groups': len(self.existing_groups),
            'min_cluster_size': self.min_cluster_size,
            'max_clusters': self.max_clusters,
            'enable_group_refinement': self.enable_group_refinement
        }

    def clone(self) -> 'DynamicGroupByEmbeddingImpl':
        """Create a new instance with same configuration"""
        cloned = DynamicGroupByEmbeddingImpl(
            input_schema=self.input_schema,
            model_name=self.model_name,
            group_by_instruction_section=self.group_by_instruction_section,
            group_name_field=self.group_name_field,
            group_description_field=self.group_description_field,
            values=self.values,
            in_context_examples=self.in_context_examples,
            enable_metrics=getattr(self.generator, 'enable_metrics', True),
            enable_group_refinement=self.enable_group_refinement,
            min_cluster_size=self.min_cluster_size,
            max_clusters=self.max_clusters,
            embedding_type=self.embedding_type,
            embedding_model=self.embedding_model,
            embedding_base_url=self.embedding_base_url,
        )
        
        # Copy state
        cloned.existing_groups = self.existing_groups.copy()
        cloned.centroids = [np.copy(c) for c in self.centroids]
        cloned.centroid_counts = self.centroid_counts.copy()
        cloned.cluster_to_group = self.cluster_to_group.copy()
        cloned.cluster_samples = {cid: list(samples) for cid, samples in self.cluster_samples.items()}
        cloned.history_records = [dict(record) for record in self.history_records]
        cloned._history_tuples = [dict(t) for t in self._history_tuples]
        cloned._history_group_keys = list(self._history_group_keys)
        
        return cloned


class DynamicGroupByEmbeddingRefinedImpl(DynamicGroupByEmbeddingImpl):
    """Name imported by the group-by facade for the refined embedding variant."""

    def __init__(self, *args, **kwargs):
        raise NotImplementedError(
            "DynamicGroupByEmbeddingRefinedImpl is not implemented"
        )
