from enum import Enum


class GroupByVariant(Enum):
    """Group-by implementations selectable on ``LLMGroupByOp``.

    Static variants classify into a predefined label set; dynamic variants
    discover groups from the data. Each LLM variant has an embedding
    counterpart that solves the same problem without prompting per tuple.

    - STATIC: LLM classification into ``values``
    - STATIC_EMBEDDING: nearest-embedding assignment to ``values``
    - STATIC_JEV: one JEV choice over ``values`` per tuple
    - DYNAMIC_LLM: LLM proposes groups as tuples arrive
    - DYNAMIC_LLM_REFINED: DYNAMIC_LLM plus periodic merge/split/rename rounds
    - DYNAMIC_JEV: JEV chooses an existing group or None; an LLM names a new group
    - DYNAMIC_EMBEDDING: online embedding centroids, LLM names each cluster once
    - DYNAMIC_EMBEDDING_REFINED: periodic spherical k-means recluster of all
      tuples seen, k chosen by silhouette, names carried across reclusters
    """

    STATIC = "static"
    STATIC_EMBEDDING = "static_embedding"
    STATIC_JEV = "static_jev"
    DYNAMIC_LLM = "dynamic_llm"
    DYNAMIC_LLM_REFINED = "dynamic_llm_refined"
    DYNAMIC_JEV = "dynamic_jev"
    DYNAMIC_EMBEDDING = "dynamic_embedding"
    DYNAMIC_EMBEDDING_REFINED = "dynamic_embedding_refined"

    @property
    def is_static(self) -> bool:
        return self in (
            GroupByVariant.STATIC,
            GroupByVariant.STATIC_EMBEDDING,
            GroupByVariant.STATIC_JEV,
        )

    @property
    def is_embedding(self) -> bool:
        return self in (
            GroupByVariant.STATIC_EMBEDDING,
            GroupByVariant.DYNAMIC_EMBEDDING,
            GroupByVariant.DYNAMIC_EMBEDDING_REFINED,
        )

    @property
    def is_refined(self) -> bool:
        return self in (GroupByVariant.DYNAMIC_LLM_REFINED, GroupByVariant.DYNAMIC_EMBEDDING_REFINED)
