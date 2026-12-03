"""Visual models, degradation transforms, and feature embedding extractors."""

from bird_drone.visual.embeddings import (
    load_dinov2_backbone,
    degrade_crop_array,
    extract_dinov2_embeddings_batch,
    extract_hog_embedding_single,
    compute_class_prototypes,
    evaluate_majority_baseline,
    evaluate_prototype_classifier,
    evaluate_embedding_classifier,
    evaluate_mlp_classifier,
)

__all__ = [
    "load_dinov2_backbone",
    "degrade_crop_array",
    "extract_dinov2_embeddings_batch",
    "extract_hog_embedding_single",
    "compute_class_prototypes",
    "evaluate_majority_baseline",
    "evaluate_prototype_classifier",
    "evaluate_embedding_classifier",
    "evaluate_mlp_classifier",
]
