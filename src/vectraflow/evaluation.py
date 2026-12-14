"""
Evaluation module for calculating accuracy metrics in VectraFlow.

This module provides interfaces for accuracy evaluation:

Public Functions:
- evaluate_all_operators: Evaluate all operators in a pipeline
- collect_operator_data: Collect accuracy data from operators
- calculate_end_to_end_accuracy: Calculate pipeline-level accuracy
- setup_fused_operator_ground_truth: Set up ground truth for fused operators

Evaluation Types:
- Classification accuracy (binary and multi-class)
- Summarization quality using BERT score
- ID-based matching for filtered data
"""

from typing import List, Dict, Any, Optional, Tuple, TYPE_CHECKING, Set
from dataclasses import dataclass
from collections import defaultdict
import json
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import os

if TYPE_CHECKING:
    from vectraflow.op import Op


@dataclass
class GroundTruthData:
    """Ground truth data for accuracy evaluation"""
    operator_id: str
    ground_truth: List[Any]
    evaluation_type: str  # "classification", "summarization", "topk"
    field_name: Optional[str] = None
    ground_truth_ids: Optional[List[str]] = None  # IDs corresponding to ground truth values
    semantic_window_ids: Optional[List[str]] = None  # Semantic window IDs for each ground truth item (for TopK evaluation)


def _extract_prediction_value(prediction: Any, field_name: Optional[str] = None) -> Any:
    """Extract prediction value from output object"""
    if field_name and isinstance(prediction, dict):
        return prediction.get(field_name, prediction)
    return prediction


def _normalize_for_comparison(value: Any) -> str:
    """Normalize value for string comparison"""
    return str(value).strip().upper()


def _is_static_group_by(operator: 'Op') -> bool:
    """Check if an operator is a static group_by operator (not dynamic variant)"""
    if not (hasattr(operator, 'op_type') and operator.op_type.value == 'group_by'):
        return False
    
    if hasattr(operator, 'variant'):
        try:
            from vectraflow.op.group_by_impl.group_by_variant import GroupByVariant
            if isinstance(operator.variant, str):
                variant = GroupByVariant(operator.variant)
            else:
                variant = operator.variant
            if isinstance(variant, GroupByVariant):
                return variant.is_static
        except (ImportError, AttributeError, ValueError):
            pass
    
    if hasattr(operator, 'group_name_field'):
        return operator.group_name_field is None
    
    return True


def _is_dynamic_group_by(operator: 'Op') -> bool:
    """Check if an operator is a dynamic group_by variant that exposes cluster results."""
    if not (hasattr(operator, 'op_type') and operator.op_type.value == 'group_by'):
        return False
    impl = getattr(operator, 'group_by_impl', None)
    return bool(impl and hasattr(impl, 'get_cluster_results'))


def _calculate_string_similarity(str1: str, str2: str) -> float:
    """
    Calculate similarity between two strings using embedding-based cosine similarity.
    
    Returns a score between 0.0 (no similarity) and 1.0 (exact match).
    """
    if not str1 or not str2:
        return 0.0
    
    # Normalize to lowercase
    s1 = str1.lower().strip()
    s2 = str2.lower().strip()
    
    # Exact match
    if s1 == s2:
        return 1.0
    
    # Use embedding-based similarity
    return _calculate_embedding_similarity(s1, s2)


def _calculate_embedding_similarity(str1: str, str2: str) -> float:
    """
    Calculate similarity between two strings using embedding cosine similarity.
    Uses Sentence Transformers for fast, local similarity computation.
    """
    try:
        from vectraflow.model.embeddings import load_sentence_transformer

        # Initialize Sentence Transformer model once (cached)
        if not hasattr(_calculate_embedding_similarity, '_model'):
            _calculate_embedding_similarity._model = load_sentence_transformer('all-MiniLM-L6-v2')
            _calculate_embedding_similarity._cache = {}
        
        # Get embeddings from cache or compute
        if str1 not in _calculate_embedding_similarity._cache:
            _calculate_embedding_similarity._cache[str1] = _calculate_embedding_similarity._model.encode(str1, convert_to_numpy=True)
        
        if str2 not in _calculate_embedding_similarity._cache:
            _calculate_embedding_similarity._cache[str2] = _calculate_embedding_similarity._model.encode(str2, convert_to_numpy=True)
        
        # Calculate cosine similarity
        emb1 = _calculate_embedding_similarity._cache[str1].reshape(1, -1)
        emb2 = _calculate_embedding_similarity._cache[str2].reshape(1, -1)
        
        similarity = cosine_similarity(emb1, emb2)[0][0]
        
        return max(0.0, min(1.0, similarity))
        
    except Exception:
        return 0.0


def _find_best_ground_truth_match(
    predicted_value: str,
    ground_truth_values: List[str],
    similarity_threshold: float = 0.5
) -> Tuple[Optional[str], float]:
    if not predicted_value or not ground_truth_values:
        return None, 0.0
    
    best_match = None
    best_score = 0.0
    
    for gt_value in ground_truth_values:
        similarity = _calculate_string_similarity(str(predicted_value), str(gt_value))
        if similarity > best_score:
            best_score = similarity
            best_match = gt_value
    
    if best_score >= similarity_threshold:
        return best_match, best_score
    
    return None, best_score


def _calculate_classification_metrics_with_id_matching(
    predictions: List[dict], 
    ground_truth: List[Any], 
    field_name: Optional[str] = None,
    ground_truth_ids: Optional[List[str]] = None,
    evaluation_type: str = "classification",
    is_static_group_by: bool = False
) -> Dict[str, Any]:
    """Calculate classification accuracy metrics using ID-based matching
    
    For filter operators (field_name=None):
    - Evaluate IDs in ground truth (already filtered to sampled IDs by caller)
    - If ID appears in predictions → filter predicted it should PASS
    - If ID doesn't appear in predictions → filter predicted it should NOT PASS
    
    For other operators:
    - Evaluate each prediction individually
    - Extract the ID, check if ID exists in ground truth IDs. If ID exists and field matches: correct, otherwise incorrect.
    """
    if not ground_truth_ids or not ground_truth:
        return {'accuracy': 0.0, 'precision': 0.0, 'recall': 0.0, 'f1': 0.0, 'error_indices': []}
    
    # Create a mapping from ID to ground truth value
    id_to_gt_value = {}
    if ground_truth_ids and len(ground_truth_ids) == len(ground_truth):
        # Use provided ground truth IDs
        for gt_id, gt_value in zip(ground_truth_ids, ground_truth):
            id_to_gt_value[str(gt_id)] = gt_value
    
    if field_name is None:
        # Filter operator: evaluate IDs in ground truth (already filtered to sampled IDs by caller)
        predicted_pass_ids = set()
        if predictions:
            for prediction in predictions:
                if isinstance(prediction, dict):
                    pred_id = prediction.get('id') or prediction.get('__id__')
                    if pred_id is not None:
                        predicted_pass_ids.add(str(pred_id))
        
        true_positives = 0
        false_positives = 0
        false_negatives = 0
        true_negatives = 0
        
        for gt_id, gt_value in zip(ground_truth_ids, ground_truth):
            gt_id_str = str(gt_id)
            predicted_pass = gt_id_str in predicted_pass_ids
            # Ground truth is now always string, convert "True"/"False" to boolean
            if isinstance(gt_value, str):
                should_pass = gt_value.lower() in ['true', '1', 'yes']
            else:
                should_pass = bool(gt_value)
            
            if predicted_pass and should_pass:
                true_positives += 1
            elif predicted_pass and not should_pass:
                false_positives += 1
            elif not predicted_pass and should_pass:
                false_negatives += 1
            else:
                true_negatives += 1
        
        # Calculate metrics
        total = len(ground_truth_ids)
        correct = true_positives + true_negatives
        accuracy = correct / total if total > 0 else 0.0
        
        precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) > 0 else 0.0
        recall = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) > 0 else 0.0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
        
        # Error indices: IDs that were incorrectly predicted (only for predictions that exist)
        error_indices = []
        if predictions:
            for i, prediction in enumerate(predictions):
                if isinstance(prediction, dict):
                    pred_id = prediction.get('id') or prediction.get('__id__')
                    if pred_id is not None:
                        gt_id_str = str(pred_id)
                        if gt_id_str in id_to_gt_value:
                            predicted_pass = True
                            gt_value = id_to_gt_value[gt_id_str]
                            # Handle both boolean and string values for ground truth
                            if isinstance(gt_value, bool):
                                should_pass = gt_value
                            elif isinstance(gt_value, str):
                                should_pass = gt_value.lower() in ['true', '1', 'yes']
                            else:
                                should_pass = bool(gt_value)
                            if predicted_pass != should_pass:
                                error_indices.append(i)
        
        return {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'error_indices': error_indices
        }
    
    # For non-filter operators, evaluate each prediction individually
    if not predictions:
        return {'accuracy': 0.0, 'precision': 0.0, 'recall': 0.0, 'f1': 0.0, 'error_indices': []}
    
    correct = 0
    total = len(predictions)
    error_indices = []
    matched_predictions = []
    matched_ground_truth = []
    
    for i, prediction in enumerate(predictions):
        pred_id = prediction.get('id') or prediction.get('__id__')
        if pred_id is not None and str(pred_id) in id_to_gt_value:
            gt_value = id_to_gt_value[str(pred_id)]
            
            # Other operators: check field value
            pred_val = _extract_prediction_value(prediction, field_name)
            
            # Use similarity matching for group-by operators (only dynamic variants)
            is_group_by_field = (field_name in ['detected_topic', 'group_name'] or 
                                'group' in field_name.lower() or 
                                'topic' in field_name.lower())
            
            if is_group_by_field and not is_static_group_by:
                unique_gt_values = list(set(ground_truth))
                pred_normalized = _normalize_for_comparison(pred_val)
                gt_normalized = _normalize_for_comparison(gt_value)

                # Exact match first
                if pred_normalized == gt_normalized:
                    is_correct = True
                else:
                    best_match, similarity = _find_best_ground_truth_match(
                        str(pred_val),
                        unique_gt_values,
                        similarity_threshold=0.3
                    )
                    is_correct = best_match is not None and _normalize_for_comparison(best_match) == gt_normalized
            else:
                pred_normalized = _normalize_for_comparison(pred_val)
                gt_normalized = _normalize_for_comparison(gt_value)
                is_correct = pred_normalized == gt_normalized
            
            if is_correct:
                correct += 1
                matched_predictions.append(prediction)
                matched_ground_truth.append(gt_value)
            else:
                error_indices.append(i)
        else:
            # ID doesn't exist in ground truth - mark as incorrect
            error_indices.append(i)
    
    accuracy = correct / total if total > 0 else 0.0
    
    # For binary classification, calculate precision, recall, F1
    if matched_ground_truth:
        unique_gt_values = set(matched_ground_truth)
        if len(unique_gt_values) == 2:
            true_positives = 0
            false_positives = 0
            false_negatives = 0
            
            positive_class = matched_ground_truth[0]
            
            for pred, gt in zip(matched_predictions, matched_ground_truth):
                # Note: Filter operators are handled separately and return early, so this code path is only for non-filter operators
                pred_val = _extract_prediction_value(pred, field_name)
                pred_is_positive = _normalize_for_comparison(pred_val) == _normalize_for_comparison(positive_class)
                gt_is_positive = _normalize_for_comparison(gt) == _normalize_for_comparison(positive_class)
                
                if pred_is_positive and gt_is_positive:
                    true_positives += 1
                elif pred_is_positive and not gt_is_positive:
                    false_positives += 1
                elif not pred_is_positive and gt_is_positive:
                    false_negatives += 1
            
            precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) > 0 else 0.0
            recall = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) > 0 else 0.0
            f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
            
            return {
                'accuracy': accuracy, 
                'precision': precision, 
                'recall': recall, 
                'f1': f1, 
                'error_indices': error_indices
            }
    
    # Multi-class: return accuracy for all metrics
    # (Filter operators are handled separately and return early)
    return {
        'accuracy': accuracy, 
        'precision': accuracy, 
        'recall': accuracy, 
        'f1': accuracy, 
        'error_indices': error_indices
    }


def calculate_classification_metrics(
    predictions: List[Any], 
    ground_truth: List[Any], 
    field_name: Optional[str] = None,
    ground_truth_ids: Optional[List[str]] = None,
    evaluation_type: str = "classification",
    is_static_group_by: bool = False
) -> Dict[str, Any]:
    """Calculate classification accuracy metrics"""
    if not predictions or not ground_truth:
        return {'accuracy': 0.0, 'precision': 0.0, 'recall': 0.0, 'f1': 0.0, 'error_indices': []}
    
    # Check if predictions contain ID information for proper matching
    if predictions and isinstance(predictions[0], dict) and ('id' in predictions[0] or '__id__' in predictions[0]):
        # Use ID-based matching for filtered data
        return _calculate_classification_metrics_with_id_matching(predictions, ground_truth, field_name, ground_truth_ids, evaluation_type, is_static_group_by)
    
    # Fallback to index-based matching for backward compatibility
    min_len = min(len(predictions), len(ground_truth))
    predictions_subset = predictions[:min_len]
    ground_truth_subset = ground_truth[:min_len]
    
    # Calculate accuracy and collect error indices
    correct = 0
    error_indices = []
    
    # Check if this is a group-by operator (dynamic variants generate group names)
    is_group_by_field = (field_name and (
        field_name in ['detected_topic', 'group_name'] or 
        'group' in field_name.lower() or 
        'topic' in field_name.lower()
    ))
    
    for i, (pred, gt) in enumerate(zip(predictions_subset, ground_truth_subset)):
        pred_val = _extract_prediction_value(pred, field_name)
        
        if is_group_by_field and not is_static_group_by:
            # Dynamic group_by: use similarity search for matching
            unique_gt_values = list(set(ground_truth))
            pred_group = None
            if isinstance(pred_val, dict):
                pred_group = pred_val.get('group_name') or pred_val.get('detected_topic')
            if pred_group is None:
                pred_group = pred_val

            pred_normalized = _normalize_for_comparison(pred_group)
            gt_normalized = _normalize_for_comparison(gt)

            best_match = gt
            similarity_score = 1.0
            if pred_normalized == gt_normalized:
                is_correct = True
            else:
                best_match, similarity_score = _find_best_ground_truth_match(
                    str(pred_group),
                    unique_gt_values,
                    similarity_threshold=0.3
                )
                is_correct = best_match is not None and _normalize_for_comparison(best_match) == gt_normalized
        else:
            # Standard exact matching for other operators
            pred_normalized = _normalize_for_comparison(pred_val)
            gt_normalized = _normalize_for_comparison(gt)
            is_correct = pred_normalized == gt_normalized
        
        if is_correct:
            correct += 1
        else:
            error_indices.append(i)
    
    # Use total predictions as denominator, not min_len
    accuracy = correct / len(predictions) if len(predictions) > 0 else 0.0
    
    # For binary classification, calculate precision, recall, F1
    unique_gt_values = set(ground_truth)
    if len(unique_gt_values) == 2:
        true_positives = 0
        false_positives = 0
        false_negatives = 0
        
        positive_class = ground_truth[0]
        
        for pred, gt in zip(predictions_subset, ground_truth_subset):
            pred_val = _extract_prediction_value(pred, field_name)
            pred_is_positive = _normalize_for_comparison(pred_val) == _normalize_for_comparison(positive_class)
            gt_is_positive = _normalize_for_comparison(gt) == _normalize_for_comparison(positive_class)
            
            if pred_is_positive and gt_is_positive:
                true_positives += 1
            elif pred_is_positive and not gt_is_positive:
                false_positives += 1
            elif not pred_is_positive and gt_is_positive:
                false_negatives += 1
        
        precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) > 0 else 0.0
        recall = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) > 0 else 0.0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
        
        return {
            'accuracy': accuracy, 
            'precision': precision, 
            'recall': recall, 
            'f1': f1, 
            'error_indices': error_indices
        }
    else:
        # Multi-class: return accuracy for all metrics
        return {
            'accuracy': accuracy, 
            'precision': accuracy, 
            'recall': accuracy, 
            'f1': accuracy, 
            'error_indices': error_indices
        }


def calculate_summarization_metrics(
    predictions: List[Any], 
    ground_truth: List[Any], 
    field_name: Optional[str] = None
) -> Dict[str, float]:
    """Calculate summarization metrics using BERT score"""
    if not predictions or not ground_truth:
        return {'accuracy': 0.0, 'bert_score': 0.0, 'bert_f1': 0.0}
    
    try:
        from bert_score import score
    except ImportError:
        print("Warning: bert_score not available. Install with: pip install bert-score")
        return {'accuracy': 0.0, 'bert_score': 0.0, 'bert_f1': 0.0}
    
    min_len = min(len(predictions), len(ground_truth))
    predictions = predictions[:min_len]
    ground_truth = ground_truth[:min_len]
    
    # Extract prediction values
    pred_texts = []
    gt_texts = []
    
    for pred, gt in zip(predictions, ground_truth):
        pred_val = _extract_prediction_value(pred, field_name)
        pred_text = str(pred_val) if pred_val else ""
        gt_text = str(gt) if gt else ""
        
        if pred_text.strip() and gt_text.strip():
            pred_texts.append(pred_text)
            gt_texts.append(gt_text)
    
    if not pred_texts or not gt_texts:
        return {'accuracy': 0.0, 'bert_score': 0.0, 'bert_f1': 0.0}
    
    try:
        # Calculate BERT score (P, R, F1)
        # Use CPU device to avoid GPU memory conflicts with vLLM
        # vLLM typically uses all available GPU memory, so bert-score should use CPU
        P, R, F1 = score(pred_texts, gt_texts, lang='en', verbose=False, device='cpu')
        
        # Convert to regular Python floats and calculate averages
        bert_p = float(P.mean())
        bert_r = float(R.mean())
        bert_f1 = float(F1.mean())
        
        # Use F1 as the accuracy metric
        accuracy = bert_f1
        
        return {
            'accuracy': accuracy,
            'bert_score': bert_f1,  # Main BERT score (F1)
            'bert_f1': bert_f1,
            'bert_precision': bert_p,
            'bert_recall': bert_r
        }
    except Exception as e:
        print(f"Warning: BERT score calculation failed: {e}")
        return {'accuracy': 0.0, 'bert_score': 0.0, 'bert_f1': 0.0}


def calculate_accuracy_metrics(
    predictions: List[Any], 
    ground_truth: List[Any], 
    evaluation_type: str, 
    field_name: Optional[str] = None,
    ground_truth_ids: Optional[List[str]] = None,
    is_static_group_by: bool = False
) -> Dict[str, Any]:
    """Calculate accuracy metrics based on evaluation type"""
    if evaluation_type == "summarization":
        return calculate_summarization_metrics(predictions, ground_truth, field_name)
    else:
        return calculate_classification_metrics(predictions, ground_truth, field_name, ground_truth_ids, evaluation_type, is_static_group_by)


def evaluate_operator(operator: 'Op') -> Optional[Dict[str, Any]]:
    """Evaluate accuracy for a single operator using actual results from execution graph"""
    expected_total = None
    if hasattr(operator, 'metrics') and getattr(operator, 'metrics'):
        expected_total = getattr(operator.metrics, 'total_tuples', None)

    if _is_dynamic_group_by(operator):
        dynamic_impl = getattr(operator, 'group_by_impl', None)
        if dynamic_impl and hasattr(dynamic_impl, 'get_cluster_results'):
            aggregated_outputs = dynamic_impl.get_cluster_results()
            if expected_total and expected_total > 0:
                if not aggregated_outputs:
                    return None
            if aggregated_outputs is not None:
                operator._actual_results = aggregated_outputs
    
    actual_results = getattr(operator, '_actual_results', None)
    
    # For filter operators, we can evaluate even with empty actual_results
    # by checking ground truth. For other operators, we need actual_results.
    is_filter_op = (hasattr(operator, 'op_type') and 
                   operator.op_type.value == 'filter')
    
    if not actual_results:
        # Check if we have ground truth data - if so, we can still evaluate filter operators
        if is_filter_op:
            ground_truth_data = operator.get_ground_truth_data()
            if not ground_truth_data:
                return None
            # For filter operators with empty results, use empty list for evaluation
            # The evaluation function will handle this by checking all ground truth IDs
            actual_results = []
        else:
            # For non-filter operators, we need actual_results to evaluate
            return None
    
    # Check if this is a fused operator that needs special evaluation
    if hasattr(operator, 'op_type') and operator.op_type.value == 'fused':
        # For fused operators, check if we have the operators_to_fuse attribute
        if hasattr(operator, 'operators_to_fuse') and operator.operators_to_fuse:
            return evaluate_fused_operator(operator, actual_results, operator.operators_to_fuse)
        else:
            # Fused operator without operators_to_fuse - evaluate like a regular operator
            # if it has its own ground truth
            if hasattr(operator, 'generator') and operator.generator:
                ground_truth_data = operator.generator.get_ground_truth_data()
                if ground_truth_data:
                    # Check if this is a static group_by operator
                    is_static_gb = _is_static_group_by(operator)
                    # Calculate accuracy metrics using actual results
                    accuracy_metrics = calculate_accuracy_metrics(
                        actual_results,
                        ground_truth_data.ground_truth,
                        ground_truth_data.evaluation_type,
                        ground_truth_data.field_name,
                        ground_truth_data.ground_truth_ids,
                        is_static_group_by=is_static_gb
                    )
                    # Store in operator
                    operator.accuracy_metrics = accuracy_metrics
                    return accuracy_metrics
            return None
    
    # Evaluate TopK window operator as a single metric
    if (
        hasattr(operator, 'window_function') and 
        hasattr(operator.window_function, '__class__') and 
        'LLMTopKWindowFunction' in operator.window_function.__class__.__name__
    ):
        topk_metrics = evaluate_topk_operator(operator)
        if topk_metrics:
            operator.accuracy_metrics = topk_metrics
            return topk_metrics
    
    # Standard single-field evaluation (for non-fused, non-TopK operators)
    ground_truth_data = operator.get_ground_truth_data()
    if not ground_truth_data:
        return None
    
    # Filter ground truth on-the-fly if operator has sampled IDs
    filtered_gt = ground_truth_data.ground_truth
    filtered_gt_ids = ground_truth_data.ground_truth_ids
    
    if hasattr(operator, '_sampled_ids') and operator._sampled_ids:
        sampled_ids = operator._sampled_ids
        if ground_truth_data.ground_truth_ids:
            # Filter ground truth to only include sampled IDs
            filtered_pairs = [
                (gt_id, gt_val) 
                for gt_id, gt_val in zip(ground_truth_data.ground_truth_ids, ground_truth_data.ground_truth)
                if str(gt_id) in sampled_ids
            ]
            if filtered_pairs:
                filtered_gt_ids, filtered_gt = zip(*filtered_pairs)
                filtered_gt_ids = list(filtered_gt_ids)
                filtered_gt = list(filtered_gt)
                
                # For filter operators, normalize boolean values to "True"/"False" strings
                if is_filter_op:
                    normalized_gt = []
                    for val in filtered_gt:
                        if isinstance(val, bool):
                            normalized_gt.append("True" if val else "False")
                        elif isinstance(val, str):
                            normalized = val.lower().strip()
                            if normalized in ['true', '1', 'yes']:
                                normalized_gt.append("True")
                            elif normalized in ['false', '0', 'no']:
                                normalized_gt.append("False")
                            else:
                                normalized_gt.append(str(val))
                        else:
                            normalized_gt.append(str(val))
                    filtered_gt = normalized_gt
            else:
                filtered_gt = []
                filtered_gt_ids = []
    
    # Check if this is a static group_by operator
    is_static_gb = _is_static_group_by(operator)
    
    # Calculate accuracy metrics using filtered ground truth
    accuracy_metrics = calculate_accuracy_metrics(
        actual_results,
        filtered_gt,
        ground_truth_data.evaluation_type,
        ground_truth_data.field_name,
        filtered_gt_ids,
        is_static_group_by=is_static_gb
    )
        
    operator.accuracy_metrics = accuracy_metrics
    return accuracy_metrics


def evaluate_dynamic_groupby_operator(
    operator: 'Op',
    aggregated_outputs: Optional[List[Dict[str, Any]]] = None
) -> Optional[Dict[str, Any]]:
    """
    Evaluate dynamic group-by operators that expose aggregated cluster results.
    
    Args:
        operator: The LLMGroupBy operator instance to evaluate.
        aggregated_outputs: Optional precomputed clustered outputs. If not provided,
            the function will attempt to read them from the operator's group_by_impl.
    
    Returns:
        Accuracy metrics dictionary or None if evaluation could not be performed.
    """
    if aggregated_outputs is None:
        dynamic_impl = getattr(operator, 'group_by_impl', None)
        if dynamic_impl and hasattr(dynamic_impl, 'get_cluster_results'):
            aggregated_outputs = dynamic_impl.get_cluster_results()
        else:
            aggregated_outputs = None

    expected_total = None
    if hasattr(operator, 'metrics') and getattr(operator, 'metrics'):
        expected_total = getattr(operator.metrics, 'total_tuples', None)

    if not aggregated_outputs:
        if expected_total and expected_total > 0:
            return None
        return None
    
    operator._actual_results = aggregated_outputs
    metrics = evaluate_operator(operator)
    return metrics


def evaluate_fused_operator(
    operator: 'Op', 
    actual_results: List[Any], 
    operators_to_fuse: List['Op']
) -> Optional[Dict[str, float]]:
    """Evaluate fused operator using actual results from execution graph"""
    
    # Check if ALL operators have ground truth data
    all_ops_have_ground_truth = all(
        hasattr(op, 'generator') and op.generator and op.generator.ground_truth_data
        for op in operators_to_fuse
    )
    
    if not all_ops_have_ground_truth:
        return None
        
    if len(operators_to_fuse) < 2:
        return None
        
    # All operators have ground truth -> use end-to-end evaluation
    return _evaluate_fused_operator_with_combined_ground_truth(operator, actual_results, operators_to_fuse)

def setup_fused_operator_ground_truth(fused_op: 'Op', operators_to_fuse: List['Op']):
    """Set up ground truth data for a fused operator by combining ground truth from individual operators
    
    Args:
        fused_op: The fused operator to set up ground truth for
        operators_to_fuse: List of original operators that were fused
    """
    
    # Find the filter operator to get the IDs that pass the filter
    filter_op = next((op for op in operators_to_fuse 
                     if hasattr(op, 'op_type') and op.op_type.value == 'filter'), None)
    
    if not filter_op:
        # If no filter operator, use all ground truth (fallback)
        combined_ground_truth = []
        combined_ground_truth_ids = []
        
        for op in operators_to_fuse:
            if hasattr(op, 'generator') and op.generator and op.generator.ground_truth_data:
                gt_data = op.generator.ground_truth_data
                
                # Add ground truth values and IDs
                combined_ground_truth.extend(gt_data.ground_truth)
                if gt_data.ground_truth_ids:
                    combined_ground_truth_ids.extend(gt_data.ground_truth_ids)
    else:
        # Get the filter ground truth to determine which IDs pass the filter
        filter_gt_data = filter_op.generator.ground_truth_data
        if not filter_gt_data or not filter_gt_data.ground_truth_ids or not filter_gt_data.ground_truth:
            # Fallback to using all ground truth
            combined_ground_truth = []
            combined_ground_truth_ids = []
            
            for op in operators_to_fuse:
                if hasattr(op, 'generator') and op.generator and op.generator.ground_truth_data:
                    gt_data = op.generator.ground_truth_data
                    combined_ground_truth.extend(gt_data.ground_truth)
                    if gt_data.ground_truth_ids:
                        combined_ground_truth_ids.extend(gt_data.ground_truth_ids)
        else:
            # For filter operators, ground_truth contains True/False values, NOT IDs
            # Extract IDs that should pass the filter based on ground truth values
            passed_ids = set()
            for gt_id, gt_value in zip(filter_gt_data.ground_truth_ids, filter_gt_data.ground_truth):
                # Convert string "True"/"False" to boolean
                if isinstance(gt_value, str):
                    should_pass = gt_value.lower().strip() in ['true', '1', 'yes']
                else:
                    should_pass = bool(gt_value)
                if should_pass:
                    passed_ids.add(str(gt_id))
            
            
            # Collect ground truth from all operators, but only for passed IDs
            combined_ground_truth = []
            combined_ground_truth_ids = []
            
            # Create a mapping of ID to ground truth values for each operator
            id_to_gt_values = {}
            for op in operators_to_fuse:
                if hasattr(op, 'generator') and op.generator and op.generator.ground_truth_data:
                    gt_data = op.generator.ground_truth_data
                    
                    # For filter operators, only include IDs that passed the filter
                    # For other operators, include ALL sampled IDs (they have ground truth for all sampled IDs)
                    if op == filter_op:
                        # Filter operator: only include passed IDs
                        if gt_data.ground_truth_ids:
                            for gt_id, gt_value in zip(gt_data.ground_truth_ids, gt_data.ground_truth):
                                if str(gt_id) in passed_ids:
                                    if str(gt_id) not in id_to_gt_values:
                                        id_to_gt_values[str(gt_id)] = []
                                    id_to_gt_values[str(gt_id)].append(gt_value)
                    else:
                        # Non-filter operators: include ground truth for IDs that passed the filter
                        # These operators have full ground truth (not filtered to sampled IDs),
                        # so we can look up any ID that passed the filter
                        if gt_data.ground_truth_ids:
                            for gt_id, gt_value in zip(gt_data.ground_truth_ids, gt_data.ground_truth):
                                if str(gt_id) in passed_ids:
                                    if str(gt_id) not in id_to_gt_values:
                                        id_to_gt_values[str(gt_id)] = []
                                    id_to_gt_values[str(gt_id)].append(gt_value)
            
            # Now create combined ground truth by pairing values for each ID
            for gt_id in passed_ids:
                if str(gt_id) in id_to_gt_values:
                    combined_ground_truth.append(id_to_gt_values[str(gt_id)])
                    combined_ground_truth_ids.append(gt_id)
    
    
    if combined_ground_truth:
        # For fused operators, use the last operator's field name for evaluation
        last_op = operators_to_fuse[-1] if operators_to_fuse else None
        field_name = None
        if last_op and hasattr(last_op, 'generator') and last_op.generator and last_op.generator.ground_truth_data:
            field_name = last_op.generator.ground_truth_data.field_name
        
        fused_ground_truth = GroundTruthData(
            operator_id=fused_op.instance_name or "fused_operator",
            ground_truth=combined_ground_truth,
            evaluation_type="classification",  # Default to classification
            field_name=field_name,  # Use the last operator's field name
            ground_truth_ids=combined_ground_truth_ids if combined_ground_truth_ids else None
        )
        
        # Set the ground truth data on the fused operator's generator
        if not hasattr(fused_op, 'generator') or not fused_op.generator:
            # Create a generator if it doesn't exist
            from vectraflow.generator import Generator, GeneratorConfig
            fused_op.generator = Generator(
                fused_op.model_type,
                fused_op.op_type,
                GeneratorConfig.GEN,
                fused_op.input_schema,
                fused_op.output_schema,
                fused_op.in_context_examples,
                tuple_batch_size=fused_op.tuple_batch_size,
                prompt_batch_size=fused_op.prompt_batch_size,
                enable_metrics=fused_op.enable_metrics,
            )
        
        fused_op.generator.ground_truth_data = fused_ground_truth


def _evaluate_fused_operator_with_combined_ground_truth(
    operator: 'Op', 
    actual_results: List[Any], 
    operators_to_fuse: List['Op']
) -> Optional[Dict[str, float]]:
    """Evaluate fused operator by combining ground truth from individual operators"""
    if not operators_to_fuse or len(operators_to_fuse) < 2:
        return None
    
    # Use actual prediction count as denominator
    total_predictions = len(actual_results)
    correct_predictions = 0
    
    for fused_output in actual_results:
        # Get the ID for this output
        pred_id = None
        if isinstance(fused_output, dict):
            pred_id = fused_output.get('id') or fused_output.get('__id__')
        
        if pred_id is None:
            continue
        
        # Check if this data point is correct by evaluating each operator
        data_point_all_correct = True
        
        for fused_operator in operators_to_fuse:
            if not hasattr(fused_operator, 'generator') or not fused_operator.generator or not fused_operator.generator.ground_truth_data:
                data_point_all_correct = False
                continue
            
            gt_data = fused_operator.generator.ground_truth_data
            field_name = gt_data.field_name
            
            # Direct lookup in full baseline ground truth (no filtering needed)
            if not gt_data.ground_truth_ids or not gt_data.ground_truth:
                data_point_all_correct = False
                continue
            
            # Build ID→value lookup from full ground truth
            id_to_value = {
                str(gt_id): gt_val 
                for gt_id, gt_val in zip(gt_data.ground_truth_ids, gt_data.ground_truth)
            }
            
            # Look up this prediction's ID
            gt_value = id_to_value.get(str(pred_id))
            
            if gt_value is None:
                data_point_all_correct = False
                continue
            
            # For filter operators (field_name=None), check if filter decision was correct
            if not field_name:
                if isinstance(gt_value, str):
                    should_pass = gt_value.lower().strip() in ['true', '1', 'yes']
                else:
                    should_pass = bool(gt_value)
                
                if not should_pass:
                    data_point_all_correct = False
            else:
                # For non-filter operators, check field value matches
                if not isinstance(fused_output, dict) or field_name not in fused_output:
                    data_point_all_correct = False
                else:
                    pred_value = fused_output[field_name]
                    if _normalize_for_comparison(pred_value) != _normalize_for_comparison(gt_value):
                        data_point_all_correct = False
        
        if data_point_all_correct:
            correct_predictions += 1
    
    # Calculate accuracy
    accuracy = correct_predictions / total_predictions if total_predictions > 0 else 0.0
    
    metrics = {
        'accuracy': accuracy,
        'precision': accuracy,
        'recall': accuracy,
        'f1': accuracy
    }
    
    operator.accuracy_metrics = metrics
    return metrics


def calculate_end_to_end_accuracy(operator_results: Dict[str, Dict]) -> Optional[float]:

    if not operator_results:
        return None
    
    # Calculate E2E accuracy as the product of individual operator accuracies
    e2e_accuracy = 1.0
    operators_with_accuracy = 0
    
    for op_id, op_data in operator_results.items():
        metrics = op_data.get('metrics')
        if metrics and 'accuracy' in metrics and metrics['accuracy'] is not None:
            e2e_accuracy *= metrics['accuracy']
            operators_with_accuracy += 1
    
    # Return None if no operators have accuracy metrics
    if operators_with_accuracy == 0:
        return None
    
    return e2e_accuracy


def evaluate_op_per_id(operator: 'Op', prediction: dict, data_id: str) -> bool:
    """Evaluate if a single row is correct for a given operator"""
    
    # Handle TopK operators (WindowedOpV2 with LLMTopKWindowFunction)
    if (hasattr(operator, 'window_function') and 
        hasattr(operator.window_function, '__class__') and 
        'LLMTopKWindowFunction' in operator.window_function.__class__.__name__):
        return evaluate_topk_per_id(operator, prediction, data_id)
    
    ground_truth_data = operator.get_ground_truth_data()
    if not ground_truth_data:
        return False
    
    # Handle fused operators
    if (hasattr(operator, 'op_type') and operator.op_type.value == 'fused' and
        hasattr(operator, 'operators_to_fuse') and operator.operators_to_fuse):
        return evaluate_fused_op_per_id(operator, prediction, data_id)
    
    # Regular operator evaluation
    return _evaluate_individual_op_per_id(operator, prediction, data_id, ground_truth_data)


def _get_topk_selections_for_window(window_results: List[dict], gt_scores: dict, k: int = 5) -> Tuple[List[str], List[str]]:
    """
    Get actual and ground truth top-k selections for a window.
    Only considers items with both ID and llm_score.
    """
    # Filter to items with ID and llm_score
    valid_results = [
        r for r in window_results
        if isinstance(r, dict) and (r.get('id') or r.get('__id__')) and r.get('llm_score') is not None
    ]
    if not valid_results:
        return [], []
    
    # Actual top-k: sort by llm_score
    actual_topk_ids = [
        str(r.get('id') or r.get('__id__'))
        for r in sorted(valid_results, key=lambda x: x['llm_score'], reverse=True)[:k]
    ]
    
    # Ground truth top-k: sort by gt_score (only items with GT scores)
    valid_with_gt = [r for r in valid_results if str(r.get('id') or r.get('__id__')) in gt_scores]
    gt_topk_ids = [
        str(r.get('id') or r.get('__id__'))
        for r in sorted(valid_with_gt, key=lambda x: gt_scores[str(x.get('id') or x.get('__id__'))], reverse=True)[:k]
    ]
    
    return actual_topk_ids, gt_topk_ids


def evaluate_topk_per_id(operator: 'Op', prediction: dict, data_id: str) -> bool:
    """
    Evaluate if a tuple ID is correctly selected as top-k by the TopK operator.
    
    Args:
        operator: TopK operator (WindowedOpV2 with LLMTopKWindowFunction)
        prediction: The prediction output for this ID
        data_id: The tuple ID to evaluate
        
    Returns:
        True if the ID is correctly selected as top-k, False otherwise
    """
    # Use the existing TopK accuracy calculation logic
    topk_accuracy = evaluate_topk_operator(operator)
    if not topk_accuracy:
        return False
    
    # Get intermediate results from the operator
    actual_results = getattr(operator, '_actual_results', [])
    if not actual_results:
        return False
    
    # Get ground truth data
    ground_truth_data = operator.window_function.get_ground_truth_data()
    if not ground_truth_data:
        return False
    
    # Create a lookup for ground truth scores by ID
    gt_scores = {}
    if ground_truth_data.ground_truth_ids and ground_truth_data.ground_truth:
        for gt_id, gt_score in zip(ground_truth_data.ground_truth_ids, ground_truth_data.ground_truth):
            gt_scores[str(gt_id)] = gt_score
    
    # Find results for this data_id with ID and llm_score
    data_id_results = [
        r for r in actual_results 
        if isinstance(r, dict) and 
           str(r.get('id') or r.get('__id__')) == data_id and
           r.get('llm_score') is not None
    ]
    if not data_id_results or str(data_id) not in gt_scores:
        return False
    
    # Check if data_id is in top-k for any window containing it
    for result in data_id_results:
        window_results = [
            r for r in actual_results 
            if isinstance(r, dict) and
               r.get('__group_id__') == result.get('__group_id__', 'default') and
               r.get('__window_id__') == result.get('__window_id__', 'window_1') and
               (r.get('id') or r.get('__id__')) and
               r.get('llm_score') is not None
        ]
        
        actual_topk_ids, gt_topk_ids = _get_topk_selections_for_window(window_results, gt_scores)
        if str(data_id) in actual_topk_ids and str(data_id) in gt_topk_ids:
            return True
    
    return False


def evaluate_fused_op_per_id(fused_op: 'Op', prediction: dict, data_id: str) -> bool:
    operators_to_fuse = fused_op.operators_to_fuse
    
    # Check each fused field
    for fused_operator in operators_to_fuse:
        if not hasattr(fused_operator, 'generator') or not fused_operator.generator or not fused_operator.generator.ground_truth_data:
            return False
        
        gt_data = fused_operator.generator.ground_truth_data
        field_name = gt_data.field_name
        
        # Check if ID exists in ground truth
        if not gt_data.ground_truth_ids:
            return False
        
        if str(data_id) not in [str(gt_id) for gt_id in gt_data.ground_truth_ids]:
            return False
        
        # For filter operators (field_name=None), just check ID existence
        if not field_name:
            continue
        
        # For non-filter operators, check field value
        if not isinstance(prediction, dict) or field_name not in prediction:
            return False
        
        # Get ground truth value for this ID
        if len(gt_data.ground_truth_ids) != len(gt_data.ground_truth):
            return False
        
        gt_value = next(
            (gt_val for gt_id, gt_val in zip(gt_data.ground_truth_ids, gt_data.ground_truth)
             if str(gt_id) == data_id),
            None
        )
        
        if gt_value is None:
            return False
        
        # Compare predicted vs ground truth
        pred_value = prediction[field_name]
        if _normalize_for_comparison(pred_value) != _normalize_for_comparison(gt_value):
            return False
    
    return True


def _evaluate_individual_op_per_id(operator: 'Op', prediction: dict, data_id: str, ground_truth_data) -> bool:
    """Evaluate a single row for a regular operator"""
    # Check if ID exists in ground truth
    if not ground_truth_data.ground_truth_ids:
        return False
    
    if str(data_id) not in [str(gt_id) for gt_id in ground_truth_data.ground_truth_ids]:
        return False
    
    # For filter operators (field_name=None), just check ID existence
    if not ground_truth_data.field_name:
        return True
    
    # For non-filter operators, check field value
    if len(ground_truth_data.ground_truth_ids) != len(ground_truth_data.ground_truth):
        return False
    
    gt_value = next(
        (gt_val for gt_id, gt_val in zip(ground_truth_data.ground_truth_ids, ground_truth_data.ground_truth)
         if str(gt_id) == data_id),
        None
    )
    
    if gt_value is None:
        return False
    
    # Compare predicted vs ground truth
    pred_value = _extract_prediction_value(prediction, ground_truth_data.field_name)
    return _normalize_for_comparison(pred_value) == _normalize_for_comparison(gt_value)



def evaluate_all_operators(processing_ops: List) -> None:
    """Evaluate all processing operators (including fused operators) and store results"""
    for op in processing_ops:
        if not hasattr(op, 'accuracy_metrics') or not op.accuracy_metrics:
            result = evaluate_operator(op)


def collect_operator_data(processing_ops: List, op_ids: Dict) -> Tuple[Dict, int, int]:
    """Collect accuracy data from processing operators"""
    total_operators = 0
    operators_with_metrics = 0
    operator_results = {}
   
    for op in processing_ops:
        op_id = op_ids[op]
        
        total_operators += 1
        
        # Include operators that have metrics OR ground truth data
        metrics = op.get_accuracy_metrics()
        has_ground_truth = (hasattr(op, 'generator') and op.generator and 
                           op.generator.ground_truth_data)
        
        # Also check for WindowedOpV2 operators with ground truth data
        if not has_ground_truth and hasattr(op, '__class__') and 'WindowedOp' in op.__class__.__name__:
            if hasattr(op, 'window_function') and hasattr(op.window_function, 'get_ground_truth_data'):
                ground_truth_data = op.window_function.get_ground_truth_data()
                has_ground_truth = ground_truth_data is not None
        
        if metrics or has_ground_truth:
            if metrics is None and (
                hasattr(op, 'window_function') and
                hasattr(op.window_function, '__class__') and
                'LLMTopKWindowFunction' in op.window_function.__class__.__name__
            ):
                topk_metrics = evaluate_topk_operator(op)
                if topk_metrics:
                    metrics = topk_metrics
            if metrics:
                operators_with_metrics += 1
             
            # Use actual results stored by the operator
            actual_results = getattr(op, '_actual_results', [])
            operator_results[op_id] = {
                'op': op,
                'metrics': metrics,
                'collected_data': (None, actual_results)
            }
    
    return operator_results, total_operators, operators_with_metrics


def _rebuild_topk_ground_truth_for_sample(operator: 'Op', original_gt_data: 'GroundTruthData') -> Optional['GroundTruthData']:
    """Rebuild TopK ground truth for sampled data, preserving window structure.

    If the original GT already carries semantic_window_ids (stored during GT generation),
    those are reused directly so that the evaluation always uses the SAME window boundaries
    as when the GT was created.  This guarantees T=1 accuracy equals 1.0 by construction.
    When no stored window ids exist the old heuristic (reconstruct from input order) is used.
    """
    sampled_ids = operator._sampled_ids
    sampled_input_data = operator._sampled_input_data

    # Build ID->score and ID->window_id mappings from original ground truth
    id_to_score = {
        str(gt_id): gt_val
        for gt_id, gt_val in zip(original_gt_data.ground_truth_ids, original_gt_data.ground_truth)
    }
    orig_semantic = getattr(original_gt_data, 'semantic_window_ids', None)
    id_to_window: dict = {}
    if orig_semantic and len(orig_semantic) == len(original_gt_data.ground_truth_ids):
        id_to_window = {
            str(gt_id): w_id
            for gt_id, w_id in zip(original_gt_data.ground_truth_ids, orig_semantic)
        }

    filtered_ids = []
    filtered_scores = []
    filtered_semantic_ids = []

    if id_to_window:
        # --- Fast path: use stored GT window assignments ---
        # Iterate in sampled_input_data order so that article ordering matches
        # the actual execution order (important for window boundary faithfulness).
        for row in sampled_input_data:
            row_id = row.get('id') or row.get('__id__')
            if row_id is None:
                continue
            row_id_str = str(row_id)
            if row_id_str not in sampled_ids or row_id_str not in id_to_score:
                continue
            w_id = id_to_window.get(row_id_str)
            if w_id is None:
                # Article passed the filter but has no stored window (e.g., GT was
                # generated before window tracking was added). Fall through to heuristic.
                id_to_window = {}
                filtered_ids.clear()
                filtered_scores.clear()
                filtered_semantic_ids.clear()
                break
            filtered_ids.append(row_id_str)
            filtered_scores.append(id_to_score[row_id_str])
            filtered_semantic_ids.append(w_id)

    if not id_to_window:
        # --- Fallback: reconstruct window IDs from input order ---
        window_assigner = getattr(operator, 'window_assigner', None)
        group_field = getattr(window_assigner, 'group_id', None) if window_assigner else None
        window_size = getattr(window_assigner, 'window_size', None) if window_assigner else None
        slide_size = getattr(window_assigner, 'slide_size', window_size) if window_assigner else None
        group_counts: dict = {}

        for row in sampled_input_data:
            row_id = row.get('id') or row.get('__id__')
            if row_id is None:
                continue
            row_id_str = str(row_id)
            if row_id_str not in sampled_ids or row_id_str not in id_to_score:
                continue

            filtered_ids.append(row_id_str)
            filtered_scores.append(id_to_score[row_id_str])

            group_value = str(row.get(group_field, "default")) if group_field else "default"
            group_index = group_counts.get(group_value, 0)
            window_idx = (group_index // slide_size) if (window_size and slide_size) else 0
            filtered_semantic_ids.append(f"{group_value}__window_{window_idx}")
            group_counts[group_value] = group_index + 1

    if not filtered_ids:
        return None

    return GroundTruthData(
        operator_id=original_gt_data.operator_id,
        ground_truth=filtered_scores,
        evaluation_type=original_gt_data.evaluation_type,
        field_name=original_gt_data.field_name,
        ground_truth_ids=filtered_ids,
        semantic_window_ids=filtered_semantic_ids if filtered_semantic_ids else None
    )


def evaluate_topk_operator(operator: 'Op') -> Optional[Dict[str, Any]]:
    """
    Evaluate a TopK operator by comparing its top-k selections with ground truth.
    Window-ID agnostic: compare actual selected IDs against the union of GT top-k IDs across windows.
    """
    # Get intermediate results from the operator
    actual_results = getattr(operator, '_actual_results', [])
    if not actual_results:
        return None
    
    # Get ground truth data (prefer window_function GT for WindowedOpV2)
    ground_truth_data = None
    if hasattr(operator, 'window_function') and hasattr(operator.window_function, 'get_ground_truth_data'):
        ground_truth_data = operator.window_function.get_ground_truth_data()
    else:
        ground_truth_data = operator.get_ground_truth_data()
    
    if not ground_truth_data:
        return None
    
    if not (ground_truth_data.ground_truth_ids and ground_truth_data.ground_truth):
        return None
    
    # If operator has sampled data, rebuild ground truth for sampled window structure
    if hasattr(operator, '_sampled_ids') and operator._sampled_ids and hasattr(operator, '_sampled_input_data'):
        ground_truth_data = _rebuild_topk_ground_truth_for_sample(operator, ground_truth_data)
        if not ground_truth_data or not ground_truth_data.ground_truth_ids:
            return None
    
    # Determine k (lazy import avoids evaluation ↔ optimizer circular import)
    from vectraflow.optimizer.eval_utils import topk_k_of
    k = topk_k_of(operator) or 5
    
    operator_id = None
    if hasattr(operator, 'get_instance_name'):
        try:
            operator_id = operator.get_instance_name()
        except Exception:
            operator_id = getattr(operator, 'instance_name', 'unknown_topk_operator')
    if not operator_id:
        operator_id = getattr(operator, 'instance_name', 'unknown_topk_operator')

    # Build GT per-window grouping if semantic_window_ids available; otherwise treat as single window
    gt_top_ids_per_window: Dict[str, List[str]] = defaultdict(list)
    total_slots = 0
    
    if getattr(ground_truth_data, 'semantic_window_ids', None) and \
       len(ground_truth_data.semantic_window_ids) == len(ground_truth_data.ground_truth_ids):
        # Group by provided semantic_window_ids
        unique_window_ids = set(ground_truth_data.semantic_window_ids)
        
        for window_id in unique_window_ids:
            window_indices = [
                idx for idx, w_id in enumerate(ground_truth_data.semantic_window_ids)
                if w_id == window_id
            ]
            window_scores = []
            for idx in window_indices:
                tuple_id = ground_truth_data.ground_truth_ids[idx]
                try:
                    score = float(ground_truth_data.ground_truth[idx])
                except (TypeError, ValueError):
                    continue
                window_scores.append((str(tuple_id), score))
            if not window_scores:
                continue
            window_scores.sort(key=lambda x: x[1], reverse=True)
            top_window_ids = [tuple_id for tuple_id, _ in window_scores[:k]]
            gt_top_ids_per_window[str(window_id)] = top_window_ids
            total_slots += min(k, len(window_scores))
    else:
        # No semantic window ids – compute global top-k as a single window
        gt_pairs = []
        for gt_id, gt_score in zip(ground_truth_data.ground_truth_ids, ground_truth_data.ground_truth):
            try:
                gt_pairs.append((str(gt_id), float(gt_score)))
            except (TypeError, ValueError):
                continue
        if not gt_pairs:
            return None
        gt_pairs.sort(key=lambda x: x[1], reverse=True)
        top_ids_global = [tuple_id for tuple_id, _ in gt_pairs[:k]]
        gt_top_ids_per_window['__global__'] = top_ids_global
        total_slots += min(k, len(gt_pairs))
    
    if total_slots == 0:
        return None
    
    # Collect actual selected IDs: union of top-k per actual window (or globally if no window ids)
    actual_selected: Set[str] = set()
    reverse = getattr(operator.window_function, 'reverse', True) if hasattr(operator, 'window_function') else True
    actual_by_window: Dict[str, List[Tuple[str, float]]] = defaultdict(list)
    window_sorted_cache: Dict[str, List[Tuple[str, float]]] = {}
    
    has_window_ids = any(isinstance(r, dict) and r.get('__window_id__') is not None for r in actual_results)
    
    for result in actual_results:
        if not isinstance(result, dict):
            continue
        tuple_id = result.get('id') or result.get('__id__')
        llm_score = result.get('llm_score')
        if tuple_id is None or llm_score is None:
            continue
        window_key = result.get('__window_id__') if has_window_ids else '__global__'
        actual_by_window[str(window_key)].append((str(tuple_id), float(llm_score)))
    
    for window_id, tuples in actual_by_window.items():
        tuples_sorted = sorted(tuples, key=lambda x: x[1], reverse=reverse)
        window_sorted_cache[window_id] = tuples_sorted
        top_ids = [tuple_id for tuple_id, _ in tuples_sorted[:k]]
        actual_selected.update(top_ids)
    
    # Window-ID agnostic correctness: compare union sets
    gt_selected_union: Set[str] = set()
    for gt_ids in gt_top_ids_per_window.values():
        gt_selected_union.update(gt_ids)
    
    correct = len(actual_selected & gt_selected_union)
    accuracy = correct / total_slots if total_slots > 0 else 0.0
    
    metrics = {
        'accuracy': accuracy,
        'precision': accuracy,
        'recall': accuracy,
        'f1': accuracy,
        'total_correct_selections': correct,
        'total_possible_selections': total_slots
    }

    return metrics