"""Local Isolation Forest score sensitivity explanations using the saved detector only."""
import numpy as np
import pandas as pd

from backend.data_handler import FEATURE_COLUMNS
from backend.model_handler import load_anomaly_detector

_MAX_BOUNDARIES_PER_FEATURE = 3


def explain_isolation_forest(scaled_flow, raw_flow, expected_score, expected_threshold,
                             expected_flag):
    """Rank local feature sensitivities by crossing nearby learned tree splits.

    This is a model-sensitivity analysis, not an additive attribution or a causal
    explanation. Every counterfactual changes one scaled feature only and is
    scored by the same saved Isolation Forest and cutoff as the original flow.
    """
    if not isinstance(scaled_flow, pd.DataFrame) or scaled_flow.shape != (1, len(FEATURE_COLUMNS)):
        raise ValueError('Isolation Forest explanation expects one scaled feature row.')
    if list(scaled_flow.columns) != list(FEATURE_COLUMNS):
        raise ValueError('Isolation Forest explanation feature order does not match the trained inputs.')
    if raw_flow is not None and (not isinstance(raw_flow, pd.DataFrame)
                                 or raw_flow.shape != scaled_flow.shape
                                 or list(raw_flow.columns) != list(FEATURE_COLUMNS)):
        raise ValueError('Raw and scaled flow features must have the same shape and order.')

    detector, threshold = load_anomaly_detector()
    threshold = float(threshold)
    if not np.isclose(threshold, float(expected_threshold), rtol=0.0, atol=1e-12):
        return {'available': False, 'score_matches_detection': False,
                'reason': 'The saved Isolation Forest cutoff changed during analysis.'}

    baseline = float(detector.decision_function(scaled_flow[FEATURE_COLUMNS])[0])
    baseline_flag = bool(baseline < threshold)
    if (not np.isclose(baseline, float(expected_score), rtol=1e-7, atol=1e-9)
            or baseline_flag != bool(expected_flag)):
        return {'available': False, 'score_matches_detection': False,
                'reason': 'The explanation score did not match the flow detection result.'}

    estimators = getattr(detector, 'estimators_', None)
    feature_subsets = getattr(detector, 'estimators_features_', None)
    if not estimators or feature_subsets is None or len(estimators) != len(feature_subsets):
        return {'available': False, 'score_matches_detection': True,
                'reason': 'This saved Isolation Forest does not expose the tree paths needed for local sensitivity.'}

    row = scaled_flow[FEATURE_COLUMNS].astype(float)
    path_thresholds = [[] for _ in FEATURE_COLUMNS]
    for estimator, selected_features in zip(estimators, feature_subsets):
        selected = np.asarray(selected_features, dtype=int)
        path_nodes = estimator.decision_path(row.iloc[:, selected].to_numpy(dtype=float)).indices
        tree = estimator.tree_
        for node in path_nodes:
            local_feature = int(tree.feature[node])
            if local_feature < 0:
                continue
            feature_index = int(selected[local_feature])
            split = float(tree.threshold[node])
            if np.isfinite(split):
                path_thresholds[feature_index].append(split)

    counterfactuals = []
    counterfactual_features = []
    for feature_index, splits in enumerate(path_thresholds):
        if not splits:
            continue
        current_value = float(row.iloc[0, feature_index])
        unique_splits = sorted(set(splits), key=lambda value: abs(value - current_value))
        for split in unique_splits[:_MAX_BOUNDARIES_PER_FEATURE]:
            for candidate in (np.nextafter(split, -np.inf), np.nextafter(split, np.inf)):
                if not np.isfinite(candidate) or candidate == current_value:
                    continue
                changed = row.copy()
                changed.iloc[0, feature_index] = candidate
                counterfactuals.append(changed)
                counterfactual_features.append(feature_index)

    if not counterfactuals:
        return {'available': False, 'score_matches_detection': True,
                'reason': 'No usable learned split boundaries were found for this flow.'}

    perturbed = pd.concat(counterfactuals, ignore_index=True)[FEATURE_COLUMNS]
    perturbed_scores = np.asarray(detector.decision_function(perturbed), dtype=float)
    grouped = {}
    for feature_index, score in zip(counterfactual_features, perturbed_scores):
        grouped.setdefault(feature_index, []).append(float(score - baseline))

    contributions = []
    for feature_index, deltas in grouped.items():
        delta_array = np.asarray(deltas, dtype=float)
        feature = FEATURE_COLUMNS[feature_index]
        raw_value = (float(raw_flow.iloc[0][feature]) if raw_flow is not None
                     else float(row.iloc[0][feature]))
        contributions.append({
            'feature': feature,
            'raw_value': raw_value,
            'mean_absolute_score_change': float(np.mean(np.abs(delta_array))),
            'mean_score_delta': float(np.mean(delta_array)),
            'min_score_delta': float(np.min(delta_array)),
            'max_score_delta': float(np.max(delta_array)),
            'anomaly_flip_rate': float(np.mean((baseline + delta_array < threshold) != baseline_flag)),
            'perturbations_tested': int(len(deltas)),
            'path_split_count': int(len(path_thresholds[feature_index])),
        })
    contributions.sort(key=lambda item: item['mean_absolute_score_change'], reverse=True)
    return {
        'available': True,
        'model': 'Isolation Forest',
        'method': ('For each feature used on this flow’s tree paths, change only that feature '
                   'to either side of up to three nearest learned split boundaries and rescore.'),
        'score_direction': 'Lower decision_function scores indicate more anomalous behavior.',
        'baseline_score': baseline,
        'threshold': threshold,
        'anomaly_flag': baseline_flag,
        'score_matches_detection': True,
        'features': contributions,
    }
