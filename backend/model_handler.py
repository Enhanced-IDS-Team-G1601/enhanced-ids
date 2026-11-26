import os
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import (accuracy_score, classification_report,
                             precision_recall_fscore_support, confusion_matrix,
                             recall_score)
from sklearn.model_selection import train_test_split
from backend.data_handler import (get_data_splits, FEATURE_COLUMNS, DATA_DIR, normalize_attack_name,
                                  load_scaler_and_encoder)

MODEL_FILE = os.path.join(DATA_DIR, 'model.joblib')
IFOREST_FILE = os.path.join(DATA_DIR, 'isolation_forest.joblib')
METRICS_FILE = os.path.join(DATA_DIR, 'metrics.joblib')
THRESHOLD_FILE = os.path.join(DATA_DIR, 'iforest_threshold.joblib')
HELD_OUT_ATTACKS = [normalize_attack_name(name) for name in os.environ.get('IDS_HELD_OUT_ATTACKS', 'Infiltration').split(',') if name.strip()]


def _robustness_report(model, sample):
    """Measure RF prediction stability under controlled feature changes."""
    if sample.empty:
        return {'protocol': 'single-feature +/-10%', 'overall_flip_rate': None, 'by_feature': []}
    sample = sample[FEATURE_COLUMNS].astype(float)
    baseline = model.predict(sample)
    reports = []
    flips = []
    for feature in FEATURE_COLUMNS:
        changed = sample.copy()
        changed[feature] = changed[feature] * 1.1
        changed_pred = model.predict(changed[FEATURE_COLUMNS])
        flip_rate = float(np.mean(changed_pred != baseline))
        flips.append(flip_rate)
        reports.append({'feature': feature, 'increase_10pct_flip_rate': flip_rate})
    return {'protocol': 'increase each selected feature by 10%, one at a time',
            'overall_flip_rate': float(np.mean(flips)), 'by_feature': reports}


def _class_counts(encoded_labels, label_encoder):
    counts = np.bincount(np.asarray(encoded_labels, dtype=int), minlength=len(label_encoder.classes_))
    return {str(label): int(counts[index]) for index, label in enumerate(label_encoder.classes_)}


def _classifier_experiment_metrics(estimator, X_test, y_test, label_encoder, train_counts):
    """Summarize a candidate on the same untouched, known-label evaluation rows."""
    classes = np.arange(len(label_encoder.classes_))
    predictions = estimator.predict(X_test[FEATURE_COLUMNS])
    precision, recall, f1, support = precision_recall_fscore_support(
        y_test, predictions, labels=classes, zero_division=0
    )
    weighted_f1 = precision_recall_fscore_support(
        y_test, predictions, average='weighted', zero_division=0
    )[2]
    return {
        'status': 'completed',
        'evaluation_rows': int(len(y_test)),
        'evaluation_rows_resampled': False,
        'accuracy': float(accuracy_score(y_test, predictions)),
        'macro_precision': float(np.mean(precision)),
        'macro_recall': float(np.mean(recall)),
        'macro_f1': float(np.mean(f1)),
        'weighted_f1': float(weighted_f1),
        'per_class': {
            str(label): {
                'training_support': int(train_counts[str(label)]),
                'evaluation_support': int(support[index]),
                'precision': float(precision[index]),
                'recall': float(recall[index]),
                'f1': float(f1[index]),
            }
            for index, label in enumerate(label_encoder.classes_)
        },
        'confusion_matrix': confusion_matrix(y_test, predictions, labels=classes).tolist(),
    }


def _run_imbalance_experiments(baseline_model, X_train, y_train, X_test, y_test,
                               label_encoder):
    """Compare optional RF balancing strategies without changing the production model."""
    y_train = np.asarray(y_train, dtype=int)
    y_test = np.asarray(y_test, dtype=int)
    train_counts = _class_counts(y_train, label_encoder)
    result = {
        'enabled': True,
        'baseline': 'current production Random Forest (class_weight=balanced_subsample)',
        'fit_scope': 'Training partition only; resampling is inside an imbalanced-learn Pipeline.',
        'evaluation_scope': 'Same untouched known-label test partition for all variants.',
        'training_class_counts': train_counts,
        'evaluation_class_counts': _class_counts(y_test, label_encoder),
        'experiments': {},
    }
    result['experiments']['original_random_forest'] = _classifier_experiment_metrics(
        baseline_model, X_test, y_test, label_encoder, train_counts
    )

    balanced = RandomForestClassifier(
        n_estimators=200, max_depth=None, class_weight='balanced',
        random_state=42, n_jobs=-1,
    )
    balanced.fit(X_train[FEATURE_COLUMNS], y_train)
    result['experiments']['balanced_class_weights'] = _classifier_experiment_metrics(
        balanced, X_test, y_test, label_encoder, train_counts
    )

    try:
        from imblearn.over_sampling import RandomOverSampler, SMOTE
        from imblearn.pipeline import Pipeline as ImbalancedPipeline
    except ImportError as exc:
        message = (
            'SMOTE and RandomOverSampler require imbalanced-learn; install the '
            'project requirements before enabling these experiments.'
        )
        for name in ('smote', 'random_over_sampler'):
            result['experiments'][name] = {'status': 'unavailable', 'reason': message}
        result['dependency_error'] = str(exc)
        return result

    minimum_class_size = min(train_counts.values()) if train_counts else 0
    samplers = {
        'smote': (SMOTE(random_state=42, k_neighbors=min(5, minimum_class_size - 1))
                  if minimum_class_size >= 2 else None),
        'random_over_sampler': RandomOverSampler(random_state=42),
    }
    for name, sampler in samplers.items():
        if sampler is None:
            result['experiments'][name] = {
                'status': 'unavailable',
                'reason': 'SMOTE requires at least two training rows per class; '
                          'the current split contains a singleton class.',
            }
            continue
        pipeline = ImbalancedPipeline([
            ('sampler', sampler),
            ('classifier', RandomForestClassifier(
                n_estimators=200, max_depth=None, class_weight=None,
                random_state=42, n_jobs=-1,
            )),
        ])
        pipeline.fit(X_train[FEATURE_COLUMNS], y_train)
        result['experiments'][name] = _classifier_experiment_metrics(
            pipeline, X_test, y_test, label_encoder, train_counts
        )
        result['experiments'][name]['resampling_method'] = name
        resampled_counts = dict(train_counts)
        additions = pipeline.named_steps['sampler'].sampling_strategy_
        for encoded_class, added_rows in additions.items():
            class_name = str(label_encoder.inverse_transform([int(encoded_class)])[0])
            resampled_counts[class_name] += int(added_rows)
        result['experiments'][name]['training_class_counts_after_resampling'] = resampled_counts
    return result


def _binary_detection_metrics(y_true_attack, y_pred_attack):
    y_true = np.asarray(y_true_attack, dtype=int)
    y_pred = np.asarray(y_pred_attack, dtype=int)
    labels = np.array([0, 1], dtype=int)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=labels).ravel()
    return {
        'evaluation_rows': int(len(y_true)),
        'accuracy': float(accuracy_score(y_true, y_pred)),
        'precision': float(precision[1]),
        'recall': float(recall[1]),
        'macro_f1': float(np.mean(f1)),
        'weighted_f1': float(precision_recall_fscore_support(
            y_true, y_pred, labels=labels, average='weighted', zero_division=0
        )[2]),
        'confusion_matrix_labels': ['BENIGN', 'ATTACK'],
        'confusion_matrix': [[int(tn), int(fp)], [int(fn), int(tp)]],
        'per_class': {
            name: {
                'precision': float(precision[index]),
                'recall': float(recall[index]),
                'f1': float(f1[index]),
                'support': int(support[index]),
            }
            for index, name in enumerate(('BENIGN', 'ATTACK'))
        },
        'false_positive_rate': float(fp / (fp + tn)) if fp + tn else None,
        'false_negative_rate': float(fn / (fn + tp)) if fn + tp else None,
        'true_positive': int(tp), 'false_positive': int(fp),
        'true_negative': int(tn), 'false_negative': int(fn),
    }


def _known_multiclass_metrics(y_true, y_pred, label_encoder):
    labels = np.arange(len(label_encoder.classes_))
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    return {
        'evaluation_scope': 'Known attack labels and BENIGN rows only; held-out families are reported separately.',
        'evaluation_rows': int(len(y_true)),
        'accuracy': float(accuracy_score(y_true, y_pred)),
        'macro_precision': float(np.mean(precision)),
        'macro_recall': float(np.mean(recall)),
        'macro_f1': float(np.mean(f1)),
        'weighted_f1': float(precision_recall_fscore_support(
            y_true, y_pred, labels=labels, average='weighted', zero_division=0
        )[2]),
        'confusion_matrix_labels': [str(value) for value in label_encoder.classes_],
        'confusion_matrix': confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        'per_class': {
            str(name): {
                'precision': float(precision[index]),
                'recall': float(recall[index]),
                'f1': float(f1[index]),
                'support': int(support[index]),
            }
            for index, name in enumerate(label_encoder.classes_)
        },
    }


def _resolve_threshold_override(explicit_threshold=None):
    """Return an explicitly configured threshold, or None when unset."""
    raw = explicit_threshold
    if raw is None:
        raw = os.environ.get('IDS_IF_DECISION_THRESHOLD', '').strip()
    if raw is None or raw == '':
        return None
    try:
        value = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError('IDS_IF_DECISION_THRESHOLD must be a finite number.') from exc
    if not np.isfinite(value):
        raise ValueError('IDS_IF_DECISION_THRESHOLD must be a finite number.')
    return value


def evaluate_detector_configurations(num_samples=100000, iforest_threshold=None,
                                     include_row_predictions=False):
    """Evaluate A-F on one untouched test split; fit all experimental models in memory only."""
    (X_train_scaled, X_test_scaled, y_train, y_test, label_encoder,
     X_train_raw, X_test_raw, y_test_raw, _) = get_data_splits(
        num_samples=num_samples, held_out_attacks=HELD_OUT_ATTACKS
    )
    X_train = X_train_raw[FEATURE_COLUMNS]
    X_test = X_test_raw[FEATURE_COLUMNS]
    y_train = np.asarray(y_train, dtype=int)
    y_test = np.asarray(y_test, dtype=int)
    y_test_raw = np.asarray(y_test_raw, dtype=str)
    benign_code = int(label_encoder.transform(['BENIGN'])[0])
    known_mask = y_test >= 0
    y_true_attack = (y_test_raw != 'BENIGN').astype(int)
    held_families = {normalize_attack_name(name).casefold() for name in HELD_OUT_ATTACKS}
    unfamiliar_mask = np.asarray([
        normalize_attack_name(name).casefold() in held_families for name in y_test_raw
    ], dtype=bool)

    # The multiclass RF matches the production model configuration but is kept
    # in memory so the production artifact is never replaced by this evaluation.
    multiclass_rf = RandomForestClassifier(
        n_estimators=200, max_depth=None, class_weight='balanced_subsample',
        random_state=42, n_jobs=-1,
    )
    multiclass_rf.fit(X_train, y_train)
    rf_prediction = multiclass_rf.predict(X_test)
    rf_attack = rf_prediction != benign_code

    # Binary RF is experimental only. It uses exactly the same training rows.
    binary_train = (y_train != benign_code).astype(int)
    binary_rf = RandomForestClassifier(
        n_estimators=200, max_depth=None, class_weight='balanced_subsample',
        random_state=43, n_jobs=-1,
    )
    binary_rf.fit(X_train, binary_train)
    binary_prediction = binary_rf.predict(X_test).astype(bool)

    normal_rows = X_train_scaled.iloc[np.flatnonzero(y_train == benign_code)]
    if len(normal_rows) < 10:
        raise ValueError('At least 10 BENIGN training rows are needed for IF fit/calibration.')
    normal_fit, normal_calibration = train_test_split(
        normal_rows, test_size=0.20, random_state=42
    )
    iforest = IsolationForest(
        n_estimators=200, contamination='auto', random_state=42, n_jobs=-1,
    )
    iforest.fit(normal_fit)
    calibration_scores = iforest.decision_function(normal_calibration)
    test_scores = iforest.decision_function(X_test_scaled)
    fit_scores = iforest.decision_function(normal_fit)

    # The saved threshold is retained as a comparison baseline. If no saved
    # artifact exists, the original in-sample 1st percentile method is used.
    saved_threshold = None
    if os.path.exists(THRESHOLD_FILE):
        saved_threshold = float(joblib.load(THRESHOLD_FILE))
    fresh_fit_threshold = float(np.quantile(fit_scores, 0.01))
    override = _resolve_threshold_override(iforest_threshold)
    active_threshold = (override if override is not None else
                        saved_threshold if saved_threshold is not None else fresh_fit_threshold)
    active_source = ('request override' if iforest_threshold is not None else
                     'IDS_IF_DECISION_THRESHOLD' if override is not None else
                     'saved threshold artifact' if saved_threshold is not None else
                     'fresh IF-fit scores, 1st percentile')

    threshold_candidates = {
        'active_production_baseline': (float(active_threshold), active_source),
        'fresh_fit_1pct_method': (fresh_fit_threshold, 'in-memory IF-fit normal scores, 1st percentile'),
        'normal_calibration_1pct': (float(np.quantile(calibration_scores, 0.01)), 'normal-only calibration scores, 1st percentile'),
        'normal_calibration_5pct': (float(np.quantile(calibration_scores, 0.05)), 'normal-only calibration scores, 5th percentile'),
        'normal_calibration_10pct': (float(np.quantile(calibration_scores, 0.10)), 'normal-only calibration scores, 10th percentile'),
    }
    if saved_threshold is not None:
        threshold_candidates['saved_artifact_value'] = (
            saved_threshold, 'saved numeric threshold applied to the in-memory evaluation IF'
        )

    def evaluate_at_threshold(threshold):
        if_flags = test_scores < threshold
        combo_rf_if = rf_attack | if_flags
        combo_binary_if = binary_prediction | if_flags
        combo_all = rf_attack | binary_prediction | if_flags
        return {
            'isolation_forest_alone': _binary_detection_metrics(y_true_attack, if_flags),
            'multiclass_rf_or_if': _binary_detection_metrics(y_true_attack, combo_rf_if),
            'binary_rf_or_if': _binary_detection_metrics(y_true_attack, combo_binary_if),
            'multiclass_binary_rf_or_if': _binary_detection_metrics(y_true_attack, combo_all),
            'iforest_anomaly_detection_rate': float(np.mean(if_flags)) if len(if_flags) else None,
            'iforest_false_alarm_rate_on_benign': (
                float(np.mean(if_flags[(y_test_raw == 'BENIGN')]))
                if np.any(y_test_raw == 'BENIGN') else None
            ),
            'iforest_unfamiliar_attack_detection_rate': (
                float(np.mean(if_flags[unfamiliar_mask]))
                if np.any(unfamiliar_mask) else None
            ),
        }

    baseline_if_flags = test_scores < active_threshold
    predictions = {
        'A': rf_attack,
        'B': baseline_if_flags,
        'C': rf_attack | baseline_if_flags,
        'D': binary_prediction,
        'E': binary_prediction | baseline_if_flags,
        'F': rf_attack | binary_prediction | baseline_if_flags,
    }
    names = {
        'A': 'Multiclass Random Forest alone',
        'B': 'Isolation Forest alone',
        'C': 'Multiclass Random Forest OR Isolation Forest',
        'D': 'Binary Random Forest alone',
        'E': 'Binary Random Forest OR Isolation Forest',
        'F': 'Multiclass RF + Binary RF + Isolation Forest',
    }
    configurations = {}
    for key, name in names.items():
        flags = predictions[key]
        configurations[key] = {
            'name': name,
            'binary_attack_detection': _binary_detection_metrics(y_true_attack, flags),
            'detected_count': int(np.sum(flags)),
            'known_attack_detection_rate': (
                float(np.mean(flags[(y_test_raw != 'BENIGN') & ~unfamiliar_mask]))
                if np.any((y_test_raw != 'BENIGN') & ~unfamiliar_mask) else None
            ),
            'unfamiliar_attack_detection_rate': (
                float(np.mean(flags[unfamiliar_mask])) if np.any(unfamiliar_mask) else None
            ),
            'decision_labels': {
                'BENIGN': int(np.sum(~flags & (y_test_raw == 'BENIGN'))),
                'ATTACK': int(np.sum(flags & (y_test_raw != 'BENIGN'))),
                'FALSE_ALERT': int(np.sum(flags & (y_test_raw == 'BENIGN'))),
                'MISSED_ATTACK': int(np.sum(~flags & (y_test_raw != 'BENIGN'))),
            },
        }
        if key in {'A', 'C', 'F'}:
            configurations[key]['multiclass_rf_known_classification'] = _known_multiclass_metrics(
                y_test[known_mask], rf_prediction[known_mask], label_encoder
            )
        if key == 'B':
            configurations[key]['anomaly_detection'] = {
                'flagged_rows': int(np.sum(baseline_if_flags)),
                'anomaly_rate': float(np.mean(baseline_if_flags)),
                'false_alarm_rate_on_benign': configurations[key]['binary_attack_detection']['false_positive_rate'],
                'unfamiliar_attack_detection_rate': configurations[key]['unfamiliar_attack_detection_rate'],
                'interpretation': 'An anomaly is unusual traffic, not confirmation of an attack or attack family.',
            }

    rf_binary_disagreements = int(np.sum(rf_attack != binary_prediction))
    configurations['F']['fusion'] = {
        'rule': 'Multiclass RF known family takes precedence; otherwise binary RF positive yields ATTACK_SUSPECTED_NO_FAMILY; otherwise IF anomaly yields UNFAMILIAR_ANOMALY; otherwise LIKELY_BENIGN.',
        'individual_components_preserved': True,
        'multiclass_rf_attack_flags': int(np.sum(rf_attack)),
        'binary_rf_attack_flags': int(np.sum(binary_prediction)),
        'iforest_anomaly_flags': int(np.sum(baseline_if_flags)),
        'multiclass_binary_rf_disagreements': rf_binary_disagreements,
        'multiclass_rf_only_flags': int(np.sum(rf_attack & ~binary_prediction)),
        'binary_rf_only_flags': int(np.sum(binary_prediction & ~rf_attack)),
        'both_rf_components_flag': int(np.sum(rf_attack & binary_prediction)),
        'rf_attack_iforest_normal_disagreements': int(np.sum(rf_attack & ~baseline_if_flags)),
        'rf_benign_iforest_anomaly_disagreements': int(np.sum(~rf_attack & baseline_if_flags)),
    }
    configurations['C']['fusion'] = {
        'rule': 'Keep the multiclass RF family when RF predicts an attack; otherwise label an IF-only flag as UNFAMILIAR_ANOMALY; otherwise LIKELY_BENIGN.',
        'rf_category_preserved': True,
    }
    configurations['E']['fusion'] = {
        'rule': 'Binary RF positive yields ATTACK_SUSPECTED_NO_FAMILY; otherwise an IF-only flag yields UNFAMILIAR_ANOMALY; otherwise LIKELY_BENIGN.',
        'binary_attack_is_not_a_family_label': True,
    }

    threshold_sensitivity = {}
    for key, (threshold, source) in threshold_candidates.items():
        threshold_sensitivity[key] = {
            'threshold': float(threshold),
            'source': source,
            'calibration_false_alarm_rate': float(np.mean(calibration_scores < threshold)),
            'test_results': evaluate_at_threshold(threshold),
        }

    best_macro_f1 = max(
        configurations,
        key=lambda code: configurations[code]['binary_attack_detection']['macro_f1'],
    )
    output = {
        'evaluation_type': 'in-memory comparison; no production artifacts written',
        'dataset': 'CICIDS2017',
        'requested_sample_limit': int(num_samples),
        'rows': {
            'training': int(len(X_train)),
            'test': int(len(X_test)),
            'test_known_labels': int(np.sum(known_mask)),
            'test_unfamiliar_attack': int(np.sum(unfamiliar_mask)),
            'test_benign': int(np.sum(y_test_raw == 'BENIGN')),
        },
        'features': FEATURE_COLUMNS,
        'threshold': {
            'active_value': float(active_threshold),
            'active_source': active_source,
            'direction': 'IF decision_function score below threshold is anomalous.',
            'if_fit_rows': int(len(normal_fit)),
            'normal_only_calibration_rows': int(len(normal_calibration)),
            'threshold_selection_uses_test_labels': False,
            'saved_artifact_threshold': saved_threshold,
            'sensitivity': threshold_sensitivity,
        },
        'configurations': configurations,
        'ranking': {
            'metric': 'binary attack-detection macro F1 on the shared untouched test set',
            'highest_macro_f1_configuration': best_macro_f1,
            'warning': 'A single metric does not account for the operational cost of false alerts; compare FPR, FNR, known-family metrics, and unfamiliar-family support.',
        },
        'limitations': [
            'Held-out attack families are evaluated only as attack/not-benign; the test cannot establish whether a detector can name an attack family absent from training.',
            'Unfamiliar-family estimates are limited by their number of rows in this sampled split.',
            'The saved numeric threshold was learned with a different saved IF artifact; its value is retained and shown as a threshold baseline, while calibration thresholds are derived from this evaluation split training partition.',
        ],
    }
    if include_row_predictions:
        rf_labels = label_encoder.inverse_transform(rf_prediction).astype(str)
        final_verdicts = {
            'A': np.where(rf_attack, 'KNOWN_ATTACK', 'LIKELY_BENIGN'),
            'B': np.where(baseline_if_flags, 'UNFAMILIAR_ANOMALY', 'LIKELY_BENIGN'),
            'C': np.where(rf_attack, 'KNOWN_ATTACK', np.where(
                baseline_if_flags, 'UNFAMILIAR_ANOMALY', 'LIKELY_BENIGN')),
            'D': np.where(binary_prediction, 'ATTACK_SUSPECTED_NO_FAMILY', 'LIKELY_BENIGN'),
            'E': np.where(binary_prediction, 'ATTACK_SUSPECTED_NO_FAMILY', np.where(
                baseline_if_flags, 'UNFAMILIAR_ANOMALY', 'LIKELY_BENIGN')),
            'F': np.where(rf_attack, 'KNOWN_ATTACK', np.where(
                binary_prediction, 'ATTACK_SUSPECTED_NO_FAMILY', np.where(
                    baseline_if_flags, 'UNFAMILIAR_ANOMALY', 'LIKELY_BENIGN'))),
        }
        output['row_predictions'] = {
            'ground_truth_label': y_test_raw.tolist(),
            'multiclass_rf_label': rf_labels.tolist(),
            'multiclass_rf_attack_flag': rf_attack.astype(bool).tolist(),
            'binary_rf_label': np.where(binary_prediction, 'ATTACK', 'BENIGN').tolist(),
            'binary_rf_attack_flag': binary_prediction.astype(bool).tolist(),
            'isolation_forest_score': test_scores.astype(float).tolist(),
            'isolation_forest_anomaly_flag': baseline_if_flags.astype(bool).tolist(),
            'final_verdict_by_configuration': {
                key: values.tolist() for key, values in final_verdicts.items()
            },
            'attack_family_by_configuration': {
                'A': np.where(rf_attack, rf_labels, '').tolist(),
                'B': [''] * len(rf_labels),
                'C': np.where(rf_attack, rf_labels, '').tolist(),
                'D': [''] * len(rf_labels),
                'E': [''] * len(rf_labels),
                'F': np.where(rf_attack, rf_labels, '').tolist(),
            },
            'note': 'An empty attack_family means that configuration made no known-family claim.',
        }
    return output


def train_ids_model(num_samples=10000, run_imbalance_experiments=None):
    """Train known-attack RF and benign-only anomaly detector on CICIDS CSV data."""
    (X_train_scaled, X_test_scaled, y_train, y_test, label_encoder,
     X_train_raw, X_test_raw, y_test_raw, scaler) = get_data_splits(
        num_samples=num_samples, held_out_attacks=HELD_OUT_ATTACKS
    )
    if run_imbalance_experiments is None:
        run_imbalance_experiments = os.environ.get(
            'IDS_RUN_IMBALANCE_EXPERIMENTS', 'false'
        ).strip().casefold() in {'1', 'true', 'yes', 'on'}
    model = RandomForestClassifier(n_estimators=200, max_depth=None,
                                   class_weight='balanced_subsample',
                                   random_state=42, n_jobs=-1)
    model.fit(X_train_raw[FEATURE_COLUMNS], y_train)

    # Isolation Forest learns normal behavior only. Calibrate its cutoff on
    # benign training flows to target a 1% training false-positive rate.
    benign_code = int(label_encoder.transform(['BENIGN'])[0]) if 'BENIGN' in label_encoder.classes_ else None
    if benign_code is None:
        raise ValueError('CICIDS training split has no BENIGN class for anomaly training.')
    benign_train = X_train_scaled[y_train == benign_code]
    iforest = IsolationForest(n_estimators=200, contamination='auto',
                              random_state=42, n_jobs=-1)
    iforest.fit(benign_train)
    threshold = float(np.quantile(iforest.decision_function(benign_train), 0.01))

    known_mask = y_test >= 0
    known_y = y_test[known_mask]
    known_pred = model.predict(X_test_raw.iloc[np.flatnonzero(known_mask)][FEATURE_COLUMNS])
    precision, recall, f1, _ = precision_recall_fscore_support(
        known_y, known_pred, average='weighted', zero_division=0
    )
    classes = label_encoder.classes_
    cm = confusion_matrix(known_y, known_pred, labels=range(len(classes)))
    class_precision, class_recall, class_f1, class_support = precision_recall_fscore_support(
        known_y, known_pred, labels=range(len(classes)), zero_division=0
    )
    class_metrics = {
        str(name): {'precision': float(class_precision[i]), 'recall': float(class_recall[i]),
                    'f1': float(class_f1[i]), 'support': int(class_support[i])}
        for i, name in enumerate(classes)
    }

    held_mask = ~known_mask
    held_x_scaled = X_test_scaled.iloc[np.flatnonzero(held_mask)]
    held_x_raw = X_test_raw.iloc[np.flatnonzero(held_mask)][FEATURE_COLUMNS]
    held_if_detected = iforest.decision_function(held_x_scaled) < threshold if len(held_x_scaled) else np.array([])
    held_rf_pred = model.predict(held_x_raw) if len(held_x_raw) else np.array([])
    held_combined_detected = (held_rf_pred != benign_code) | held_if_detected if len(held_x_raw) else np.array([])
    benign_test_mask = known_mask & (y_test == benign_code)
    benign_x_scaled = X_test_scaled.iloc[np.flatnonzero(benign_test_mask)]
    benign_false_alert_rate = float(np.mean(iforest.decision_function(benign_x_scaled) < threshold)) if len(benign_x_scaled) else None

    importances = sorted(
        [{'feature': feat, 'importance': float(imp)} for feat, imp in zip(FEATURE_COLUMNS, model.feature_importances_)],
        key=lambda item: item['importance'], reverse=True
    )
    metrics = {
        'accuracy': float(accuracy_score(known_y, known_pred)) if len(known_y) else None,
        'precision': float(precision), 'recall': float(recall), 'f1': float(f1),
        'confusion_matrix': cm.tolist(), 'classes': classes.tolist(),
        'class_metrics': class_metrics,
        'class_distribution': {
            'training_known': _class_counts(y_train, label_encoder),
            'test_known': _class_counts(y_test[known_mask], label_encoder),
            'test_held_out_unseen': {
                str(label): int(count)
                for label, count in zip(*np.unique(y_test_raw[held_mask], return_counts=True))
            },
        },
        'data_source': os.environ.get('IDS_DATA_PATH', 'auto-detected Downloads/datasets.zip'),
        'training_mode': 'real CICIDS-2017 CSVs',
        'rf_input_preprocessing': 'raw',
        'if_input_preprocessing': 'standard_scaled',
        'held_out_attack_families': HELD_OUT_ATTACKS,
        'known_attack_classification': {
            'accuracy': float(accuracy_score(known_y, known_pred)) if len(known_y) else None,
            'precision': float(precision), 'recall': float(recall), 'f1': float(f1),
            'confusion_matrix': cm.tolist(), 'classes': classes.tolist(),
            'class_metrics': class_metrics,
        },
        'unseen_attack_detection': {
            'families': HELD_OUT_ATTACKS,
            'samples': int(len(held_x_raw)),
            'isolation_forest_recall': float(np.mean(held_if_detected)) if len(held_x_raw) else None,
            'combined_detection_recall': float(np.mean(held_combined_detected)) if len(held_x_raw) else None,
            'benign_false_alert_rate': benign_false_alert_rate,
            'threshold': threshold,
        },
        'feature_importances': importances,
        'robustness': _robustness_report(model, X_test_raw.iloc[:500]),
    }
    if run_imbalance_experiments:
        metrics['imbalance_experiments'] = _run_imbalance_experiments(
            model,
            X_train_raw[FEATURE_COLUMNS], y_train,
            X_test_raw.iloc[np.flatnonzero(known_mask)][FEATURE_COLUMNS], known_y,
            label_encoder,
        )
    os.makedirs(DATA_DIR, exist_ok=True)
    background_file = os.path.join(DATA_DIR, 'explainer_background.joblib')
    if os.path.exists(background_file):
        os.remove(background_file)
    joblib.dump(X_train_raw[FEATURE_COLUMNS].sample(n=min(100, len(X_train_raw)), random_state=42), background_file)
    joblib.dump(scaler, os.path.join(DATA_DIR, 'scaler.joblib'))
    joblib.dump(label_encoder, os.path.join(DATA_DIR, 'label_encoder.joblib'))
    joblib.dump(model, MODEL_FILE)
    joblib.dump(iforest, IFOREST_FILE)
    joblib.dump(threshold, THRESHOLD_FILE)
    try:
        from backend.xai_handler import validate_shap_additivity
        metrics['shap_validation'] = validate_shap_additivity(
            sample=X_test_raw[FEATURE_COLUMNS].sample(n=min(100, len(X_test_raw)), random_state=42)
        )
    except Exception as exc:
        metrics['shap_validation'] = {'error': 'SHAP validation could not be completed.'}
    joblib.dump(metrics, METRICS_FILE)
    return model, metrics


def evaluate_adversarial_evasion(max_per_family=10):
    """Offline controlled feature-shift evasion experiment on CICIDS attack rows."""
    from backend.data_handler import get_data_splits, load_scaler_and_encoder

    model, model_metrics = load_trained_model()
    scaler, encoder = load_scaler_and_encoder()
    detector, threshold = load_anomaly_detector()
    benign_name = 'BENIGN'
    (_, _, y_train, _, split_encoder, X_train_raw, test_raw, test_labels, _) = get_data_splits(
        held_out_attacks=HELD_OUT_ATTACKS
    )
    # Fit the benign reference from training rows only; do not use evaluation rows.
    decoded_train = split_encoder.inverse_transform(y_train)
    benign_train = X_train_raw.loc[np.asarray([str(label).casefold() == benign_name.casefold() for label in decoded_train])]
    if benign_train.empty or not len(test_raw):
        raise ValueError('Adversarial evaluation needs both BENIGN and malicious CICIDS rows.')

    # Use only the deterministic evaluation partition; retain all held-out families.
    test_frame = test_raw.copy()
    test_frame['Label'] = test_labels
    attacks = test_frame[test_frame['Label'].astype(str).str.casefold() != benign_name.casefold()]
    if attacks.empty:
        raise ValueError('No malicious test flows are available for adversarial evaluation.')
    sample = attacks.groupby('Label', group_keys=False).apply(
        lambda group: group.sample(n=min(len(group), max_per_family), random_state=42)
    ).reset_index(drop=True)
    x_raw = sample[FEATURE_COLUMNS].astype(float)
    x_scaled = pd.DataFrame(scaler.transform(x_raw), columns=FEATURE_COLUMNS)
    rf_uses_raw = model_metrics.get('rf_input_preprocessing') == 'raw'
    rf_input = x_raw if rf_uses_raw else x_scaled
    baseline_probabilities = model.predict_proba(rf_input)
    # RandomForest predict() selects the largest class probability; reuse it
    # here to avoid traversing every tree twice for the same baseline rows.
    baseline_codes = model.classes_[np.argmax(baseline_probabilities, axis=1)]
    baseline_labels = encoder.inverse_transform(baseline_codes)
    class_indices = {str(label): index for index, label in enumerate(encoder.classes_)}
    baseline_confidence = np.asarray([
        baseline_probabilities[i, class_indices[str(label)]]
        for i, label in enumerate(baseline_labels)
    ])
    benign_median = benign_train[FEATURE_COLUMNS].median()
    observed_min = X_train_raw[FEATURE_COLUMNS].min()
    observed_max = X_train_raw[FEATURE_COLUMNS].max()
    integer_features = {'Destination Port', 'Total Fwd Packets', 'Total Backward Packets',
                        'Fwd Header Length', 'Bwd Header Length'}
    strengths = (0.10, 0.25, 0.50)
    records = []
    feature_effects = {feature: {'tests': 0, 'classifier_evasions': 0,
                                 'system_evasions': 0, 'confidence_delta_sum': 0.0,
                                 'benign_probability_delta_sum': 0.0}
                       for feature in FEATURE_COLUMNS}
    for i, (_, row) in enumerate(x_raw.iterrows()):
        baseline_attack_pred = baseline_labels[i] != benign_name
        baseline_anomaly = detector.decision_function(x_scaled.iloc[[i]])[0] < threshold
        baseline_system_detected = bool(baseline_attack_pred or baseline_anomaly)
        sample_record = {'family': str(sample.iloc[i]['Label']),
                         'baseline_classifier_detected': bool(baseline_attack_pred),
                         'baseline_system_detected': baseline_system_detected,
                         'single_feature_classifier_evasion': False,
                         'coordinated_classifier_evasion': False,
                         'single_feature_system_evasion': False,
                         'coordinated_system_evasion': False}
        candidate_rows = []
        candidate_info = []
        for strength in strengths:
            for feature in FEATURE_COLUMNS:
                changed = row.copy()
                value = float(row[feature] + strength * (float(benign_median[feature]) - float(row[feature])))
                value = float(np.clip(value, observed_min[feature], observed_max[feature]))
                if feature in integer_features:
                    value = float(round(value))
                changed[feature] = value
                candidate_rows.append(changed)
                candidate_info.append(('single', strength, feature))
        for strength in strengths:
            coordinated = row + strength * (benign_median - row)
            coordinated = coordinated.clip(lower=observed_min, upper=observed_max)
            for feature in integer_features:
                coordinated[feature] = round(float(coordinated[feature]))
            candidate_rows.append(coordinated)
            candidate_info.append(('coordinated', strength, None))
        if baseline_system_detected:
            candidates = pd.DataFrame(candidate_rows, columns=FEATURE_COLUMNS)
            candidates_scaled = pd.DataFrame(scaler.transform(candidates), columns=FEATURE_COLUMNS)
            candidate_rf_input = candidates if rf_uses_raw else candidates_scaled
            candidate_probabilities = model.predict_proba(candidate_rf_input)
            # Reuse the RF probabilities for the equivalent predict() class decision.
            candidate_codes = model.classes_[np.argmax(candidate_probabilities, axis=1)]
            candidate_predictions = encoder.inverse_transform(candidate_codes)
            candidate_anomalies = detector.decision_function(candidates_scaled) < threshold
            for candidate_index, (prediction, anomaly, info) in enumerate(zip(candidate_predictions, candidate_anomalies, candidate_info)):
                kind, strength, feature = info
                original_class_confidence = float(candidate_probabilities[candidate_index, class_indices[str(baseline_labels[i])]])
                benign_probability = float(candidate_probabilities[candidate_index, class_indices[benign_name]])
                if prediction == benign_name:
                    classifier_key = ('single_feature_classifier_evasion' if kind == 'single'
                                 else 'coordinated_classifier_evasion')
                    system_key = ('single_feature_system_evasion' if kind == 'single'
                              else 'coordinated_system_evasion')
                    sample_record[classifier_key] |= bool(baseline_attack_pred)
                    sample_record[system_key] |= bool(not anomaly)
                if kind == 'single' and baseline_attack_pred:
                    effect = feature_effects[feature]
                    effect['tests'] += 1
                    effect['classifier_evasions'] += int(prediction == benign_name)
                    effect['system_evasions'] += int(prediction == benign_name and not anomaly)
                    effect['confidence_delta_sum'] += float(baseline_confidence[i]) - original_class_confidence
                    effect['benign_probability_delta_sum'] += benign_probability - float(
                        baseline_probabilities[i, class_indices[benign_name]]
                    )
        records.append(sample_record)

    baseline_classifier_detected = [record for record in records if record['baseline_classifier_detected']]
    baseline_system_detected = [record for record in records if record['baseline_system_detected']]
    baseline_combined_detection_rate = float(np.mean([r['baseline_system_detected'] for r in records])) if records else None
    overall_single_classifier = float(np.mean([r['single_feature_classifier_evasion'] for r in baseline_classifier_detected])) if baseline_classifier_detected else None
    overall_coordinated_classifier = float(np.mean([r['coordinated_classifier_evasion'] for r in baseline_classifier_detected])) if baseline_classifier_detected else None
    overall_single_system = float(np.mean([r['single_feature_system_evasion'] for r in baseline_system_detected])) if baseline_system_detected else None
    overall_coordinated_system = float(np.mean([r['coordinated_system_evasion'] for r in baseline_system_detected])) if baseline_system_detected else None
    per_family = {}
    for family in sorted({r['family'] for r in records}):
        family_records = [r for r in records if r['family'] == family]
        family_classifier_detected = [r for r in family_records if r['baseline_classifier_detected']]
        family_system_detected = [r for r in family_records if r['baseline_system_detected']]
        per_family[family] = {
            'samples': len(family_records),
            'baseline_classifier_attack_rate': float(np.mean([r['baseline_classifier_detected'] for r in family_records])),
            'baseline_combined_detection_rate': float(np.mean([r['baseline_system_detected'] for r in family_records])),
            'baseline_classifier_detected_samples': len(family_classifier_detected),
            'baseline_system_detected_samples': len(family_system_detected),
            'single_feature_classifier_evasion_rate': float(np.mean([r['single_feature_classifier_evasion'] for r in family_classifier_detected])) if family_classifier_detected else None,
            'coordinated_classifier_evasion_rate': float(np.mean([r['coordinated_classifier_evasion'] for r in family_classifier_detected])) if family_classifier_detected else None,
            'single_feature_system_evasion_rate': float(np.mean([r['single_feature_system_evasion'] for r in family_system_detected])) if family_system_detected else None,
            'coordinated_system_evasion_rate': float(np.mean([r['coordinated_system_evasion'] for r in family_system_detected])) if family_system_detected else None,
        }
    feature_impact = [
        {'feature': feature, 'tests': values['tests'],
         'classifier_evasion_rate': (values['classifier_evasions'] / values['tests']) if values['tests'] else None,
         'full_system_evasion_rate': (values['system_evasions'] / values['tests']) if values['tests'] else None,
         'mean_original_class_confidence_drop': (values['confidence_delta_sum'] / values['tests']) if values['tests'] else None,
         'mean_benign_probability_change': (values['benign_probability_delta_sum'] / values['tests']) if values['tests'] else None}
        for feature, values in feature_effects.items() if values['tests']
    ]
    feature_impact.sort(key=lambda item: (
        item['classifier_evasion_rate'] or 0.0,
        item['mean_benign_probability_change'] or 0.0,
        item['mean_original_class_confidence_drop'] or 0.0
    ), reverse=True)
    return {
        'protocol': 'Offline feature shifts toward benign training medians at 10%, 25%, and 50%; clipped to observed CICIDS feature ranges; discrete fields rounded.',
        'samples': int(len(records)),
        'baseline_classifier_detected_samples': int(len(baseline_classifier_detected)),
        'baseline_classifier_attack_rate': float(np.mean(np.asarray(baseline_labels) != benign_name)) if len(records) else None,
        'baseline_combined_detection_rate': baseline_combined_detection_rate,
        'single_feature_classifier_evasion_rate': overall_single_classifier,
        'coordinated_classifier_evasion_rate': overall_coordinated_classifier,
        'single_feature_system_evasion_rate': overall_single_system,
        'coordinated_system_evasion_rate': overall_coordinated_system,
        'per_attack_family': per_family,
        'feature_impact': feature_impact,
        'confidence_definition': 'Confidence is Random Forest probability. Per-feature confidence drop is the average decrease in probability assigned to the original predicted attack class after shifts toward benign training medians; benign-probability change is also reported.',
        'interpretation': 'Classifier-only evasion is measured among flows initially classified as attacks. Full-system evasion is measured among flows initially detected by either the classifier or Isolation Forest. A flow counts as evaded only if at least one tested modification makes the classifier predict BENIGN; full-system evasion also requires Isolation Forest not to flag it. This is a feature-space experiment, not proof of a realizable packet-level evasion.'
    }


def load_trained_model():
    if not os.path.exists(MODEL_FILE) or not os.path.exists(METRICS_FILE):
        raise FileNotFoundError('Model or metrics not found. Train on CICIDS-2017 first.')
    return joblib.load(MODEL_FILE), joblib.load(METRICS_FILE)


def load_anomaly_detector():
    if not os.path.exists(IFOREST_FILE) or not os.path.exists(THRESHOLD_FILE):
        raise FileNotFoundError('Isolation Forest not found. Train the IDS first.')
    detector = joblib.load(IFOREST_FILE)
    stored_threshold = float(joblib.load(THRESHOLD_FILE))
    configured_threshold = _resolve_threshold_override()
    return detector, stored_threshold if configured_threshold is None else configured_threshold


def predict_single_flow(scaled_flow_df, raw_flow_df=None):
    model, metrics = load_trained_model()
    model_input = scaled_flow_df
    if metrics.get('rf_input_preprocessing') == 'raw':
        if raw_flow_df is None:
            scaler, _ = load_scaler_and_encoder()
            raw_values = scaler.inverse_transform(scaled_flow_df[FEATURE_COLUMNS])
            raw_flow_df = pd.DataFrame(raw_values, columns=FEATURE_COLUMNS, index=scaled_flow_df.index)
        model_input = raw_flow_df[FEATURE_COLUMNS]
    pred_idx = model.predict(model_input)[0]
    probs = model.predict_proba(model_input)[0]
    _, encoder = load_scaler_and_encoder()
    pred_label = encoder.inverse_transform([pred_idx])[0]
    return pred_label, {label: float(probs[i]) for i, label in enumerate(encoder.classes_)}


def fuse_prediction(scaled_flow_df, raw_flow_df=None):
    """Fuse RF and IF while keeping component results and the configured rule explicit."""
    label, probabilities = predict_single_flow(scaled_flow_df, raw_flow_df=raw_flow_df)
    anomaly_model, threshold = load_anomaly_detector()
    anomaly_score = float(anomaly_model.decision_function(scaled_flow_df)[0])
    anomalous = anomaly_score < threshold
    mode = os.environ.get('IDS_PRODUCTION_FUSION_MODE', 'rf_or_if').strip().casefold()
    allowed_modes = {'rf_or_if', 'rf_only', 'if_only'}
    if mode not in allowed_modes:
        raise ValueError(
            'IDS_PRODUCTION_FUSION_MODE must be one of: '
            + ', '.join(sorted(allowed_modes))
        )
    rf_attack = label != 'BENIGN'
    if mode in {'rf_or_if', 'rf_only'} and rf_attack:
        verdict = 'KNOWN_ATTACK'
    elif mode in {'rf_or_if', 'if_only'} and anomalous:
        verdict = 'UNFAMILIAR_ANOMALY'
    else:
        verdict = 'LIKELY_BENIGN'
    return {'prediction': label, 'verdict': verdict,
            'anomaly_score': anomaly_score, 'anomaly_threshold': threshold,
            'anomaly_flag': bool(anomalous), 'probabilities': probabilities,
            'configuration': mode,
            'components': {
                'multiclass_random_forest': {
                    'prediction': label, 'attack_flag': bool(rf_attack),
                },
                'isolation_forest': {
                    'score': anomaly_score, 'threshold': threshold,
                    'anomaly_flag': bool(anomalous),
                },
            },
            'final_decision': verdict}
