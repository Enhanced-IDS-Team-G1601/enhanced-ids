"""Leakage-controlled held-out family evaluation for NSL-KDD."""
import os
import tempfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from backend.data_handler import DATA_DIR

NSL_KDD_DIR = Path.home() / 'Downloads' / 'datasets 2' / 'datasets' / 'NSL-KDD'
PROJECT_NSL_KDD_DIR = Path(__file__).resolve().parents[2] / 'datasets' / 'NSL-KDD' / 'raw'


def _resolve_nsl_path(env_name, default_name):
    configured = Path(os.environ.get(env_name, NSL_KDD_DIR / default_name)).expanduser()
    if configured.is_file():
        return configured
    csv_name = configured.name.replace('+', '')
    if csv_name.lower().endswith('.txt'):
        csv_name = csv_name[:-4] + '.csv'
    candidates = [configured.with_name(csv_name), configured.with_suffix('.csv'),
                  PROJECT_NSL_KDD_DIR / csv_name]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return configured


TRAIN_PATH = _resolve_nsl_path('IDS_NSL_KDD_TRAIN_PATH', 'KDDTrain+.txt')
TEST_PATH = _resolve_nsl_path('IDS_NSL_KDD_TEST_PATH', 'KDDTest+.txt')
LEGACY_U2R_CACHE_PATH = Path(tempfile.gettempdir()) / 'xai_ids_nsl_kdd_u2r_cache.joblib'

CATEGORICAL_COLUMNS = ['protocol_type', 'service', 'flag']
NSL_COLUMNS = [
    'duration', 'protocol_type', 'service', 'flag', 'src_bytes', 'dst_bytes',
    'land', 'wrong_fragment', 'urgent', 'hot', 'num_failed_logins', 'logged_in',
    'num_compromised', 'root_shell', 'su_attempted', 'num_root',
    'num_file_creations', 'num_shells', 'num_access_files', 'num_outbound_cmds',
    'is_host_login', 'is_guest_login', 'count', 'srv_count', 'serror_rate',
    'srv_serror_rate', 'rerror_rate', 'srv_rerror_rate', 'same_srv_rate',
    'diff_srv_rate', 'srv_diff_host_rate', 'dst_host_count',
    'dst_host_srv_count', 'dst_host_same_srv_rate', 'dst_host_diff_srv_rate',
    'dst_host_same_src_port_rate', 'dst_host_srv_diff_host_rate',
    'dst_host_serror_rate', 'dst_host_srv_serror_rate', 'dst_host_rerror_rate',
    'dst_host_srv_rerror_rate', 'label', 'difficulty'
]
NUMERIC_COLUMNS = [column for column in NSL_COLUMNS[:41]
                   if column not in CATEGORICAL_COLUMNS]
ATTACK_FAMILIES = {
    'DOS': {'back', 'land', 'neptune', 'pod', 'smurf', 'teardrop', 'mailbomb',
            'apache2', 'processtable', 'udpstorm', 'worm'},
    'PROBE': {'satan', 'ipsweep', 'nmap', 'portsweep', 'mscan', 'saint'},
    'R2L': {'guess_passwd', 'ftp_write', 'imap', 'phf', 'multihop', 'warezmaster',
            'warezclient', 'spy', 'xlock', 'xsnoop', 'snmpguess', 'snmpgetattack',
            'httptunnel', 'sendmail', 'named'},
    'U2R': {'buffer_overflow', 'loadmodule', 'perl', 'rootkit', 'ps', 'xterm', 'sqlattack'},
}
BENIGN_LABEL = 'normal'
MAX_PER_LABEL = 6000
MAX_NORMAL_TRAIN_ROWS = 20000
RF_TREES = 100


def _read_nsl_file(path):
    if not path.is_file():
        raise FileNotFoundError(
            f'NSL-KDD file not found: {path}. Set IDS_NSL_KDD_TRAIN_PATH and '
            'IDS_NSL_KDD_TEST_PATH to the supplied KDDTrain+.txt and KDDTest+.txt files.'
        )
    frame = pd.read_csv(path, header=None, skipinitialspace=True, low_memory=False)
    if frame.shape[1] not in (42, 43):
        raise ValueError(f'{path.name} should contain 42 or 43 comma-separated fields; found {frame.shape[1]}.')
    if len(frame):
        first = frame.iloc[0].astype(str).str.strip().str.casefold()
        width = frame.shape[1]
        header_matches = (
            first.iloc[0] == 'duration' and first.iloc[1] == 'protocol_type'
            and first.iloc[2] == 'service' and first.iloc[3] == 'flag'
            and first.iloc[41] in {'attack', 'label'}
            and (width == 42 or (width == 43 and first.iloc[42] == 'difficulty'))
        )
        if header_matches:
            frame = frame.iloc[1:].copy()
    frame.columns = NSL_COLUMNS[:frame.shape[1]]
    if 'attack' in frame.columns:
        frame.rename(columns={'attack': 'label'}, inplace=True)
    frame['label'] = frame['label'].astype(str).str.strip().str.lower().str.rstrip('.')
    known_labels = {'normal'}.union(*(labels for labels in ATTACK_FAMILIES.values()))
    invalid_labels = sorted(set(frame['label']) - known_labels)
    if invalid_labels:
        raise ValueError(
            f'{path.name} contains labels incompatible with NSL-KDD: {invalid_labels[:10]}'
        )
    for column in CATEGORICAL_COLUMNS:
        frame[column] = frame[column].replace(r'^\s*$', np.nan, regex=True).map(
            lambda value: value.strip().lower() if isinstance(value, str) else np.nan
        )
    for column in NUMERIC_COLUMNS:
        frame[column] = pd.to_numeric(frame[column], errors='coerce')
    frame.replace([np.inf, -np.inf], np.nan, inplace=True)
    frame.dropna(subset=['label'], inplace=True)
    return frame.reset_index(drop=True)


def _dataset_signature(held_family):
    return tuple((str(path.resolve()), path.stat().st_size, path.stat().st_mtime_ns)
                 for path in (TRAIN_PATH, TEST_PATH)) + (
                     MAX_PER_LABEL, MAX_NORMAL_TRAIN_ROWS, RF_TREES,
                     held_family, tuple(sorted(ATTACK_FAMILIES[held_family])), 6
                 )


def _fit_or_load_pipeline(train_frame, held_labels, held_family, signature):
    cache_path = Path(tempfile.gettempdir()) / f'xai_ids_nsl_kdd_{held_family.lower()}_family_v6.joblib'
    if cache_path.is_file():
        try:
            cached = joblib.load(cache_path)
            if cached.get('signature') == signature and cached.get('held_family') == held_family:
                return cached
        except Exception:
            pass

    known = train_frame[~train_frame['label'].isin(held_labels)].copy()
    if known.empty or BENIGN_LABEL not in set(known['label']):
        raise ValueError(f'Training data must contain normal traffic and non-{held_family} attack rows.')

    # Bound the one-time CPU work while retaining every non-held attack label.
    pieces = []
    for label, group in known.groupby('label', sort=True):
        limit = MAX_NORMAL_TRAIN_ROWS if label == BENIGN_LABEL else MAX_PER_LABEL
        pieces.append(group.sample(n=min(len(group), limit), random_state=42))
    known = pd.concat(pieces, ignore_index=True).sample(frac=1, random_state=42).reset_index(drop=True)

    feature_columns = NSL_COLUMNS[:41]
    training_columns = feature_columns + ['label']
    benign_rows = known.loc[known['label'] == BENIGN_LABEL, training_columns]
    benign_fit, benign_calibration = train_test_split(benign_rows, test_size=0.20, random_state=42)
    attack_rows = known.loc[known['label'] != BENIGN_LABEL, training_columns]
    classifier_train = pd.concat([benign_fit, attack_rows], ignore_index=True)
    numeric_features = [column for column in feature_columns if column not in CATEGORICAL_COLUMNS]
    numeric_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
    ])
    categorical_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('encoder', OneHotEncoder(handle_unknown='ignore')),
    ])
    preprocessor = ColumnTransformer(
        transformers=[
            ('numeric', numeric_pipeline, numeric_features),
            ('categorical', categorical_pipeline, CATEGORICAL_COLUMNS),
        ],
        remainder='drop'
    )
    cpu_count = os.cpu_count() or 2
    worker_count = max(1, min(4, cpu_count // 2))
    x_train = preprocessor.fit_transform(classifier_train[feature_columns])
    y_train = classifier_train['label'].to_numpy()
    classifier = RandomForestClassifier(
        n_estimators=RF_TREES, max_depth=28, min_samples_leaf=1,
        class_weight='balanced_subsample', random_state=42, n_jobs=worker_count
    )
    classifier.fit(x_train, y_train)

    # Separate binary detector learns broad attack-vs-normal patterns across
    # known attacks. U2R rows remain excluded from its training labels.
    binary_targets = np.where(classifier_train['label'].to_numpy() == BENIGN_LABEL, 'normal', 'attack')
    binary_detector = RandomForestClassifier(
        n_estimators=80, max_depth=28, min_samples_leaf=1,
        class_weight='balanced_subsample', random_state=43, n_jobs=worker_count
    )
    binary_detector.fit(x_train, binary_targets)

    # IF owns a normal-only fitted transformation. Calibration rows are
    # excluded from both RFs and from IF fitting.
    if_preprocessor = ColumnTransformer(
        transformers=[
            ('numeric', Pipeline([
                ('imputer', SimpleImputer(strategy='median')),
                ('scaler', StandardScaler()),
            ]), numeric_features),
            ('categorical', Pipeline([
                ('imputer', SimpleImputer(strategy='most_frequent')),
                ('encoder', OneHotEncoder(handle_unknown='ignore')),
            ]), CATEGORICAL_COLUMNS),
        ], remainder='drop'
    )
    x_benign_fit = if_preprocessor.fit_transform(benign_fit[feature_columns])
    x_benign_calibration = if_preprocessor.transform(benign_calibration[feature_columns])
    detector = IsolationForest(n_estimators=100, contamination='auto', max_samples=256,
                               random_state=42, n_jobs=worker_count)
    detector.fit(x_benign_fit)
    calibration_scores = detector.decision_function(x_benign_calibration)
    threshold_by_fpr = {
        target: float(np.quantile(calibration_scores, target))
        for target in (0.01, 0.05, 0.10)
    }
    calibration_false_alert_rates = {
        str(int(target * 100)): float(np.mean(calibration_scores < threshold))
        for target, threshold in threshold_by_fpr.items()
    }
    attack_class_index = int(np.where(binary_detector.classes_ == 'attack')[0][0])
    binary_calibration_features = preprocessor.transform(benign_calibration[feature_columns])
    binary_benign_scores = binary_detector.predict_proba(binary_calibration_features)[:, attack_class_index]
    binary_threshold_by_fpr = {
        target: float(np.quantile(binary_benign_scores, 1 - target))
        for target in (0.01, 0.05, 0.10)
    }
    binary_calibration_false_alert_rates = {
        str(int(target * 100)): float(np.mean(binary_benign_scores > threshold))
        for target, threshold in binary_threshold_by_fpr.items()
    }

    fitted = {
        'signature': signature,
        'held_family': held_family,
        'preprocessor': preprocessor,
        'if_preprocessor': if_preprocessor,
        'classifier': classifier,
        'binary_detector': binary_detector,
        'detector': detector,
        'threshold_by_fpr': threshold_by_fpr,
        'calibration_false_alert_rates': calibration_false_alert_rates,
        'binary_threshold_by_fpr': binary_threshold_by_fpr,
        'binary_calibration_false_alert_rates': binary_calibration_false_alert_rates,
        'calibration_benign_rows': int(len(benign_calibration)),
        'feature_names': preprocessor.get_feature_names_out().tolist(),
        'training_rows': int(len(classifier_train)),
        'training_labels': sorted(classifier_train['label'].unique().tolist()),
        'held_family_rows_excluded_from_training': int(train_frame['label'].isin(held_labels).sum()),
        'calibration_rows_excluded_from_rf_training': int(len(benign_calibration)),
    }
    try:
        joblib.dump(fitted, cache_path, compress=3)
    except OSError:
        # Cache is only an optimization; continue if the temp directory is unavailable.
        pass
    return fitted


def _class_shap_values(values, row_index, class_index, class_count, feature_count):
    if isinstance(values, list):
        return np.asarray(values[class_index][row_index]).reshape(-1)
    values = np.asarray(values)
    if values.ndim == 2:
        return values[row_index]
    if values.ndim != 3:
        raise ValueError(f'Unexpected SHAP output shape: {values.shape}')
    if values.shape[1] == feature_count and values.shape[2] == class_count:
        return values[row_index, :, class_index]
    if values.shape[2] == feature_count and values.shape[0] == class_count:
        return values[class_index, row_index, :]
    if values.shape[1] == class_count and values.shape[2] == feature_count:
        return values[row_index, class_index, :]
    raise ValueError(f'Cannot align SHAP output {values.shape} with model classes/features.')


def _binary_metrics(actual_attack, predicted_attack):
    actual_attack = np.asarray(actual_attack, dtype=bool)
    predicted_attack = np.asarray(predicted_attack, dtype=bool)
    tn = int(np.sum(~actual_attack & ~predicted_attack))
    fp = int(np.sum(~actual_attack & predicted_attack))
    fn = int(np.sum(actual_attack & ~predicted_attack))
    tp = int(np.sum(actual_attack & predicted_attack))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        'attack_samples_detected': tp,
        'attack_samples_missed': fn,
        'attack_detection_rate': recall,
        'recall': recall,
        'precision': precision,
        'f1': f1,
        'accuracy': (tn + tp) / max(1, tn + fp + fn + tp),
        'false_positive_rate': fp / (fp + tn) if fp + tn else None,
        'false_negative_rate': fn / (fn + tp) if fn + tp else None,
        'confusion_matrix_labels': ['BENIGN', 'ATTACK'],
        'confusion_matrix': [[tn, fp], [fn, tp]],
    }


def evaluate_nsl_kdd_family(held_family='U2R', explanation_limit=10, iforest_fpr_percent=5):
    """Hold out one NSL-KDD attack family and compare independent detector paths."""
    held_family = str(held_family).strip().upper()
    if held_family not in ATTACK_FAMILIES:
        raise ValueError(f'Unsupported family {held_family!r}. Choose one of {", ".join(ATTACK_FAMILIES)}.')
    if iforest_fpr_percent not in (1, 5, 10):
        raise ValueError('False-alert budget must be 1, 5, or 10 percent.')
    held_labels = ATTACK_FAMILIES[held_family]
    train_frame = _read_nsl_file(TRAIN_PATH)
    test_frame = _read_nsl_file(TEST_PATH)
    held_train = train_frame[train_frame['label'].isin(held_labels)]
    held_test = test_frame[test_frame['label'].isin(held_labels)].copy().reset_index(drop=True)
    if held_test.empty:
        raise ValueError(f'No {held_family}-labeled rows were found in KDDTest+. Check the supplied test file.')
    benign_test = test_frame[test_frame['label'] == BENIGN_LABEL].copy().reset_index(drop=True)
    if benign_test.empty:
        raise ValueError('KDDTest+ has no normal rows for independent false-positive evaluation.')

    fitted = _fit_or_load_pipeline(train_frame, held_labels, held_family,
                                   _dataset_signature(held_family))
    iforest_false_alert_budget_percent = iforest_fpr_percent
    feature_columns = NSL_COLUMNS[:41]
    evaluation = pd.concat([benign_test, held_test], ignore_index=True)
    actual_attack = (evaluation['label'].to_numpy() != BENIGN_LABEL)
    attack_mask = actual_attack
    benign_mask = ~actual_attack

    classifier = fitted['classifier']
    x_rf = fitted['preprocessor'].transform(evaluation[feature_columns])
    predictions = classifier.predict(x_rf)
    probabilities = classifier.predict_proba(x_rf)
    confidence = probabilities.max(axis=1)

    binary_detector = fitted['binary_detector']
    binary_attack_index = int(np.where(binary_detector.classes_ == 'attack')[0][0])
    binary_attack_scores = binary_detector.predict_proba(x_rf)[:, binary_attack_index]
    if_scores = fitted['if_preprocessor'].transform(evaluation[feature_columns])
    anomaly_scores = fitted['detector'].decision_function(if_scores)
    target = iforest_false_alert_budget_percent
    if_threshold = fitted['threshold_by_fpr'][target / 100]
    binary_threshold = fitted['binary_threshold_by_fpr'][target / 100]
    if_flags = anomaly_scores < if_threshold
    binary_flags = binary_attack_scores > binary_threshold
    multiclass_flags = predictions != BENIGN_LABEL

    decision_sets = {
        'Multi-class Random Forest': multiclass_flags,
        'Binary Random Forest': binary_flags,
        'Isolation Forest': if_flags,
        'Multi-class RF OR Isolation Forest': multiclass_flags | if_flags,
        'Binary RF OR Isolation Forest': binary_flags | if_flags,
        'Multi-class RF OR Binary RF': multiclass_flags | binary_flags,
        'All three detectors OR': multiclass_flags | binary_flags | if_flags,
    }
    detector_metrics = {name: _binary_metrics(actual_attack, flags)
                        for name, flags in decision_sets.items()}

    bin_attack = binary_flags[attack_mask]
    if_attack = if_flags[attack_mask]
    overlap = {
        'attack_samples': int(len(bin_attack)),
        'binary_rf_only': int(np.sum(bin_attack & ~if_attack)),
        'if_only': int(np.sum(if_attack & ~bin_attack)),
        'both': int(np.sum(bin_attack & if_attack)),
        'missed_by_both': int(np.sum(~bin_attack & ~if_attack)),
        'binary_rf_detected': int(np.sum(bin_attack)),
        'if_detected': int(np.sum(if_attack)),
        'combined_binary_rf_or_if_detected': int(np.sum(bin_attack | if_attack)),
        'if_adds_new_detections_to_binary_rf': bool(np.any(if_attack & ~bin_attack)),
        'if_new_detections_beyond_binary_rf': int(np.sum(if_attack & ~bin_attack)),
    }

    threshold_tradeoff = []
    for budget in (1, 5, 10):
        flags_if = anomaly_scores < fitted['threshold_by_fpr'][budget / 100]
        flags_binary = binary_attack_scores > fitted['binary_threshold_by_fpr'][budget / 100]
        threshold_tradeoff.append({
            'benign_false_alert_budget_percent': budget,
            'if_calibration_false_alert_rate': fitted['calibration_false_alert_rates'][str(budget)],
            'binary_rf_calibration_false_alert_rate': fitted['binary_calibration_false_alert_rates'][str(budget)],
            'if_test_false_positive_rate': _binary_metrics(actual_attack, flags_if)['false_positive_rate'],
            'binary_rf_test_false_positive_rate': _binary_metrics(actual_attack, flags_binary)['false_positive_rate'],
            'binary_rf_test_detection_rate': _binary_metrics(actual_attack, flags_binary)['recall'],
            'if_test_detection_rate': _binary_metrics(actual_attack, flags_if)['recall'],
            'binary_rf_or_if_test_detection_rate': _binary_metrics(actual_attack, flags_binary | flags_if)['recall'],
            'multiclass_rf_test_detection_rate': _binary_metrics(actual_attack, multiclass_flags)['recall'],
            'multiclass_rf_or_if_test_detection_rate': _binary_metrics(actual_attack, multiclass_flags | flags_if)['recall'],
        })

    attack_predictions = predictions[attack_mask]
    multiclass_labels = sorted(set(held_test['label'].tolist()) | set(predictions[attack_mask].tolist()))
    multiclass_confusion = []
    for actual_label in multiclass_labels:
        actual_rows = held_test['label'].to_numpy() == actual_label
        multiclass_confusion.append([
            int(np.sum(actual_rows & (attack_predictions == predicted_label)))
            for predicted_label in multiclass_labels
        ])
    old_outcomes = []
    for predicted, anomalous in zip(attack_predictions, if_attack):
        if predicted != BENIGN_LABEL:
            old_outcomes.append('classified_as_known_attack')
        elif anomalous:
            old_outcomes.append('flagged_as_unfamiliar_anomaly')
        else:
            old_outcomes.append('missed_as_normal')
    outcome_counts = {name: old_outcomes.count(name) for name in (
        'classified_as_known_attack', 'flagged_as_unfamiliar_anomaly', 'missed_as_normal'
    )}

    # SHAP remains attached only to the multi-class RF's predicted-class output.
    explanation_limit = max(1, min(int(explanation_limit), 20))
    representative = []
    for outcome in ('classified_as_known_attack', 'flagged_as_unfamiliar_anomaly', 'missed_as_normal'):
        match = next((i for i, value in enumerate(old_outcomes) if value == outcome), None)
        if match is not None and match not in representative and len(representative) < explanation_limit:
            representative.append(match)
    representative.extend(i for i in range(len(held_test))
                          if i not in representative and len(representative) < explanation_limit)
    shap_top, shap_error = {}, None
    attack_rf_rows = x_rf[np.flatnonzero(attack_mask)]
    if representative:
        try:
            explainer = shap.TreeExplainer(classifier)
            explanation_matrix = attack_rf_rows[representative]
            if hasattr(explanation_matrix, 'toarray'):
                explanation_matrix = explanation_matrix.toarray()
            shap_values = explainer.shap_values(explanation_matrix, check_additivity=False)
            feature_names = fitted['feature_names']
            for local_index, attack_index in enumerate(representative):
                class_index = int(np.where(classifier.classes_ == attack_predictions[attack_index])[0][0])
                row_values = _class_shap_values(
                    shap_values, local_index, class_index, len(classifier.classes_), len(feature_names)
                )
                top_indices = np.argsort(np.abs(row_values))[-5:][::-1]
                shap_top[attack_index] = [
                    {'feature': str(feature_names[i]), 'shap_value': float(row_values[i])}
                    for i in top_indices
                ]
        except Exception as exc:
            shap_error = str(exc)

    details = []
    for attack_index, row in held_test.iterrows():
        eval_index = int(np.flatnonzero(attack_mask)[attack_index])
        details.append({
            'test_row': int(attack_index) + 1,
            'actual_attack_type': row['label'],
            'actual_u2r_type': row['label'] if held_family == 'U2R' else None,
            'multiclass_rf_prediction': str(predictions[eval_index]),
            'random_forest_prediction': str(predictions[eval_index]),
            'random_forest_confidence': float(confidence[eval_index]),
            'binary_rf_attack_score': float(binary_attack_scores[eval_index]),
            'binary_rf_attack_flag': bool(binary_flags[eval_index]),
            'isolation_forest_flag': bool(if_flags[eval_index]),
            'anomaly_score': float(anomaly_scores[eval_index]),
            'multiclass_rf_detected': bool(multiclass_flags[eval_index]),
            'multiclass_rf_plus_iforest_detected': bool((multiclass_flags | if_flags)[eval_index]),
            'binary_rf_plus_iforest_detected': bool((binary_flags | if_flags)[eval_index]),
            'outcome': old_outcomes[attack_index],
            'shap_top_features': shap_top.get(attack_index, []),
        })

    mrf_plus_if_count = detector_metrics['Multi-class RF OR Isolation Forest']['attack_samples_detected']
    binary_count = detector_metrics['Binary Random Forest']['attack_samples_detected']
    return {
        'dataset': 'NSL-KDD', 'held_out_family': held_family,
        'held_out_labels': sorted(held_labels),
        'u2r_subtypes_in_test': sorted(held_test['label'].unique().tolist()) if held_family == 'U2R' else [],
        'held_family_rows_removed_from_training': fitted['held_family_rows_excluded_from_training'],
        'u2r_rows_removed_from_training': fitted['held_family_rows_excluded_from_training'] if held_family == 'U2R' else 0,
        'training_rows_used': fitted['training_rows'],
        'calibration_rows': fitted['calibration_benign_rows'],
        'calibration_rows_excluded_from_rf_training': fitted['calibration_rows_excluded_from_rf_training'],
        'known_labels_trained': fitted['training_labels'],
        'u2r_test_samples': int(len(held_test)), 'test_attack_samples': int(len(held_test)),
        'test_benign_control_rows': int(len(benign_test)),
        'outcome_counts': outcome_counts,
        'iforest_false_alert_budget_percent': target,
        'iforest_calibration_benign_rows': fitted['calibration_benign_rows'],
        'iforest_calibration_false_alert_rate': fitted['calibration_false_alert_rates'][str(target)],
        'binary_rf_calibration_false_alert_rate': fitted['binary_calibration_false_alert_rates'][str(target)],
        'threshold_tradeoff': threshold_tradeoff,
        'individual_detection': detector_metrics,
        'overlap_analysis_binary_rf_vs_if': overlap,
        'misclassification': {
            'multiclass_rf_predicted_benign': int(np.sum(attack_predictions == BENIGN_LABEL)),
            'multiclass_rf_predicted_known_attack_labels': {
                str(label): int(count) for label, count in pd.Series(attack_predictions).value_counts().items()
                if label != BENIGN_LABEL
            },
        },
        'multiclass_rf_confusion_matrix_labels': multiclass_labels,
        'multiclass_rf_confusion_matrix': multiclass_confusion,
        'binary_rf_attack_prediction_rate': float(np.mean(bin_attack)),
        'binary_rf_attack_flagged_samples': int(np.sum(bin_attack)),
        'binary_rf_plus_iforest_detection_rate': float(np.mean(bin_attack | if_attack)),
        'binary_rf_plus_iforest_detected_samples': int(np.sum(bin_attack | if_attack)),
        'binary_rf_plus_iforest_missed_samples': int(np.sum(~(bin_attack | if_attack))),
        'isolation_forest_anomaly_rate': float(np.mean(if_attack)),
        'random_forest_attack_prediction_rate': float(np.mean(attack_predictions != BENIGN_LABEL)),
        'combined_attack_or_anomaly_detection_rate': detector_metrics['Multi-class RF OR Isolation Forest']['recall'],
        'combined_attack_or_anomaly_detected_samples': int(mrf_plus_if_count),
        'mean_random_forest_confidence': float(np.mean(confidence[attack_mask])),
        'shap_explained_samples': len(shap_top), 'shap_explanation_error': shap_error,
        'why_binary_and_multiclass_differ': (
            f'Binary RF detected {binary_count}/{len(held_test)} held-out attacks. '
            f'Multi-class RF + IF detected {mrf_plus_if_count}/{len(held_test)}. '
            'These are different decision paths: Binary RF directly predicts attack vs normal; '
            'the multi-class RF must choose a known attack subtype or normal, and its combined result '
            'adds only the Isolation Forest anomaly flag. Binary RF detections are not included in that combination.'
            ' Earlier counts from other runs or thresholds are not a like-for-like comparison; this panel '
            're-evaluates every path on the same held-out rows and reports independent test false-positive rates. '
            'A high attack recall such as 63/65 alone does not reveal how many benign flows were falsely flagged.'
        ),
        'protocol': (
            f'Train the multi-class RF and binary attack-vs-normal RF on KDDTrain+ with all {held_family} labels excluded. '
            'Hold a normal-only calibration partition out of RF and IF fitting; fit IF preprocessing and IF on normal fit rows only. '
            'Calibrate thresholds on the separate KDDTrain+ normal partition. Evaluate only the selected family plus independent '
            'normal controls from KDDTest+. No held-family test rows are used in fitting or threshold selection.'
        ),
        'interpretation': (
            'Test false-positive rates use KDDTest+ normal controls; attack recall uses only the selected held-out family. '
            'Threshold calibration rates are tuning-set measurements, not final test FPRs. SHAP explains the multi-class Random Forest only; '
            'it does not explain Binary RF or Isolation Forest decisions.'
        ),
        'flows': details,
    }


def evaluate_nsl_kdd_u2r(explanation_limit=10, iforest_fpr_percent=5):
    """Backward-compatible entry point for the detailed U2R family fold."""
    return evaluate_nsl_kdd_family(
        held_family='U2R', explanation_limit=explanation_limit,
        iforest_fpr_percent=iforest_fpr_percent,
    )
