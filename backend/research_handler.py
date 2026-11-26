"""Dataset-isolated, bounded research evaluations; trained project artifacts are never overwritten."""
import io
import json
import os
import tempfile
import threading
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, FunctionTransformer

from backend.data_handler import (DATA_SOURCE, FEATURE_COLUMNS, load_cicids_data,
                                  normalize_attack_name, validate_cicids_labels)

NSL_COLUMNS = [
    'duration', 'protocol_type', 'service', 'flag', 'src_bytes', 'dst_bytes',
    'land', 'wrong_fragment', 'urgent', 'hot', 'num_failed_logins', 'logged_in',
    'num_compromised', 'root_shell', 'su_attempted', 'num_root',
    'num_file_creations', 'num_shells', 'num_access_files', 'num_outbound_cmds',
    'is_host_login', 'is_guest_login', 'count', 'srv_count', 'serror_rate',
    'srv_serror_rate', 'rerror_rate', 'srv_rerror_rate', 'same_srv_rate',
    'diff_srv_rate', 'srv_diff_host_rate', 'dst_host_count', 'dst_host_srv_count',
    'dst_host_same_srv_rate', 'dst_host_diff_srv_rate',
    'dst_host_same_src_port_rate', 'dst_host_srv_diff_host_rate',
    'dst_host_serror_rate', 'dst_host_srv_serror_rate', 'dst_host_rerror_rate',
    'dst_host_srv_rerror_rate', 'label', 'difficulty'
]
NSL_CATEGORICAL = ['protocol_type', 'service', 'flag']
NSL_NUMERIC = [column for column in NSL_COLUMNS[:41] if column not in NSL_CATEGORICAL]

NSL_ATTACK_FAMILIES = {
    'DoS': {'back', 'land', 'neptune', 'pod', 'smurf', 'teardrop', 'mailbomb',
            'apache2', 'processtable', 'udpstorm', 'worm'},
    'Probe': {'satan', 'ipsweep', 'nmap', 'portsweep', 'mscan', 'saint'},
    'R2L': {'guess_passwd', 'ftp_write', 'imap', 'phf', 'multihop', 'warezmaster',
            'warezclient', 'spy', 'xlock', 'xsnoop', 'snmpguess', 'snmpgetattack',
            'httptunnel', 'sendmail', 'named'},
    'U2R': {'buffer_overflow', 'loadmodule', 'perl', 'rootkit', 'sqlattack', 'xterm',
            'ps'},
}
NSL_KDD_SUPPORTED_LABELS = frozenset({'normal'}).union(
    *(labels for labels in NSL_ATTACK_FAMILIES.values())
)


def _validate_nsl_labels(labels, context='NSL-KDD data'):
    normalized = pd.Series(labels).astype('string').str.strip().str.casefold().str.rstrip('.')
    if normalized.isna().any() or normalized.eq('').fillna(False).any():
        raise ValueError(f'{context} contains rows without an attack label.')
    invalid = sorted(set(normalized.dropna()) - NSL_KDD_SUPPORTED_LABELS)
    if invalid:
        shown = ', '.join(repr(label) for label in invalid[:10])
        suffix = ' ...' if len(invalid) > 10 else ''
        raise ValueError(
            f'{context} contains labels incompatible with NSL-KDD: {shown}{suffix}. '
            'Expected normal or a supported NSL-KDD attack label.'
        )
    return normalized


class UploadedDatasetError(ValueError):
    """Upload failure with a stable category for API clients and logs."""
    def __init__(self, category, message):
        super().__init__(message)
        self.category = category


def _upload_error_category(error):
    message = str(error).casefold()
    if 'emptydataerror' in message or 'no columns to parse' in message:
        return 'empty_dataset'
    if ('missing label' in message or ('missing' in message and 'label column' in message)
            or ('missing the required label column' in message)
            or 'without an attack label' in message or 'without a label' in message):
        return 'missing_label_column' if 'column' in message else 'invalid_values'
    if ('missing required columns' in message or ('missing' in message and 'features' in message)):
        return 'missing_required_features'
    if 'incompatible with cicids' in message or 'incompatible with nsl-kdd' in message:
        return 'unsupported_label'
    if 'schema' in message or 'fields' in message or 'select nsl-kdd' in message or 'format' in message:
        return 'incorrect_dataset_format'
    if 'empty' in message or 'no rows' in message:
        return 'empty_dataset'
    if any(token in message for token in ('missing or nonnumeric', 'infinite', 'non-finite', 'invalid value')):
        return 'invalid_values'
    return 'preprocessing_failure'
LOAFO_HISTORY_PATH = Path(__file__).resolve().parent.parent / 'data' / 'research_results' / 'loafo_runs.json'
_LOAFO_HISTORY_LOCK = threading.Lock()
MAX_SAVED_LOAFO_RUNS = 25


def _nsl_family(label):
    name = str(label).strip().lower().rstrip('.')
    if name == 'normal':
        return 'BENIGN'
    for family, labels in NSL_ATTACK_FAMILIES.items():
        if name in labels:
            return family
    return 'Other'


def _cicids_family(label):
    name = normalize_attack_name(label).casefold().replace('\u2013', '-').replace('\u2014', '-')
    if name == 'benign':
        return 'BENIGN'
    if 'ddos' in name or name.startswith('dos ') or name.startswith('dos-') or name == 'dos':
        return 'DDoS' if 'ddos' in name else 'DoS'
    if 'portscan' in name or name == 'port scan':
        # Keep the CICIDS-2017 name; 'Probe' is an NSL-KDD family label.
        return 'PortScan'
    if 'web attack' in name or 'webattack' in name:
        return 'Web Attack'
    if any(token in name for token in ('patator', 'brute force', 'bruteforce')):
        return 'Brute Force'
    if 'infiltration' in name:
        return 'Infiltration'
    if name == 'bot' or 'botnet' in name:
        return 'Botnet'
    if 'heartbleed' in name:
        return 'Heartbleed'
    if name:
        return f'Other: {normalize_attack_name(label)}'
    return 'Other'


def _find_nsl_paths():
    root = Path(__file__).resolve().parent.parent
    downloads = Path.home() / 'Downloads'
    candidates = [
        root / 'data' / 'NSL-KDD',
        downloads / 'datasets 2' / 'datasets' / 'NSL-KDD',
        downloads / 'NSL-KDD',
    ]
    train_path = os.environ.get('IDS_NSL_KDD_TRAIN_PATH', '').strip()
    test_path = os.environ.get('IDS_NSL_KDD_TEST_PATH', '').strip()
    train = Path(train_path).expanduser() if train_path else None
    test = Path(test_path).expanduser() if test_path else None
    if train is None or not train.is_file():
        train = next((folder / 'KDDTrain+.txt' for folder in candidates
                      if (folder / 'KDDTrain+.txt').is_file()), None)
    if test is None or not test.is_file():
        test = next((folder / 'KDDTest+.txt' for folder in candidates
                     if (folder / 'KDDTest+.txt').is_file()), None)
    return train, test


def dataset_availability():
    train, test = _find_nsl_paths()
    return {
        'CICIDS2017': {'available': bool(os.path.exists(DATA_SOURCE)), 'source': 'configured CICIDS2017 source'},
        'NSL-KDD': {'available': bool(train and test), 'source': 'KDDTrain+ and KDDTest+' if train and test else 'not configured'},
    }


def _read_nsl_csv(source, context='NSL-KDD CSV', max_rows=None):
    """Read headered or headerless NSL-KDD exports with or without difficulty."""
    try:
        frame = pd.read_csv(source, low_memory=False, nrows=max_rows)
    except Exception as exc:
        raise ValueError(f'Could not read {context}: {exc}') from exc
    original_columns = [str(column).lstrip('\ufeff').strip() for column in frame.columns]
    normalized_columns = [column.casefold() for column in original_columns]
    nsl_features = set(NSL_COLUMNS[:41])
    header_feature_matches = nsl_features.intersection(normalized_columns)
    required = NSL_COLUMNS[:41] + ['label']
    if len(header_feature_matches) >= 20:
        if 'label' not in normalized_columns and 'attack' not in normalized_columns:
            raise ValueError(f'{context} is missing the required NSL-KDD label column (label or attack).')
        if 'label' not in normalized_columns:
            normalized_columns[normalized_columns.index('attack')] = 'label'
        missing = sorted(nsl_features - set(normalized_columns))
        if missing:
            raise ValueError(f'{context} is missing required NSL-KDD features: {missing}')
        if len(set(normalized_columns)) != len(normalized_columns):
            raise ValueError(f'{context} has duplicate column names after case/whitespace normalization.')
        frame.columns = normalized_columns
        frame = frame[required].copy()
    else:
        frame = None

    if frame is None:
        try:
            # The caller may pass an in-memory upload stream; the header probe
            # above consumed it, so rewind before parsing headerless rows.
            if hasattr(source, 'seek'):
                source.seek(0)
            raw = pd.read_csv(source, header=None, skipinitialspace=True,
                              low_memory=False, nrows=max_rows)
        except Exception as exc:
            raise ValueError(f'Could not read headerless {context}: {exc}') from exc
        if raw.shape[1] not in (42, 43):
            raise ValueError(
                f'{context} must contain 42 or 43 comma-separated fields; found {raw.shape[1]}.'
            )
        raw.columns = NSL_COLUMNS[:raw.shape[1]]
        first = raw.iloc[0].astype(str).str.strip().str.casefold() if len(raw) else pd.Series(dtype=str)
        header_row = (
            first.get('duration') == 'duration'
            and first.get('protocol_type') == 'protocol_type'
            and first.get('service') == 'service'
            and first.get('flag') == 'flag'
            and first.get('label') in {'label', 'attack'}
        )
        if header_row:
            raw = raw.iloc[1:].copy()
        frame = raw[NSL_COLUMNS[:41] + ['label']].copy()

    if frame.empty:
        raise ValueError(f'{context} contains no data rows.')

    frame['original_label'] = frame['label'].astype('string')
    frame['label'] = _validate_nsl_labels(frame['label'], context=context)
    for column in NSL_CATEGORICAL:
        values = frame[column].astype('string').str.strip().str.lower()
        frame[column] = values.mask(values.eq('') | values.eq('nan'), np.nan)
    for column in NSL_NUMERIC:
        frame[column] = pd.to_numeric(frame[column], errors='coerce')
    frame.replace([np.inf, -np.inf], np.nan, inplace=True)
    return frame.reset_index(drop=True)


def _read_nsl_file(path):
    if not Path(path).is_file():
        raise FileNotFoundError(f'NSL-KDD data file not found: {path}')
    frame = _read_nsl_csv(path, context=f'NSL-KDD data file {Path(path).name}')
    frame['family'] = frame['label'].map(_nsl_family)
    return frame


def _cap_by_group(frame, group_column, cap, seed=42):
    parts = [part.sample(n=cap, random_state=seed) if len(part) > cap else part
             for _, part in frame.groupby(group_column, sort=True)]
    return pd.concat(parts, ignore_index=True) if parts else frame.iloc[:0].copy()


def _cap_family_rows(frame, label_column, cap, seed=42):
    """Cap a grouped family in total while keeping raw CICIDS labels represented."""
    cap = max(1, int(cap))
    if len(frame) <= cap:
        return frame.reset_index(drop=True)
    groups = list(frame.groupby(label_column, sort=True))
    if cap < len(groups):
        return frame.sample(n=cap, random_state=seed).reset_index(drop=True)

    ideals = {label: cap * len(rows) / len(frame) for label, rows in groups}
    allocation = {
        label: min(len(rows), max(1, int(np.floor(ideals[label]))))
        for label, rows in groups
    }
    while sum(allocation.values()) < cap:
        candidates = [(ideals[label] - allocation[label], str(label), label)
                      for label, rows in groups if allocation[label] < len(rows)]
        if not candidates:
            break
        _, _, label = max(candidates)
        allocation[label] += 1
    while sum(allocation.values()) > cap:
        candidates = [(ideals[label] - allocation[label], str(label), label)
                      for label, rows in groups if allocation[label] > 1]
        if not candidates:
            break
        _, _, label = min(candidates)
        allocation[label] -= 1

    parts = [rows.sample(n=allocation[label], random_state=seed)
             for label, rows in groups if allocation[label]]
    return pd.concat(parts, ignore_index=True).sample(
        frac=1.0, random_state=seed
    ).reset_index(drop=True)


def _split_attack_labels(frame, target_column, held_family):
    known = frame[(frame['family'] != 'BENIGN') & (frame['family'] != held_family)]
    training_parts = []
    validation_parts = []
    for _, rows in known.groupby(target_column, sort=True):
        rows = rows.sample(frac=1.0, random_state=42)
        cut = max(1, int(len(rows) * 0.8))
        training_parts.append(rows.iloc[:cut])
        validation_parts.append(rows.iloc[cut:])
    train_attacks = pd.concat(training_parts) if training_parts else known.iloc[:0]
    val_attacks = pd.concat(validation_parts) if validation_parts else known.iloc[:0]
    return train_attacks, val_attacks


def _split_benign(frame):
    benign = frame[frame['family'] == 'BENIGN'].sample(frac=1.0, random_state=73)
    if len(benign) < 15:
        raise ValueError('At least 15 normal rows are required for train/calibration/FPR partitions.')
    n_train = max(1, int(len(benign) * 0.6))
    n_calibration = max(1, int(len(benign) * 0.2))
    train = benign.iloc[:n_train]
    calibration = benign.iloc[n_train:n_train + n_calibration]
    fpr_control = benign.iloc[n_train + n_calibration:]
    if fpr_control.empty:
        fpr_control = calibration.iloc[-1:]
    return train, calibration, fpr_control


def _feature_fingerprints(frame, features):
    """Stable row keys used only to prevent exact-flow leakage across splits."""
    if frame.empty:
        return pd.Series(index=frame.index, dtype='uint64')
    normalized = frame[features].copy()
    for column in normalized.columns:
        if pd.api.types.is_numeric_dtype(normalized[column]):
            normalized[column] = pd.to_numeric(normalized[column], errors='coerce')
    return pd.util.hash_pandas_object(normalized, index=False, categorize=True)


def _remove_evaluation_duplicates(frame, evaluation_frame, features):
    """Remove training-source rows whose feature vectors occur in evaluation."""
    evaluation_keys = set(_feature_fingerprints(evaluation_frame, features).tolist())
    keys = _feature_fingerprints(frame, features)
    overlap = keys.isin(evaluation_keys)
    return frame.loc[~overlap].copy(), int(overlap.sum())


def _make_preprocessor(dataset, train_features, scale_numeric=False):
    if dataset == 'NSL-KDD':
        numeric_steps = [('imputer', SimpleImputer(strategy='median'))]
        if scale_numeric:
            numeric_steps.append(('scaler', StandardScaler()))
        return ColumnTransformer([
            ('numeric', Pipeline(numeric_steps), NSL_NUMERIC),
            ('categorical', Pipeline([
                ('imputer', SimpleImputer(strategy='most_frequent')),
                ('encoder', OneHotEncoder(handle_unknown='ignore')),
            ]), NSL_CATEGORICAL),
        ], remainder='drop')
    return StandardScaler() if scale_numeric else FunctionTransformer(validate=False)


def _evaluate_fold(dataset, fit_frame, test_frame, attack_target, held_family,
                   max_attack_rows, external_benign_control=False):
    held = test_frame[test_frame['family'] == held_family]
    if held.empty:
        return None
    held_source_count = len(held)
    held = _cap_family_rows(held, attack_target, max_attack_rows)
    held_after_cap_count = len(held)
    target = 'label' if dataset == 'NSL-KDD' else 'Label'
    benign_label = 'normal' if dataset == 'NSL-KDD' else 'BENIGN'
    features = NSL_COLUMNS[:41] if dataset == 'NSL-KDD' else FEATURE_COLUMNS
    # Make each attack flow count once and keep benign controls disjoint from
    # held-family feature vectors. These same samples are scored by all models.
    held = held.loc[~_feature_fingerprints(held, features).duplicated()].copy()
    if external_benign_control:
        normal_control = test_frame[test_frame['family'] == 'BENIGN'].copy()
    else:
        _, _, normal_control = _split_benign(fit_frame)
        normal_control = normal_control.copy()
    control_count_before_dedup = len(normal_control)
    control_keys = _feature_fingerprints(normal_control, features)
    held_keys = set(_feature_fingerprints(held, features).tolist())
    normal_control = normal_control.loc[~control_keys.isin(held_keys)]
    normal_control = normal_control.loc[~_feature_fingerprints(normal_control, features).duplicated()].copy()
    control_count_after_dedup = len(normal_control)
    if len(normal_control) > 1000:
        normal_control = normal_control.sample(n=1000, random_state=47)
    evaluation = pd.concat([held, normal_control], ignore_index=True)
    fit_frame, purged_training_duplicates = _remove_evaluation_duplicates(fit_frame, evaluation, features)
    normal_train, normal_calibration, _ = _split_benign(fit_frame)
    train_attacks, validation_attacks = _split_attack_labels(fit_frame, attack_target, held_family)
    held_rows_in_fit_source = int((fit_frame['family'] == held_family).sum())
    if (train_attacks['family'] == held_family).any() or (validation_attacks['family'] == held_family).any():
        raise RuntimeError(f'Leakage guard failed: {held_family} rows entered a fit/validation split.')
    if train_attacks.empty:
        return None
    train = pd.concat([normal_train, train_attacks], ignore_index=True)
    preprocessor = _make_preprocessor(dataset, train[features])
    try:
        X_train = preprocessor.fit_transform(train[features])
        X_held = preprocessor.transform(held[features])
        X_calibration = preprocessor.transform(normal_calibration[features])
        X_control = preprocessor.transform(normal_control[features])
    except Exception as exc:
        raise ValueError(f'Preprocessing failure for {dataset}: {exc}') from exc
    y_train = train[target].astype(str).to_numpy()

    classifier = RandomForestClassifier(
        n_estimators=100, class_weight='balanced_subsample', random_state=42,
        n_jobs=2, min_samples_leaf=1,
    )
    try:
        classifier.fit(X_train, y_train)
    except Exception as exc:
        raise ValueError(f'Model compatibility failure for multiclass Random Forest: {exc}') from exc

    # A binary RF learns attack-vs-normal patterns across known attack families,
    # which can transfer better when the held-out subtype is entirely unseen.
    binary_targets = (train['family'].to_numpy() != 'BENIGN').astype(int)
    binary_classifier = RandomForestClassifier(
        n_estimators=100, class_weight='balanced_subsample', random_state=43,
        n_jobs=2, min_samples_leaf=1,
    )
    try:
        binary_classifier.fit(X_train, binary_targets)
    except Exception as exc:
        raise ValueError(f'Model compatibility failure for binary Random Forest: {exc}') from exc
    attack_class_index = int(np.flatnonzero(binary_classifier.classes_ == 1)[0])
    binary_calibration_scores = binary_classifier.predict_proba(X_calibration)[:, attack_class_index]
    binary_threshold = float(np.quantile(binary_calibration_scores, 0.95))

    # Isolation Forest has its own normal-only preprocessing fit as well as a
    # normal-only detector fit; attack statistics/categories never shape IF.
    if_preprocessor = _make_preprocessor(dataset, normal_train[features], scale_numeric=True)
    try:
        X_if_train = if_preprocessor.fit_transform(normal_train[features])
        X_if_held = if_preprocessor.transform(held[features])
        X_if_calibration = if_preprocessor.transform(normal_calibration[features])
        X_if_control = if_preprocessor.transform(normal_control[features])
    except Exception as exc:
        raise ValueError(f'Preprocessing failure for Isolation Forest: {exc}') from exc
    detector = IsolationForest(n_estimators=100, contamination='auto', random_state=42, n_jobs=2)
    try:
        detector.fit(X_if_train)
    except Exception as exc:
        raise ValueError(f'Model compatibility failure for Isolation Forest: {exc}') from exc

    # Threshold is set only from normal calibration rows; the held-out attack fold
    # is not used for threshold choice, early stopping, or other tuning.
    calibration_scores = detector.decision_function(X_if_calibration)
    threshold = float(np.quantile(calibration_scores, 0.05))
    rf_labels = classifier.predict(X_held)
    rf_detected = rf_labels != benign_label
    binary_scores_held = binary_classifier.predict_proba(X_held)[:, attack_class_index]
    binary_detected = binary_scores_held > binary_threshold
    if_scores = detector.decision_function(X_if_held)
    if_detected = if_scores < threshold
    combined_rf_if = rf_detected | if_detected
    combined = rf_detected | binary_detected | if_detected

    benign_labels = classifier.predict(X_control)
    binary_scores_control = binary_classifier.predict_proba(X_control)[:, attack_class_index]
    binary_rf_operating_points = []
    for target_fpr_percent in (1, 5):
        target_fpr = target_fpr_percent / 100
        binary_point_threshold = float(np.quantile(binary_calibration_scores, 1 - target_fpr))
        attack_flags = binary_scores_held > binary_point_threshold
        control_flags = binary_scores_control > binary_point_threshold
        tp = int(np.sum(attack_flags))
        fn = int(len(attack_flags) - tp)
        fp = int(np.sum(control_flags))
        tn = int(len(control_flags) - fp)
        recall = tp / (tp + fn) if tp + fn else 0.0
        test_fpr = fp / (fp + tn) if fp + tn else None
        precision = tp / (tp + fp) if tp + fp else 0.0
        prevalence_precision = (
            recall * 0.05 / (recall * 0.05 + test_fpr * 0.95)
            if test_fpr is not None and recall * 0.05 + test_fpr * 0.95 else 0.0
        )
        calibration_fp = int(np.sum(binary_calibration_scores > binary_point_threshold))
        binary_rf_operating_points.append({
            'target_false_positive_rate_percent': target_fpr_percent,
            'threshold': binary_point_threshold,
            'calibration_rows': int(len(binary_calibration_scores)),
            'calibration_false_positives': calibration_fp,
            'calibration_false_positive_rate': calibration_fp / len(binary_calibration_scores),
            'test_attack_samples': int(len(attack_flags)),
            'test_benign_control_samples': int(len(control_flags)),
            'true_positive': tp, 'false_negative': fn,
            'false_positive': fp, 'true_negative': tn,
            'test_false_positive_rate': test_fpr,
            'test_recall': recall,
            'test_precision_at_sample_ratio': precision,
            'precision_at_95pct_benign': prevalence_precision,
        })
    binary_control_detected = binary_scores_control > binary_threshold
    benign_if = detector.decision_function(X_if_control) < threshold
    controls = {
        'Random Forest': benign_labels != benign_label,
        'Binary Random Forest': binary_control_detected,
        'Isolation Forest': benign_if,
        'Multi-class RF OR Isolation Forest': (benign_labels != benign_label) | benign_if,
        'All detectors OR': (benign_labels != benign_label) | binary_control_detected | benign_if,
    }
    truths = np.concatenate([np.zeros(len(normal_control), dtype=int), np.ones(len(held), dtype=int)])
    detectors = {
        'Random Forest': np.concatenate([controls['Random Forest'].astype(int), rf_detected.astype(int)]),
        'Binary Random Forest': np.concatenate([controls['Binary Random Forest'].astype(int), binary_detected.astype(int)]),
        'Isolation Forest': np.concatenate([controls['Isolation Forest'].astype(int), if_detected.astype(int)]),
        'Multi-class RF OR Isolation Forest': np.concatenate([controls['Multi-class RF OR Isolation Forest'].astype(int), combined_rf_if.astype(int)]),
        'All detectors OR': np.concatenate([controls['All detectors OR'].astype(int), combined.astype(int)]),
    }
    metrics = {}
    for name, predictions in detectors.items():
        tn, fp, fn, tp = confusion_matrix(truths, predictions, labels=[0, 1]).ravel()
        precision = float(tp / (tp + fp)) if tp + fp else 0.0
        recall = float(tp / (tp + fn)) if tp + fn else 0.0
        f1 = float(2 * precision * recall / (precision + recall)) if precision + recall else 0.0
        metrics[name] = {
            'attack_detection_rate': recall, 'detection_rate': recall,
            'recall': recall, 'precision': precision,
            'f1': f1, 'accuracy': float((tp + tn) / len(truths)),
            'false_positive_rate': float(fp / (fp + tn)) if fp + tn else None,
            'false_negative_rate': float(fn / (fn + tp)) if fn + tp else None,
            'confusion_matrix_labels': ['benign_control', 'held_out_attack'],
            'confusion_matrix': [[int(tn), int(fp)], [int(fn), int(tp)]],
            'true_negative': int(tn), 'false_positive': int(fp),
            'false_negative': int(fn), 'true_positive': int(tp),
            'attack_samples': int(len(held)), 'benign_control_samples': int(len(normal_control)),
        }
    misclassified = Counter(str(value) for value in rf_labels)
    misclassified.pop(benign_label, None)
    missed_as_benign = int(np.sum(rf_labels == benign_label))
    return {
        'held_out_family': held_family,
        'test_attack_samples': int(len(held)),
        'training_rows': int(len(train)),
        'excluded_from_all_fit_and_tuning': True,
        'split_audit': {
            'held_family_rows_present_in_source': held_rows_in_fit_source,
            'held_family_rows_in_training': int((train['family'] == held_family).sum()),
            'held_family_rows_in_attack_validation': int((validation_attacks['family'] == held_family).sum()),
            'held_family_rows_in_threshold_calibration': 0,
            'attack_validation_rows_not_used_for_threshold_tuning': int(len(validation_attacks)),
            'hyperparameter_tuning_used_held_family_rows': False,
            'held_family_rows_used_for_training_or_tuning': 0,
            'exact_feature_duplicate_rows_purged_from_training_source': purged_training_duplicates,
            'attack_rows_omitted_by_family_cap': int(held_source_count - held_after_cap_count),
            'held_attack_duplicate_rows_removed_from_evaluation': int(held_after_cap_count - len(held)),
            'held_family_label_counts_tested': {
                str(label): int(count)
                for label, count in held[attack_target].value_counts().sort_index().items()
            },
            'benign_control_duplicate_or_attack_overlap_rows_removed': int(control_count_before_dedup - control_count_after_dedup),
            'evaluation_feature_vectors_unique': True,
            'evaluation_feature_vectors_overlap_training': False,
            'benign_control_source': (
                'official_test_file' if dataset == 'NSL-KDD' and external_benign_control
                else 'uploaded_csv' if external_benign_control
                else 'reserved_training_source_partition'
            ),
            'benign_control_source_independent_of_training_file': bool(
                dataset == 'NSL-KDD' and external_benign_control
                or external_benign_control and dataset == 'CICIDS2017'
            ),
            'benign_control_collection_independence_verified': False,
        },
        'rf_only': metrics['Random Forest'],
        'binary_rf_only': metrics['Binary Random Forest'],
        'if_only': metrics['Isolation Forest'],
        'combined_rf_if': metrics['Multi-class RF OR Isolation Forest'],
        'combined_binary_rf_if': metrics['All detectors OR'],
        # Legacy keys remain available for the existing dashboard and saved-run reader.
        'random_forest': metrics['Random Forest'],
        'binary_random_forest': metrics['Binary Random Forest'],
        'isolation_forest': metrics['Isolation Forest'],
        'combined': metrics['All detectors OR'],
        'binary_rf_operating_points': binary_rf_operating_points,
        'binary_rf_calibration': {
            'target_false_positive_rate': 0.05,
            'calibration_rows': int(len(normal_calibration)),
            'threshold': binary_threshold,
            'calibration_false_positive_rate': float(np.mean(binary_calibration_scores > binary_threshold)),
        },
        'random_forest_misclassification': {
            'predicted_benign': missed_as_benign,
            'predicted_as_known_attack': dict(misclassified),
        },
        'iforest_threshold_calibration': {
            'target_false_positive_rate': 0.05,
            'calibration_rows': int(len(normal_calibration)),
            'independent_benign_control_rows': int(len(normal_control)),
        },
    }


def evaluate_loafo(dataset: str, max_attack_rows: int = 500):
    """Evaluate each available attack family in a dataset-specific LOAFO loop."""
    dataset = dataset.upper().replace('_', '-')
    if dataset in {'CICIDS', 'CICIDS2017', 'CICIDS-2017'}:
        dataset = 'CICIDS2017'
        if not os.path.exists(DATA_SOURCE):
            return {'dataset': dataset, 'available': False, 'reason': 'CICIDS2017 source is not configured.'}
        frame = load_cicids_data(source=DATA_SOURCE, max_rows=100000)
        frame['family'] = frame['Label'].map(_cicids_family)
        target = 'Label'
        # Bound per actual label, then preserve the mapping from actual CICIDS labels to groups.
        frame = _cap_by_group(frame, target, 5000)
    elif dataset == 'NSL-KDD':
        train_path, test_path = _find_nsl_paths()
        if not train_path or not test_path:
            return {'dataset': dataset, 'available': False,
                    'reason': 'Configure IDS_NSL_KDD_TRAIN_PATH and IDS_NSL_KDD_TEST_PATH in .env, or place KDDTrain+ and KDDTest+ under Downloads/datasets 2/datasets/NSL-KDD.'}
        # Preserve the official NSL-KDD train/test boundary. The train file is the
        # only source for model fitting and normal calibration; the official test
        # file supplies the held-family attack rows and independent benign controls.
        train_frame = _read_nsl_file(train_path)
        test_frame = _read_nsl_file(test_path)
        train_frame['split'] = 'train_source'
        test_frame['split'] = 'test_source'
        frame = pd.concat([train_frame, test_frame], ignore_index=True)
        # Fit and calibration splits for each fold are made from KDDTrain+ only.
        # KDDTest+ is reserved for evaluation; held attacks are selected there.
        frame.attrs['official_train_source'] = train_frame
        frame.attrs['official_test_source'] = test_frame
        target = 'label'
    else:
        raise ValueError('Dataset must be CICIDS2017 or NSL-KDD.')

    if dataset == 'NSL-KDD':
        fit_frame = frame.attrs['official_train_source']
        test_frame = frame.attrs['official_test_source']
        # LOAFO folds are driven by actual held-out labels in KDDTest+, not by
        # whether that family happened to appear in KDDTrain+.
        families = sorted(set(test_frame['family']) - {'BENIGN', 'Other'})
    else:
        fit_frame = frame
        test_frame = frame
        families = sorted(set(frame['family']) - {'BENIGN', 'Other'})
    results = []
    for family in families:
        if dataset == 'NSL-KDD':
            held = test_frame[test_frame['family'] == family]
        else:
            held = test_frame[test_frame['family'] == family]
        if held.empty:
            continue
        try:
            result = _evaluate_fold(dataset, fit_frame, test_frame, target, family,
                                    max_attack_rows=max(1, min(int(max_attack_rows), 1000)),
                                    external_benign_control=(dataset == 'NSL-KDD'))
        except ValueError as exc:
            result = {'held_out_family': family, 'available': False, 'reason': str(exc)}
        if result:
            results.append(result)
    return {
        'dataset': dataset,
        'available': True,
        'source_rows_loaded': int(len(frame)),
        'family_mapping': ({str(label): _cicids_family(label) for label in sorted(frame['Label'].unique())}
                           if dataset == 'CICIDS2017' else
                           {str(label): _nsl_family(label) for label in sorted(frame['label'].unique())}),
        'method': ('Leave one complete attack family out. Multi-class and binary Random Forests are fit on benign plus other known attack labels. Binary RF thresholds targeting 1% and 5% calibration FPR, and the Isolation Forest threshold, use separate normal calibration rows only. Isolation Forest is fit only on training normal rows. Every held-family test row is excluded from model fitting, threshold calibration, and hyperparameter tuning.'
                   if dataset == 'NSL-KDD' else
                   'Leave one complete attack family out. Multi-class and binary Random Forests are fit on benign plus other known attack labels. Binary RF thresholds target 1% and 5% calibration FPR using normal calibration rows, then report realized FPR on independent benign controls. Isolation Forest is fit only on training normal rows; its threshold is calibrated on normal rows and measured on independent benign controls. Every held-family test row is excluded from model fitting, attack validation, threshold calibration, and hyperparameter tuning.'),
        'configurations': {
            'rf_only': 'Multiclass Random Forest only.',
            'binary_rf_only': 'Binary Random Forest only (experimental).',
            'if_only': 'Isolation Forest only.',
            'combined_rf_if': 'Multiclass Random Forest OR Isolation Forest; binary RF is excluded.',
            'combined_binary_rf_if': 'Multiclass RF OR binary RF OR Isolation Forest; reported independently.',
        },
        'combined_decision_rule': 'Production architecture: multiclass Random Forest OR Isolation Forest. The separate combined_binary_rf_if experiment also includes binary Random Forest.',
        'false_positive_note': 'False-positive rates use the separately reported benign control split; attack recall uses only the selected held-out family. CICIDS2017 controls are a reserved partition of the same source; NSL-KDD controls come from KDDTest+. The datasets are not combined.',
        'benign_control_independence_note': (
            'Controls come from official KDDTest+, separate from KDDTrain+. Exact feature-vector duplicates shared with training/calibration are purged; independent capture provenance cannot be verified.'
            if dataset == 'NSL-KDD' else
            'Controls are a reserved partition of the configured CICIDS2017 source, not an independent capture. Exact feature-vector duplicates shared with fitting/calibration are purged.'
        ),
        'results': results,
    }


def _summarize_loafo(results):
    """Aggregate fold confusion counts, then derive rates from the totals."""
    available = [item for item in results if item.get('available', True)]
    summary = {
        'total_attack_samples_tested': int(sum(item.get('test_attack_samples', 0) for item in available)),
        'models': {},
    }
    configurations = {
        'rf_only': ('rf_only', 'random_forest'),
        'binary_rf_only': ('binary_rf_only', 'binary_random_forest'),
        'if_only': ('if_only', 'isolation_forest'),
        'combined_rf_if': ('combined_rf_if',),
        'combined_binary_rf_if': ('combined_binary_rf_if', 'combined'),
    }
    for key, legacy_keys in configurations.items():
        tn = fp = fn = tp = 0
        for fold in available:
            metric_key = next((candidate for candidate in (key, *legacy_keys) if candidate in fold), None)
            if metric_key is None:
                continue
            matrix = fold[metric_key].get('confusion_matrix', [[0, 0], [0, 0]])
            tn += int(matrix[0][0]); fp += int(matrix[0][1])
            fn += int(matrix[1][0]); tp += int(matrix[1][1])
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        false_positive_rate = fp / (fp + tn) if fp + tn else None
        precision_at_95pct_benign = (
            recall * 0.05 / (recall * 0.05 + false_positive_rate * 0.95)
            if false_positive_rate is not None and recall * 0.05 + false_positive_rate * 0.95 else 0.0
        )
        summary['models'][key] = {
            'attack_samples_tested': tp + fn,
            'correctly_detected': tp,
            'missed': fn,
            'false_positives': fp,
            'benign_control_samples': tn + fp,
            'detection_rate': recall, 'recall': recall,
            'precision': precision,
            'precision_at_95pct_benign': precision_at_95pct_benign,
            'f1': 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
            'accuracy': (tn + tp) / (tn + fp + fn + tp) if tn + fp + fn + tp else 0.0,
            'false_positive_rate': fp / (fp + tn) if fp + tn else None,
            'false_negative_rate': fn / (fn + tp) if fn + tp else None,
            'confusion_matrix': [[tn, fp], [fn, tp]],
            'confusion_matrix_labels': ['benign_control', 'held_out_attack'],
        }
    # Preserve summary keys consumed by current UI and previously saved runs.
    for legacy, canonical in {
        'random_forest': 'rf_only', 'binary_random_forest': 'binary_rf_only',
        'isolation_forest': 'if_only', 'combined': 'combined_binary_rf_if',
    }.items():
        summary['models'][legacy] = summary['models'][canonical]
    operating_points = []
    for target_fpr_percent in (1, 5):
        points = [
            point for fold in available
            for point in fold.get('binary_rf_operating_points', [])
            if point.get('target_false_positive_rate_percent') == target_fpr_percent
        ]
        if not points:
            continue
        tn = sum(point['true_negative'] for point in points)
        fp = sum(point['false_positive'] for point in points)
        fn = sum(point['false_negative'] for point in points)
        tp = sum(point['true_positive'] for point in points)
        calibration_rows = sum(point['calibration_rows'] for point in points)
        calibration_fp = sum(point['calibration_false_positives'] for point in points)
        recall = tp / (tp + fn) if tp + fn else 0.0
        test_fpr = fp / (fp + tn) if fp + tn else None
        precision = tp / (tp + fp) if tp + fp else 0.0
        prevalence_precision = (
            recall * 0.05 / (recall * 0.05 + test_fpr * 0.95)
            if test_fpr is not None and recall * 0.05 + test_fpr * 0.95 else 0.0
        )
        operating_points.append({
            'target_false_positive_rate_percent': target_fpr_percent,
            'calibration_rows': calibration_rows,
            'calibration_false_positive_rate': calibration_fp / calibration_rows if calibration_rows else None,
            'test_attack_samples': tp + fn,
            'test_benign_control_samples': tn + fp,
            'true_positive': tp, 'false_negative': fn,
            'false_positive': fp, 'true_negative': tn,
            'test_false_positive_rate': test_fpr,
            'test_recall': recall,
            'test_precision_at_sample_ratio': precision,
            'precision_at_95pct_benign': prevalence_precision,
            'fold_thresholds': [point['threshold'] for point in points],
        })
    summary['binary_rf_operating_points'] = operating_points
    return summary



MAX_LOAFO_UPLOAD_BYTES = 25 * 1024 * 1024
MAX_LOAFO_UPLOAD_ROWS = 100_000


def _read_uploaded_loafo_csv(csv_bytes, dataset):
    """Parse a labeled evaluation CSV into the dataset-specific LOAFO schema."""
    try:
        frame = pd.read_csv(io.BytesIO(csv_bytes), low_memory=False,
                            nrows=MAX_LOAFO_UPLOAD_ROWS + 1, encoding='utf-8-sig')
    except Exception as exc:
        raise ValueError(f'Could not read uploaded CSV: {exc}') from exc
    frame.columns = [str(column).lstrip('\ufeff').strip() for column in frame.columns]
    if len(frame) > MAX_LOAFO_UPLOAD_ROWS:
        raise ValueError(f'Uploaded CSV exceeds the {MAX_LOAFO_UPLOAD_ROWS:,}-row limit.')
    if frame.columns.duplicated().any():
        raise ValueError('Uploaded CSV contains duplicate column names.')

    if dataset == 'NSL-KDD':
        frame = _read_nsl_csv(io.BytesIO(csv_bytes), context='Uploaded NSL-KDD CSV',
                               max_rows=MAX_LOAFO_UPLOAD_ROWS + 1)
        frame['family'] = frame['label'].map(_nsl_family)
        return frame.reset_index(drop=True), NSL_COLUMNS[:41], 'label'

    required = FEATURE_COLUMNS + ['Label']
    normalized_upload_columns = {str(column).casefold() for column in frame.columns}
    nsl_features = {column.casefold() for column in NSL_COLUMNS[:41]}
    if (nsl_features.issubset(normalized_upload_columns)
            and bool(normalized_upload_columns & {'label', 'attack'})):
        raise ValueError('This CSV uses the NSL-KDD schema. Select NSL-KDD in the Dataset field before uploading it.')
    header_lookup = {}
    for column in frame.columns:
        key = column.casefold()
        if key in header_lookup:
            raise ValueError(f'Uploaded CICIDS2017 CSV has duplicate column names after whitespace/case normalization: {column}')
        header_lookup[key] = column
    missing = [column for column in required if column.casefold() not in header_lookup]
    if 'label' in [column.casefold() for column in missing]:
        raise ValueError('CICIDS2017 CSV is missing the required Label column.')
    if missing:
        raise ValueError(f'CICIDS2017 CSV is missing required features: {missing}')
    frame = frame[[header_lookup[column.casefold()] for column in required]].copy()
    frame.columns = required
    frame['original_label'] = frame['Label'].astype('string')
    for column in FEATURE_COLUMNS:
        frame[column] = pd.to_numeric(frame[column], errors='coerce')
    frame['Label'] = validate_cicids_labels(
        frame['Label'], context='Uploaded CICIDS2017 CSV'
    )
    frame.replace([np.inf, -np.inf], np.nan, inplace=True)
    invalid = frame[FEATURE_COLUMNS].isna().any(axis=1)
    if invalid.any():
        columns = [column for column in FEATURE_COLUMNS if frame[column].isna().any()]
        raise ValueError(f'CICIDS2017 upload has {int(invalid.sum())} rows with missing or nonnumeric feature values in: {columns[:12]}')
    if frame['Label'].isna().any() or frame['Label'].eq('').any():
        raise ValueError('Uploaded CICIDS2017 CSV contains rows without an attack label.')
    if frame.empty:
        raise ValueError('Uploaded CICIDS2017 CSV contains no data rows.')
    frame['family'] = frame['Label'].map(_cicids_family)
    return frame.reset_index(drop=True), FEATURE_COLUMNS, 'Label'


def evaluate_uploaded_loafo(dataset, csv_bytes, filename, max_attack_rows=500):
    """Evaluate uploaded labeled rows against configured training data with each uploaded family excluded."""
    dataset = str(dataset).upper().replace('_', '-')
    if dataset in {'CICIDS', 'CICIDS-2017'}:
        dataset = 'CICIDS2017'
    if dataset not in {'NSL-KDD', 'CICIDS2017'}:
        raise UploadedDatasetError('incorrect_dataset_format', 'Dataset must be CICIDS2017 or NSL-KDD.')
    if not csv_bytes:
        raise UploadedDatasetError('empty_dataset', 'Uploaded CSV is empty.')
    if len(csv_bytes) > MAX_LOAFO_UPLOAD_BYTES:
        raise UploadedDatasetError('invalid_values', 'Uploaded CSV exceeds the 25 MB limit.')

    try:
        uploaded_frame, features, target = _read_uploaded_loafo_csv(csv_bytes, dataset)
    except Exception as exc:
        raise UploadedDatasetError(_upload_error_category(exc), str(exc)) from exc
    families = sorted(set(uploaded_frame['family']) - {'BENIGN'})
    if not families:
        raise UploadedDatasetError(
            'incorrect_dataset_format',
            'Uploaded CSV must contain at least one supported labeled attack family.',
        )

    if dataset == 'NSL-KDD':
        train_path, _ = _find_nsl_paths()
        if not train_path:
            raise UploadedDatasetError('model_compatibility_failure', 'NSL-KDD training data is not configured. Set IDS_NSL_KDD_TRAIN_PATH to the training CSV/TXT.')
        try:
            fit_frame = _read_nsl_file(train_path)
        except Exception as exc:
            raise UploadedDatasetError(_upload_error_category(exc), str(exc)) from exc
        train_source = str(train_path)
        external_benign_control = bool((uploaded_frame['family'] == 'BENIGN').any())
    else:
        if not os.path.exists(DATA_SOURCE):
            raise UploadedDatasetError('model_compatibility_failure', 'CICIDS2017 training data is not configured. Set IDS_DATA_PATH to the training CSV directory or archive.')
        try:
            fit_frame = load_cicids_data(source=DATA_SOURCE, max_rows=100000)
        except Exception as exc:
            raise UploadedDatasetError(_upload_error_category(exc), str(exc)) from exc
        fit_frame['family'] = fit_frame['Label'].map(_cicids_family)
        fit_frame = _cap_by_group(fit_frame, 'Label', 5000)
        train_source = str(DATA_SOURCE)
        external_benign_control = bool((uploaded_frame['family'] == 'BENIGN').any())

    limit = max(1, min(int(max_attack_rows), 1000))
    results = []
    for family in families:
        try:
            result = _evaluate_fold(
                dataset, fit_frame, uploaded_frame, target, family,
                max_attack_rows=limit,
                external_benign_control=external_benign_control,
            )
        except Exception as exc:
            message = str(exc)
            category = ('model_compatibility_failure' if 'model compatibility failure' in message.casefold()
                        else 'preprocessing_failure' if 'preprocessing failure' in message.casefold()
                        else _upload_error_category(exc))
            raise UploadedDatasetError(category, message) from exc
        if result:
            results.append(result)
    if not results:
        raise UploadedDatasetError('model_compatibility_failure', 'No evaluable attack-family folds were found in the uploaded CSV and configured training data.')

    benign_samples = int((uploaded_frame['family'] == 'BENIGN').sum())
    attack_samples = int(len(uploaded_frame) - benign_samples)
    return {
        'dataset': dataset,
        'available': True,
        'upload_name': Path(str(filename or 'uploaded.csv')).name,
        'uploaded_rows': int(len(uploaded_frame)),
        'total_samples': int(len(uploaded_frame)),
        'benign_samples': benign_samples,
        'attack_samples': attack_samples,
        'held_out_attack_families': families,
        'training_source_rows': int(len(fit_frame)),
        'training_source': train_source,
        'source_rows_loaded': int(len(fit_frame)),
        'family_mapping': {str(label): str(family) for label, family in
                           uploaded_frame[[target, 'family']].drop_duplicates().itertuples(index=False, name=None)},
        'uploaded_label_mapping': [
            {'original_label': str(original), 'canonical_label': str(canonical), 'family': str(family)}
            for original, canonical, family in uploaded_frame[
                ['original_label', target, 'family']
            ].drop_duplicates().itertuples(index=False, name=None)
        ],
        'method': 'Each attack family found in the uploaded CSV is held out in a separate fold. Models, preprocessing, and calibration use the configured training source; uploaded attack rows are evaluation-only. Supply an independent labeled test CSV for an unbiased result.',
        'configurations': {
            'rf_only': 'Multiclass Random Forest only.',
            'binary_rf_only': 'Binary Random Forest only (experimental).',
            'if_only': 'Isolation Forest only.',
            'combined_rf_if': 'Multiclass Random Forest OR Isolation Forest; binary RF is excluded.',
            'combined_binary_rf_if': 'Multiclass RF OR binary RF OR Isolation Forest; reported independently.',
        },
        'combined_decision_rule': 'Production architecture: multiclass Random Forest OR Isolation Forest. The separate combined_binary_rf_if experiment also includes binary Random Forest.',
        'false_positive_note': 'Attack recall uses uploaded held-family rows. False-positive rates use uploaded benign rows when present; otherwise they use the reserved benign controls from the configured training source.',
        'benign_control_independence_note': (
            'Benign controls come from the uploaded CSV; exact feature-vector duplicates shared with training/calibration and controls overlapping held attacks are removed. The upload source/capture independence cannot be verified.'
            if external_benign_control else
            'No benign controls were included in the upload; controls come from a reserved partition of the configured training source. Exact feature-vector duplicates shared with fitting/calibration are purged.'
        ),
        'results': results,
        'summary': _summarize_loafo(results),
        'max_attack_rows_per_family': limit,
        'history_saved': False,
    }


def _read_loafo_history():
    if not LOAFO_HISTORY_PATH.is_file():
        return []
    with LOAFO_HISTORY_PATH.open('r', encoding='utf-8') as handle:
        value = json.load(handle)
    return value if isinstance(value, list) else []


def evaluate_loafo_and_save(dataset: str, max_attack_rows: int = 500):
    """Run LOAFO and persist its result data; never writes model artifacts."""
    payload = evaluate_loafo(dataset, max_attack_rows=max_attack_rows)
    if not payload.get('available'):
        return payload
    payload['summary'] = _summarize_loafo(payload.get('results', []))
    payload['run_id'] = uuid.uuid4().hex[:12]
    payload['created_at'] = datetime.now(timezone.utc).isoformat()
    payload['max_attack_rows_per_family'] = max(1, min(int(max_attack_rows), 1000))
    with _LOAFO_HISTORY_LOCK:
        history = _read_loafo_history()
        history.append(payload)
        history = history[-MAX_SAVED_LOAFO_RUNS:]
        LOAFO_HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = None
        try:
            with tempfile.NamedTemporaryFile('w', encoding='utf-8', dir=LOAFO_HISTORY_PATH.parent,
                                             delete=False, suffix='.tmp') as handle:
                temporary_path = Path(handle.name)
                json.dump(history, handle, ensure_ascii=False, separators=(',', ':'))
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary_path, LOAFO_HISTORY_PATH)
        finally:
            if temporary_path and temporary_path.exists():
                temporary_path.unlink()
    payload['history_saved'] = True
    return payload


def get_loafo_history(dataset: str = ''):
    """Return saved LOAFO runs, optionally filtered by dataset."""
    with _LOAFO_HISTORY_LOCK:
        runs = _read_loafo_history()
    normalized = str(dataset or '').upper().replace('_', '-')
    if normalized in {'CICIDS', 'CICIDS-2017'}:
        normalized = 'CICIDS2017'
    if normalized:
        runs = [run for run in runs if run.get('dataset') == normalized]
    return {'runs': runs, 'max_saved_runs': MAX_SAVED_LOAFO_RUNS}


def evaluate_nsl_baseline(max_rows_per_label: int = 3000):
    """Evaluate NSL-KDD on its official split without persisting fitted artifacts."""
    from sklearn.model_selection import train_test_split

    train_path, test_path = _find_nsl_paths()
    if not train_path or not test_path:
        return {'dataset': 'NSL-KDD', 'available': False,
                'reason': 'KDDTrain+ and KDDTest+ were not found. Configure their paths in the project-root .env.'}

    train = _read_nsl_file(train_path)
    test = _read_nsl_file(test_path)
    limit = max(100, min(int(max_rows_per_label), 6000))
    train = _cap_by_group(train, 'label', limit)
    test = _cap_by_group(test, 'label', min(limit, 2000))
    features = NSL_COLUMNS[:41]
    benign_train = train[train['family'] == 'BENIGN']
    attacks = train[train['family'] != 'BENIGN']
    if len(benign_train) < 20 or attacks.empty:
        raise ValueError('NSL-KDD training split must contain normal and attack rows.')

    # Keep a normal-only calibration subset for the IF threshold. The official
    # KDDTest+ partition is reserved for the final evaluation.
    normal_fit, normal_calibration = train_test_split(
        benign_train, test_size=0.2, random_state=42
    )
    rf_train = pd.concat([normal_fit, attacks], ignore_index=True)
    rf_preprocessor = _make_preprocessor('NSL-KDD', rf_train[features])
    X_rf_train = rf_preprocessor.fit_transform(rf_train[features])
    X_rf_test = rf_preprocessor.transform(test[features])
    y_family_train = rf_train['family'].astype(str).to_numpy()
    y_family_test = test['family'].astype(str).to_numpy()
    rf = RandomForestClassifier(
        n_estimators=100, class_weight='balanced_subsample', random_state=42,
        n_jobs=2, min_samples_leaf=1,
    )
    rf.fit(X_rf_train, y_family_train)
    rf_pred = rf.predict(X_rf_test)
    class_names = sorted(set(y_family_train) | set(y_family_test))
    rf_cm = confusion_matrix(y_family_test, rf_pred, labels=class_names).tolist()
    rf_report = classification_report(
        y_family_test, rf_pred, labels=class_names, output_dict=True, zero_division=0
    )

    # IF preprocessing and detector are fit exclusively on normal training rows.
    if_preprocessor = _make_preprocessor('NSL-KDD', normal_fit[features], scale_numeric=True)
    X_if_fit = if_preprocessor.fit_transform(normal_fit[features])
    X_if_calibration = if_preprocessor.transform(normal_calibration[features])
    X_if_test = if_preprocessor.transform(test[features])
    iforest = IsolationForest(n_estimators=100, contamination='auto', random_state=42, n_jobs=2)
    iforest.fit(X_if_fit)
    threshold = float(np.quantile(iforest.decision_function(X_if_calibration), 0.05))
    if_pred = (iforest.decision_function(X_if_test) < threshold).astype(int)
    truth = (y_family_test != 'BENIGN').astype(int)
    rf_binary = (rf_pred != 'BENIGN').astype(int)
    combined_pred = ((rf_binary == 1) | (if_pred == 1)).astype(int)

    def binary_summary(predictions):
        tn, fp, fn, tp = confusion_matrix(truth, predictions, labels=[0, 1]).ravel()
        precision, recall, f1, _ = precision_recall_fscore_support(
            truth, predictions, average='binary', zero_division=0
        )
        return {
            'accuracy': float(accuracy_score(truth, predictions)),
            'precision': float(precision), 'recall': float(recall), 'f1': float(f1),
            'false_positive_rate': float(fp / (fp + tn)) if fp + tn else None,
            'false_negative_rate': float(fn / (fn + tp)) if fn + tp else None,
            'confusion_matrix_labels': ['BENIGN', 'ATTACK'],
            'confusion_matrix': [[int(tn), int(fp)], [int(fn), int(tp)]],
        }

    return {
        'dataset': 'NSL-KDD', 'available': True,
        'protocol': 'Official KDDTrain+ for fitting and normal-only IF calibration; official KDDTest+ for evaluation. RF predicts the five grouped labels (BENIGN, DoS, Probe, R2L, U2R, plus Other only if present). IF preprocessing and detector use normal training rows only. No artifact is saved.',
        'rows': {'training': int(len(rf_train)), 'test': int(len(test)),
                 'normal_calibration': int(len(normal_calibration))},
        'random_forest_family_classification': {
            'accuracy': float(accuracy_score(y_family_test, rf_pred)),
            'weighted_precision': float(rf_report['weighted avg']['precision']),
            'weighted_recall': float(rf_report['weighted avg']['recall']),
            'weighted_f1': float(rf_report['weighted avg']['f1-score']),
            'labels': class_names, 'per_family': {
                label: {metric: float(rf_report.get(label, {}).get(metric, 0.0))
                        for metric in ('precision', 'recall', 'f1-score', 'support')}
                for label in class_names
            },
            'confusion_matrix': rf_cm,
        },
        'binary_detection': {
            'Random Forest': binary_summary(rf_binary),
            'Isolation Forest': binary_summary(if_pred),
            'Combined OR': binary_summary(combined_pred),
        },
        'isolation_forest_calibration': {
            'target_false_positive_rate': 0.05,
            'calibration_rows': int(len(normal_calibration)),
        },
    }


def evaluate_feature_perturbations(max_per_family: int = 3):
    """Report RF prediction/confidence sensitivity on a bounded CICIDS holdout sample."""
    import joblib
    from sklearn.model_selection import train_test_split
    from backend.model_handler import load_trained_model, HELD_OUT_ATTACKS
    from backend.data_handler import SCALER_FILE, LABEL_ENCODER_FILE, normalize_attack_name

    model, model_metrics = load_trained_model()
    scaler = joblib.load(SCALER_FILE)
    encoder = joblib.load(LABEL_ENCODER_FILE)
    frame = load_cicids_data(source=DATA_SOURCE, max_rows=500000)
    frame['Label'] = frame['Label'].map(normalize_attack_name)
    excluded = {name.casefold() for name in HELD_OUT_ATTACKS}
    known = frame[~frame['Label'].str.casefold().isin(excluded)]
    X_train_raw, X_test_raw, y_train_raw, y_test_raw = train_test_split(
        known[FEATURE_COLUMNS], known['Label'], test_size=0.2,
        random_state=42, stratify=known['Label']
    )
    held = frame[frame['Label'].str.casefold().isin(excluded)]
    evaluation = pd.concat([
        X_test_raw.assign(Label=y_test_raw.to_numpy()),
        held[FEATURE_COLUMNS + ['Label']],
    ], ignore_index=True)
    attacks = evaluation[evaluation['Label'].str.casefold() != 'benign']
    if attacks.empty:
        raise ValueError('No malicious evaluation rows are available for CICIDS perturbation analysis.')
    attacks = _cap_by_group(attacks, 'Label', max(1, min(int(max_per_family), 10))).reset_index(drop=True)
    X = attacks[FEATURE_COLUMNS].astype(float)
    scaled = pd.DataFrame(scaler.transform(X), columns=FEATURE_COLUMNS)
    rf_input = X if model_metrics.get('rf_input_preprocessing') == 'raw' else scaled
    baseline_codes = model.predict(rf_input)
    baseline_probs = model.predict_proba(rf_input)
    class_positions = {int(code): pos for pos, code in enumerate(model.classes_)}
    benign_code = int(encoder.transform(['BENIGN'])[0]) if 'BENIGN' in encoder.classes_ else None
    benign_reference = X_train_raw[y_train_raw.str.casefold().to_numpy() == 'benign']
    benign_median = benign_reference[FEATURE_COLUMNS].median()
    lower = X_train_raw.quantile(0.01)
    upper = X_train_raw.quantile(0.99)
    strengths = (0.10, 0.25, 0.50)
    effects = {feature: {'tests': 0, 'class_flips': 0, 'to_benign': 0,
                         'confidence_drop': 0.0, 'benign_probability_change': 0.0}
               for feature in FEATURE_COLUMNS}
    family_summary = {}
    attack_by_row = attacks['Label'].astype(str).to_numpy()
    baseline_labels = encoder.inverse_transform(baseline_codes)
    for index, original in X.iterrows():
        family = attack_by_row[index]
        row_base_code = int(baseline_codes[index])
        row_base_label = str(baseline_labels[index])
        row_base_conf = float(baseline_probs[index, class_positions[row_base_code]])
        base_benign = float(baseline_probs[index, class_positions[benign_code]]) if benign_code in class_positions else 0.0
        family_entry = family_summary.setdefault(family, {'samples': 0, 'baseline_detected': 0, 'modified_flows': 0, 'prediction_changed_flows': 0, 'changed_to_benign_flows': 0})
        family_entry['samples'] += 1
        family_entry['baseline_detected'] += int(row_base_label != 'BENIGN')
        row_changed = False
        row_to_benign = False
        candidate_rows = []
        candidate_features = []
        for feature in FEATURE_COLUMNS:
            for strength in strengths:
                changed = original.copy()
                shifted = float(original[feature] + strength * (float(benign_median[feature]) - float(original[feature])))
                changed[feature] = float(np.clip(shifted, float(lower[feature]), float(upper[feature])))
                candidate_rows.append(changed)
                candidate_features.append(feature)
        candidate_scaled = pd.DataFrame(scaler.transform(pd.DataFrame(candidate_rows, columns=FEATURE_COLUMNS)), columns=FEATURE_COLUMNS)
        candidate_raw = pd.DataFrame(candidate_rows, columns=FEATURE_COLUMNS)
        candidate_rf_input = candidate_raw if model_metrics.get('rf_input_preprocessing') == 'raw' else candidate_scaled
        codes = model.predict(candidate_rf_input)
        probabilities = model.predict_proba(candidate_rf_input)
        for candidate_index, (feature, code) in enumerate(zip(candidate_features, codes)):
            position = class_positions[int(code)]
            confidence = float(probabilities[candidate_index, position])
            same_class_probability = float(probabilities[candidate_index, class_positions[row_base_code]])
            benign_probability = float(probabilities[candidate_index, class_positions[benign_code]]) if benign_code in class_positions else 0.0
            prediction_changed = int(code) != row_base_code
            to_benign = benign_code is not None and int(code) == benign_code
            effect = effects[feature]
            effect['tests'] += 1
            effect['class_flips'] += int(prediction_changed)
            effect['to_benign'] += int(to_benign)
            effect['confidence_drop'] += row_base_conf - same_class_probability
            effect['benign_probability_change'] += benign_probability - base_benign
            row_changed |= prediction_changed
            row_to_benign |= to_benign
        family_entry['modified_flows'] += int(row_changed)
        family_entry['prediction_changed_flows'] += int(row_changed)
        family_entry['changed_to_benign_flows'] += int(row_to_benign)

    feature_results = [
        {'feature': feature, 'tests': value['tests'],
         'prediction_flip_rate': value['class_flips'] / value['tests'] if value['tests'] else None,
         'attack_to_benign_rate': value['to_benign'] / value['tests'] if value['tests'] else None,
         'mean_original_class_confidence_drop': value['confidence_drop'] / value['tests'] if value['tests'] else None,
         'mean_benign_probability_change': value['benign_probability_change'] / value['tests'] if value['tests'] else None}
        for feature, value in effects.items()
    ]
    feature_results.sort(key=lambda item: (item['attack_to_benign_rate'] or 0.0,
                                           item['mean_benign_probability_change'] or 0.0,
                                           item['prediction_flip_rate'] or 0.0), reverse=True)
    return {
        'dataset': 'CICIDS2017',
        'samples': int(len(attacks)),
        'protocol': 'RF only; CICIDS2017 held-out partition reconstructed with the existing deterministic split; at most the requested number of samples per actual label. Each selected feature is moved 10%, 25%, and 50% toward the benign training median, clipped to the 1st–99th percentile of known training features. No models or artifacts are fitted or saved.',
        'feature_impact': feature_results,
        'per_attack_label': family_summary,
        'interpretation': 'This is a tabular feature-space sensitivity analysis. It measures RF class-probability changes, not packet-level realizability. Compare the ranked features with the Random Forest SHAP explanations in Model Explainability; SHAP is not attributed to Isolation Forest.',
    }

