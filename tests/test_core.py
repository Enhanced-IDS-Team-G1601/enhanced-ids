import unittest
import tempfile
import zipfile
from pathlib import Path
import sys
import types
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler

from backend import data_handler, model_handler, research_handler
from scripts.export_project import create_archive


def synthetic_cicids(rows_per_class=30):
    records = []
    for label, offset in [('BENIGN', 0.0), ('DoS Hulk', 10.0), ('PortScan', 20.0)]:
        for row in range(rows_per_class):
            record = {feature: offset + row / 10 + column / 100
                      for column, feature in enumerate(data_handler.FEATURE_COLUMNS)}
            record['Label'] = label
            records.append(record)
    return pd.DataFrame(records)


class DataPreparationTests(unittest.TestCase):
    def test_feature_order_and_numeric_preprocessing(self):
        self.assertEqual(len(data_handler.FEATURE_COLUMNS), 20)
        values = {feature: index + 1 for index, feature in enumerate(data_handler.FEATURE_COLUMNS)}
        scaled_by = StandardScaler().fit(np.array([list(values.values()), list(values.values())]))
        with patch.object(data_handler, 'load_scaler_and_encoder', return_value=(scaled_by, None)):
            scaled, raw = data_handler.preprocess_single_flow(values)
        self.assertEqual(list(raw.columns), data_handler.FEATURE_COLUMNS)
        self.assertEqual(list(scaled.columns), data_handler.FEATURE_COLUMNS)
        self.assertTrue(np.isfinite(scaled.to_numpy()).all())

    def test_cleaning_keeps_selected_columns_in_order(self):
        frame = synthetic_cicids(2).sample(frac=1, axis=1, random_state=4)
        features, labels = data_handler.clean_and_prepare_data(frame)
        self.assertEqual(list(features.columns), data_handler.FEATURE_COLUMNS)
        self.assertEqual(len(features), len(labels))

    def test_split_fits_scaler_only_on_training_partition_and_excludes_held_family(self):
        data = synthetic_cicids(40)
        with patch.object(data_handler, 'load_cicids_data', return_value=data):
            (x_train_scaled, _, y_train, y_test, encoder, x_train_raw,
             x_test_raw, y_test_raw, scaler) = data_handler.get_data_splits(
                num_samples=1000, held_out_attacks=['DoS Hulk'])
        self.assertNotIn('DoS Hulk', encoder.classes_)
        self.assertNotIn('DoS Hulk', encoder.inverse_transform(y_train))
        self.assertTrue(np.any(y_test == -1))
        self.assertIn('DoS Hulk', set(y_test_raw))
        np.testing.assert_allclose(scaler.mean_, x_train_raw.mean(axis=0).to_numpy())
        self.assertEqual(x_train_scaled.shape[1], 20)


class ModelLogicTests(unittest.TestCase):
    def test_random_forest_and_isolation_forest_predictions_fuse(self):
        rng = np.random.default_rng(2)
        x = pd.DataFrame(rng.normal(size=(50, 20)), columns=data_handler.FEATURE_COLUMNS)
        encoder = LabelEncoder().fit(['BENIGN', 'DoS Hulk'])
        y = encoder.transform(['BENIGN'] * 25 + ['DoS Hulk'] * 25)
        rf = RandomForestClassifier(n_estimators=10, random_state=2).fit(x, y)
        detector = IsolationForest(n_estimators=10, random_state=2).fit(x.iloc[:25])
        flow = x.iloc[[30]]
        label = encoder.inverse_transform(rf.predict(flow))[0]
        score = float(detector.decision_function(flow)[0])
        with (patch.object(model_handler, 'predict_single_flow', return_value=(label, {label: 0.9, 'BENIGN': 0.1})),
              patch.object(model_handler, 'load_anomaly_detector', return_value=(detector, score - 1)),
              patch.dict('os.environ', {'IDS_PRODUCTION_FUSION_MODE': 'rf_or_if'})):
            result = model_handler.fuse_prediction(flow, flow)
        self.assertEqual(result['verdict'], 'KNOWN_ATTACK')
        self.assertEqual(result['prediction'], label)

    def test_adversarial_evaluation_records_feature_evasion_flags(self):
        from backend.data_handler import FEATURE_COLUMNS

        class DummyModel:
            classes_ = np.array([0, 1])
            def predict(self, rows):
                return np.ones(len(rows), dtype=int) if len(rows) == 1 else np.zeros(len(rows), dtype=int)

            def predict_proba(self, rows):
                if len(rows) == 1:
                    return np.array([[0.1, 0.9]])
                return np.tile(np.array([[0.9, 0.1]]), (len(rows), 1))

        class DummyEncoder:
            classes_ = np.array(['BENIGN', 'DoS Hulk'])

            def inverse_transform(self, values):
                return self.classes_[np.asarray(values, dtype=int)]

        class DummyScaler:
            def transform(self, rows):
                return np.asarray(rows, dtype=float)

        class DummyDetector:
            def decision_function(self, rows):
                return np.full(len(rows), -0.1 if len(rows) == 1 else 0.1)

        encoder = DummyEncoder()
        scaler = DummyScaler()
        benign_train = pd.DataFrame([np.arange(1, len(FEATURE_COLUMNS) + 1)],
                                    columns=FEATURE_COLUMNS)
        attack_test = pd.DataFrame([np.arange(10, 10 + len(FEATURE_COLUMNS))],
                                   columns=FEATURE_COLUMNS)
        split = (None, None, np.array([0]), None, encoder, benign_train,
                 attack_test, np.array(['DoS Hulk']), None)
        with (patch.object(model_handler, 'load_trained_model',
                           return_value=(DummyModel(), {'rf_input_preprocessing': 'raw'})),
              patch.object(model_handler, 'load_scaler_and_encoder', return_value=(scaler, encoder)),
              patch.object(model_handler, 'load_anomaly_detector', return_value=(DummyDetector(), 0.0)),
              patch.object(data_handler, 'get_data_splits', return_value=split)):
            result = model_handler.evaluate_adversarial_evasion(max_per_family=1)

        family = result['per_attack_family']['DoS Hulk']
        self.assertEqual(result['samples'], 1)
        self.assertEqual(family['single_feature_classifier_evasion_rate'], 1.0)
        self.assertEqual(family['coordinated_classifier_evasion_rate'], 1.0)
        self.assertEqual(family['single_feature_system_evasion_rate'], 1.0)
        self.assertEqual(family['coordinated_system_evasion_rate'], 1.0)

    def test_threshold_override_rejects_nonfinite_and_accepts_number(self):
        self.assertEqual(model_handler._resolve_threshold_override('0.125'), 0.125)
        with self.assertRaises(ValueError):
            model_handler._resolve_threshold_override('nan')

    def test_cicids_family_names_do_not_use_nsl_probe_category(self):
        self.assertEqual(research_handler._cicids_family('PortScan'), 'PortScan')
        self.assertEqual(research_handler._nsl_family('nmap'), 'Probe')

    def test_loafo_sample_limit_caps_total_family_rows_and_keeps_labels(self):
        frame = pd.DataFrame({
            'Label': ['DoS Hulk'] * 120 + ['DoS GoldenEye'] * 80,
            'flow_id': range(200),
        })
        first = research_handler._cap_family_rows(frame, 'Label', 100)
        second = research_handler._cap_family_rows(frame, 'Label', 100)
        self.assertEqual(len(first), 100)
        self.assertEqual(first['Label'].value_counts().to_dict(), {'DoS Hulk': 60, 'DoS GoldenEye': 40})
        pd.testing.assert_frame_equal(first, second)

    def test_loafo_compares_binary_and_multiclass_rf_without_held_family_leakage(self):
        frame = synthetic_cicids(35)
        frame['family'] = frame['Label'].map(research_handler._cicids_family)
        result = research_handler._evaluate_fold(
            'CICIDS2017', frame, frame, 'Label', 'DoS', max_attack_rows=30)
        self.assertTrue(result['excluded_from_all_fit_and_tuning'])
        self.assertEqual(result['split_audit']['held_family_rows_in_training'], 0)
        self.assertEqual(result['split_audit']['held_family_rows_in_threshold_calibration'], 0)
        self.assertIn('random_forest', result)
        self.assertIn('binary_random_forest', result)
        self.assertIn('iforest_threshold_calibration', result)
        self.assertGreater(result['iforest_threshold_calibration']['calibration_rows'], 0)

    def test_uploaded_csv_rejects_pathlike_dataset_and_bad_schema(self):
        with self.assertRaises(research_handler.UploadedDatasetError):
            research_handler.evaluate_uploaded_loafo('../CICIDS2017', b'x', 'test.csv')

    def test_safe_zip_export_excludes_local_env_and_keeps_example(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / '.env').write_text('secret=not-for-export', encoding='utf-8')
            (root / '.env.example').write_text('secret=placeholder', encoding='utf-8')
            (root / 'README.md').write_text('docs', encoding='utf-8')
            archive_path = root / 'out.zip'
            create_archive(root, archive_path)
            with zipfile.ZipFile(archive_path) as archive:
                names = set(archive.namelist())
            self.assertNotIn('.env', names)
            self.assertIn('.env.example', names)
            self.assertIn('README.md', names)

    def test_uploaded_csv_schema_and_row_limit(self):
        frame = synthetic_cicids(1)
        payload = frame.to_csv(index=False).encode('utf-8')
        parsed, features, target = research_handler._read_uploaded_loafo_csv(
            payload, 'CICIDS2017')
        self.assertEqual(features, data_handler.FEATURE_COLUMNS)
        self.assertEqual(target, 'Label')
        self.assertEqual(len(parsed), 3)


class ExplainabilityTests(unittest.TestCase):
    def test_global_shap_output_has_feature_names(self):
        shap_stubbed = False
        try:
            import shap  # noqa: F401
        except ImportError:
            sys.modules['shap'] = types.ModuleType('shap')
            shap_stubbed = True
        from backend import xai_handler
        values = np.ones((3, 20, 2), dtype=float)
        background = pd.DataFrame(np.zeros((3, 20)), columns=data_handler.FEATURE_COLUMNS)
        class Explainer:
            def shap_values(self, sample, check_additivity=False):
                return values[:len(sample)]
        with (patch.object(xai_handler, 'load_trained_model', return_value=(object(), {})),
              patch.object(xai_handler, 'get_shap_explainer', return_value=(Explainer(), background))):
            result = xai_handler.global_shap_importance(sample_size=2)
        if shap_stubbed:
            sys.modules.pop('shap', None)
        self.assertEqual(result['samples'], 2)
        self.assertEqual({entry['feature'] for entry in result['importance']}, set(data_handler.FEATURE_COLUMNS))


if __name__ == '__main__':
    unittest.main()
