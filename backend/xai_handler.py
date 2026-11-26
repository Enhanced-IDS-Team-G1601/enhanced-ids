import os
import shap
import numpy as np
import pandas as pd
import joblib
from backend.model_handler import load_trained_model, MODEL_FILE, HELD_OUT_ATTACKS
from backend.data_handler import (load_cicids_data, clean_and_prepare_data,
                                  load_scaler_and_encoder, normalize_attack_name,
                                  FEATURE_COLUMNS, DATA_DIR)

EXPLAINER_BACKGROUND_FILE = os.path.join(DATA_DIR, 'explainer_background.joblib')

def get_shap_explainer():
    """
    Initializes and returns a SHAP TreeExplainer, using a saved background sample for reference.
    Reconstructs a bounded background in memory if the saved sample is absent.
    """
    model, model_metrics = load_trained_model()
    rf_uses_raw = model_metrics.get('rf_input_preprocessing') == 'raw'
    
    # Check if we have saved background data
    if not os.path.exists(EXPLAINER_BACKGROUND_FILE):
        print("SHAP background is absent; rebuilding an in-memory sample without changing saved artifacts...")
        raw = load_cicids_data()
        X_raw, labels = clean_and_prepare_data(raw.copy())
        held_out = {normalize_attack_name(name).casefold() for name in HELD_OUT_ATTACKS}
        X_raw = X_raw.loc[~labels.map(lambda name: normalize_attack_name(name).casefold()).isin(held_out)]
        if rf_uses_raw:
            background = X_raw[FEATURE_COLUMNS].copy()
        else:
            scaler, _ = load_scaler_and_encoder()
            background = pd.DataFrame(scaler.transform(X_raw), columns=FEATURE_COLUMNS)
        background = shap.sample(background, min(100, len(background)), random_state=42)
    else:
        background = joblib.load(EXPLAINER_BACKGROUND_FILE)
        
    # Use TreeExplainer (optimized for tree-based models like Random Forest)
    explainer = shap.TreeExplainer(model, data=background)
    return explainer, background


def global_shap_importance(sample_size=50):
    """Return mean absolute SHAP values for the saved Random Forest only."""
    model, _ = load_trained_model()
    explainer, background = get_shap_explainer()
    sample = background.sample(n=min(max(1, int(sample_size)), len(background)), random_state=42)
    values = explainer.shap_values(sample, check_additivity=False)
    if isinstance(values, list):
        values = np.stack(values, axis=-1)
    values = np.asarray(values)
    if values.ndim != 3:
        raise ValueError(f'Unexpected multiclass SHAP output shape: {values.shape}')
    if values.shape[1] == len(FEATURE_COLUMNS):
        importance = np.abs(values).mean(axis=(0, 2))
    elif values.shape[2] == len(FEATURE_COLUMNS):
        importance = np.abs(values).mean(axis=(0, 1))
    else:
        raise ValueError(f'Cannot align SHAP values with {len(FEATURE_COLUMNS)} features: {values.shape}')
    ranked = sorted(
        ({'feature': feature, 'mean_absolute_shap': float(value)}
         for feature, value in zip(FEATURE_COLUMNS, importance)),
        key=lambda item: item['mean_absolute_shap'], reverse=True,
    )
    return {'model': 'Random Forest', 'samples': int(len(sample)),
            'importance': ranked, 'explanation': 'Mean absolute SHAP across output classes; SHAP does not explain Isolation Forest.'}

def explain_prediction(scaled_flow_df, raw_flow_df, target_class_label=None):
    """Explain the RF prediction in the feature space used by that saved model."""
    explainer, background = get_shap_explainer()
    _, label_encoder = load_scaler_and_encoder()
    model, model_metrics = load_trained_model()
    from backend.model_handler import predict_single_flow

    rf_uses_raw = model_metrics.get('rf_input_preprocessing') == 'raw'
    rf_input = raw_flow_df[FEATURE_COLUMNS] if rf_uses_raw else scaled_flow_df[FEATURE_COLUMNS]
    pred_label, prob_dict = predict_single_flow(scaled_flow_df, raw_flow_df=raw_flow_df)
    if target_class_label is None:
        target_class_label = pred_label
    target_class_idx = list(label_encoder.classes_).index(target_class_label)
    shap_values = explainer.shap_values(rf_input, check_additivity=False)

    if isinstance(shap_values, list):
        sample_shap = shap_values[target_class_idx][0]
    else:
        if len(shap_values.shape) == 3:
            if shap_values.shape[2] == len(label_encoder.classes_):
                sample_shap = shap_values[0, :, target_class_idx]
            else:
                sample_shap = shap_values[target_class_idx, 0, :]
        else:
            sample_shap = shap_values[0]

    base_values = explainer.expected_value
    if isinstance(base_values, (list, np.ndarray)):
        base_value = float(base_values[target_class_idx])
    else:
        base_value = float(base_values)

    contributions = []
    for i, col in enumerate(FEATURE_COLUMNS):
        shap_val = float(sample_shap[i])
        raw_val = float(raw_flow_df.iloc[0][col])
        scaled_val = float(scaled_flow_df.iloc[0][col])
        contributions.append({
            'feature': col,
            'shap_value': shap_val,
            'raw_value': raw_val,
            'scaled_value': scaled_val,
            'abs_shap': abs(shap_val)
        })
    contributions.sort(key=lambda item: item['abs_shap'], reverse=True)

    baseline_probability = prob_dict[pred_label]
    background_median = background.median(axis=0)
    if rf_uses_raw:
        raw_background_median = background_median.to_numpy(dtype=float)
    else:
        scaler, _ = load_scaler_and_encoder()
        raw_background_median = scaler.inverse_transform(
            background_median.to_numpy(dtype=float).reshape(1, -1)
        )[0]
    ablations = []
    for contribution in (contributions[0], contributions[-1]):
        feature = contribution['feature']
        masked = rf_input.copy()
        masked.loc[masked.index[0], feature] = float(background_median[feature])
        masked_probabilities = model.predict_proba(masked)[0]
        changed_index = int(np.argmax(masked_probabilities))
        changed_label = label_encoder.inverse_transform([changed_index])[0]
        changed_confidence = float(masked_probabilities[changed_index])
        ablations.append({
            'feature': feature,
            'shap_value': contribution['shap_value'],
            'original_value': contribution['raw_value'],
            'masked_value': float(raw_background_median[FEATURE_COLUMNS.index(feature)]),
            'prediction_after_mask': changed_label,
            'confidence_after_mask': changed_confidence,
            'original_class_probability_after_mask': float(masked_probabilities[target_class_idx]),
            'original_class_probability_change': float(masked_probabilities[target_class_idx] - baseline_probability),
            'class_changed': bool(changed_label != pred_label),
        })

    return {
        'target_class': target_class_label,
        'predicted_class': pred_label,
        'prediction_probability': prob_dict[target_class_label],
        'base_value': base_value,
        'contributions': contributions,
        'feature_ablation': {
            'baseline_prediction': pred_label,
            'baseline_confidence': float(prob_dict[pred_label]),
            'method': 'Replace one feature value with its training-background median; keep remaining inputs unchanged.',
            'results': ablations,
        }
    }

def validate_shap_additivity(sample_size=100, sample=None):
    """Check SHAP additivity and compare high/low-SHAP feature perturbations."""
    model, _ = load_trained_model()
    explainer, _ = get_shap_explainer()
    _, background = get_shap_explainer()
    if sample is None:
        sample = background.sample(n=min(sample_size, len(background)), random_state=42)
        sample_source = 'training background fallback'
    else:
        sample = sample.sample(n=min(sample_size, len(sample)), random_state=42)
        sample_source = 'held-out evaluation split'
    values = explainer.shap_values(sample, check_additivity=False)
    if isinstance(values, list):
        values = np.stack(values, axis=-1)
    values = np.asarray(values)
    bases = np.asarray(explainer.expected_value)
    probabilities = model.predict_proba(sample)
    if values.ndim != 3:
        raise ValueError(f'Unexpected multiclass SHAP shape: {values.shape}')
    if values.shape[1] == len(FEATURE_COLUMNS):  # rows, features, classes
        reconstructed = bases.reshape(1, -1) + values.sum(axis=1)
    elif values.shape[2] == len(FEATURE_COLUMNS):  # rows, classes, features
        reconstructed = bases.reshape(1, -1) + values.sum(axis=2)
    else:
        raise ValueError(f'Cannot align SHAP values with {len(FEATURE_COLUMNS)} features: {values.shape}')
    errors = np.abs(reconstructed - probabilities)
    # Compare a bounded change to each sample's top- and bottom-SHAP feature.
    if values.shape[1] != len(FEATURE_COLUMNS):
        values = np.transpose(values, (0, 2, 1))
    predicted = np.argmax(probabilities, axis=1)
    feature_iqr = background.quantile(0.75) - background.quantile(0.25)
    feature_min = background.min(axis=0)
    feature_max = background.max(axis=0)
    feature_median = background.median(axis=0)
    top_impacts, low_impacts, top_flips, low_flips, top_beats_low = [], [], [], [], []
    top_ablation_impacts, low_ablation_impacts = [], []
    top_ablation_flips, low_ablation_flips, top_ablation_beats_low = [], [], []
    for row_index in range(len(sample)):
        class_index = int(predicted[row_index])
        feature_impacts = np.abs(values[row_index, :, class_index])
        top_index, low_index = int(np.argmax(feature_impacts)), int(np.argmin(feature_impacts))
        effects, flips = [], []
        for feature_index in (top_index, low_index):
            delta = 0.1 * float(feature_iqr.iloc[feature_index])
            directions = (delta, -delta) if delta else (0.0,)
            direction_effects, direction_flips = [], []
            for signed_delta in directions:
                perturbed = sample.iloc[[row_index]].copy()
                current = float(perturbed.iloc[0, feature_index])
                perturbed.iloc[0, feature_index] = np.clip(
                    current + signed_delta, float(feature_min.iloc[feature_index]),
                    float(feature_max.iloc[feature_index]))
                changed_probabilities = model.predict_proba(perturbed)[0]
                direction_effects.append(abs(float(probabilities[row_index, class_index] - changed_probabilities[class_index])))
                direction_flips.append(int(np.argmax(changed_probabilities) != class_index))
            effects.append(float(np.mean(direction_effects)))
            flips.append(float(np.mean(direction_flips)))
        top_impacts.append(effects[0])
        low_impacts.append(effects[1])
        top_flips.append(flips[0])
        low_flips.append(flips[1])
        top_beats_low.append(int(effects[0] > effects[1]))
        ablation_effects, ablation_flips = [], []
        for feature_index in (top_index, low_index):
            ablated = sample.iloc[[row_index]].copy()
            ablated.iloc[0, feature_index] = float(feature_median.iloc[feature_index])
            ablated_probabilities = model.predict_proba(ablated)[0]
            ablation_effects.append(abs(float(probabilities[row_index, class_index] - ablated_probabilities[class_index])))
            ablation_flips.append(int(np.argmax(ablated_probabilities) != class_index))
        top_ablation_impacts.append(ablation_effects[0])
        low_ablation_impacts.append(ablation_effects[1])
        top_ablation_flips.append(ablation_flips[0])
        low_ablation_flips.append(ablation_flips[1])
        top_ablation_beats_low.append(int(ablation_effects[0] > ablation_effects[1]))
    return {'samples': int(len(sample)), 'sample_source': sample_source,
            'mean_absolute_additivity_error': float(errors.mean()),
            'max_absolute_additivity_error': float(errors.max()),
            'tolerance': 0.01, 'passes_tolerance': bool(errors.max() <= 0.01),
            'perturbation_protocol': 'increase/decrease top- and bottom-SHAP features by 10% of training-background IQR, clipped to observed background range',
            'top_shap_feature_mean_probability_change': float(np.mean(top_impacts)),
            'lowest_shap_feature_mean_probability_change': float(np.mean(low_impacts)),
            'top_shap_feature_larger_effect_rate': float(np.mean(top_beats_low)),
            'top_shap_feature_prediction_flip_rate': float(np.mean(top_flips)),
            'lowest_shap_feature_prediction_flip_rate': float(np.mean(low_flips)),
            'ablation_protocol': 'replace one feature at a time with its training-background median; all other inputs unchanged',
            'top_shap_feature_ablation_mean_probability_change': float(np.mean(top_ablation_impacts)),
            'lowest_shap_feature_ablation_mean_probability_change': float(np.mean(low_ablation_impacts)),
            'top_shap_feature_ablation_prediction_flip_rate': float(np.mean(top_ablation_flips)),
            'lowest_shap_feature_ablation_prediction_flip_rate': float(np.mean(low_ablation_flips)),
            'top_shap_feature_ablation_larger_effect_rate': float(np.mean(top_ablation_beats_low))}
