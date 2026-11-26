import os
import io
import shutil
import uuid
import logging
import threading
import re
from datetime import datetime, timezone
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, BackgroundTasks, File, Form, UploadFile
from fastapi import Request, Response
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from typing import Dict, Any, Optional, Literal

# Load project-root .env before application modules read environment settings.
from backend.settings import validate_security_settings, COOKIE_SECURE
from backend.data_handler import preprocess_single_flow, DATA_FILE, DATA_SOURCE, FEATURE_COLUMNS
from backend.model_handler import (train_ids_model, load_trained_model, fuse_prediction,
                                  evaluate_adversarial_evasion, evaluate_detector_configurations,
                                  MODEL_FILE, IFOREST_FILE, METRICS_FILE, THRESHOLD_FILE)
from backend.xai_handler import explain_prediction, global_shap_importance
from backend.if_explainability import explain_isolation_forest
from backend.sniff_handler import global_sniffer
from backend.recommendation_engine import get_recommendations
from backend.auth import (COOKIE_NAME, SESSION_SECONDS, authenticate, make_session,
                          require_role, revoke_session)
from backend.security import ApiSecurityMiddleware, login_failures
from backend.nsl_kdd_handler import evaluate_nsl_kdd_family, evaluate_nsl_kdd_u2r
from backend.research_handler import (dataset_availability, evaluate_loafo_and_save,
                                      evaluate_uploaded_loafo, get_loafo_history, evaluate_nsl_baseline)
from backend.data_handler import SCALER_FILE, LABEL_ENCODER_FILE

_api_docs_enabled = os.environ.get('IDS_ENABLE_API_DOCS', 'false').strip().casefold() in {'1', 'true', 'yes', 'on'}
app = FastAPI(
    title="Explainable AI Intrusion Detection System", version="1.0.0",
    docs_url='/docs' if _api_docs_enabled else None,
    redoc_url='/redoc' if _api_docs_enabled else None,
    openapi_url='/openapi.json' if _api_docs_enabled else None,
)
app.add_middleware(ApiSecurityMiddleware)
security_logger = logging.getLogger('ids.security')
_ROBUSTNESS_EVALUATION_LOCK = threading.Lock()


def _hide_internal_paths(value):
    """Keep configured data locations private in API payloads while preserving the schema."""
    if isinstance(value, dict):
        result = {}
        path_keys = {
            'data_source', 'training_source', 'dataset_path', 'source_path',
            'model_path', 'artifact_path', 'metrics_path', 'scaler_path',
        }
        for key, item in value.items():
            key_name = str(key).casefold()
            if key_name in path_keys:
                result[key] = 'configured dataset source'
            elif (key_name in {'reason', 'error', 'detail'} and isinstance(item, str)
                  and re.search(r'\b[A-Za-z]:[\\/]|(?<!\w)/(?:home|tmp|mnt|data|workspace)/', item)):
                result[key] = 'Evaluation failed because of a configured data-source issue.'
            else:
                result[key] = _hide_internal_paths(item)
        return result
    if isinstance(value, list):
        return [_hide_internal_paths(item) for item in value]
    if isinstance(value, tuple):
        return [_hide_internal_paths(item) for item in value]
    return value


@app.on_event('startup')
def validate_auth_configuration():
    validate_security_settings()

# Flow Input Model for Manual Analysis
class FlowInput(BaseModel):
    destination_port: float = Field(..., alias="Destination Port")
    flow_duration: float = Field(..., alias="Flow Duration")
    total_fwd_packets: float = Field(..., alias="Total Fwd Packets")
    total_backward_packets: float = Field(..., alias="Total Backward Packets")
    total_length_of_fwd_packets: float = Field(..., alias="Total Length of Fwd Packets")
    total_length_of_bwd_packets: float = Field(..., alias="Total Length of Bwd Packets")
    fwd_packet_length_max: float = Field(..., alias="Fwd Packet Length Max")
    fwd_packet_length_min: float = Field(..., alias="Fwd Packet Length Min")
    fwd_packet_length_mean: float = Field(..., alias="Fwd Packet Length Mean")
    bwd_packet_length_max: float = Field(..., alias="Bwd Packet Length Max")
    bwd_packet_length_min: float = Field(..., alias="Bwd Packet Length Min")
    bwd_packet_length_mean: float = Field(..., alias="Bwd Packet Length Mean")
    flow_bytes_s: float = Field(..., alias="Flow Bytes/s")
    flow_packets_s: float = Field(..., alias="Flow Packets/s")
    flow_iat_mean: float = Field(..., alias="Flow IAT Mean")
    flow_iat_max: float = Field(..., alias="Flow IAT Max")
    fwd_header_length: float = Field(..., alias="Fwd Header Length")
    bwd_header_length: float = Field(..., alias="Bwd Header Length")
    packet_length_mean: float = Field(..., alias="Packet Length Mean")
    average_packet_size: float = Field(..., alias="Average Packet Size")

    class Config:
        populate_by_name = True

class ToggleAttacksInput(BaseModel):
    enabled: bool

class LoginInput(BaseModel):
    role: str = Field(..., min_length=1, max_length=16)
    password: str = Field(..., min_length=1, max_length=256)

class TrainInput(BaseModel):
    confirm_overwrite: bool = False

class CSVUploadInput(BaseModel):
    csv_text: str

class RobustnessInput(BaseModel):
    max_per_family: int = Field(default=10, ge=1, le=25)

class DetectorConfigurationEvaluationInput(BaseModel):
    num_samples: int = Field(default=100000, ge=1000, le=500000)
    iforest_threshold: Optional[float] = None
    include_row_predictions: bool = False

class NSLU2REvaluationInput(BaseModel):
    explanation_limit: int = Field(default=10, ge=1, le=20)
    iforest_false_alert_budget_percent: Literal[1, 5, 10] = 5

class NSLFamilyEvaluationInput(BaseModel):
    family: Literal['DOS', 'PROBE', 'R2L', 'U2R'] = 'U2R'
    explanation_limit: int = Field(default=10, ge=1, le=20)
    iforest_false_alert_budget_percent: Literal[1, 5, 10] = 5

class LOAFOInput(BaseModel):
    dataset: Literal['CICIDS2017', 'NSL-KDD']
    max_attack_rows: int = Field(default=500, ge=1, le=1000)


@app.post('/api/auth/login')
def login(data: LoginInput, request: Request, response: Response):
    role = data.role.strip().lower()
    ip = request.client.host if request.client else 'unknown'
    account_key = role if role in {'user', 'admin'} else 'invalid-role'
    retry_after = login_failures.check(ip, account_key)
    if retry_after:
        security_logger.warning('login_rate_limit role=%s', role)
        raise HTTPException(status_code=429, detail='Authentication temporarily unavailable. Try again later.',
                            headers={'Retry-After': str(retry_after)})
    if role not in {'user', 'admin'} or not authenticate(role, data.password):
        login_failures.fail(ip, account_key)
        security_logger.warning('login_failure account=%s', account_key)
        raise HTTPException(status_code=401, detail='Incorrect role or password.')
    login_failures.succeed(ip, account_key)
    security_logger.info('login_success role=%s', role)
    response.set_cookie(COOKIE_NAME, make_session(role), max_age=SESSION_SECONDS,
                        httponly=True, secure=COOKIE_SECURE, samesite='strict', path='/')
    return {'role': role}


@app.get('/api/auth/me')
def current_user(request: Request):
    try:
        return {'authenticated': True, 'role': require_role(request)}
    except HTTPException as exc:
        if exc.status_code == 401:
            return {'authenticated': False, 'role': None}
        raise


@app.post('/api/auth/logout')
def logout(request: Request, response: Response):
    revoke_session(request.cookies.get(COOKIE_NAME, ''))
    response.delete_cookie(COOKIE_NAME, path='/', httponly=True, secure=COOKIE_SECURE, samesite='strict')
    return {'success': True}


@app.get("/api/status")
def get_status():
    """
    Checks if the model is trained and returns server configurations.
    """
    model_exists = os.path.exists(os.path.join(os.path.dirname(__file__), '..', 'data', 'model.joblib'))
    return {
        "status": "online",
        "model_trained": model_exists and os.path.exists(IFOREST_FILE),
        "sniffer_running": global_sniffer.is_running,
        "sniffer_fallback_mode": global_sniffer.fallback_mode,
        "simulate_attacks": getattr(global_sniffer, 'simulate_attacks', True)
    }

def _backup_model_artifacts():
    """Copy existing production artifacts before an explicitly approved retrain."""
    paths = [MODEL_FILE, IFOREST_FILE, METRICS_FILE, THRESHOLD_FILE,
             SCALER_FILE, LABEL_ENCODER_FILE,
             os.path.join(os.path.dirname(MODEL_FILE), 'explainer_background.joblib')]
    existing = [path for path in paths if os.path.isfile(path)]
    if not existing:
        return None
    backup_root = os.path.join(os.path.dirname(MODEL_FILE), 'model_backups')
    os.makedirs(backup_root, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    backup_dir = os.path.join(backup_root, f'{stamp}-{uuid.uuid4().hex[:8]}')
    os.makedirs(backup_dir)
    try:
        for source in existing:
            shutil.copy2(source, os.path.join(backup_dir, os.path.basename(source)))
    except OSError:
        shutil.rmtree(backup_dir, ignore_errors=True)
        raise
    return backup_dir


@app.post("/api/train")
def trigger_training(data: TrainInput, request: Request):
    """
    Triggers the training of the Random Forest model and returns the metrics.
    """
    require_role(request, 'admin')
    saved_artifacts = [MODEL_FILE, IFOREST_FILE, METRICS_FILE, THRESHOLD_FILE,
                       SCALER_FILE, LABEL_ENCODER_FILE]
    if any(os.path.isfile(path) for path in saved_artifacts) and not data.confirm_overwrite:
        raise HTTPException(
            status_code=409,
            detail='Saved model artifacts already exist. Confirm overwrite in the dashboard to create a backup and retrain.'
        )
    try:
        _backup_model_artifacts()
    except OSError as exc:
        raise HTTPException(status_code=500, detail='Could not back up saved model artifacts; training was not started.') from exc
    try:
        _, metrics = train_ids_model(num_samples=10000)
        return {
            "success": True,
            "message": "Model trained successfully.",
            "metrics": _hide_internal_paths(metrics)
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail="Training failed. Check server logs for details.") from e

@app.post('/api/evaluate/detector-configurations')
def evaluate_detector_configurations_api(data: DetectorConfigurationEvaluationInput,
                                         request: Request):
    """Compare A-F in memory without saving or replacing production artifacts."""
    require_role(request, 'admin')
    try:
        return _hide_internal_paths(evaluate_detector_configurations(
            num_samples=data.num_samples,
            iforest_threshold=data.iforest_threshold,
            include_row_predictions=data.include_row_predictions,
        ))
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=400, detail='Detector evaluation could not run. Check the dataset and threshold settings.') from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail='Detector evaluation failed. Check server logs for details.') from exc

@app.get("/api/metrics")
def get_metrics(request: Request):
    """
    Retrieves the trained model's performance metrics.
    """
    require_role(request, 'admin')
    try:
        _, metrics = load_trained_model()
        matrix = np.asarray(metrics.get('confusion_matrix', []), dtype=int)
        classes = [str(value) for value in metrics.get('classes', [])]
        if matrix.ndim == 2 and matrix.shape == (len(classes), len(classes)) and 'BENIGN' in classes:
            benign = classes.index('BENIGN')
            tn = int(matrix[benign, benign])
            fp = int(matrix[benign, :].sum() - tn)
            fn = int(matrix[:, benign].sum() - tn)
            tp = int(matrix.sum() - tn - fp - fn)
            metrics['binary_detection_summary'] = {
                'labels': ['BENIGN', 'ATTACK'],
                'confusion_matrix': [[tn, fp], [fn, tp]],
                'false_positive_rate': float(fp / (fp + tn)) if fp + tn else None,
                'false_negative_rate': float(fn / (fn + tp)) if fn + tp else None,
            }
        return _hide_internal_paths(metrics)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Model is not trained yet. Please trigger training first.")
    except Exception as e:
        raise HTTPException(status_code=500, detail="Metrics could not be loaded. Check server logs for details.") from e

@app.post("/api/sniff/start")
def start_sniffer(request: Request):
    """
    Starts packet sniffing / simulation.
    """
    require_role(request)
    try:
        global_sniffer.start()
        return {"success": True, "message": "Sniffer started successfully."}
    except Exception as e:
        raise HTTPException(status_code=500, detail="Sniffer operation failed. Check server logs for details.") from e

@app.post("/api/sniff/stop")
def stop_sniffer(request: Request):
    """
    Stops packet sniffing / simulation.
    """
    require_role(request)
    try:
        global_sniffer.stop()
        return {"success": True, "message": "Sniffer stopped successfully."}
    except Exception as e:
        raise HTTPException(status_code=500, detail="Sniffer operation failed. Check server logs for details.") from e

@app.post("/api/sniff/toggle_attacks")
def toggle_attacks(data: ToggleAttacksInput, request: Request):
    """
    Toggles whether simulated attacks are generated.
    """
    require_role(request, 'admin')
    try:
        global_sniffer.simulate_attacks = data.enabled
        return {"success": True, "simulate_attacks": global_sniffer.simulate_attacks}
    except Exception as e:
        raise HTTPException(status_code=500, detail="Traffic data could not be read. Check server logs for details.") from e


@app.get("/api/sniff/traffic")
def get_traffic(request: Request):
    """
    Fetches recent network flows, making real-time Random Forest predictions on each.
    """
    require_role(request)
    try:
        raw_flows = global_sniffer.get_recent_flows(limit=50)
        
        # Check if model is trained
        model_trained = os.path.exists(MODEL_FILE) and os.path.exists(IFOREST_FILE)
        
        processed_flows = []
        for flow in raw_flows:
            flow_copy = flow.copy()
            
            if model_trained:
                try:
                    # Preprocess and predict
                    scaled_df, raw_df = preprocess_single_flow(flow)
                    fused = fuse_prediction(scaled_df, raw_flow_df=raw_df)
                    flow_copy['Prediction'] = fused['prediction']
                    flow_copy['Verdict'] = fused['verdict']
                    flow_copy['Confidence'] = fused['probabilities'][fused['prediction']]
                    flow_copy['Probabilities'] = fused['probabilities']
                    flow_copy['AnomalyScore'] = fused['anomaly_score']
                    flow_copy['AnomalyFlag'] = fused['anomaly_flag']
                except Exception as ex:
                    flow_copy['Prediction'] = 'Error'
                    flow_copy['Confidence'] = 0.0
                    flow_copy['ErrorDetail'] = 'Flow could not be analyzed.'
            else:
                flow_copy['Prediction'] = 'Model Untrained'
                flow_copy['Confidence'] = 1.0
                
            processed_flows.append(flow_copy)
            
        return {
            "flows": processed_flows,
            "sniffer_running": global_sniffer.is_running,
            "fallback_mode": global_sniffer.fallback_mode
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail="Traffic data could not be read. Check server logs for details.") from e

@app.post("/api/analyze")
def analyze_flow(flow: Dict[str, Any], request: Request):
    """
    Analyzes a single network flow:
    1. Classifies it using the Random Forest model.
    2. Generates SHAP explainability contributions.
    3. Produces security response recommendations.
    """
    try:
        role = require_role(request)
        # Check if model is trained
        model_exists = os.path.exists(MODEL_FILE) and os.path.exists(IFOREST_FILE)
        if not model_exists:
            raise HTTPException(status_code=400, detail="Model is not trained. Please train the model first.")
        
        # 1. Preprocess the flow
        if not isinstance(flow, dict) or len(flow) > len(FEATURE_COLUMNS) + 8:
            security_logger.warning('flow_input_validation_failure')
            raise HTTPException(status_code=400, detail='Flow input has an invalid structure.')
        for feature in FEATURE_COLUMNS:
            try:
                value = float(flow[feature])
            except (KeyError, TypeError, ValueError) as exc:
                security_logger.warning('flow_input_validation_failure')
                raise HTTPException(status_code=400, detail='Flow input must contain valid numeric model features.') from exc
            if not np.isfinite(value) or abs(value) > 1e15:
                security_logger.warning('flow_input_validation_failure')
                raise HTTPException(status_code=400, detail='Flow input contains an invalid numeric value.')
        scaled_df, raw_df = preprocess_single_flow(flow)
        
        # 2. Predict the label
        fused = fuse_prediction(scaled_df, raw_flow_df=raw_df)
        pred_label, prob_dict = fused['prediction'], fused['probabilities']
        
        # SHAP details and ablation checks are computed only for administrators.
        shap_explanation = None
        isolation_forest_explanation = None
        if role == 'admin':
            shap_explanation = explain_prediction(scaled_df, raw_df, target_class_label=pred_label)
            try:
                isolation_forest_explanation = explain_isolation_forest(
                    scaled_df, raw_df,
                    expected_score=fused['anomaly_score'],
                    expected_threshold=fused['anomaly_threshold'],
                    expected_flag=fused['anomaly_flag'],
                )
            except Exception:
                # Explanation failures must not change the detector result or hide the RF SHAP output.
                isolation_forest_explanation = {
                    'available': False,
                    'score_matches_detection': False,
                    'reason': 'Isolation Forest feature sensitivity could not be calculated for this flow.',
                }
        
        # 4. Fetch security recommendations
        recommendations = get_recommendations(
            'UNFAMILIAR_ANOMALY' if fused['verdict'] == 'UNFAMILIAR_ANOMALY' else pred_label
        )
        
        result = {
            "prediction": pred_label,
            "verdict": fused['verdict'],
            "confidence": prob_dict[pred_label],
            "probabilities": prob_dict,
            "anomaly": {"flag": fused['anomaly_flag'], "score": fused['anomaly_score'],
                        "threshold": fused['anomaly_threshold']},
            "recommendations": recommendations
        }
        if role == 'admin':
            result['explanation'] = shap_explanation
            result['isolation_forest_explanation'] = isolation_forest_explanation
        return result
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail="Flow analysis failed. Check server logs for details.") from e


@app.post('/api/analyze/csv')
def analyze_csv(upload: CSVUploadInput, request: Request):
    """Classify uploaded CICIDS-schema CSV rows for either signed-in role."""
    require_role(request)
    if len(upload.csv_text.encode('utf-8')) > 5 * 1024 * 1024:
        security_logger.warning('csv_upload_validation_failure reason=body_too_large')
        raise HTTPException(status_code=413, detail='CSV upload is limited to 5 MB.')
    try:
        frame = pd.read_csv(io.StringIO(upload.csv_text), nrows=5001, encoding='utf-8-sig')
        frame.columns = [str(column).strip() for column in frame.columns]
        if frame.columns.duplicated().any():
            raise HTTPException(status_code=400, detail='CSV contains duplicate column names.')
        if 'Label' in frame.columns:
            frame = frame.drop(columns=['Label'])
        missing = [column for column in FEATURE_COLUMNS if column not in frame.columns]
        if missing:
            raise HTTPException(status_code=400, detail=f'CSV is missing required model features: {", ".join(missing)}')
        if len(frame) > 5000:
            raise HTTPException(status_code=413, detail='CSV upload is limited to 5,000 flows per request.')
        if frame.empty:
            raise HTTPException(status_code=400, detail='CSV contains no flow rows.')
        if len(frame.columns) > 100:
            raise HTTPException(status_code=400, detail='CSV contains too many columns.')
        frame = frame[FEATURE_COLUMNS].apply(pd.to_numeric, errors='coerce')
        results = []
        for index, row in frame.iterrows():
            if (row.isna().any() or not np.isfinite(row.to_numpy(dtype=float)).all()
                    or (row.abs() > 1e15).any()):
                security_logger.warning('csv_row_validation_failure row=%d', int(index) + 2)
                results.append({'row': int(index) + 2, 'error': 'Missing or invalid numeric feature value.'})
                continue
            scaled, raw = preprocess_single_flow(row.to_dict())
            fused = fuse_prediction(scaled, raw_flow_df=raw)
            results.append({'row': int(index) + 2, 'prediction': fused['prediction'],
                            'verdict': fused['verdict'], 'confidence': fused['probabilities'][fused['prediction']]})
        return {'rows': results, 'processed': len(results), 'limit': 5000}
    except HTTPException:
        security_logger.warning('csv_upload_validation_failure')
        raise
    except Exception as exc:
        security_logger.warning('csv_upload_parse_failure')
        raise HTTPException(status_code=400, detail='Could not process CSV. Check the required headers and numeric values.') from exc


@app.post('/api/robustness/evaluate')
def adversarial_robustness(data: RobustnessInput, request: Request):
    """Run an offline, admin-only feature-space evasion experiment."""
    require_role(request, 'admin')
    if not _ROBUSTNESS_EVALUATION_LOCK.acquire(blocking=False):
        security_logger.warning('robustness_evaluation_rejected reason=already_running')
        raise HTTPException(status_code=409, detail='An offline robustness evaluation is already running.')
    try:
        try:
            return evaluate_adversarial_evasion(max_per_family=data.max_per_family)
        except Exception as exc:
            security_logger.exception('adversarial_robustness_evaluation_failed')
            raise HTTPException(status_code=500, detail='Robustness evaluation failed. Check configuration and server logs.') from exc
    finally:
        _ROBUSTNESS_EVALUATION_LOCK.release()

@app.post('/api/research/nsl-kdd-u2r/evaluate')
def evaluate_unseen_u2r(data: NSLU2REvaluationInput, request: Request):
    """Train without U2R, evaluate NSL-KDD test U2R, and return RF SHAP details."""
    require_role(request, 'admin')
    try:
        return _hide_internal_paths(evaluate_nsl_kdd_u2r(
            explanation_limit=data.explanation_limit,
            iforest_fpr_percent=data.iforest_false_alert_budget_percent
        ))
    except Exception as exc:
        raise HTTPException(status_code=500, detail='NSL-KDD U2R evaluation failed. Check dataset configuration and server logs.') from exc


@app.post('/api/research/nsl-kdd-family/evaluate')
def evaluate_unseen_nsl_family(data: NSLFamilyEvaluationInput, request: Request):
    """Detailed held-out-family detector comparison for NSL-KDD."""
    require_role(request, 'admin')
    try:
        return _hide_internal_paths(evaluate_nsl_kdd_family(
            held_family=data.family,
            explanation_limit=data.explanation_limit,
            iforest_fpr_percent=data.iforest_false_alert_budget_percent,
        ))
    except Exception as exc:
        raise HTTPException(status_code=500, detail='NSL-KDD family evaluation failed. Check dataset configuration and server logs.') from exc


@app.post('/api/research/loafo')
def run_loafo(data: LOAFOInput, request: Request):
    """Evaluate each supported attack family separately; models remain in memory."""
    require_role(request, 'admin')
    try:
        return _hide_internal_paths(evaluate_loafo_and_save(data.dataset, max_attack_rows=data.max_attack_rows))
    except Exception as exc:
        raise HTTPException(status_code=400, detail='LOAFO evaluation failed. Check the dataset selection and server logs.') from exc


@app.post('/api/research/loafo/upload')
def run_uploaded_loafo(request: Request, dataset: str = Form(...),
                       max_attack_rows: int = Form(500), file: UploadFile = File(...)):
    """Evaluate uploaded labeled rows with complete attack-family exclusion from training."""
    require_role(request, 'admin')
    if not (file.filename or '').lower().endswith('.csv'):
        security_logger.warning('research_upload_validation_failure reason=invalid_extension')
        raise HTTPException(
            status_code=400,
            detail='Uploaded LOAFO evaluation failed [incorrect_dataset_format]: Please upload a .csv file.',
        )
    try:
        content = file.file.read(25 * 1024 * 1024 + 1)
        if len(content) > 25 * 1024 * 1024:
            security_logger.warning('research_upload_validation_failure reason=body_too_large')
            raise HTTPException(status_code=413, detail='Research CSV upload is limited to 25 MB.')
        return _hide_internal_paths(evaluate_uploaded_loafo(
            dataset=dataset, csv_bytes=content, filename=file.filename,
            max_attack_rows=max_attack_rows,
        ))
    except HTTPException:
        raise
    except Exception as exc:
        category = getattr(exc, 'category', 'evaluation_failure')
        security_logger.warning('research_upload_validation_failure category=%s', category)
        raise HTTPException(status_code=400, detail=f'Uploaded LOAFO evaluation failed [{category}]. Check the CSV schema and values.') from exc
    finally:
        file.file.close()


@app.get('/api/research/loafo/history')
def read_loafo_history(request: Request, dataset: Optional[str] = None):
    require_role(request)
    try:
        return _hide_internal_paths(get_loafo_history(dataset or ''))
    except Exception as exc:
        raise HTTPException(status_code=500, detail='Could not read saved LOAFO runs. Check server logs for details.') from exc


@app.get('/api/research/datasets')
def get_research_datasets(request: Request):
    require_role(request, 'admin')
    return dataset_availability()


@app.get('/api/research/shap/global')
def get_global_shap(request: Request):
    require_role(request, 'admin')
    try:
        return global_shap_importance(sample_size=50)
    except Exception as exc:
        raise HTTPException(status_code=500, detail='Random Forest SHAP calculation failed. Check server logs for details.') from exc


@app.post('/api/evaluation/nsl-kdd')
def get_nsl_evaluation(request: Request):
    require_role(request, 'admin')
    try:
        return _hide_internal_paths(evaluate_nsl_baseline())
    except Exception as exc:
        raise HTTPException(status_code=400, detail='NSL-KDD evaluation failed. Check dataset configuration and server logs.') from exc

# Mount the static frontend directory.
# Note: This requires the frontend folder to exist.
FRONTEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'frontend'))
if os.path.exists(FRONTEND_DIR):
    app.mount("/frontend", StaticFiles(directory=FRONTEND_DIR), name="frontend")

# Serve index.html at root
@app.get("/")
def read_index():
    index_path = os.path.join(FRONTEND_DIR, "index.html")
    if os.path.exists(index_path):
        return FileResponse(index_path)
    return {"message": "Welcome to XAI-IDS API. Frontend files not found yet."}
