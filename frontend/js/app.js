// ==========================================================================
// XAI-IDS Frontend Application Logic
// ==========================================================================

// Global State
let currentTab = 'dashboard';
const TAB_IDS = new Set(['dashboard', 'sniffer', 'manual', 'model', 'explainability', 'robustness', 'unseen']);
let currentRole = null;
let dashboardInitialized = false;
let manualAnalysisGeneration = 0;
let snifferInterval = null;
let snifferRunning = false;
let modelTrained = false;
let trafficChartInstance = null;
let featureChartInstance = null;
let trafficHistory = []; // To feed the dashboard volume graph
let capturedFlows = []; // Local cache of captured network flows to prevent race conditions

// Keep the /api/analyze payload limited to its exact model schema. Traffic rows
// also include display metadata and predictions from /api/sniff/traffic.
const MODEL_ANALYSIS_FEATURES = Object.freeze([
    'Destination Port', 'Flow Duration', 'Total Fwd Packets', 'Total Backward Packets',
    'Total Length of Fwd Packets', 'Total Length of Bwd Packets', 'Fwd Packet Length Max',
    'Fwd Packet Length Min', 'Fwd Packet Length Mean', 'Bwd Packet Length Max',
    'Bwd Packet Length Min', 'Bwd Packet Length Mean', 'Flow Bytes/s', 'Flow Packets/s',
    'Flow IAT Mean', 'Flow IAT Max', 'Fwd Header Length', 'Bwd Header Length',
    'Packet Length Mean', 'Average Packet Size'
]);

function buildModelAnalysisPayload(flow) {
    if (!flow || typeof flow !== 'object' || Array.isArray(flow)) {
        throw new Error('Selected traffic flow has an invalid structure.');
    }

    return Object.fromEntries(MODEL_ANALYSIS_FEATURES.map(feature => {
        const rawValue = flow[feature];
        if (rawValue === undefined || rawValue === null || rawValue === '' || typeof rawValue === 'boolean') {
            throw new Error(`Captured flow is missing a valid value for ${feature}.`);
        }
        const value = Number(rawValue);
        if (!Number.isFinite(value)) {
            throw new Error(`Captured flow has a non-numeric value for ${feature}.`);
        }
        return [feature, value];
    }));
}
const API_URL = ''; // Same origin
const formatAttackLabel = value => String(value ?? '').replace(/\uFFFD/g, '\u2013');
const escapeHTML = value => formatAttackLabel(value).replace(/[&<>"']/g, ch => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[ch]));
const percentage = value => value == null || Number.isNaN(Number(value)) ? 'N/A' : (Number(value) * 100).toFixed(1) + '%';

// Presets mapping for Manual Analyzer
const FORM_PRESETS = {
    benign: {
        "Destination Port": 443, "Flow Duration": 2.35, "Total Fwd Packets": 12, "Total Backward Packets": 10,
        "Total Length of Fwd Packets": 540, "Total Length of Bwd Packets": 980, "Fwd Packet Length Max": 130,
        "Fwd Packet Length Min": 0, "Fwd Packet Length Mean": 45.0, "Bwd Packet Length Max": 230,
        "Bwd Packet Length Min": 0, "Bwd Packet Length Mean": 98.0, "Flow Bytes/s": 646.8, "Flow Packets/s": 9.36,
        "Flow IAT Mean": 0.11, "Flow IAT Max": 0.85, "Fwd Header Length": 240, "Bwd Header Length": 200,
        "Packet Length Mean": 69.09, "Average Packet Size": 72.54
    },
    doshulk: {
        "Destination Port": 80, "Flow Duration": 83.508399, "Total Fwd Packets": 8, "Total Backward Packets": 5,
        "Total Length of Fwd Packets": 415, "Total Length of Bwd Packets": 11595, "Fwd Packet Length Max": 409,
        "Fwd Packet Length Min": 0, "Fwd Packet Length Mean": 51.875, "Bwd Packet Length Max": 5792,
        "Bwd Packet Length Min": 0, "Bwd Packet Length Mean": 2319, "Flow Bytes/s": 143.8178691, "Flow Packets/s": 0.155672964,
        "Flow IAT Mean": 6.95903325, "Flow IAT Max": 83.4, "Fwd Header Length": 252, "Bwd Header Length": 168,
        "Packet Length Mean": 857.8571429, "Average Packet Size": 923.8461538
    },
    ddos: {
        "Destination Port": 80, "Flow Duration": 8.098507, "Total Fwd Packets": 7, "Total Backward Packets": 5,
        "Total Length of Fwd Packets": 50, "Total Length of Bwd Packets": 11607, "Fwd Packet Length Max": 20,
        "Fwd Packet Length Min": 0, "Fwd Packet Length Mean": 7.142857143, "Bwd Packet Length Max": 7215,
        "Bwd Packet Length Min": 0, "Bwd Packet Length Mean": 2321.4, "Flow Bytes/s": 1439.401114, "Flow Packets/s": 1.4817546,
        "Flow IAT Mean": 0.7362279091, "Flow IAT Max": 6.075462, "Fwd Header Length": 152, "Bwd Header Length": 112,
        "Packet Length Mean": 897.1538462, "Average Packet Size": 971.9166667
    },
    portscan: {
        "Destination Port": 84, "Flow Duration": 0.000044, "Total Fwd Packets": 1, "Total Backward Packets": 1,
        "Total Length of Fwd Packets": 0, "Total Length of Bwd Packets": 6, "Fwd Packet Length Max": 0,
        "Fwd Packet Length Min": 0, "Fwd Packet Length Mean": 0, "Bwd Packet Length Max": 6,
        "Bwd Packet Length Min": 6, "Bwd Packet Length Mean": 6, "Flow Bytes/s": 136363.6364, "Flow Packets/s": 45454.54545,
        "Flow IAT Mean": 0.000044, "Flow IAT Max": 0.000044, "Fwd Header Length": 40, "Bwd Header Length": 20,
        "Packet Length Mean": 2, "Average Packet Size": 3
    },
    ssh: {
        "Destination Port": 22, "Flow Duration": 14.201661, "Total Fwd Packets": 21, "Total Backward Packets": 32,
        "Total Length of Fwd Packets": 2008, "Total Length of Bwd Packets": 2745, "Fwd Packet Length Max": 640,
        "Fwd Packet Length Min": 0, "Fwd Packet Length Mean": 95.61904762, "Bwd Packet Length Max": 976,
        "Bwd Packet Length Min": 0, "Bwd Packet Length Mean": 85.78125, "Flow Bytes/s": 334.6791618, "Flow Packets/s": 3.731957832,
        "Flow IAT Mean": 0.2731088654, "Flow IAT Max": 2.501407, "Fwd Header Length": 680, "Bwd Header Length": 1032,
        "Packet Length Mean": 88.01851852, "Average Packet Size": 89.67924528
    },
    web: {
        "Destination Port": 80, "Flow Duration": 5.006127, "Total Fwd Packets": 4, "Total Backward Packets": 4,
        "Total Length of Fwd Packets": 447, "Total Length of Bwd Packets": 530, "Fwd Packet Length Max": 447,
        "Fwd Packet Length Min": 0, "Fwd Packet Length Mean": 111.75, "Bwd Packet Length Max": 530,
        "Bwd Packet Length Min": 0, "Bwd Packet Length Mean": 132.5, "Flow Bytes/s": 195.1608499, "Flow Packets/s": 1.59804176,
        "Flow IAT Mean": 0.715161, "Flow IAT Max": 5.000415, "Fwd Header Length": 136, "Bwd Header Length": 136,
        "Packet Length Mean": 108.5555556, "Average Packet Size": 122.125
    }
};

// Initial App Setup
document.addEventListener("DOMContentLoaded", () => {
    checkAuthSession();
});

async function checkAuthSession() {
    try {
        const res = await fetch('/api/auth/me');
        const data = await res.json();
        if (data.authenticated) enterDashboard(data.role);
        else if (!res.ok) document.getElementById('auth-error').textContent = data.detail || 'Role passwords are not configured. Set IDS_USER_PASSWORD and IDS_ADMIN_PASSWORD, then restart the server.';
    } catch (err) {
        console.error('Unable to check IDS session:', err);
        document.getElementById('auth-error').textContent = 'Cannot reach the IDS server. Start run.py and reload this page.';
    }
}

function enterDashboard(role) {
    currentRole = role;
    document.getElementById('auth-overlay').style.display = 'none';
    document.getElementById('app-root').style.display = '';
    const badge = document.getElementById('role-badge');
    badge.textContent = role === 'admin' ? 'Administrator' : 'User';
    applyRoleUI();
    if (!dashboardInitialized) {
        dashboardInitialized = true;
        updateTime();
        setInterval(updateTime, 1000);
        checkSystemStatus();
        setInterval(checkSystemStatus, 6000);
        initDashboardChart();
        loadPreset(false);
    }
    restoreTabFromLocation();
}

function applyRoleUI() {
    document.querySelectorAll('[data-admin-only="true"]').forEach(el => {
        el.hidden = currentRole !== 'admin';
    });
    document.querySelectorAll('[data-user-only="true"]').forEach(el => {
        el.hidden = currentRole !== 'user';
    });
}

async function signIn(event) {
    event.preventDefault();
    const error = document.getElementById('auth-error');
    const button = document.getElementById('auth-submit');
    error.textContent = '';
    button.disabled = true;
    try {
        const res = await fetch('/api/auth/login', {
            method: 'POST', headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({role: document.getElementById('auth-role').value,
                                  password: document.getElementById('auth-password').value})
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || 'Sign-in failed.');
        document.getElementById('auth-password').value = '';
        enterDashboard(data.role);
    } catch (err) {
        error.textContent = err.message;
    } finally {
        button.disabled = false;
    }
}

async function signOut() {
    await fetch('/api/auth/logout', {method: 'POST'});
    window.location.reload();
}

async function uploadTrafficCSV() {
    const file = document.getElementById('traffic-csv-file').files[0];
    const results = document.getElementById('csv-results');
    if (!file) { results.textContent = 'Choose a CSV file first.'; return; }
    if (file.size > 5 * 1024 * 1024) { results.textContent = 'CSV upload is limited to 5 MB.'; return; }
    results.textContent = 'Analyzing flows…';
    try {
        const response = await fetch('/api/analyze/csv', {
            method: 'POST', headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({csv_text: await file.text()})
        });
        const data = await response.json();
        if (!response.ok) throw new Error(data.detail || 'CSV analysis failed.');
        const rows = data.rows.map(item => `<tr><td>${item.row}</td><td>${escapeHTML(item.error || item.prediction || '')}</td><td>${escapeHTML(item.verdict || '—')}</td><td>${item.confidence == null ? '—' : (item.confidence * 100).toFixed(1) + '%'}</td></tr>`).join('');
        results.innerHTML = `<p>Processed ${data.processed} rows.</p><div class="table-container"><table><thead><tr><th>CSV row</th><th>Prediction / status</th><th>Verdict</th><th>Confidence</th></tr></thead><tbody>${rows}</tbody></table></div>`;
    } catch (err) { results.textContent = err.message; }
}

async function runAdversarialEvaluation() {
    const button = document.getElementById('btn-run-robustness');
    const output = document.getElementById('robustness-results');
    const maxPerFamily = Math.max(1, Math.min(25, Number(document.getElementById('robustness-samples').value) || 10));
    button.disabled = true;
    output.textContent = 'Running offline evaluation on the CICIDS test split. This may take a few minutes.';
    try {
        const response = await fetch('/api/robustness/evaluate', {
            method: 'POST', headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({max_per_family: maxPerFamily})
        });
        const data = await response.json();
        if (!response.ok) throw new Error(data.detail || 'Evaluation failed.');
        const pct = value => value == null ? 'N/A' : (value * 100).toFixed(1) + '%';
        const rows = Object.entries(data.per_attack_family || {}).map(([family, metrics]) => `<tr><td>${family}</td><td>${metrics.samples}</td><td>${pct(metrics.baseline_classifier_attack_rate)}</td><td>${pct(metrics.baseline_combined_detection_rate)}</td><td>${pct(metrics.single_feature_classifier_evasion_rate)}</td><td>${pct(metrics.coordinated_classifier_evasion_rate)}</td><td>${pct(metrics.single_feature_system_evasion_rate)}</td><td>${pct(metrics.coordinated_system_evasion_rate)}</td></tr>`).join('');
        const featureRows = (data.feature_impact || []).slice(0, 15).map(item => `<tr><td>${item.feature}</td><td>${item.tests}</td><td>${pct(item.classifier_evasion_rate)}</td><td>${pct(item.full_system_evasion_rate)}</td><td>${item.mean_original_class_confidence_drop == null ? 'N/A' : (item.mean_original_class_confidence_drop * 100).toFixed(2) + ' pp'}</td><td>${item.mean_benign_probability_change == null ? 'N/A' : (item.mean_benign_probability_change * 100).toFixed(2) + ' pp'}</td></tr>`).join('');
        output.innerHTML = `<p><strong>Test flows:</strong> ${data.samples} · <strong>Detected by classifier at baseline:</strong> ${data.baseline_classifier_detected_samples} · <strong>Baseline full-system detection:</strong> ${pct(data.baseline_combined_detection_rate)}</p><p><strong>Classifier-only evasion:</strong> single feature ${pct(data.single_feature_classifier_evasion_rate)}, coordinated ${pct(data.coordinated_classifier_evasion_rate)} · <strong>Full IDS evasion:</strong> single feature ${pct(data.single_feature_system_evasion_rate)}, coordinated ${pct(data.coordinated_system_evasion_rate)}</p><h3>Features with the largest measured effect</h3><p class="text-muted">Ranked by attack-to-BENIGN prediction flips, then increase in BENIGN probability. Confidence values are probability-point changes.</p><div class="table-container"><table><thead><tr><th>Changed feature</th><th>Tests</th><th>RF changed to BENIGN</th><th>Full IDS evasion</th><th>Mean original-class confidence drop</th><th>Mean BENIGN probability change</th></tr></thead><tbody>${featureRows || '<tr><td colspan="6">No baseline-detected attack samples to evaluate.</td></tr>'}</tbody></table></div><h3>Results by attack family</h3><div class="table-container"><table><thead><tr><th>True attack family</th><th>Flows</th><th>Baseline RF detects</th><th>Baseline full IDS detects</th><th>Single-feature RF evasion</th><th>Coordinated RF evasion</th><th>Single-feature full IDS evasion</th><th>Coordinated full IDS evasion</th></tr></thead><tbody>${rows}</tbody></table></div><p class="text-muted">${data.protocol}<br>${data.confidence_definition}<br>${data.interpretation}</p>`;
    } catch (err) { output.textContent = err.message; }
    finally { button.disabled = false; }
}

const DETAILED_NSL_HISTORY_KEY = 'xaiIdsDetailedNslFamilyRunsV1';
const DETAILED_NSL_MAX_HISTORY = 20;
const DETAILED_NSL_MODELS = [
    ['Binary Random Forest', 'Binary RF'],
    ['Multi-class Random Forest', 'Multi-class RF'],
    ['Isolation Forest', 'Isolation Forest'],
    ['Multi-class RF OR Isolation Forest', 'Combined: Multi-class RF OR IF'],
    ['Binary RF OR Isolation Forest', 'Combined: Binary RF OR IF'],
    ['All three detectors OR', 'Combined: all three'],
];
let currentDetailedNslRun = null;

function readDetailedNslHistory() {
    try {
        const runs = JSON.parse(localStorage.getItem(DETAILED_NSL_HISTORY_KEY) || '[]');
        return Array.isArray(runs) ? runs : [];
    }
    catch (_) { return []; }
}

function saveDetailedNslRun(data) {
    const entry = {...data, client_run_id: `${Date.now()}-${Math.random().toString(16).slice(2, 8)}`, saved_at: new Date().toISOString()};
    const history = readDetailedNslHistory().filter(run => run.client_run_id !== entry.client_run_id);
    history.push(entry);
    try {
        localStorage.setItem(DETAILED_NSL_HISTORY_KEY, JSON.stringify(history.slice(-DETAILED_NSL_MAX_HISTORY)));
        entry.saved_in_browser = true;
    } catch (_) {
        entry.saved_in_browser = false;
    }
    return entry;
}

function updateDetailedNslHistory() {
    const family = document.getElementById('u2r-family').value;
    const select = document.getElementById('u2r-history-run');
    const historyElement = document.getElementById('u2r-history-summary');
    const runs = readDetailedNslHistory().filter(run => run.dataset === 'NSL-KDD' && run.held_out_family === family).reverse();
    select.innerHTML = runs.map(run => `<option value="${escapeHTML(run.client_run_id)}">${escapeHTML(run.saved_at || '')} · ${escapeHTML(run.held_out_family)} · ${escapeHTML(run.client_run_id)} · ${run.test_attack_samples ?? 0} attacks</option>`).join('') || '<option value="">No saved runs for this family</option>';
    const rows = runs.map(run => {
        const metrics = run.individual_detection || {};
        const detected = name => metrics[name]?.attack_samples_detected ?? 0;
        return `<tr><td>${escapeHTML(run.saved_at || '')}</td><td>${escapeHTML(run.client_run_id)}</td><td>${run.test_attack_samples ?? 0}</td><td>${detected('Binary Random Forest')}</td><td>${detected('Multi-class Random Forest OR Isolation Forest')}</td><td>${detected('Isolation Forest')}</td></tr>`;
    }).join('');
    historyElement.innerHTML = `<div class="table-container loafo-history-table"><table><thead><tr><th>Saved at</th><th>Run ID</th><th>Attack samples</th><th>Binary RF detected</th><th>Multiclass RF + IF detected</th><th>IF detected</th></tr></thead><tbody>${rows || '<tr><td colspan="6">No saved runs for this family yet.</td></tr>'}</tbody></table></div>`;
    updateDetailedNslHistoryActions();
}

function updateDetailedNslHistoryActions() {
    const family = document.getElementById('u2r-family').value;
    const selectedId = document.getElementById('u2r-history-run').value;
    const selectedRun = readDetailedNslHistory().find(run => run.client_run_id === selectedId);
    document.getElementById('btn-view-u2r-run').disabled = !selectedRun;
    document.getElementById('btn-compare-u2r-run').disabled = !currentDetailedNslRun || currentDetailedNslRun.held_out_family !== family || !selectedRun || selectedRun.client_run_id === currentDetailedNslRun.client_run_id || selectedRun.held_out_family !== currentDetailedNslRun.held_out_family;
}

function renderDetailedNslResult(run, comparisonRun = null, statusLabel = 'Completed') {
    const output = document.getElementById('u2r-results');
    const familyNames = {DOS: 'DoS', PROBE: 'Probe', R2L: 'R2L', U2R: 'U2R'};
    const family = familyNames[run.held_out_family] || run.held_out_family || 'Unknown';
    const metrics = run.individual_detection || {};
    const pct = percentage;
    const getMetric = name => metrics[name] || {};
    const attackSamples = run.test_attack_samples ?? run.u2r_test_samples ?? 0;
    const binary = getMetric('Binary Random Forest');
    const combined = getMetric('Multi-class RF OR Isolation Forest');
    const cards = [
        ['Dataset / family', `${run.dataset || 'NSL-KDD'} · ${family}`, 'cyan'],
        ['Held-out attack samples', attackSamples, 'amber'],
        ['Binary RF detection', `${binary.attack_samples_detected ?? 0}/${attackSamples} · ${pct(binary.recall)}`, 'blue'],
        ['Multi-class RF + IF', `${combined.attack_samples_detected ?? 0}/${attackSamples} · ${pct(combined.recall)}`, 'red'],
        ['Benign false-alert target', `${run.iforest_false_alert_budget_percent ?? 'N/A'}%`, 'amber'],
    ].map(([label, value, color]) => `<div class="card stat-card"><div class="stat-icon-wrapper ${color}"><i class="fa-solid fa-chart-simple"></i></div><div class="stat-details"><span class="stat-label">${escapeHTML(label)}</span><span class="stat-value">${escapeHTML(value)}</span></div></div>`).join('');
    const metricRows = DETAILED_NSL_MODELS.map(([name, label]) => {
        const metric = getMetric(name);
        const cm = metric.confusion_matrix || [[0, 0], [0, 0]];
        return `<tr><td>${escapeHTML(label)}</td><td>${metric.attack_samples_detected ?? 0}/${attackSamples}</td><td>${pct(metric.recall)}</td><td>${pct(metric.precision)}</td><td>${pct(metric.f1)}</td><td>${pct(metric.accuracy)}</td><td>${pct(metric.false_positive_rate)}</td><td>${pct(metric.false_negative_rate)}</td><td>${cm[0]?.[0] ?? 0}</td><td>${cm[0]?.[1] ?? 0}</td><td>${cm[1]?.[0] ?? 0}</td><td>${cm[1]?.[1] ?? 0}</td></tr>`;
    }).join('');
    const comparisonMetrics = comparisonRun ? DETAILED_NSL_MODELS.map(([name, label]) => {
        const current = getMetric(name);
        const previous = comparisonRun.individual_detection?.[name] || {};
        const delta = Number(current.recall || 0) - Number(previous.recall || 0);
        return `<tr><td>${escapeHTML(label)}</td><td>${pct(current.recall)}</td><td>${pct(previous.recall)}</td><td>${delta > 0 ? '+' : ''}${(delta * 100).toFixed(1)} pp</td><td>${pct(current.false_positive_rate)}</td><td>${pct(previous.false_positive_rate)}</td></tr>`;
    }).join('') : '';
    const comparisonLabel = comparisonRun ? ` · compared with saved run ${escapeHTML(comparisonRun.client_run_id)} (${escapeHTML(comparisonRun.saved_at || '')})` : '';
    const comparisonBars = comparisonRun?.individual_detection || {};
    const chartRows = DETAILED_NSL_MODELS.map(([name, label]) => {
        const currentRate = getMetric(name).recall ?? 0;
        const oldRate = comparisonBars[name]?.recall;
        const bar = (legend, value, saved = false) => `<div class="loafo-bar-line"><span>${legend}</span><div class="loafo-bar-track" role="img" aria-label="${escapeHTML(label)} ${legend} detection ${pct(value)}"><div class="loafo-bar-fill${saved ? ' saved' : ''}" style="width:${Math.max(0, Math.min(100, Number(value || 0) * 100))}%"></div></div><span class="loafo-bar-value">${pct(value)}</span></div>`;
        return `<div class="loafo-chart-row"><span class="loafo-chart-label">${escapeHTML(label)}</span><div class="loafo-bar-set">${bar(comparisonRun ? 'Current' : 'Detection', currentRate)}${oldRate == null ? '' : bar('Saved run', oldRate, true)}</div></div>`;
    }).join('');
    const shapGroups = new Map();
    const explanationRows = (run.flows || []).flatMap(flow => (flow.shap_top_features || []).map(item => {
        const feature = String(item.feature);
        const group = shapGroups.get(feature) || {total: 0, count: 0};
        group.total += Math.abs(Number(item.shap_value) || 0); group.count += 1; shapGroups.set(feature, group);
        const contribution = Number(item.shap_value) || 0;
        return `<tr><td>${flow.test_row}</td><td>${escapeHTML(flow.actual_attack_type || flow.actual_u2r_type || '')}</td><td>${escapeHTML(flow.multiclass_rf_prediction || '')}</td><td>${escapeHTML(feature)}</td><td>${contribution > 0 ? '+' : ''}${contribution.toFixed(5)}</td><td>${contribution >= 0 ? 'Supports predicted class' : 'Opposes predicted class'}</td></tr>`;
    })).join('');
    const shapImportance = [...shapGroups.entries()].map(([feature, values]) => ({feature, mean: values.total / values.count, count: values.count})).sort((a, b) => b.mean - a.mean).slice(0, 12);
    const maxImportance = Math.max(0.000001, ...shapImportance.map(item => item.mean));
    const importanceRows = shapImportance.map(item => `<div class="loafo-chart-row"><span class="loafo-chart-label">${escapeHTML(item.feature)}</span><div class="loafo-bar-set"><div class="loafo-bar-line"><span>Mean |SHAP|</span><div class="loafo-bar-track"><div class="loafo-bar-fill" style="width:${Math.min(100, item.mean / maxImportance * 100)}%"></div></div><span class="loafo-bar-value">${item.mean.toFixed(4)}</span></div></div></div>`).join('');
    const shapStatus = run.shap_explanation_error ? `<p class="text-red">SHAP explanation failed: ${escapeHTML(run.shap_explanation_error)}</p>` : `<p class="text-muted">SHAP explains the predicted-class output of the Multi-class Random Forest only. ${run.shap_explained_samples ?? 0} held-out flows were explained.</p>`;
    const multiclassLabels = (run.multiclass_rf_confusion_matrix_labels || []).map(escapeHTML);
    const multiclassRows = (run.multiclass_rf_confusion_matrix || []).map((row, index) => `<tr><th>${multiclassLabels[index] || ''}</th>${row.map(value => `<td>${value}</td>`).join('')}</tr>`).join('');
    const overlap = run.overlap_analysis_binary_rf_vs_if || {};
    const savedStatus = run.saved_in_browser === false ? 'Not saved (browser storage unavailable or full)' : 'Saved in this browser';
    output.innerHTML = `<div class="card padding-md" style="margin-bottom:16px;"><span class="badge ${statusLabel === 'Completed' ? 'bg-active' : 'bg-warning'}">${escapeHTML(statusLabel)}</span><strong style="margin-left:10px;">${escapeHTML(run.dataset || 'NSL-KDD')} · ${escapeHTML(family)} holdout</strong><span class="text-muted">${comparisonLabel}</span><p class="text-muted" style="margin:10px 0 0;">${attackSamples} attack samples · ${run.test_benign_control_rows ?? 0} independent benign controls · ${escapeHTML(savedStatus)}</p></div><div class="stat-grid">${cards}</div><div class="card padding-lg margin-bottom-md"><div class="card-header"><h3>Detector performance</h3></div><p class="text-muted">Detection metrics use the selected held-out family. FPR uses independent KDDTest+ benign controls. Confusion matrix columns show actual counts: TN, FP, FN, TP.</p><div class="table-container"><table><thead><tr><th>Model / decision rule</th><th>Detected</th><th>Recall</th><th>Precision</th><th>F1</th><th>Accuracy</th><th>FPR</th><th>FNR</th><th>TN</th><th>FP</th><th>FN</th><th>TP</th></tr></thead><tbody>${metricRows}</tbody></table></div><p><strong>Combined IDS rule:</strong> an alert is raised when the corresponding Random Forest predicts an attack OR Isolation Forest flags an anomaly. The table distinguishes multiclass-RF + IF, binary-RF + IF, and all-three combinations.</p><p>${escapeHTML(run.why_binary_and_multiclass_differ || '')}</p><h4>Binary RF / Isolation Forest overlap</h4><p>Binary RF only <strong>${overlap.binary_rf_only ?? 0}</strong> · IF only <strong>${overlap.if_only ?? 0}</strong> · both <strong>${overlap.both ?? 0}</strong> · missed by both <strong>${overlap.missed_by_both ?? 0}</strong>. IF added ${overlap.if_new_detections_beyond_binary_rf ?? 0} detections beyond Binary RF at this threshold.</p></div><div class="card padding-lg margin-bottom-md"><div class="card-header"><h3>Detection rate comparison</h3></div><p class="text-muted">Bar length shows held-out attack recall on a 0–100% scale. ${comparisonRun ? 'Cyan shows this run; purple shows the saved run.' : 'Save another run of this family to compare them side by side.'}</p><div class="loafo-family-chart">${chartRows}</div>${comparisonRun ? `<div class="table-container"><table><thead><tr><th>Model</th><th>Current recall</th><th>Saved recall</th><th>Recall change</th><th>Current FPR</th><th>Saved FPR</th></tr></thead><tbody>${comparisonMetrics}</tbody></table></div>` : ''}</div><div class="card padding-lg margin-bottom-md"><div class="card-header"><h3>SHAP feature importance</h3></div>${shapStatus}<p class="text-muted">Mean absolute SHAP is aggregated only from the displayed top features for explained rows; it is a compact summary, not a global explanation of Isolation Forest.</p><div class="loafo-chart">${importanceRows || '<p class="text-muted">No per-flow SHAP values are available for this run.</p>'}</div><h4>Individual Multi-class RF explanations</h4><div class="table-container"><table><thead><tr><th>Test row</th><th>Actual attack type</th><th>RF predicted class</th><th>Feature</th><th>SHAP value</th><th>Contribution to predicted class</th></tr></thead><tbody>${explanationRows || '<tr><td colspan="6">No SHAP feature explanations were returned.</td></tr>'}</tbody></table></div></div><div class="card padding-lg"><div class="card-header"><h3>Experiment and leakage audit</h3></div><div class="stat-grid"><div><span class="stat-label">Dataset</span><div>NSL-KDD · KDDTrain+ / KDDTest+</div></div><div><span class="stat-label">Selected held-out family</span><div>${escapeHTML(family)} · ${escapeHTML((run.held_out_labels || []).length)} labels</div></div><div><span class="stat-label">Held-family rows excluded from training</span><div>${run.held_family_rows_removed_from_training ?? 0}</div></div><div><span class="stat-label">Calibration rows kept out of RF fit</span><div>${run.calibration_rows_excluded_from_rf_training ?? run.calibration_rows ?? 0}</div></div></div><p class="text-muted">${escapeHTML(run.protocol || '')}<br>${escapeHTML(run.interpretation || '')}</p><h4>Multi-class RF attack-label confusion matrix</h4><p class="text-muted">Rows are actual held-family labels; columns are RF predictions.</p><div class="table-container"><table><thead><tr><th>Actual \ Predicted</th>${multiclassLabels.map(label => `<th>${label}</th>`).join('')}</tr></thead><tbody>${multiclassRows || '<tr><td colspan="2">No class confusion data.</td></tr>'}</tbody></table></div></div>`;
}

function viewSavedDetailedNslRun() {
    const runId = document.getElementById('u2r-history-run').value;
    const run = readDetailedNslHistory().find(item => item.client_run_id === runId);
    if (!run) return;
    currentDetailedNslRun = run;
    renderDetailedNslResult(run, null, 'Saved result');
    updateDetailedNslHistory();
}

function compareSavedDetailedNslRun() {
    if (!currentDetailedNslRun) return;
    const runId = document.getElementById('u2r-history-run').value;
    const comparison = readDetailedNslHistory().find(item => item.client_run_id === runId);
    if (!comparison || comparison.client_run_id === currentDetailedNslRun.client_run_id || comparison.held_out_family !== currentDetailedNslRun.held_out_family) return;
    renderDetailedNslResult(currentDetailedNslRun, comparison);
}

async function runU2REvaluation() {
    const button = document.getElementById('btn-run-u2r');
    const output = document.getElementById('u2r-results');
    const family = document.getElementById('u2r-family').value;
    const familyName = {DOS: 'DoS', PROBE: 'Probe', R2L: 'R2L', U2R: 'U2R'}[family] || family;
    const explanationLimit = Math.max(1, Math.min(20, Number(document.getElementById('u2r-explanation-limit').value) || 10));
    const falseAlertBudget = Number(document.getElementById('u2r-iforest-budget').value) || 5;
    button.disabled = true;
    output.innerHTML = `<div class="card padding-md"><span class="badge bg-warning">Running</span><p>Evaluating ${escapeHTML(familyName)} using NSL-KDD KDDTrain+ and KDDTest+. The first run can take a few minutes.</p></div>`;
    try {
        const response = await fetch('/api/research/nsl-kdd-family/evaluate', {
            method: 'POST', headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({family, explanation_limit: explanationLimit, iforest_false_alert_budget_percent: falseAlertBudget})
        });
        const data = await response.json().catch(() => ({detail: `The server returned HTTP ${response.status} without a readable error message.`}));
        if (!response.ok) throw new Error(data.detail || `Evaluation failed with HTTP ${response.status}.`);
        if (!data || !data.individual_detection || !Array.isArray(data.flows)) throw new Error('The server response is missing required evaluation results. Refresh the app and try again.');
        currentDetailedNslRun = saveDetailedNslRun(data);
        renderDetailedNslResult(currentDetailedNslRun);
        updateDetailedNslHistory();
    } catch (error) {
        output.innerHTML = `<div class="card padding-md" style="border-left:4px solid var(--red);"><span class="badge bg-threat">Experiment failed</span><p style="margin:12px 0 4px;">${escapeHTML(error.message || 'The evaluation could not be completed.')}</p><p class="text-muted">Check that the NSL-KDD files are available and the server is running, then retry. No evaluation result was saved for this attempt.</p></div>`;
    } finally {
        button.disabled = false;
    }
}

// System Clock
function updateTime() {
    const timeEl = document.getElementById("system-time");
    if (timeEl) {
        const now = new Date();
        timeEl.textContent = now.toLocaleTimeString();
    }
}

// Tab switcher. Hash routes make the current page refresh-safe in this single-page app.
function restoreTabFromLocation() {
    const requestedTab = String(window.location.hash || '').slice(1);
    const isAdminTab = ['explainability', 'robustness', 'unseen'].includes(requestedTab);
    switchTab(TAB_IDS.has(requestedTab) && (!isAdminTab || currentRole === 'admin') ? requestedTab : 'dashboard', false);
}

function switchTab(tabId, updateLocation = true) {
    if (!TAB_IDS.has(tabId)) return false;
    if (['explainability', 'robustness', 'unseen'].includes(tabId) && currentRole !== 'admin') return false;

    const activeView = document.getElementById(`tab-${tabId}`);
    if (!activeView || activeView.hidden) return false;

    currentTab = tabId;
    if (tabId === 'model') loadSavedModelUnseenResults();
    if (tabId === 'unseen' && currentRole === 'admin' && document.querySelector('.unseen-history')?.open) loadLoafoHistory();

    document.querySelectorAll('.nav-btn').forEach(btn => btn.classList.remove('active'));
    const activeBtn = document.getElementById(`tab-${tabId}-btn`);
    if (activeBtn) activeBtn.classList.add('active');

    document.querySelectorAll('.tab-view').forEach(view => view.classList.remove('active'));
    activeView.classList.add('active');

    const titles = {
        dashboard: 'Security Dashboard',
        sniffer: 'Live Traffic Sniffer',
        manual: 'Manual Flow Analyzer',
        model: 'Model Evaluation',
        explainability: 'Model Explainability',
        robustness: 'Adversarial Evasion Tests',
        unseen: 'Unseen Attack Evaluation'
    };
    const title = document.getElementById('page-title');
    if (title) title.textContent = titles[tabId];

    if (updateLocation && window.location.hash !== `#${tabId}`) {
        window.history.pushState({tabId}, '', `#${tabId}`);
    }
    return true;
}

window.addEventListener('popstate', restoreTabFromLocation);
window.addEventListener('hashchange', restoreTabFromLocation);

async function runNslEvaluation() {
    const button = document.getElementById('btn-nsl-evaluation');
    const output = document.getElementById('nsl-baseline-summary');
    button.disabled = true;
    output.textContent = 'Evaluating official KDDTrain+ / KDDTest+ partitions. This can use CPU for a few minutes; it does not replace saved models.';
    try {
        const response = await fetch('/api/evaluation/nsl-kdd', {method: 'POST'});
        const data = await response.json();
        if (!response.ok) throw new Error(data.detail || 'NSL-KDD evaluation failed.');
        if (!data.available) { output.textContent = data.reason; return; }
        const rf = data.random_forest_family_classification;
        const perFamily = Object.entries(rf.per_family).map(([label, metric]) => `<tr><td>${escapeHTML(label)}</td><td>${percentage(metric.precision)}</td><td>${percentage(metric.recall)}</td><td>${percentage(metric['f1-score'])}</td><td>${metric.support}</td></tr>`).join('');
        const binary = Object.entries(data.binary_detection).map(([name, metric]) => `<tr><td>${escapeHTML(name)}</td><td>${percentage(metric.accuracy)}</td><td>${percentage(metric.precision)}</td><td>${percentage(metric.recall)}</td><td>${percentage(metric.f1)}</td><td>${percentage(metric.false_positive_rate)}</td><td>${percentage(metric.false_negative_rate)}</td><td>${escapeHTML(metric.confusion_matrix.map(row => row.join('/')).join(' ; '))}</td></tr>`).join('');
        output.innerHTML = `<p>${escapeHTML(data.protocol)}</p><p>Rows: ${data.rows.training} training · ${data.rows.test} test · ${data.rows.normal_calibration} normal calibration.</p><h3>Random Forest family classification</h3><p>Accuracy ${percentage(rf.accuracy)} · weighted precision ${percentage(rf.weighted_precision)} · weighted recall ${percentage(rf.weighted_recall)} · weighted F1 ${percentage(rf.weighted_f1)}</p><div class="table-container"><table><thead><tr><th>Family</th><th>Precision</th><th>Recall</th><th>F1</th><th>Support</th></tr></thead><tbody>${perFamily}</tbody></table></div><p>Family confusion matrix (${escapeHTML(rf.labels.join(', '))}; rows actual, columns predicted): ${escapeHTML(rf.confusion_matrix.map(row => row.join('/')).join(' ; '))}</p><h3>Binary detection</h3><div class="table-container"><table><thead><tr><th>Detector</th><th>Accuracy</th><th>Precision</th><th>Recall</th><th>F1</th><th>FPR</th><th>FNR</th><th>Confusion matrix TN/FP ; FN/TP</th></tr></thead><tbody>${binary}</tbody></table></div><p class="text-muted">Isolation Forest is an anomaly detector and does not classify attack families. SHAP is not attributed to Isolation Forest.</p>`;
    } catch (error) { output.textContent = error.message; }
    finally { button.disabled = false; }
}

let currentLoafoRun = null;
let configuredLoafoAttemptState = 'idle';
let lastUploadedLoafoResult = null;
let savedLoafoRuns = [];

async function readLoafoResponse(response, fallbackMessage) {
    let data = null;
    try { data = await response.json(); } catch (_) { /* Keep the HTTP fallback below. */ }
    if (!response.ok) {
        const detail = data?.detail;
        const message = Array.isArray(detail)
            ? detail.map(item => `${(Array.isArray(item.loc) ? item.loc : []).slice(1).join('.') || 'Input'}: ${item.msg || 'Invalid value'}`).join('; ')
            : typeof detail === 'string' ? detail : '';
        throw new Error(message || `${fallbackMessage} (HTTP ${response.status}).`);
    }
    if (!data || typeof data !== 'object') throw new Error(`${fallbackMessage}: the server returned an empty or unreadable response.`);
    return data;
}

async function fetchLoafo(url, options) {
    try { return await fetch(url, options); }
    catch (error) {
        if (error instanceof TypeError) {
            const origin = window.location.origin === 'null' ? 'http://127.0.0.1:8000' : window.location.origin;
            throw new Error(`Cannot reach the IDS backend at ${origin}. Start the app with python .\\run.py and open the dashboard from that same address.`);
        }
        throw error;
    }
}

function setLoafoStatus(message, state = 'running') {
    const status = document.getElementById('loafo-run-status');
    status.hidden = !message;
    status.className = `unseen-status${state === 'failed' ? ' is-failed' : state === 'success' ? ' is-success' : ''}`;
    status.setAttribute('role', state === 'failed' ? 'alert' : 'status');
    status.setAttribute('aria-live', state === 'failed' ? 'assertive' : 'polite');
    status.textContent = message || '';
}

function renderLoafoResults(data, source = 'Built-in LOAFO') {
    const output = document.getElementById('loafo-results');
    const summary = data.summary || {};
    const models = summary.models || {};
    const folds = (data.results || []).filter(fold => fold.available !== false);
    const detectors = [
        {key:'binary_random_forest', label:'Binary Random Forest', metric:models.binary_random_forest, color:'#19c5d8', positive:'Attack'},
        {key:'isolation_forest', label:'Isolation Forest · anomaly detector', metric:models.isolation_forest, color:'#a78bfa', positive:'Anomaly'}
    ].filter(detector => detector.metric);
    if (!detectors.length || !folds.length) {
        output.innerHTML = '<p class="text-muted">This evaluation returned no usable held-out-family results.</p>';
        return;
    }
    const metrics = [
        ['Attack detection rate / recall', 'recall'],
        ['False-positive rate', 'false_positive_rate'],
        ['Precision', 'precision'],
        ['F1-score', 'f1']
    ];
    const cards = detectors.map(detector => `<section class="unseen-detector"><h3>${detector.label}</h3><div class="unseen-metric-grid">${metrics.map(([label,key]) => `<article class="unseen-metric"><span>${label}</span><strong>${percentage(detector.metric[key])}</strong></article>`).join('')}</div></section>`).join('');

    const familyWidth = Math.max(760, folds.length * 112 + 100);
    const chartHeight = 330, left = 58, right = 20, top = 22, bottom = 104;
    const plotHeight = chartHeight - top - bottom, plotWidth = familyWidth - left - right;
    const groupWidth = plotWidth / folds.length, barWidth = Math.min(28, groupWidth * 0.24);
    let familyChart = `<svg viewBox="0 0 ${familyWidth} ${chartHeight}" role="img" aria-label="Grouped bar chart of detection rates by held-out attack family">`;
    for (let tick = 0; tick <= 100; tick += 20) {
        const y = top + plotHeight * (1 - tick / 100);
        familyChart += `<line x1="${left}" y1="${y}" x2="${familyWidth-right}" y2="${y}" stroke="rgba(148,163,184,.2)"/><text x="${left-9}" y="${y+4}" text-anchor="end" fill="#9aa9bd" font-size="11">${tick}%</text>`;
    }
    folds.forEach((fold, index) => {
        const center = left + groupWidth * (index + .5);
        detectors.forEach((detector, detectorIndex) => {
            const value = fold[detector.key]?.recall;
            if (value == null) return;
            const height = plotHeight * Math.max(0, Math.min(1, Number(value)));
            const x = center + (detectorIndex - (detectors.length - 1) / 2) * (barWidth + 5) - barWidth / 2;
            const y = top + plotHeight - height;
            familyChart += `<rect x="${x}" y="${y}" width="${barWidth}" height="${height}" rx="3" fill="${detector.color}"><title>${escapeHTML(fold.held_out_family)} · ${detector.label}: ${percentage(value)}</title></rect>`;
        });
        const familyLabel = escapeHTML(fold.held_out_family || 'Unknown');
        familyChart += `<text transform="translate(${center},${top+plotHeight+16}) rotate(45)" text-anchor="start" fill="#c4cfdd" font-size="11">${familyLabel}</text>`;
    });
    familyChart += '</svg>';
    const legend = detectors.map(detector => `<span class="unseen-legend"><i style="background:${detector.color}"></i>${detector.label}</span>`).join('');

    const comparisons = metrics.map(([label,key]) => `<div class="unseen-compare-metric"><strong>${label}</strong>${detectors.map(detector => {
        const value = detector.metric[key];
        const width = value == null ? 0 : Math.max(0, Math.min(100, Number(value) * 100));
        return `<div class="unseen-compare-row"><span>${detector.label}</span><div class="unseen-track"><i style="width:${width}%;background:${detector.color}"></i></div><b>${percentage(value)}</b></div>`;
    }).join('')}</div>`).join('');

    const matrices = detectors.map(detector => {
        const matrix = detector.metric.confusion_matrix;
        const predicted = detector.key === 'isolation_forest' ? 'Predicted Anomaly' : 'Predicted Attack';
        if (!Array.isArray(matrix) || matrix.length < 2) return `<section class="unseen-matrix"><h3>${detector.label}</h3><p class="text-muted">No confusion matrix was returned.</p></section>`;
        return `<section class="unseen-matrix"><h3>${detector.label}</h3><div class="table-container"><table><thead><tr><th>Actual / Predicted</th><th>Predicted Normal</th><th>${predicted}</th></tr></thead><tbody><tr><th>Actual Normal</th><td>${matrix[0]?.[0] ?? '—'}</td><td>${matrix[0]?.[1] ?? '—'}</td></tr><tr><th>Actual Attack</th><td>${matrix[1]?.[0] ?? '—'}</td><td>${matrix[1]?.[1] ?? '—'}</td></tr></tbody></table></div></section>`;
    }).join('');

    const familyRows = folds.map(fold => `<tr><td>${escapeHTML(fold.held_out_family)}</td><td>${fold.test_attack_samples ?? '—'}</td><td>${percentage(fold.binary_random_forest?.recall)}</td><td>${percentage(fold.isolation_forest?.recall)}</td></tr>`).join('');
    const sourceNote = source === 'Uploaded held-out-family evaluation'
        ? 'Uploaded rows were evaluation-only. Each reported attack family was excluded from its configured training fold.'
        : 'Each attack family is evaluated in a separate fold and excluded from that fold’s training and calibration.';
    const totalSamples = summary.total_attack_samples_tested ?? folds.reduce((sum, fold) => sum + Number(fold.test_attack_samples || 0), 0);
    output.innerHTML = `<section class="unseen-results-heading"><div><h2>${source} · ${escapeHTML(data.dataset || '')}</h2><p>${sourceNote}</p></div><span>${totalSamples.toLocaleString()} attack samples</span></section>
        <section class="unseen-results-section"><h2>Overall metrics</h2><div class="unseen-detectors">${cards}</div></section>
        <section class="unseen-results-section"><h2>Attack-family detection</h2><div class="unseen-legend">${legend}</div><div class="unseen-chart-scroll"><div class="unseen-family-chart" style="min-width:${familyWidth}px">${familyChart}</div></div></section>
        <section class="unseen-results-section"><h2>Detector comparison</h2><div class="unseen-comparison">${comparisons}</div></section>
        <section class="unseen-results-section"><h2>Binary confusion matrices</h2><div class="unseen-matrices">${matrices}</div></section>
        <section class="unseen-results-section"><h2>Per-family results</h2><div class="table-container"><table><thead><tr><th>Attack family</th><th>Test samples</th><th>Binary RF detection rate</th><th>Isolation Forest suspicious rate</th></tr></thead><tbody>${familyRows}</tbody></table></div></section>`;
}

async function renderLoafoHistory(runs) {
    savedLoafoRuns = (runs || []).slice().reverse();
    const target = document.getElementById('loafo-history-summary');
    if (!savedLoafoRuns.length) {
        target.innerHTML = '<p class="text-muted">No saved experiments yet.</p>';
        return;
    }
    target.innerHTML = `<div class="table-container"><table><thead><tr><th>Date</th><th>Dataset</th><th>Attack families</th><th>Attack samples</th><th>Binary RF recall</th><th>Isolation Forest suspicious rate</th></tr></thead><tbody>${savedLoafoRuns.map(run => {
        const families = (run.results || []).filter(fold => fold.available !== false).map(fold => escapeHTML(fold.held_out_family)).join(', ');
        return `<tr><td>${escapeHTML(run.created_at || '')}</td><td>${escapeHTML(run.dataset || '')}</td><td>${families || '—'}</td><td>${run.summary?.total_attack_samples_tested ?? 0}</td><td>${percentage(run.summary?.models?.binary_random_forest?.recall)}</td><td>${percentage(run.summary?.models?.isolation_forest?.recall)}</td></tr>`;
    }).join('')}</tbody></table></div>`;
}

async function loadLoafoHistory() {
    const target = document.getElementById('loafo-history-summary');
    target.innerHTML = '<p class="text-muted">Loading saved experiments…</p>';
    try {
        const response = await fetchLoafo('/api/research/loafo/history');
        const data = await readLoafoResponse(response, 'Could not load previous experiments');
        renderLoafoHistory(data.runs || []);
    } catch (error) {
        target.innerHTML = `<p class="text-red" role="alert">${escapeHTML(error.message || 'Could not load previous experiments.')}</p>`;
    }
}

document.querySelector('.unseen-history')?.addEventListener('toggle', event => {
    if (event.currentTarget.open) loadLoafoHistory();
});

async function runLoafoEvaluation() {
    const button = document.getElementById('btn-run-loafo');
    const dataset = document.getElementById('loafo-dataset').value;
    const maxRows = Number(document.getElementById('loafo-limit').value);
    button.disabled = true;
    setLoafoStatus(`Testing held-out attack families in ${dataset}…`);
    try {
        const response = await fetchLoafo('/api/research/loafo', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({dataset, max_attack_rows:maxRows})});
        const data = await readLoafoResponse(response, 'Unseen-attack evaluation failed');
        if (!data.available) throw new Error(data.reason || `${dataset} is not available.`);
        currentLoafoRun = data;
        configuredLoafoAttemptState = 'success';
        renderLoafoResults(data);
        setLoafoStatus(`Completed ${dataset} held-out-family evaluation.`, 'success');
    } catch (error) {
        configuredLoafoAttemptState = 'failed';
        setLoafoStatus(error.message || 'The evaluation could not be completed.', 'failed');
    } finally { button.disabled = false; }
}

let loafoUploadFileValid = false;
let loafoUploadDataset = '';
let loafoUploadValidationRun = 0;

const CICIDS_UPLOAD_FEATURES = [
    'Destination Port', 'Flow Duration', 'Total Fwd Packets', 'Total Backward Packets',
    'Total Length of Fwd Packets', 'Total Length of Bwd Packets', 'Fwd Packet Length Max',
    'Fwd Packet Length Min', 'Fwd Packet Length Mean', 'Bwd Packet Length Max',
    'Bwd Packet Length Min', 'Bwd Packet Length Mean', 'Flow Bytes/s', 'Flow Packets/s',
    'Flow IAT Mean', 'Flow IAT Max', 'Fwd Header Length', 'Bwd Header Length',
    'Packet Length Mean', 'Average Packet Size'
].map(column => column.toLowerCase());
const NSL_UPLOAD_FEATURES = [
    'duration', 'protocol_type', 'service', 'flag', 'src_bytes', 'dst_bytes',
    'land', 'wrong_fragment', 'urgent', 'hot', 'num_failed_logins', 'logged_in',
    'num_compromised', 'root_shell', 'su_attempted', 'num_root',
    'num_file_creations', 'num_shells', 'num_access_files', 'num_outbound_cmds',
    'is_host_login', 'is_guest_login', 'count', 'srv_count', 'serror_rate',
    'srv_serror_rate', 'rerror_rate', 'srv_rerror_rate', 'same_srv_rate',
    'diff_srv_rate', 'srv_diff_host_rate', 'dst_host_count', 'dst_host_srv_count',
    'dst_host_same_srv_rate', 'dst_host_diff_srv_rate', 'dst_host_same_src_port_rate',
    'dst_host_srv_diff_host_rate', 'dst_host_serror_rate', 'dst_host_srv_serror_rate',
    'dst_host_rerror_rate', 'dst_host_srv_rerror_rate'
];

function parseLoafoCsvHeader(line) {
    const columns = [];
    let value = '';
    let quoted = false;
    for (let index = 0; index < line.length; index += 1) {
        const character = line[index];
        if (character === '"' && quoted && line[index + 1] === '"') {
            value += '"';
            index += 1;
        } else if (character === '"') {
            quoted = !quoted;
        } else if (character === ',' && !quoted) {
            columns.push(value.trim().replace(/^\uFEFF/, '').toLowerCase());
            value = '';
        } else {
            value += character;
        }
    }
    columns.push(value.trim().replace(/^\uFEFF/, '').toLowerCase());
    return columns;
}

function detectLoafoCsvDataset(preview) {
    const firstLine = String(preview || '').replace(/^\uFEFF/, '').split(/\r?\n/, 1)[0].trim();
    if (!firstLine) return {error: 'This CSV is empty or has no readable first row.'};
    const columns = parseLoafoCsvHeader(firstLine);
    const columnSet = new Set(columns);
    const hasLabel = columnSet.has('label') || columnSet.has('attack');
    const hasCicidsFeatures = CICIDS_UPLOAD_FEATURES.every(column => columnSet.has(column));
    const hasNslFeatures = NSL_UPLOAD_FEATURES.every(column => columnSet.has(column));
    if (hasCicidsFeatures && columnSet.has('label')) return {dataset: 'CICIDS2017'};
    if (hasNslFeatures && hasLabel) return {dataset: 'NSL-KDD'};
    // The backend also accepts headerless NSL-KDD rows (41 features + label,
    // optionally followed by the difficulty field).
    if ((columns.length === 42 || columns.length === 43) && /^\s*[+-]?(?:\d+(?:\.\d*)?|\.\d+)/.test(firstLine)) {
        return {dataset: 'NSL-KDD'};
    }
    return {error: 'Could not identify a supported CSV schema. Use CICIDS2017 feature columns with a Label column, or the NSL-KDD schema with a label column.'};
}

function setLoafoUploadValidation(message, state = '') {
    const validation = document.getElementById('loafo-upload-validation');
    validation.textContent = message;
    validation.hidden = !message;
    validation.className = `unseen-upload-validation${state ? ` is-${state}` : ''}`;
    validation.setAttribute('role', state === 'error' ? 'alert' : 'status');
}

async function validateLoafoUploadSelection() {
    const input = document.getElementById('loafo-upload-file');
    const button = document.getElementById('btn-upload-loafo');
    const filename = document.getElementById('loafo-upload-filename');
    const file = input.files?.[0];
    const validationRun = ++loafoUploadValidationRun;
    loafoUploadFileValid = false;
    loafoUploadDataset = '';
    button.disabled = true;
    filename.textContent = file ? file.name : '';
    filename.title = file ? file.name : '';
    if (!file) {
        setLoafoUploadValidation('');
        return;
    }
    if (!file.name.toLowerCase().endsWith('.csv')) {
        setLoafoUploadValidation('Choose a file with the .csv extension.', 'error');
        return;
    }
    if (!file.size) {
        setLoafoUploadValidation('This CSV file is empty.', 'error');
        return;
    }
    if (file.size > 25 * 1024 * 1024) {
        setLoafoUploadValidation('CSV files must be 25 MB or smaller.', 'error');
        return;
    }
    try {
        const preview = await file.slice(0, 65536).text();
        if (validationRun !== loafoUploadValidationRun) return;
        const schema = detectLoafoCsvDataset(preview);
        if (!schema.dataset) {
            setLoafoUploadValidation(schema.error, 'error');
            return;
        }
        loafoUploadDataset = schema.dataset;
        loafoUploadFileValid = true;
        button.disabled = false;
        setLoafoUploadValidation('');
    } catch (_) {
        if (validationRun === loafoUploadValidationRun) setLoafoUploadValidation('The selected file could not be read.', 'error');
    }
}

document.getElementById('loafo-upload-file')?.addEventListener('change', validateLoafoUploadSelection);

async function uploadLoafoEvaluation() {
    const input = document.getElementById('loafo-upload-file');
    const button = document.getElementById('btn-upload-loafo');
    const file = input.files?.[0];
    if (!file || !loafoUploadFileValid || !loafoUploadDataset) {
        button.disabled = true;
        setLoafoUploadValidation('Choose a supported labeled CSV file first.', 'error');
        return;
    }
    const form = new FormData();
    form.append('file', file);
    form.append('dataset', loafoUploadDataset);
    form.append('max_attack_rows', '1000');
    button.disabled = true;
    try {
        const response = await fetchLoafo('/api/research/loafo/upload', {method:'POST', body:form});
        const data = await readLoafoResponse(response, 'Uploaded-data evaluation failed');
        lastUploadedLoafoResult = data;
        renderLoafoResults(data, 'Uploaded held-out-family evaluation');
        setLoafoUploadValidation('');
    } catch (error) {
        setLoafoUploadValidation(error.message || 'The uploaded-data evaluation could not be completed.', 'error');
    } finally {
        button.disabled = !loafoUploadFileValid;
    }
}

function setExplainabilityStatus(elementId, message, state = 'ready') {
    const element = document.getElementById(elementId);
    if (!element) return;
    element.className = `explain-status${state === 'error' ? ' is-error' : state === 'success' ? ' is-success' : ''}`;
    element.setAttribute('role', state === 'error' ? 'alert' : 'status');
    element.setAttribute('aria-live', state === 'error' ? 'assertive' : 'polite');
    element.textContent = message;
}

function explainabilityPercent(value) {
    if (value === null || value === undefined || value === '') return 'N/A';
    const number = Number(value);
    return Number.isFinite(number) ? `${(number * 100).toFixed(1)}%` : 'N/A';
}

function explainabilityNumber(value, digits = 5) {
    if (value === null || value === undefined || value === '') return 'N/A';
    const number = Number(value);
    return Number.isFinite(number) ? number.toFixed(digits) : 'N/A';
}

function renderGlobalShap(data) {
    const output = document.getElementById('global-shap-results');
    const allItems = Array.isArray(data.importance) ? data.importance : [];
    const topItems = allItems.slice(0, 10);
    const maxValue = Math.max(0, ...topItems.map(item => Number(item.mean_absolute_shap) || 0));
    const rows = (items, offset = 0) => items.map((item, index) => {
        const value = Number(item.mean_absolute_shap);
        const width = maxValue > 0 && Number.isFinite(value) ? Math.max(0, value / maxValue * 100) : 0;
        return `<div class="explain-feature-row"><span class="explain-feature-name"><small>${String(index + offset + 1).padStart(2, '0')}</small>${escapeHTML(item.feature || 'Unknown feature')}</span><div class="explain-track" role="img" aria-label="${escapeHTML(item.feature || 'Feature')} mean absolute SHAP ${explainabilityNumber(value, 6)}"><span class="explain-fill" style="width:${width}%"></span></div><span class="explain-value">${explainabilityNumber(value, 6)}</span></div>`;
    }).join('');
    output.innerHTML = `<p class="explain-status">Most recent successful calculation</p><div class="explain-global-result-head"><span class="explain-model-tag">${escapeHTML(data.model || 'Random Forest')}</span><span class="explain-status">${Number(data.samples) || 0} backend sample(s)</span></div>${topItems.length ? `<div class="explain-chart" aria-label="Top 10 global mean absolute SHAP feature values">${rows(topItems)}</div>` : '<div class="explain-empty"><strong>No global SHAP values returned</strong><span>The backend response did not include feature importance values.</span></div>'}<p class="explain-global-footnote">Mean absolute SHAP shows overall influence magnitude across model outputs. It has no positive or negative direction; signed direction is shown in the local explanation.</p>${allItems.length > 10 ? `<details class="explain-global-details"><summary>View all ${allItems.length} returned features</summary><div class="explain-chart">${rows(allItems.slice(10), 10)}</div></details>` : ''}`;
}

async function loadGlobalShap() {
    const button = document.getElementById('btn-global-shap');
    button.disabled = true;
    setExplainabilityStatus('global-shap-status', 'Calculating global Random Forest SHAP importance…');
    try {
        const response = await fetch('/api/research/shap/global');
        let data = null;
        try { data = await response.json(); } catch (_) { /* Use the readable HTTP fallback below. */ }
        if (!response.ok) {
            const detail = data?.detail;
            throw new Error((typeof detail === 'string' && detail) || `SHAP feature importance failed (HTTP ${response.status}).`);
        }
        if (!data || !Array.isArray(data.importance)) throw new Error('The backend response did not contain global SHAP importance values.');
        renderGlobalShap(data);
        setExplainabilityStatus('global-shap-status', `Calculated ${data.importance.length} Random Forest feature value(s) from ${data.samples ?? 0} sample(s).`, 'success');
    } catch (error) {
        setExplainabilityStatus('global-shap-status', error.message || 'SHAP feature importance could not be calculated.', 'error');
    } finally { button.disabled = false; }
}

function renderLocalExplainability(analysis) {
    const output = document.getElementById('local-shap-results');
    const explanation = analysis?.explanation || {};
    const contributions = Array.isArray(explanation.contributions) ? explanation.contributions : [];
    const predictedClass = explanation.predicted_class || analysis?.prediction || 'Unavailable';
    const confidence = analysis?.confidence ?? explanation.prediction_probability;
    const modelName = explanation.model || analysis?.model || 'Random Forest';
    const ranked = contributions.slice().sort((a, b) => Math.abs(Number(b.shap_value) || 0) - Math.abs(Number(a.shap_value) || 0));
    const topContributions = ranked.slice(0, 10);
    const maxAbs = Math.max(0, ...topContributions.map(item => Math.abs(Number(item.shap_value) || 0)));
    const mostInfluential = ranked[0];
    const strongestPositive = contributions.filter(item => Number(item.shap_value) > 0).sort((a, b) => Number(b.shap_value) - Number(a.shap_value))[0];
    const strongestNegative = contributions.filter(item => Number(item.shap_value) < 0).sort((a, b) => Number(a.shap_value) - Number(b.shap_value))[0];
    const renderContributionRows = items => items.map(item => {
        const value = Number(item.shap_value) || 0;
        const width = maxAbs > 0 ? Math.min(50, Math.abs(value) / maxAbs * 50) : 0;
        const left = value < 0 ? 50 - width : 50;
        const direction = value > 0 ? 'positive' : value < 0 ? 'negative' : 'neutral';
        const raw = Number(item.raw_value);
        const rawLabel = Number.isFinite(raw) ? raw.toLocaleString(undefined, {maximumFractionDigits: 4}) : String(item.raw_value ?? 'N/A');
        return `<div class="explain-contribution-row"><span class="explain-feature-name">${escapeHTML(item.feature || 'Unknown feature')}<small>Flow value: ${escapeHTML(rawLabel)}</small></span><div class="explain-signed-track" role="img" aria-label="${escapeHTML(item.feature || 'Feature')} ${direction} SHAP contribution ${explainabilityNumber(value, 6)}"><span class="explain-signed-bar ${direction}" style="left:${left}%;width:${width}%"></span></div><span class="explain-value ${direction}-value">${value > 0 ? '+' : ''}${explainabilityNumber(value, 6)}</span></div>`;
    }).join('');
    const contributionRows = renderContributionRows(topContributions);
    const additionalContributionRows = renderContributionRows(ranked.slice(10));
    const summaryCard = (label, value, extraClass = '') => `<article class="explain-summary-card"><span>${label}</span><strong class="${extraClass}">${value}</strong></article>`;
    const summary = `<div class="explain-summary-grid">${summaryCard('Predicted class', escapeHTML(predictedClass))}${summaryCard('Model used', escapeHTML(modelName))}${summaryCard('Prediction confidence', explainabilityPercent(confidence))}${summaryCard('Most influential feature', mostInfluential ? `${escapeHTML(mostInfluential.feature)} · ${explainabilityNumber(mostInfluential.shap_value, 5)}` : 'No SHAP values returned')}${summaryCard('Strongest positive', strongestPositive ? `${escapeHTML(strongestPositive.feature)} · +${explainabilityNumber(strongestPositive.shap_value, 5)}` : 'None returned', 'explain-positive-text')}${summaryCard('Strongest negative', strongestNegative ? `${escapeHTML(strongestNegative.feature)} · ${explainabilityNumber(strongestNegative.shap_value, 5)}` : 'None returned', 'explain-negative-text')}</div>`;
    const ablation = explanation.feature_ablation;
    const ablationResults = Array.isArray(ablation?.results) ? ablation.results : [];
    const ablationCards = ablationResults.map(result => {
        const changed = typeof result.class_changed === 'boolean' ? result.class_changed : result.prediction_after_mask !== (ablation.baseline_prediction || predictedClass);
        const sameClassProbability = Number(result.original_class_probability_after_mask);
        const ppChange = Number(result.original_class_probability_change);
        const ppLabel = Number.isFinite(ppChange) ? `${ppChange >= 0 ? '+' : ''}${(ppChange * 100).toFixed(2)} percentage points` : 'N/A';
        return `<article class="explain-ablation-card"><h5>Replace ${escapeHTML(result.feature || 'feature')} with training-background median</h5><p>Baseline prediction: <strong>${escapeHTML(ablation.baseline_prediction || predictedClass)}</strong> · confidence ${explainabilityPercent(ablation.baseline_confidence ?? confidence)}</p><p>After replacement: <strong>${escapeHTML(result.prediction_after_mask || 'Unavailable')}</strong> · predicted-class confidence ${explainabilityPercent(result.confidence_after_mask)}</p><p>Original predicted-class probability after replacement: <strong>${explainabilityPercent(sameClassProbability)}</strong> · change <strong>${ppLabel}</strong></p><p>Predicted class changed: <strong>${changed ? 'Yes' : 'No'}</strong></p><p>Value: ${escapeHTML(String(result.original_value ?? 'N/A'))} → ${escapeHTML(explainabilityNumber(result.masked_value, 4))}</p></article>`;
    }).join('');
    output.innerHTML = `${summary}<div class="explain-local-chart-heading"><h4>Top signed contributions for ${escapeHTML(predictedClass)}</h4><div class="explain-legend"><span><i></i>Positive · supports class</span><span><i class="negative-dot"></i>Negative · opposes class</span></div></div>${contributionRows ? `<div class="explain-chart">${contributionRows}</div><p class="explain-local-footnote">Bars are centered at zero. Positive values support the predicted class; negative values oppose it. Numbers are the actual signed SHAP contributions returned for this prediction.</p>${additionalContributionRows ? `<details class="explain-global-details"><summary>View remaining ${ranked.length - topContributions.length} of ${ranked.length} local contribution values</summary><div class="explain-chart">${additionalContributionRows}</div></details>` : ''}` : '<div class="explain-empty"><strong>Prediction available; no SHAP values returned</strong><span>Manual Analyzer did not return local feature contributions for this flow.</span></div>'}${ablationResults.length ? `<details class="explain-ablation"><summary>Feature ablation analysis · ${ablationResults.length} feature replacement(s)</summary><div class="explain-ablation-content"><div class="explain-ablation-baseline">Baseline prediction: <strong>${escapeHTML(ablation.baseline_prediction || predictedClass)}</strong> · confidence ${explainabilityPercent(ablation.baseline_confidence ?? confidence)}. ${escapeHTML(ablation.method || 'Each replacement changes one feature while the remaining values are held constant.')}</div><div class="explain-ablation-grid">${ablationCards}</div><p class="explain-causality-note">Ablation is a model sensitivity check: it compares predictions after a feature value is replaced. It does not establish that the feature caused the prediction.</p></div></details>` : '<div class="explain-empty"><strong>Feature ablation unavailable</strong><span>No ablation results were returned for this flow.</span></div>'}`;
    setExplainabilityStatus('local-shap-status', `Latest Manual Analyzer flow: ${predictedClass} · ${explainabilityPercent(confidence)} confidence · ${modelName} SHAP.`, 'success');
}

function setLocalExplainabilityPending() {
    setExplainabilityStatus('local-shap-status', 'Manual Analyzer is processing a flow. Its Random Forest explanation will appear here when complete.');
    document.getElementById('local-shap-results').innerHTML = '<div class="explain-empty"><strong>Analysis in progress</strong><span>Waiting for the Manual Analyzer response.</span></div>';
}

function setLocalExplainabilityError(message) {
    setExplainabilityStatus('local-shap-status', message || 'Manual Analyzer could not produce an explanation.', 'error');
    document.getElementById('local-shap-results').innerHTML = '<div class="explain-empty"><strong>No current flow explanation</strong><span>Correct the Manual Analyzer issue and analyze a flow again.</span></div>';
}

// Check backend status
async function checkSystemStatus() {
    try {
        const res = await fetch('/api/status');
        const data = await res.json();
        
        // Status Dot & Indicator
        const dot = document.getElementById("status-dot");
        const txt = document.getElementById("status-text");
        
        if (data.status === "online") {
            dot.className = "status-dot green";
            txt.textContent = "API: Connected";
        } else {
            dot.className = "status-dot red";
            txt.textContent = "API: Offline";
        }
        
        // Model Indicator
        const modelTxt = document.getElementById("model-status-text");
        modelTrained = data.model_trained;
        if (modelTrained) {
            modelTxt.textContent = "Classifier: Trained";
            modelTxt.parentElement.querySelector("i").className = "fa-solid fa-brain text-green";
            // Saved known-class metrics stay stored but are not shown on Model Evaluation.
        } else {
            modelTxt.textContent = "Classifier: Untrained";
            modelTxt.parentElement.querySelector("i").className = "fa-solid fa-brain text-red";
        }
        
        // Synchronize Sniffer states
        snifferRunning = data.sniffer_running;
        updateSnifferUI();
        
        // Synchronize Simulate Attacks checkbox state
        const chkAttacks = document.getElementById("chk-simulate-attacks");
        if (chkAttacks && data.simulate_attacks !== undefined) {
            chkAttacks.checked = data.simulate_attacks;
        }
        
    } catch (e) {
        console.error("Connection error checking status:", e);
        const dot = document.getElementById("status-dot");
        const txt = document.getElementById("status-text");
        dot.className = "status-dot red";
        txt.textContent = "API: Disconnected";
        
        const modelTxt = document.getElementById("model-status-text");
        modelTxt.textContent = "Classifier: Disconnected";
    }
}

// Chart Initializations
function initDashboardChart() {
    const ctx = document.getElementById('trafficVolumeChart').getContext('2d');
    
    // Generate empty history labels/data
    const labels = Array.from({length: 15}, (_, i) => '');
    const dataPoints = Array.from({length: 15}, () => 0);
    
    trafficChartInstance = new Chart(ctx, {
        type: 'line',
        data: {
            labels: labels,
            datasets: [{
                label: 'Flows/Sec',
                data: dataPoints,
                borderColor: '#06b6d4',
                backgroundColor: 'rgba(6, 182, 212, 0.05)',
                borderWidth: 2,
                tension: 0.4,
                fill: true,
                pointRadius: 2,
                pointHoverRadius: 5
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: { display: false }
            },
            scales: {
                x: { display: false },
                y: {
                    grid: { color: 'rgba(255, 255, 255, 0.03)' },
                    ticks: { color: '#64748b', font: { family: 'JetBrains Mono' } }
                }
            }
        }
    });
}

function updateDashboardChart(flowCount) {
    if (!trafficChartInstance) return;
    
    // Add value, slide window
    trafficChartInstance.data.datasets[0].data.push(flowCount);
    trafficChartInstance.data.datasets[0].data.shift();
    
    // Dummy labels just to force layout
    trafficChartInstance.data.labels.push('');
    trafficChartInstance.data.labels.shift();
    
    trafficChartInstance.update('none');
}

// Model Performance module
function renderModelUnseenResults(data) {
    const output = document.getElementById('model-loafo-results');
    const summary = data.summary || {};
    const folds = (data.results || []).filter(fold => fold.available !== false);
    const detectors = [
        {key:'binary_random_forest', label:'Binary Random Forest', kind:'Attack classifier'},
        {key:'isolation_forest', label:'Isolation Forest', kind:'Anomaly detector'}
    ].map(detector => ({...detector, metric:summary.models?.[detector.key]})).filter(detector => detector.metric);
    if (!detectors.length) {
        output.innerHTML = '<p class="text-muted">This evaluation did not return Binary Random Forest or Isolation Forest results.</p>';
        return;
    }
    const metricCards = detectors.map(({label,metric}) => `<section class="model-unseen-detector"><h3>${label} · ${detectors.find(detector => detector.label === label)?.kind || 'Detector'}</h3><div class="model-unseen-metrics">${[
        ['Attack Detection Rate / Recall', metric.recall], ['False Positive Rate', metric.false_positive_rate], ['Precision', metric.precision], ['F1-Score', metric.f1]
    ].map(([name,value]) => `<article class="model-unseen-metric"><span>${name}</span><strong>${value == null ? 'N/A' : percentage(value)}</strong></article>`).join('')}</div></section>`).join('');
    const maxBar = (n) => Math.max(0, Math.min(100, Number(n || 0) * 100));
    const families = folds.map(fold => fold.held_out_family);
    const colors = ['#16b8c8','#9a7af5'];
    const chartW=760, chartH=290, left=52, right=16, top=20, bottom=62, plotW=chartW-left-right, plotH=chartH-top-bottom;
    const groupW=plotW/Math.max(families.length,1), barW=Math.min(30,groupW*.25);
    let familySvg=`<svg viewBox="0 0 ${chartW} ${chartH}" role="img" aria-label="Grouped attack family detection rate chart">`;
    for(let tick=0;tick<=100;tick+=20){const y=top+plotH*(1-tick/100);familySvg+=`<line x1="${left}" y1="${y}" x2="${chartW-right}" y2="${y}" stroke="rgba(148,163,184,.22)"/><text x="${left-8}" y="${y+4}" text-anchor="end" fill="#9aa9bd" font-size="11">${tick}%</text>`;}
    folds.forEach((fold,i)=>{
        const cx=left+groupW*(i+.5);
        detectors.forEach((det,j)=>{const rate=fold[det.key]?.recall; if(rate==null)return; const h=plotH*maxBar(rate)/100, x=cx+(j-(detectors.length-1)/2)*(barW+4)-barW/2, y=top+plotH-h; familySvg+=`<rect x="${x}" y="${y}" width="${barW}" height="${h}" rx="3" fill="${colors[j]}"/><title>${escapeHTML(fold.held_out_family)} · ${det.label}: ${percentage(rate)}</title>`;});
        familySvg+=`<text x="${cx}" y="${chartH-35}" text-anchor="middle" fill="#c4cfdd" font-size="11">${escapeHTML(fold.held_out_family)}</text>`;
    });
    familySvg+='</svg>';
    const legend=detectors.map((d,i)=>`<span class="model-unseen-legend"><i style="background:${colors[i]}"></i>${d.label}</span>`).join('');
    const overallSvg=`<div class="model-unseen-overall-chart">${['Detection rate / recall','False positive rate','Precision','F1-score'].map(name=>{const key={'Detection rate / recall':'recall','False positive rate':'false_positive_rate','Precision':'precision','F1-score':'f1'}[name];return `<div class="model-unseen-chart-group"><strong>${name}</strong>${detectors.map((d,i)=>{const value=d.metric[key];return `<div class="model-unseen-chart-row"><span>${d.label}</span><div class="model-unseen-track"><i style="width:${maxBar(value)}%;background:${colors[i]}"></i></div><b>${value==null?'N/A':percentage(value)}</b></div>`}).join('')}</div>`}).join('')}</div>`;
    const matrices=detectors.map(({key,label,metric})=>{const cm=metric.confusion_matrix; if(!cm)return `<section class="model-unseen-matrix"><h3>${label}</h3><p class="text-muted">No confusion matrix was returned.</p></section>`;return `<section class="model-unseen-matrix"><h3>${label}</h3><div class="table-container"><table><thead><tr><th>Actual ↓ / Predicted →</th><th>Normal</th><th>Suspicious / Attack</th></tr></thead><tbody><tr><th>Normal</th><td>${cm[0]?.[0]??'—'}</td><td>${cm[0]?.[1]??'—'}</td></tr><tr><th>Suspicious / Attack</th><td>${cm[1]?.[0]??'—'}</td><td>${cm[1]?.[1]??'—'}</td></tr></tbody></table></div></section>`}).join('');
    const tableRows=folds.map(f=>`<tr><td>${escapeHTML(f.held_out_family)}</td><td>${f.test_attack_samples??0}</td><td>${f.binary_random_forest?.recall==null?'N/A':percentage(f.binary_random_forest.recall)}</td><td>${f.isolation_forest?.recall==null?'N/A':percentage(f.isolation_forest.recall)}</td></tr>`).join('');
    output.innerHTML=`<section class="model-unseen-section"><h3>Unseen-attack metrics · ${escapeHTML(data.dataset||'')}</h3><p class="text-muted model-unseen-note">Binary Random Forest predicts attack. Isolation Forest flags anomalous behavior; an anomaly is not confirmation of an attack.</p>${metricCards}</section><section class="model-unseen-section"><h3>Attack-family detection rate</h3><div class="model-unseen-legend-wrap">${legend}</div><div class="model-unseen-svg">${familySvg}</div></section><section class="model-unseen-section"><h3>Overall detector comparison</h3>${overallSvg}</section><section class="model-unseen-section"><h3>Binary confusion matrices</h3><p class="text-muted">Rows are actual classes; columns are predictions.</p><div class="model-unseen-matrices">${matrices}</div></section><section class="model-unseen-section"><h3>Per-family results</h3><div class="table-container"><table><thead><tr><th>Attack family</th><th>Held-out test samples</th><th>Binary RF detection rate</th><th>Isolation Forest suspicious detection rate</th></tr></thead><tbody>${tableRows||'<tr><td colspan="4">No supported held-out families were returned.</td></tr>'}</tbody></table></div></section><p class="model-unseen-audit">False-positive rates use independent benign controls; attack detection uses only the held-out family. ${escapeHTML(data.false_positive_note||'')}</p>`;
}

async function loadSavedModelUnseenResults() {
    const output = document.getElementById('model-loafo-results');
    if (!output) return;
    output.innerHTML = '<p class="text-muted">Loading saved unseen-attack results…</p>';
    try {
        const response = await fetch('/api/research/loafo/history');
        const data = await readLoafoResponse(response, 'Could not load saved unseen-attack results');
        const runs = Array.isArray(data.runs) ? data.runs : [];
        const savedRun = [...runs].reverse().find(run => run && run.available !== false && run.summary?.models && Array.isArray(run.results));
        if (!savedRun) {
            output.innerHTML = '<p class="text-muted">No saved unseen-attack results are available.</p>';
            return;
        }
        renderModelUnseenResults(savedRun);
    } catch (error) {
        output.innerHTML = `<p class="text-muted" role="alert">Saved unseen-attack results could not be retrieved: ${escapeHTML(error.message || 'Please check the backend connection.')}</p>`;
    }
}

async function loadModelMetrics() {
    if (currentRole !== 'admin') return;
    if (!modelTrained) return;
    
    try {
        const res = await fetch('/api/metrics');
        if (!res.ok) return;
        const data = await res.json();
        
        // Update Stats
        const accEl = document.getElementById("stats-accuracy");
        if (accEl) accEl.textContent = (data.accuracy * 100).toFixed(1) + "%";
        
        // Render Model Dashboard Performance
        renderModelDashboard(data);
    } catch (e) {
        console.error("Error loading model metrics:", e);
    }
}

function renderModelDashboard(metrics) {
    const container = document.getElementById("model-dashboard-panel");
    if (!container) return;
    
    // We construct columns for metrics, confusion matrix, and feature importances
    let classRowsHtml = '';
    for (const [cls, vals] of Object.entries(metrics.class_metrics)) {
        classRowsHtml += `
            <tr>
                <td style="font-weight:600;">${cls}</td>
                <td class="td-mono">${(vals.precision * 100).toFixed(1)}%</td>
                <td class="td-mono">${(vals.recall * 100).toFixed(1)}%</td>
                <td class="td-mono">${(vals.f1 * 100).toFixed(1)}%</td>
                <td class="td-mono">${vals.support}</td>
            </tr>
        `;
    }
    
    // Compute confusion matrix HTML grid
    const cm = metrics.confusion_matrix;
    const classes = metrics.classes;
    let cmHtml = '<div class="cm-labels-header">';
    classes.forEach(c => {
        // Shorter labels for headers
        const short = c.length > 8 ? c.substring(0, 7) + '.' : c;
        cmHtml += `<span>${short}</span>`;
    });
    cmHtml += '</div><div class="cm-container">';
    
    for (let r = 0; r < cm.length; r++) {
        cmHtml += '<div class="cm-row">';
        for (let c = 0; c < cm[r].length; c++) {
            const val = cm[r][c];
            // Compute visual class depending on correct (diagonal) vs incorrect
            let levelClass = 'cm-lvl-0';
            if (r === c) {
                // Correct classification
                if (val > 500) levelClass = 'cm-lvl-4';
                else if (val > 100) levelClass = 'cm-lvl-3';
                else if (val > 20) levelClass = 'cm-lvl-2';
                else if (val > 0) levelClass = 'cm-lvl-1';
            } else {
                // Misclassification
                if (val > 10) levelClass = 'cm-err-3';
                else if (val > 2) levelClass = 'cm-err-2';
                else if (val > 0) levelClass = 'cm-err-1';
            }
            
            cmHtml += `
                <div class="cm-cell ${levelClass}">
                    <span class="cm-cell-val">${val}</span>
                    <div class="cm-tooltip">True: ${classes[r]}<br>Pred: ${classes[c]}<br>Count: ${val}</div>
                </div>
            `;
        }
        cmHtml += '</div>';
    }
    cmHtml += '</div>';
    
    container.innerHTML = `
        <!-- Main Stats -->
        <div class="card padding-lg model-metric-card glow-cyan">
            <span class="model-metric-val">${(metrics.accuracy * 100).toFixed(2)}%</span>
            <span class="model-metric-lbl">Accuracy</span>
        </div>
        <div class="card padding-lg model-metric-card glow-blue">
            <span class="model-metric-val">${(metrics.precision * 100).toFixed(2)}%</span>
            <span class="model-metric-lbl">Weighted Precision</span>
        </div>
        <div class="card padding-lg model-metric-card glow-amber">
            <span class="model-metric-val">${(metrics.recall * 100).toFixed(2)}%</span>
            <span class="model-metric-lbl">Weighted Recall</span>
        </div>
        <div class="card padding-lg model-metric-card glow-red">
            <span class="model-metric-val">${(metrics.f1 * 100).toFixed(2)}%</span>
            <span class="model-metric-lbl">Weighted F1-Score</span>
        </div>
        <div class="card padding-md" style="grid-column: span 12;">
            <strong>Known-class BENIGN vs ATTACK rates:</strong>
            False-positive rate ${percentage(metrics.binary_detection_summary?.false_positive_rate)} ·
            False-negative rate ${percentage(metrics.binary_detection_summary?.false_negative_rate)}.
            <span class="text-muted">Derived from the saved CICIDS2017 multiclass confusion matrix; original saved metrics remain unchanged.</span>
        </div>
        
        <!-- Detailed Table -->
        <div class="card padding-lg model-plot-card" style="grid-column: span 7;">
            <div class="card-header border-bottom">
                <h2>Class-wise Diagnostics</h2>
            </div>
            <div class="table-container" style="max-height: 250px; margin-top: 15px;">
                <table>
                    <thead>
                        <tr>
                            <th>Class</th>
                            <th>Precision</th>
                            <th>Recall</th>
                            <th>F1-Score</th>
                            <th>Support</th>
                        </tr>
                    </thead>
                    <tbody>
                        ${classRowsHtml}
                    </tbody>
                </table>
            </div>
        </div>
        
        <!-- Confusion Matrix -->
        <div class="card padding-lg model-plot-card" style="grid-column: span 5;">
            <div class="card-header border-bottom">
                <h2>Confusion Matrix</h2>
            </div>
            ${cmHtml}
            <div class="cm-axis-label">Columns: Predicted // Rows: Actual</div>
        </div>
        
    `;
    
}

// Retrain Model action
async function trainModel() {
    if (!confirm('Retraining replaces the saved CICIDS2017 Random Forest, Isolation Forest, scaler, encoder, and metrics. A timestamped backup will be created first. Continue?')) return;
    const btn = document.getElementById("btn-train-model");
    const loader = btn.querySelector("i");
    
    btn.disabled = true;
    loader.className = "fa-solid fa-gears fa-spin";
    btn.lastChild.textContent = " Training Random Forest...";
    
    try {
        const res = await fetch('/api/train', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ confirm_overwrite: true })
        });
        const data = await res.json();
        
        if (data.success) {
            modelTrained = true;
            document.getElementById("model-status-text").textContent = "Classifier: Trained";
            document.getElementById("model-status-text").parentElement.querySelector("i").className = "fa-solid fa-brain text-green";
            
            // Reload metrics
            renderModelDashboard(data.metrics);
            
            // Update dashboard accuracy card
            const accEl = document.getElementById("stats-accuracy");
            if (accEl) accEl.textContent = (data.metrics.accuracy * 100).toFixed(1) + "%";
            
            alert("Model training completed successfully! Diagnostics and SHAP explainer have been re-initialized.");
        } else {
            alert("Training failed: " + data.message);
        }
    } catch (e) {
        console.error("Training request failed:", e);
        alert("Training request failed. Verify API is active.");
    } finally {
        btn.disabled = false;
        loader.className = "fa-solid fa-gears animate-spin-hover";
        btn.lastChild.textContent = " Retrain Random Forest";
    }
}

// Presets Loading
function loadPreset(shouldAnalyze = true) {
    const preset = document.getElementById("preset-select").value;
    const vals = FORM_PRESETS[preset];
    if (!vals) return;
    
    for (const [col, val] of Object.entries(vals)) {
        // Map feature name to ID convention
        const id = mapColToId(col);
        const el = document.getElementById(id);
        if (el) el.value = val;
    }
    if (shouldAnalyze && preset !== "custom") {
        document.getElementById("manual-analysis-form")?.requestSubmit();
    }
}

function markManualPresetCustom() {
    const selector = document.getElementById('preset-select');
    if (selector && selector.value !== 'custom') selector.value = 'custom';
}

function mapColToId(colName) {
    const mapping = {
        'Destination Port': 'm-port',
        'Flow Duration': 'm-duration',
        'Total Fwd Packets': 'm-fwd-pkts',
        'Total Backward Packets': 'm-bwd-pkts',
        'Total Length of Fwd Packets': 'm-fwd-len',
        'Total Length of Bwd Packets': 'm-bwd-len',
        'Fwd Packet Length Max': 'm-fwd-max',
        'Fwd Packet Length Min': 'm-fwd-min',
        'Fwd Packet Length Mean': 'm-fwd-mean',
        'Bwd Packet Length Max': 'm-bwd-max',
        'Bwd Packet Length Min': 'm-bwd-min',
        'Bwd Packet Length Mean': 'm-bwd-mean',
        'Flow Bytes/s': 'm-bytes-s',
        'Flow Packets/s': 'm-pkts-s',
        'Flow IAT Mean': 'm-iat-mean',
        'Flow IAT Max': 'm-iat-max',
        'Fwd Header Length': 'm-fwd-header',
        'Bwd Header Length': 'm-bwd-header',
        'Packet Length Mean': 'm-pkt-mean',
        'Average Packet Size': 'm-pkt-size'
    };
    return mapping[colName] || '';
}

// Sniffer toggle
async function toggleSniffer() {
    const btn = document.getElementById("btn-toggle-sniffer");
    const badge = document.getElementById("sniffer-badge");
    
    if (snifferRunning) {
        // Stop
        try {
            const res = await fetch('/api/sniff/stop', { method: 'POST' });
            if (res.ok) {
                snifferRunning = false;
                clearInterval(snifferInterval);
                snifferInterval = null;
                updateSnifferUI();
            }
        } catch (e) {
            console.error("Error stopping sniffer:", e);
        }
    } else {
        // Start
        try {
            const res = await fetch('/api/sniff/start', { method: 'POST' });
            if (res.ok) {
                snifferRunning = true;
                snifferInterval = setInterval(fetchTraffic, 1500);
                updateSnifferUI();
            }
        } catch (e) {
            console.error("Error starting sniffer:", e);
        }
    }
}

function updateSnifferUI() {
    const btn = document.getElementById("btn-toggle-sniffer");
    const badge = document.getElementById("sniffer-badge");
    const info = document.getElementById("sniffer-status-info");
    const tblContainer = document.querySelector(".table-container");
    
    if (!btn || !badge) return;
    
    if (snifferRunning) {
        btn.className = "btn btn-danger";
        btn.innerHTML = `<i class="fa-solid fa-stop"></i> Stop Traffic Sniffing`;
        
        badge.className = "badge bg-active";
        badge.querySelector(".badge-text").textContent = "Sniffer Active";
        
        info.textContent = "Sniffer capturing packet flows in background. Click table rows to generate SHAP interpretations.";
        
        if (tblContainer) tblContainer.classList.add("scanning");
        
        // Start interval if not running (e.g. from page reload)
        if (!snifferInterval) {
            snifferInterval = setInterval(fetchTraffic, 1500);
        }
    } else {
        btn.className = "btn btn-primary";
        btn.innerHTML = `<i class="fa-solid fa-play"></i> Start Traffic Sniffing`;
        
        badge.className = "badge bg-inactive";
        badge.querySelector(".badge-text").textContent = "Sniffer Inactive";
        
        info.textContent = "Sniffer stands ready. Will auto-fallback to simulated stream if driver or privileges are unavailable.";
        
        if (tblContainer) tblContainer.classList.remove("scanning");
        
        if (snifferInterval) {
            clearInterval(snifferInterval);
            snifferInterval = null;
        }
    }
}

// Fetch Traffic data from Sniffer API
let alertCount = 0;
let totalFlows = 0;
let alertsDatabase = [];

async function fetchTraffic() {
    try {
        const res = await fetch('/api/sniff/traffic');
        const data = await res.json();
        
        const flows = data.flows;
        capturedFlows = flows; // Store in local client cache
        totalFlows = totalFlows + flows.length; // Approximate total counters for visualization
        document.getElementById("stats-total-flows").textContent = totalFlows;
        
        // Update Chart with number of incoming flows in this batch
        updateDashboardChart(flows.length);
        
        // Re-render table
        renderTrafficTable(flows);
        
        // Scan for new attacks
        flows.forEach(flow => {
            if (flow.Verdict === 'KNOWN_ATTACK' || flow.Verdict === 'UNFAMILIAR_ANOMALY' ||
                (flow.Prediction && flow.Prediction !== 'BENIGN' && flow.Prediction !== 'Model Untrained' && flow.Prediction !== 'Error')) {
                // Prevent duplicate alerts (key by flow tuple or timestamp)
                const alertKey = `${flow.Timestamp}_${flow['Source IP']}_${flow.Verdict || flow.Prediction}`;
                if (!alertsDatabase.includes(alertKey)) {
                    alertsDatabase.push(alertKey);
                    alertCount++;
                    document.getElementById("stats-alerts").textContent = alertCount;
                    
                    // Update highest threat label
                    document.getElementById("stats-highest-threat").textContent = flow.Verdict === 'UNFAMILIAR_ANOMALY' ? 'Unfamiliar anomaly' : flow.Prediction;
                    
                    // Append Alert to Dashboard Feed
                    addAlertFeedItem(flow);
                }
            }
        });
        
        // Compute active Threat Level Percentage
        const attackFlows = flows.filter(f => ['KNOWN_ATTACK', 'UNFAMILIAR_ANOMALY'].includes(f.Verdict) ||
            (f.Prediction && f.Prediction !== 'BENIGN' && f.Prediction !== 'Model Untrained' && f.Prediction !== 'Error')).length;
        const totalInBatch = flows.length || 1;
        const threatPct = Math.round((attackFlows / totalInBatch) * 100);
        
        const threatBar = document.getElementById("threat-bar");
        const threatTxt = document.getElementById("threat-text");
        const threatPctEl = document.getElementById("threat-percentage");
        
        if (threatBar && threatTxt && threatPctEl) {
            threatBar.style.width = `${threatPct}%`;
            threatPctEl.textContent = `${threatPct}%`;
            
            if (threatPct > 50) {
                threatTxt.textContent = "CRITICAL BREACH DETECTED";
                threatTxt.className = "threat-level-text text-red animate-pulse";
            } else if (threatPct > 15) {
                threatTxt.textContent = "SUSPICIOUS ACTIVITY";
                threatTxt.className = "threat-level-text text-amber";
            } else {
                threatTxt.textContent = "SECURE";
                threatTxt.className = "threat-level-text text-green";
            }
        }
        
    } catch (e) {
        console.error("Error fetching traffic:", e);
    }
}

// Alert feed rendering
function addAlertFeedItem(flow) {
    const feed = document.getElementById("alerts-feed");
    if (!feed) return;
    
    const emptyState = feed.querySelector(".empty-state");
    if (emptyState) emptyState.remove();
    
    const el = document.createElement("div");
    el.className = "alert-item";
    
    el.innerHTML = `
        <div class="alert-main">
            <div class="alert-title-row">
                <span class="badge bg-threat">${flow.Verdict === 'UNFAMILIAR_ANOMALY' ? 'Unfamiliar anomaly' : flow.Prediction}</span>
                <span class="alert-title">Source: ${flow['Source IP']}</span>
            </div>
            <span class="alert-desc">${flow.Verdict || 'Attack'} · port ${flow['Destination Port']} · ${flow.Protocol}. Flow duration ${(flow['Flow Duration'] / 1000000).toFixed(4)}s.</span>
        </div>
        <span class="alert-time">${flow.Timestamp}</span>
    `;
    
    // Insert at top
    feed.insertBefore(el, feed.firstChild);
    
    // Cap feed items
    if (feed.children.length > 20) {
        feed.removeChild(feed.lastChild);
    }
}

function clearAlerts() {
    alertCount = 0;
    alertsDatabase = [];
    document.getElementById("stats-alerts").textContent = "0";
    document.getElementById("stats-highest-threat").textContent = "-";
    
    const feed = document.getElementById("alerts-feed");
    if (feed) {
        feed.innerHTML = `
            <div class="empty-state">
                <i class="fa-solid fa-check-shield text-green"></i>
                <p>No threats detected. System secure.</p>
            </div>
        `;
    }
    
    // Reset threat bar
    document.getElementById("threat-bar").style.width = "0%";
    document.getElementById("threat-percentage").textContent = "0%";
    document.getElementById("threat-text").textContent = "SECURE";
    document.getElementById("threat-text").className = "threat-level-text text-green";
}

// Render Sniffer Flow Logs
let selectedFlowId = null;
function renderTrafficTable(flows) {
    const tbody = document.getElementById("traffic-tbody");
    if (!tbody) return;
    
    if (flows.length === 0) {
        tbody.innerHTML = `
            <tr class="placeholder-row">
                <td colspan="7" class="text-center text-muted">
                    No traffic captured yet. Keep sniffer active.
                </td>
            </tr>
        `;
        return;
    }
    
    let html = '';
    // Reverse the flows to show newest first, but map each back to its original index in the flows array
    flows.slice().reverse().forEach((flow, reversedIdx) => {
        const idx = flows.length - 1 - reversedIdx;
        const isBenign = flow.Prediction === 'BENIGN' && flow.Verdict !== 'UNFAMILIAR_ANOMALY';
        const isUntrained = flow.Prediction === 'Model Untrained';
        const isError = flow.Prediction === 'Error';
        
        let predClass = 'bg-inactive';
        if (isBenign) predClass = 'bg-benign';
        else if (isUntrained || isError) predClass = 'bg-inactive';
        else predClass = 'bg-threat';
        
        const flowId = `flow-${idx}`;
        const isSelected = selectedFlowId === flowId;
        
        // Ensure confidence represents percentages nicely
        const confidenceVal = flow.Confidence ? (flow.Confidence * 100).toFixed(1) + "%" : 'N/A';
        
        html += `
            <tr id="${flowId}" class="${isSelected ? 'selected-row' : ''}" onclick="selectTrafficFlow(${idx}, '${flowId}')">
                <td class="td-mono">${flow.Timestamp}</td>
                <td class="td-mono">${flow['Source IP']}</td>
                <td class="td-mono">${flow['Destination IP']}</td>
                <td>${flow.Protocol}</td>
                <td class="td-mono">${flow['Destination Port']}</td>
                <td><span class="badge ${predClass}">${flow.Prediction}</span></td>
                <td class="td-mono">${confidenceVal}</td>
            </tr>
        `;
    });
    
    tbody.innerHTML = html;
}

// Select flow from log and query explainability
let recentFlowCache = null;
async function selectTrafficFlow(index, elementId) {
    // Select styling
    document.querySelectorAll("#traffic-tbody tr").forEach(r => r.classList.remove("selected-row"));
    const row = document.getElementById(elementId);
    if (row) row.classList.add("selected-row");
    selectedFlowId = elementId;
    
    // Retrieve cached flow data directly from local memory
    try {
        const flow = capturedFlows[index];
        if (!flow) return;
        
        const detailPanel = document.getElementById("sniffer-detail-panel");
        detailPanel.innerHTML = `
            <div class="empty-state">
                <i class="fa-solid fa-spinner fa-spin text-cyan"></i>
                <h3>Running Explainable AI Engine</h3>
                <p>Computing SHAP values against background training datasets. Please hold...</p>
            </div>
        `;
        
        // POST to /api/analyze to trigger prediction + SHAP explainability
        const analysisPayload = buildModelAnalysisPayload(flow);
        const postRes = await fetch('/api/analyze', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(analysisPayload)
        });
        
        if (!postRes.ok) {
            const errData = await postRes.json();
            throw new Error(errData.detail || "Explainability engine error");
        }
        
        const analysis = await postRes.json();
        renderAnalysisOutput(analysis, flow, detailPanel);
        
    } catch (e) {
        console.error("Error analyzing flow:", e);
        document.getElementById("sniffer-detail-panel").innerHTML = `
            <div class="card padding-md bg-danger" style="border-left:4px solid var(--red);">
                <h3 class="text-red"><i class="fa-solid fa-triangle-exclamation"></i> Analysis Failure</h3>
                <p style="font-size:13px; margin-top:8px;">${e.message || "Model must be trained before generating explainability logs."}</p>
            </div>
        `;
    }
}

// Render SHAP graph & Recommendations
function renderAnalysisOutput(analysis, rawFlow, targetContainer) {
    const finalVerdict = analysis.verdict || (analysis.prediction === 'BENIGN' ? 'LIKELY_BENIGN' : 'KNOWN_ATTACK');
    const verdictLabels = {
        LIKELY_BENIGN: 'LIKELY BENIGN',
        KNOWN_ATTACK: 'KNOWN ATTACK',
        UNFAMILIAR_ANOMALY: 'UNFAMILIAR / ANOMALOUS'
    };
    const verdictLabel = verdictLabels[finalVerdict] || finalVerdict.replaceAll('_', ' ');
    const isBenign = finalVerdict === 'LIKELY_BENIGN';
    const badgeClass = isBenign ? 'bg-benign' : 'bg-threat';
    const anomaly = analysis.anomaly || {};
    const anomalyStatus = anomaly.flag ? 'flagged as anomalous' : 'not flagged as anomalous';
    const anomalyScore = Number.isFinite(Number(anomaly.score)) ? Number(anomaly.score).toFixed(4) : 'N/A';
    const anomalyThreshold = Number.isFinite(Number(anomaly.threshold)) ? Number(anomaly.threshold).toFixed(4) : 'N/A';
    
    // Meta variables grid
    const metaHtml = `
        <div class="flow-meta-grid">
            <div class="meta-field"><label>Source IP</label><span>${rawFlow['Source IP'] || 'Local'}</span></div>
            <div class="meta-field"><label>Dest IP</label><span>${rawFlow['Destination IP'] || 'Local'}</span></div>
            <div class="meta-field"><label>Port</label><span>${rawFlow['Destination Port']}</span></div>
            <div class="meta-field"><label>Protocol</label><span>${rawFlow.Protocol || 'TCP'}</span></div>
        </div>
    `;
    
    // SHAP explanation chart construction
    let shapHtml = '';
    const explanation = analysis.explanation;
    const topContribs = explanation?.contributions?.slice(0, 7) || [];
    if (currentRole === 'admin' && topContribs.length) shapHtml = '<div class="shap-chart">';
    
    // Find absolute maximum shap value to scale bars relative to each other
    const targetClassLabel = formatAttackLabel(explanation?.target_class || analysis.prediction);
    const maxShap = Math.max(...topContribs.map(c => Math.abs(c.shap_value))) || 0.001;
    
    if (currentRole === 'admin') topContribs.forEach(c => {
        const isPos = c.shap_value > 0;
        const widthPct = Math.min(100, Math.round((Math.abs(c.shap_value) / maxShap) * 100));
        const barClass = isPos ? 'positive' : 'negative';
        
        // SHAP values are for the predicted class, which may itself be BENIGN.
        const pushLabel = isPos ? `Supports ${targetClassLabel}` : `Opposes ${targetClassLabel}`;
        
        // Round floats for clean displays
        const formattedRaw = c.raw_value % 1 === 0 ? c.raw_value.toFixed(0) : c.raw_value.toFixed(4);
        const formattedShap = c.shap_value > 0 ? `+${c.shap_value.toFixed(4)}` : c.shap_value.toFixed(4);
        
        shapHtml += `
            <div class="shap-row">
                <div class="shap-label-row">
                    <span class="shap-feat-name">${escapeHTML(c.feature)} <span class="shap-feat-val">(${formattedRaw})</span></span>
                    <span class="shap-feat-val ${isPos ? 'text-amber' : 'text-green'}" title="${pushLabel}">${formattedShap}</span>
                </div>
                <div class="shap-bar-container">
                    <div class="shap-bar ${barClass}" style="--width: ${widthPct}%"></div>
                </div>
            </div>
        `;
    });
    if (currentRole === 'admin' && topContribs.length) shapHtml += '</div>';

    const ablation = currentRole === 'admin' ? explanation?.feature_ablation : null;
    const ablationHtml = ablation ? `
        <div class="rec-section" style="margin-top:16px;">
            <div class="rec-header"><h4>SHAP Feature Ablation Check</h4></div>
            <p>Baseline: <strong>${escapeHTML(ablation.baseline_prediction)}</strong> (${(ablation.baseline_confidence * 100).toFixed(1)}% predicted-class confidence).</p>
            <p class="card-subtitle">${ablation.method} A prediction is still produced; compare how its class or confidence changes.</p>
            ${ablation.results.map(result => {
                const classProbability = (result.original_class_probability_after_mask * 100).toFixed(1);
                const change = (result.original_class_probability_change * 100).toFixed(1);
                const changeText = `${result.original_class_probability_change > 0 ? '+' : ''}${change} percentage points`;
                return `<p style="margin:10px 0;"><strong>${escapeHTML(result.feature)}</strong> (${result.shap_value > 0 ? '+' : ''}${result.shap_value.toFixed(4)} SHAP): value ${result.original_value} → median ${result.masked_value.toFixed(4)}. Ablated prediction: <strong>${escapeHTML(result.prediction_after_mask)}</strong> (${(result.confidence_after_mask * 100).toFixed(1)}% predicted-class confidence); original predicted-class probability after masking: ${classProbability}% (${changeText}).</p>`;
            }).join('')}
            <p class="card-subtitle">Compare the high- and low-SHAP rows. A larger change for the high-SHAP feature supports local feature influence, but does not prove SHAP is universally correct.</p>
        </div>` : '';
    
    // Security recommendations actions list
    let recListHtml = '';
    analysis.recommendations.actions.forEach(action => {
        recListHtml += `<li>${escapeHTML(action)}</li>`;
    });
    
    const recHtml = `
        <div class="rec-section severity-${analysis.recommendations.severity}">
            <div class="rec-header severity-${analysis.recommendations.severity}">
                <i class="fa-solid fa-circle-radiation"></i>
                <h4>Security Response Plan [Severity: ${analysis.recommendations.severity}]</h4>
            </div>
            <div class="rec-summary">${escapeHTML(analysis.recommendations.summary)}</div>
            <ul class="rec-list">
                ${recListHtml}
            </ul>
        </div>
    `;
    
    targetContainer.innerHTML = `
        <div class="detail-header">
            <span class="badge ${badgeClass}" style="float: right; margin-top: 4px;">${escapeHTML(verdictLabel)}</span>
            <h3>Flow Diagnostics</h3>
            <span class="card-subtitle">Random Forest class: ${escapeHTML(analysis.prediction)} · class probability: ${percentage(analysis.confidence)}<br>Isolation Forest: ${anomalyStatus} · score ${anomalyScore} (cutoff ${anomalyThreshold})</span>
        </div>
        
        ${metaHtml}
        
        ${currentRole === 'admin' && topContribs.length ? `<div class="xai-section">
            <h4>Explainable AI (XAI) feature impact logs (SHAP)</h4>
            <span class="card-subtitle">SHAP explains ${escapeHTML(targetClassLabel)}. Positive values support this class; negative values oppose it.</span>
            ${shapHtml}
            ${ablationHtml}
        </div>` : ''}
        
        ${recHtml}
    `;
}

// Manual Analysis Run
async function runManualAnalysis(event) {
    event.preventDefault();
    
    const runId = ++manualAnalysisGeneration;
    const resultPanel = document.getElementById("manual-result-panel");
    const btn = document.getElementById("btn-manual-analyze");
    
    btn.disabled = true;
    btn.innerHTML = `<i class="fa-solid fa-spinner fa-spin"></i> Processing Network Vector...`;
    
    resultPanel.innerHTML = `
        <div class="empty-state">
            <i class="fa-solid fa-brain fa-pulse text-cyan"></i>
            <h3>Analyzing Parameters</h3>
            <p>Preprocessing inputs, executing model, and mapping SHAP contributions...</p>
        </div>
    `;
    setLocalExplainabilityPending();
    
    // Construct serialized flow dictionary from inputs
    const form = document.getElementById("manual-analysis-form");
    const formData = new FormData(form);
    
    const flow = {};
    formData.forEach((val, key) => {
        flow[key] = parseFloat(val);
    });
    // The manual form accepts seconds; CICIDS model features use microseconds.
    for (const feature of ['Flow Duration', 'Flow IAT Mean', 'Flow IAT Max']) {
        if (Number.isFinite(flow[feature])) flow[feature] *= 1_000_000;
    }
    
    try {
        const res = await fetch('/api/analyze', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(flow)
        });
        
        if (!res.ok) {
            const errData = await res.json();
            throw new Error(errData.detail || "Explainability request failed.");
        }
        
        const analysis = await res.json();
        if (runId !== manualAnalysisGeneration) return;
        
        // Create simulated labels just to support the UI mapping
        const mockRawFlow = {
            'Source IP': 'Manual Vector',
            'Destination IP': '192.168.1.10',
            'Destination Port': flow['Destination Port'],
            'Protocol': 'TCP'
        };
        
        renderAnalysisOutput(analysis, mockRawFlow, resultPanel);
        renderLocalExplainability(analysis);
        
    } catch (e) {
        if (runId !== manualAnalysisGeneration) return;
        console.error("Manual analysis error:", e);
        setLocalExplainabilityError(e.message || "Manual Analyzer could not produce an explanation.");
        resultPanel.innerHTML = `
            <div class="card padding-md bg-danger" style="border-left:4px solid var(--red);">
                <h3 class="text-red"><i class="fa-solid fa-triangle-exclamation"></i> Analysis Failure</h3>
                <p style="font-size:13px; margin-top:8px;">${e.message || "Model must be trained before generating manual reports."}</p>
            </div>
        `;
    } finally {
        if (runId === manualAnalysisGeneration) {
            btn.disabled = false;
            btn.innerHTML = `<i class="fa-solid fa-wand-magic-sparkles"></i> Classify & Explain Flow`;
        }
    }
}



// Export captured network traffic to CSV format
function exportTrafficCSV() {
    if (!capturedFlows || capturedFlows.length === 0) {
        alert("No traffic flows captured yet to export.");
        return;
    }
    
    const headers = [
        'Timestamp', 'Source IP', 'Destination IP', 'Protocol', 'Destination Port',
        'Flow Duration', 'Total Fwd Packets', 'Total Backward Packets', 
        'Total Length of Fwd Packets', 'Total Length of Bwd Packets', 
        'Fwd Packet Length Max', 'Fwd Packet Length Min', 'Fwd Packet Length Mean', 
        'Bwd Packet Length Max', 'Bwd Packet Length Min', 'Bwd Packet Length Mean', 
        'Flow Bytes/s', 'Flow Packets/s', 'Flow IAT Mean', 'Flow IAT Max', 
        'Fwd Header Length', 'Bwd Header Length', 'Packet Length Mean', 
        'Average Packet Size', 'Prediction', 'Confidence'
    ];
    
    // Create CSV rows
    let csvRows = [];
    csvRows.push(headers.join(','));
    
    capturedFlows.forEach(flow => {
        const row = headers.map(header => {
            let val = flow[header];
            if (val === undefined) val = '';
            
            // Format confidence nice percentage
            if (header === 'Confidence' && typeof val === 'number') {
                return (val * 100).toFixed(1) + "%";
            }
            
            // Escape quotes and commas if any
            let valStr = String(val).replace(/"/g, '""');
            if (valStr.includes(',') || valStr.includes('\n') || valStr.includes('"')) {
                valStr = `"${valStr}"`;
            }
            return valStr;
        });
        csvRows.push(row.join(','));
    });
    
    const csvContent = csvRows.join("\n");
    const blob = new Blob([csvContent], { type: 'text/csv;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    
    const link = document.createElement("a");
    link.setAttribute("href", url);
    link.setAttribute("download", `xai_ids_traffic_export_${new Date().toISOString().slice(0, 10)}.csv`);
    document.body.appendChild(link); // Required for FF
    
    link.click();
    document.body.removeChild(link);
    URL.revokeObjectURL(url);
}



// Toggle simulated attack injection inside fallback stream
async function toggleSimulatedAttacks(enabled) {
    try {
        const res = await fetch('/api/sniff/toggle_attacks', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ enabled: enabled })
        });
        const data = await res.json();
        if (data.success) {
            console.log("Simulated attacks set to: " + data.simulate_attacks);
        } else {
            console.error("Failed to toggle simulated attacks.");
        }
    } catch (e) {
        console.error("Error sending toggle simulated attacks request:", e);
    }
}




