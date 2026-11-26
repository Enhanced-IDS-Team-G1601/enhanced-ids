import os
import re
import unicodedata
import glob
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
import joblib

# Selected subset of 20 key features matching CICIDS2017 for intrusion detection
FEATURE_COLUMNS = [
    'Destination Port',
    'Flow Duration',
    'Total Fwd Packets',
    'Total Backward Packets',
    'Total Length of Fwd Packets',
    'Total Length of Bwd Packets',
    'Fwd Packet Length Max',
    'Fwd Packet Length Min',
    'Fwd Packet Length Mean',
    'Bwd Packet Length Max',
    'Bwd Packet Length Min',
    'Bwd Packet Length Mean',
    'Flow Bytes/s',
    'Flow Packets/s',
    'Flow IAT Mean',
    'Flow IAT Max',
    'Fwd Header Length',
    'Bwd Header Length',
    'Packet Length Mean',
    'Average Packet Size'
]

DATA_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'data'))
DATA_FILE = os.path.join(DATA_DIR, 'cicids2017_sample.csv')
DATA_SOURCE = os.environ.get(
    'IDS_DATA_PATH',
    str(Path.home() / 'Downloads' / 'datasets.zip')
)
SCALER_FILE = os.path.join(DATA_DIR, 'scaler.joblib')
LABEL_ENCODER_FILE = os.path.join(DATA_DIR, 'label_encoder.joblib')

def generate_synthetic_data(num_samples=10000):
    """
    Generates a high-fidelity synthetic network traffic dataset mimicking CICIDS2017.
    Classes: BENIGN, DoS Hulk, DDoS, PortScan, FTP-Patator, SSH-Patator, Web Attack.
    """
    print(f"Generating {num_samples} synthetic network flows...")
    os.makedirs(DATA_DIR, exist_ok=True)
    
    # Reset seed to get organic new values on retrain request
    np.random.seed()
    
    # Introduce small random variation to overall sample count
    num_samples = num_samples + np.random.randint(-400, 400)
    
    # Calculate samples per class
    classes = ['BENIGN', 'DoS Hulk', 'DDoS', 'PortScan', 'FTP-Patator', 'SSH-Patator', 'Web Attack']
    class_ratios = [0.55, 0.15, 0.12, 0.08, 0.04, 0.04, 0.02]
    
    # Add random offset to counts
    class_counts = [int(num_samples * r) + np.random.randint(-25, 25) for r in class_ratios]
    
    # Adjust last class to make sure total equals dynamic num_samples
    class_counts[-1] = num_samples - sum(class_counts[:-1])
    
    data_list = []
    
    for label, count in zip(classes, class_counts):
        if count <= 0:
            continue
            
        # Initialize arrays for this class
        dest_ports = np.zeros(count, dtype=int)
        duration = np.zeros(count)
        tot_fwd_pkts = np.zeros(count, dtype=int)
        tot_bwd_pkts = np.zeros(count, dtype=int)
        tot_len_fwd_pkts = np.zeros(count)
        tot_len_bwd_pkts = np.zeros(count)
        fwd_pkt_len_max = np.zeros(count)
        fwd_pkt_len_min = np.zeros(count)
        fwd_pkt_len_mean = np.zeros(count)
        bwd_pkt_len_max = np.zeros(count)
        bwd_pkt_len_min = np.zeros(count)
        bwd_pkt_len_mean = np.zeros(count)
        flow_bytes_sec = np.zeros(count)
        flow_pkts_sec = np.zeros(count)
        flow_iat_mean = np.zeros(count)
        flow_iat_max = np.zeros(count)
        fwd_header_len = np.zeros(count, dtype=int)
        bwd_header_len = np.zeros(count, dtype=int)
        pkt_len_mean = np.zeros(count)
        avg_pkt_size = np.zeros(count)
        
        if label == 'BENIGN':
            # Benign traffic is split into a realistic mix to cover different flow types:
            # 50% Active HTTP/HTTPS (larger flows, medium duration)
            # 35% Short Queries/DNS/NTP (1-3 packets, very short duration, non-zero query payload size)
            # 15% Single-packet / Ephemeral flows (1 forward packet, 0 backward, non-zero size query)
            
            # Setup split indices
            idx_active = int(count * 0.50)
            idx_short = int(count * 0.35)
            idx_single = count - idx_active - idx_short
            
            # 1. Active traffic (larger TCP/UDP connections)
            ports_active = np.random.choice([80, 443, 8080, 3306], idx_active, p=[0.4, 0.45, 0.1, 0.05])
            duration_active = np.random.exponential(scale=5.0, size=idx_active) + 0.01
            tot_fwd_active = np.random.randint(4, 50, size=idx_active)
            tot_bwd_active = np.random.randint(4, 50, size=idx_active)
            
            fwd_min_active = np.random.choice([0, 40, 54], idx_active)
            fwd_max_active = np.random.randint(150, 1500, size=idx_active)
            fwd_mean_active = (fwd_max_active + fwd_min_active) / 2.0
            
            bwd_min_active = np.random.choice([0, 40, 54], idx_active)
            bwd_max_active = np.random.randint(150, 1500, size=idx_active)
            bwd_mean_active = (bwd_max_active + bwd_min_active) / 2.0
            
            # 2. Short queries (DNS queries on 53, NTP on 123, or simple HTTP api requests)
            ports_short = np.random.choice([53, 123, 443, 80], idx_short, p=[0.6, 0.2, 0.1, 0.1])
            duration_short = np.random.uniform(0.001, 0.15, size=idx_short)
            tot_fwd_short = np.random.randint(1, 4, size=idx_short)
            tot_bwd_short = np.random.randint(1, 3, size=idx_short)
            
            # Benign queries MUST carry data (unlike SYN scans)
            fwd_min_short = np.random.randint(40, 70, size=idx_short)
            fwd_max_short = np.random.randint(80, 300, size=idx_short)
            fwd_mean_short = (fwd_max_short + fwd_min_short) / 2.0
            
            bwd_min_short = np.random.randint(40, 70, size=idx_short)
            bwd_max_short = np.random.randint(80, 300, size=idx_short)
            bwd_mean_short = (bwd_max_short + bwd_min_short) / 2.0
            
            # 3. Single-packet / Ephemeral (DNS lookup failures, NTP check-ins)
            ports_single = np.random.choice([53, 123, 443, 80], idx_single, p=[0.7, 0.1, 0.1, 0.1])
            duration_single = np.random.uniform(0.0001, 0.005, size=idx_single)
            tot_fwd_single = np.ones(idx_single, dtype=int)
            tot_bwd_single = np.zeros(idx_single, dtype=int)
            
            fwd_min_single = np.random.randint(40, 60, size=idx_single)
            fwd_max_single = np.random.randint(60, 200, size=idx_single)
            fwd_mean_single = (fwd_max_single + fwd_min_single) / 2.0
            
            bwd_min_single = np.zeros(idx_single)
            bwd_max_single = np.zeros(idx_single)
            bwd_mean_single = np.zeros(idx_single)
            
            # Combine all subgroups
            dest_ports = np.concatenate([ports_active, ports_short, ports_single])
            duration = np.concatenate([duration_active, duration_short, duration_single])
            tot_fwd_pkts = np.concatenate([tot_fwd_active, tot_fwd_short, tot_fwd_single])
            tot_bwd_pkts = np.concatenate([tot_bwd_active, tot_bwd_short, tot_bwd_single])
            
            fwd_pkt_len_min = np.concatenate([fwd_min_active, fwd_min_short, fwd_min_single])
            fwd_pkt_len_max = np.concatenate([fwd_max_active, fwd_max_short, fwd_max_single])
            fwd_pkt_len_mean = np.concatenate([fwd_mean_active, fwd_mean_short, fwd_mean_single])
            
            bwd_pkt_len_min = np.concatenate([bwd_min_active, bwd_min_short, bwd_min_single])
            bwd_pkt_len_max = np.concatenate([bwd_max_active, bwd_max_short, bwd_max_single])
            bwd_pkt_len_mean = np.concatenate([bwd_mean_active, bwd_mean_short, bwd_mean_single])
            
            # Calculations
            tot_len_fwd_pkts = tot_fwd_pkts * fwd_pkt_len_mean
            tot_len_bwd_pkts = tot_bwd_pkts * bwd_pkt_len_mean
            
            flow_bytes_sec = (tot_len_fwd_pkts + tot_len_bwd_pkts) / duration
            flow_pkts_sec = (tot_fwd_pkts + tot_bwd_pkts) / duration
            flow_iat_mean = duration / np.maximum(1, tot_fwd_pkts + tot_bwd_pkts)
            flow_iat_max = duration * np.random.uniform(0.5, 0.95, size=count)
            
            fwd_header_len = tot_fwd_pkts * 20
            bwd_header_len = tot_bwd_pkts * 20
            
            pkt_len_mean = (tot_len_fwd_pkts + tot_len_bwd_pkts) / np.maximum(1, tot_fwd_pkts + tot_bwd_pkts)
            avg_pkt_size = pkt_len_mean * 1.1
            
        elif label == 'DoS Hulk':
            # DoS Hulk: high volume HTTP POST request flooding to port 80/443
            dest_ports = np.random.choice([80, 443], count)
            duration = np.random.uniform(10.0, 60.0, size=count) # Long duration flows
            tot_fwd_pkts = np.random.randint(500, 5000, size=count)
            tot_bwd_pkts = np.random.randint(1, 10, size=count) # Mostly one-sided
            
            fwd_pkt_len_min = np.random.randint(200, 400, size=count) # Large packets
            fwd_pkt_len_max = np.random.randint(600, 1200, size=count)
            fwd_pkt_len_mean = np.random.uniform(300, 500, size=count)
            
            bwd_pkt_len_min = np.zeros(count)
            bwd_pkt_len_max = np.random.choice([0, 60, 350], count, p=[0.7, 0.2, 0.1])
            bwd_pkt_len_mean = bwd_pkt_len_max * 0.5
            
            tot_len_fwd_pkts = tot_fwd_pkts * fwd_pkt_len_mean
            tot_len_bwd_pkts = tot_bwd_pkts * bwd_pkt_len_mean
            
            flow_bytes_sec = (tot_len_fwd_pkts + tot_len_bwd_pkts) / duration
            flow_pkts_sec = (tot_fwd_pkts + tot_bwd_pkts) / duration
            flow_iat_mean = duration / (tot_fwd_pkts + tot_bwd_pkts)
            flow_iat_max = np.random.uniform(0.1, 0.5, size=count) # Very constant small IAT
            
            fwd_header_len = tot_fwd_pkts * 20
            bwd_header_len = tot_bwd_pkts * 20
            
            pkt_len_mean = (tot_len_fwd_pkts + tot_len_bwd_pkts) / (tot_fwd_pkts + tot_bwd_pkts)
            avg_pkt_size = pkt_len_mean
            
        elif label == 'DDoS':
            # DDoS: Short flows, high frequency, random ports, heavy flow packets/s
            dest_ports = np.random.randint(1024, 65535, size=count)
            duration = np.random.uniform(0.001, 0.1, size=count) # Super short duration
            tot_fwd_pkts = np.random.randint(5, 50, size=count)
            tot_bwd_pkts = np.random.randint(0, 3, size=count)
            
            fwd_pkt_len_min = np.random.choice([0, 20, 40], count)
            fwd_pkt_len_max = np.random.randint(40, 100, size=count)
            fwd_pkt_len_mean = np.random.uniform(20, 50, size=count)
            
            bwd_pkt_len_min = np.zeros(count)
            bwd_pkt_len_max = np.random.choice([0, 40], count, p=[0.9, 0.1])
            bwd_pkt_len_mean = bwd_pkt_len_max * 0.1
            
            tot_len_fwd_pkts = tot_fwd_pkts * fwd_pkt_len_mean
            tot_len_bwd_pkts = tot_bwd_pkts * bwd_pkt_len_mean
            
            flow_bytes_sec = (tot_len_fwd_pkts + tot_len_bwd_pkts) / duration
            flow_pkts_sec = (tot_fwd_pkts + tot_bwd_pkts) / duration
            flow_iat_mean = duration / (tot_fwd_pkts + tot_bwd_pkts)
            flow_iat_max = duration * 0.9
            
            fwd_header_len = tot_fwd_pkts * 20
            bwd_header_len = tot_bwd_pkts * 20
            
            pkt_len_mean = (tot_len_fwd_pkts + tot_len_bwd_pkts) / np.maximum(1, tot_fwd_pkts + tot_bwd_pkts)
            avg_pkt_size = pkt_len_mean
            
        elif label == 'PortScan':
            # PortScan: Scans consecutive ports. Rapid connections, minimal data
            dest_ports = np.random.randint(1, 1024, size=count)
            duration = np.random.uniform(0.0001, 0.002, size=count) # Extremely short
            tot_fwd_pkts = np.random.choice([1, 2], count, p=[0.7, 0.3])
            tot_bwd_pkts = np.random.choice([0, 1], count, p=[0.8, 0.2])
            
            fwd_pkt_len_min = np.zeros(count)
            fwd_pkt_len_max = np.random.choice([0, 40], count, p=[0.9, 0.1])
            fwd_pkt_len_mean = fwd_pkt_len_max * 0.5
            
            bwd_pkt_len_min = np.zeros(count)
            bwd_pkt_len_max = np.zeros(count)
            bwd_pkt_len_mean = np.zeros(count)
            
            tot_len_fwd_pkts = tot_fwd_pkts * fwd_pkt_len_mean
            tot_len_bwd_pkts = np.zeros(count)
            
            flow_bytes_sec = (tot_len_fwd_pkts + tot_len_bwd_pkts) / duration
            flow_pkts_sec = (tot_fwd_pkts + tot_bwd_pkts) / duration
            flow_iat_mean = duration / (tot_fwd_pkts + tot_bwd_pkts)
            flow_iat_max = duration
            
            fwd_header_len = tot_fwd_pkts * 20
            bwd_header_len = tot_bwd_pkts * 20
            
            pkt_len_mean = tot_len_fwd_pkts / (tot_fwd_pkts + tot_bwd_pkts)
            avg_pkt_size = pkt_len_mean
            
        elif label == 'FTP-Patator' or label == 'SSH-Patator':
            # Brute force attacks on FTP (21) or SSH (22)
            dest_ports = np.full(count, 21 if label == 'FTP-Patator' else 22)
            duration = np.random.uniform(0.5, 3.0, size=count)
            tot_fwd_pkts = np.random.randint(10, 30, size=count)
            tot_bwd_pkts = np.random.randint(8, 25, size=count)
            
            fwd_pkt_len_min = np.random.choice([0, 20], count)
            fwd_pkt_len_max = np.random.choice([32, 64, 128], count)
            fwd_pkt_len_mean = (fwd_pkt_len_max + fwd_pkt_len_min) / 2.0
            
            bwd_pkt_len_min = np.random.choice([0, 20], count)
            bwd_pkt_len_max = np.random.choice([32, 64, 128], count)
            bwd_pkt_len_mean = (bwd_pkt_len_max + bwd_pkt_len_min) / 2.0
            
            tot_len_fwd_pkts = tot_fwd_pkts * fwd_pkt_len_mean
            tot_len_bwd_pkts = tot_bwd_pkts * bwd_pkt_len_mean
            
            flow_bytes_sec = (tot_len_fwd_pkts + tot_len_bwd_pkts) / duration
            flow_pkts_sec = (tot_fwd_pkts + tot_bwd_pkts) / duration
            flow_iat_mean = duration / (tot_fwd_pkts + tot_bwd_pkts)
            flow_iat_max = np.random.uniform(0.2, 1.0, size=count)
            
            fwd_header_len = tot_fwd_pkts * 20
            bwd_header_len = tot_bwd_pkts * 20
            
            pkt_len_mean = (tot_len_fwd_pkts + tot_len_bwd_pkts) / (tot_fwd_pkts + tot_bwd_pkts)
            avg_pkt_size = pkt_len_mean
            
        elif label == 'Web Attack':
            # Web Attack: HTTP GET/POST with specific SQLi/XSS payloads, large Fwd Length
            dest_ports = np.random.choice([80, 8080], count)
            duration = np.random.uniform(1.0, 10.0, size=count)
            tot_fwd_pkts = np.random.randint(5, 40, size=count)
            tot_bwd_pkts = np.random.randint(5, 40, size=count)
            
            # Payloads are large, pushing up Fwd Packet Length
            fwd_pkt_len_min = np.random.randint(150, 300, size=count)
            fwd_pkt_len_max = np.random.randint(1000, 2500, size=count)
            fwd_pkt_len_mean = np.random.uniform(400, 900, size=count)
            
            bwd_pkt_len_min = np.random.choice([0, 40], count)
            bwd_pkt_len_max = np.random.randint(100, 1000, size=count)
            bwd_pkt_len_mean = np.random.uniform(100, 400, size=count)
            
            tot_len_fwd_pkts = tot_fwd_pkts * fwd_pkt_len_mean
            tot_len_bwd_pkts = tot_bwd_pkts * bwd_pkt_len_mean
            
            flow_bytes_sec = (tot_len_fwd_pkts + tot_len_bwd_pkts) / duration
            flow_pkts_sec = (tot_fwd_pkts + tot_bwd_pkts) / duration
            flow_iat_mean = duration / (tot_fwd_pkts + tot_bwd_pkts)
            flow_iat_max = duration * 0.8
            
            fwd_header_len = tot_fwd_pkts * 20
            bwd_header_len = tot_bwd_pkts * 20
            
            pkt_len_mean = (tot_len_fwd_pkts + tot_len_bwd_pkts) / (tot_fwd_pkts + tot_bwd_pkts)
            avg_pkt_size = pkt_len_mean
            
        class_df = pd.DataFrame({
            'Destination Port': dest_ports,
            'Flow Duration': duration,
            'Total Fwd Packets': tot_fwd_pkts,
            'Total Backward Packets': tot_bwd_pkts,
            'Total Length of Fwd Packets': tot_len_fwd_pkts,
            'Total Length of Bwd Packets': tot_len_bwd_pkts,
            'Fwd Packet Length Max': fwd_pkt_len_max,
            'Fwd Packet Length Min': fwd_pkt_len_min,
            'Fwd Packet Length Mean': fwd_pkt_len_mean,
            'Bwd Packet Length Max': bwd_pkt_len_max,
            'Bwd Packet Length Min': bwd_pkt_len_min,
            'Bwd Packet Length Mean': bwd_pkt_len_mean,
            'Flow Bytes/s': flow_bytes_sec,
            'Flow Packets/s': flow_pkts_sec,
            'Flow IAT Mean': flow_iat_mean,
            'Flow IAT Max': flow_iat_max,
            'Fwd Header Length': fwd_header_len,
            'Bwd Header Length': bwd_header_len,
            'Packet Length Mean': pkt_len_mean,
            'Average Packet Size': avg_pkt_size,
            'Label': [label] * count
        })
        data_list.append(class_df)
        
    df = pd.concat(data_list, ignore_index=True)
    
    # Shuffle the dataset
    df = df.sample(frac=1.0, random_state=42).reset_index(drop=True)
    df.to_csv(DATA_FILE, index=False)
    print(f"Dataset generated and saved to {DATA_FILE}")
    return df

def clean_and_prepare_data(df):
    """
    Cleans infinity/NaN values, splits dataset into X and y.
    """
    # Replace infinite values with NaN and then drop NaNs
    df.columns = [str(column).strip() for column in df.columns]
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.dropna(inplace=True)
    
    X = df[FEATURE_COLUMNS].copy()
    y = df['Label'].copy()
    
    return X, y


_CICIDS_CANONICAL_LABELS = {
    'benign': 'BENIGN',
    'dos hulk': 'DoS Hulk',
    'ddos': 'DDoS',
    'portscan': 'PortScan',
    'port scan': 'PortScan',
    'ftp patator': 'FTP-Patator',
    'ssh patator': 'SSH-Patator',
    'dos goldeneye': 'DoS GoldenEye',
    'dos slowloris': 'DoS slowloris',
    'dos slowhttptest': 'DoS Slowhttptest',
    'bot': 'Bot',
    'web attack': 'Web Attack',
    'web attack brute force': 'Web Attack – Brute Force',
    'web attack xss': 'Web Attack – XSS',
    'web attack sql injection': 'Web Attack – Sql Injection',
    # Some CICIDS exports contain U+FFFD in place of the original dash.
    'web attack \ufffd brute force': 'Web Attack \u2013 Brute Force',
    'web attack \ufffd xss': 'Web Attack \u2013 XSS',
    'web attack \ufffd sql injection': 'Web Attack \u2013 Sql Injection',
    'infiltration': 'Infiltration',
    'infilteration': 'Infiltration',
    'heartbleed': 'Heartbleed',
}


def _attack_label_key(name):
    """Create a comparison key without grouping labels into broader families."""
    value = unicodedata.normalize('NFKC', str(name)).strip().casefold()
    value = re.sub(r'[\u2010-\u2015\u2212]', '-', value)
    return re.sub(r'[\s_-]+', ' ', value).strip()


def normalize_attack_name(name):
    """Canonicalize CICIDS labels and separator/case variants consistently."""
    if pd.isna(name):
        return ''
    key = _attack_label_key(name)
    if not key:
        return ''
    return _CICIDS_CANONICAL_LABELS.get(key, key)


CICIDS_SUPPORTED_LABELS = frozenset(_CICIDS_CANONICAL_LABELS.values()) | {'Web Attack'}


def validate_cicids_labels(labels, context='CICIDS2017 data'):
    """Normalize labels and reject values outside the supported CICIDS schema."""
    normalized = pd.Series(labels).map(normalize_attack_name)
    if normalized.eq('').any():
        raise ValueError(f'{context} contains rows without an attack label.')
    invalid = sorted(set(normalized) - CICIDS_SUPPORTED_LABELS)
    if invalid:
        shown = ', '.join(repr(label) for label in invalid[:10])
        suffix = ' ...' if len(invalid) > 10 else ''
        raise ValueError(
            f'{context} contains labels incompatible with CICIDS2017: {shown}{suffix}. '
            'Expected BENIGN or a supported CICIDS2017 attack label.'
        )
    return normalized


def _stratified_sample(frame, max_rows, label_column='Label', random_state=42):
    """Sample exactly up to max_rows while retaining class proportions reproducibly."""
    max_rows = int(max_rows)
    if max_rows <= 0:
        raise ValueError('The requested CICIDS sample limit must be a positive integer.')
    if len(frame) <= max_rows:
        return frame.reset_index(drop=True)
    groups = [(str(label), rows) for label, rows in frame.groupby(label_column, sort=True)]
    if max_rows < len(groups):
        raise ValueError(
            f'The requested sample limit ({max_rows}) is smaller than the '
            f'{len(groups)} represented labels; increase the limit to retain every class.'
        )
    # Five source rows provide useful support in both the training and test
    # partitions at the usual 80/20 split, and leave enough training rows for
    # SMOTE. Use lower minima only when the source or budget makes that impossible.
    if max_rows >= 5 * len(groups) and all(len(rows) >= 5 for _, rows in groups):
        min_per_label = 5
    elif max_rows >= 3 * len(groups) and all(len(rows) >= 3 for _, rows in groups):
        min_per_label = 3
    elif max_rows >= 2 * len(groups) and all(len(rows) >= 2 for _, rows in groups):
        min_per_label = 2
    else:
        min_per_label = 1
    total = len(frame)
    ideals = {label: max_rows * len(rows) / total for label, rows in groups}
    allocation = {label: min(len(rows), max(min_per_label, int(np.floor(ideals[label]))))
                  for label, rows in groups}
    while sum(allocation.values()) < max_rows:
        candidates = [(ideals[label] - allocation[label], label)
                      for label, rows in groups if allocation[label] < len(rows)]
        if not candidates:
            break
        _, label = max(candidates, key=lambda item: (item[0], item[1]))
        allocation[label] += 1
    while sum(allocation.values()) > max_rows:
        candidates = [(ideals[label] - allocation[label], label)
                      for label, rows in groups if allocation[label] > min_per_label]
        if not candidates:
            break
        _, label = min(candidates, key=lambda item: (item[0], item[1]))
        allocation[label] -= 1
    samples = [rows.sample(n=allocation[label], random_state=random_state)
               for label, rows in groups if allocation[label]]
    return pd.concat(samples, ignore_index=True).sample(
        frac=1.0, random_state=random_state
    ).reset_index(drop=True)


def load_cicids_data(source=None, max_rows=500000):
    """Load the CICIDS-2017 CSVs from an extracted directory or datasets.zip.

    Only the model's selected features and label are retained. CICIDS files
    contain inconsistent whitespace in header names, so headers are normalized
    before selecting columns. Sampling is deterministic and keeps each label
    represented when possible.
    """
    source = source or DATA_SOURCE
    if not isinstance(max_rows, (int, np.integer)) or int(max_rows) <= 0:
        raise ValueError('max_rows must be a positive integer.')
    max_rows = int(max_rows)
    wanted = set(FEATURE_COLUMNS) | {'Label'}
    frames = []

    def read_member(handle):
        opened_here = isinstance(handle, (str, os.PathLike))
        if opened_here:
            handle = open(handle, 'rb')
        header = pd.read_csv(handle, nrows=0)
        normalized = {column: str(column).strip() for column in header.columns}
        selected = [column for column, clean in normalized.items() if clean in wanted]
        missing = wanted - set(normalized.values())
        if missing:
            raise ValueError(f"CICIDS file is missing required columns: {sorted(missing)}")
        handle.seek(0)
        chunks = pd.read_csv(handle, usecols=selected, chunksize=100000)
        for chunk in chunks:
            chunk.rename(columns=normalized, inplace=True)
            # Bound memory while retaining rare labels from each chunk.
            chunk = chunk.groupby('Label', group_keys=False).apply(
                lambda group: group.sample(n=min(len(group), 2000), random_state=42)
            )
            frames.append(chunk)
        if opened_here:
            handle.close()

    if os.path.isfile(source) and source.lower().endswith('.zip'):
        with zipfile.ZipFile(source) as archive:
            members = [name for name in archive.namelist()
                       if name.lower().endswith('.csv') and 'cicids-2017' in name.lower()]
            if not members:
                raise FileNotFoundError(f"No CICIDS-2017 CSV files found in {source}")
            for member in members:
                with archive.open(member) as handle:
                    read_member(handle)
    elif os.path.isdir(source):
        candidates = glob.glob(os.path.join(source, '**', '*.csv'), recursive=True)
        candidates = [path for path in candidates if 'cicids' in path.lower() or 'machinelearningcve' in path.lower()]
        if not candidates:
            candidates = glob.glob(os.path.join(source, '*.csv'))
        if not candidates:
            raise FileNotFoundError(f"No CSV files found under {source}")
        for path in candidates:
            read_member(path)
    else:
        raise FileNotFoundError(
            f"CICIDS data not found at {source}. Set IDS_DATA_PATH to datasets.zip "
            "or the extracted MachineLearningCVE directory."
        )

    df = pd.concat(frames, ignore_index=True)
    df['Label'] = validate_cicids_labels(
        df['Label'], context='Configured CICIDS2017 training source'
    )
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.dropna(subset=list(FEATURE_COLUMNS) + ['Label'], inplace=True)
    df = _stratified_sample(df, max_rows=max_rows, label_column='Label', random_state=42)
    return df

def get_data_splits(test_size=0.2, num_samples=10000, held_out_attacks=None):
    """
    Loads dataset, creates split, and returns scaled inputs and encoders.
    """
    if not isinstance(num_samples, (int, np.integer)) or int(num_samples) <= 0:
        raise ValueError('num_samples must be a positive integer.')
    try:
        test_size = float(test_size)
    except (TypeError, ValueError) as exc:
        raise ValueError('test_size must be a number between 0 and 1.') from exc
    if not 0.0 < test_size < 1.0:
        raise ValueError('test_size must be between 0 and 1.')
    df = load_cicids_data(max_rows=int(num_samples))

    X, y = clean_and_prepare_data(df.copy())
    
    # Initialize scaler and encoder
    scaler = StandardScaler()
    label_encoder = LabelEncoder()
    
    held_out = {normalize_attack_name(name).casefold() for name in (held_out_attacks or [])}
    held_mask = y.map(lambda name: normalize_attack_name(name).casefold()).isin(held_out)
    X_known, y_known = X.loc[~held_mask], y.loc[~held_mask]
    X_held, y_held = X.loc[held_mask], y.loc[held_mask]
    if len(X_known) == 0:
        raise ValueError('No training rows remain after excluding held-out attacks.')
    class_counts = y_known.value_counts()
    too_small = class_counts[class_counts < 2]
    if not too_small.empty:
        raise ValueError(
            'Stratified train/test splitting needs at least two rows per known label; '
            f'insufficient labels: {too_small.index.astype(str).tolist()}'
        )
    n_test = int(np.ceil(len(X_known) * test_size))
    n_train = len(X_known) - n_test
    if n_test < len(class_counts) or n_train < len(class_counts):
        raise ValueError(
            'The requested sample limit and test_size cannot place every known label '
            'in both stratified partitions; increase num_samples or adjust test_size.'
        )
    X_train, X_test, y_train, y_test = train_test_split(
        X_known, y_known, test_size=test_size, random_state=42, stratify=y_known
    )
    missing_train = sorted(set(y_known) - set(y_train))
    missing_test = sorted(set(y_known) - set(y_test))
    if missing_train or missing_test:
        raise ValueError(
            'The sampled rows do not provide every known label in both stratified '
            f'partitions; missing from train={missing_train}, missing from test={missing_test}. '
            'Increase num_samples or use a less rare class distribution.'
        )
    if len(X_held):
        X_test = pd.concat([X_test, X_held])
        y_test = pd.concat([y_test, y_held])
    
    # Fit and transform
    X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), columns=FEATURE_COLUMNS)
    X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=FEATURE_COLUMNS)
    
    # Fit encoder
    y_train_encoded = label_encoder.fit_transform(y_train)
    y_test_encoded = y_test.map(lambda label: label_encoder.transform([label])[0]
                                if label in label_encoder.classes_ else -1).to_numpy()
    
    # Keep split preparation side-effect free. The explicit training operation
    # owns persistence so evaluations cannot replace production preprocessors.
    return (X_train_scaled, X_test_scaled, y_train_encoded, y_test_encoded,
            label_encoder, X_train, X_test, y_test.to_numpy(), scaler)

def load_scaler_and_encoder():
    """
    Loads the saved scaler and label encoder.
    """
    if not os.path.exists(SCALER_FILE) or not os.path.exists(LABEL_ENCODER_FILE):
        raise FileNotFoundError("Scaler or LabelEncoder not found. Please train the model first.")
    scaler = joblib.load(SCALER_FILE)
    encoder = joblib.load(LABEL_ENCODER_FILE)
    return scaler, encoder

def preprocess_single_flow(flow_dict):
    """
    Takes a single network flow dict and prepares it for prediction using the saved scaler.
    """
    scaler, _ = load_scaler_and_encoder()
    
    # Extract only matching feature columns
    features = []
    for col in FEATURE_COLUMNS:
        if col not in flow_dict:
            raise ValueError(f"Live flow is missing required feature: {col}")
        val = flow_dict[col]
        # Reject invalid live values explicitly; silently converting them to
        # zero creates a plausible but incorrect network flow.
        try:
            val = float(val)
        except (ValueError, TypeError) as exc:
            raise ValueError(f"Live flow has a non-numeric value for feature: {col}") from exc
        if not np.isfinite(val):
            raise ValueError(f"Live flow has a missing or infinite value for feature: {col}")
        features.append(val)
        
    features_array = np.array(features).reshape(1, -1)
    scaled_features = scaler.transform(features_array)
    
    # Return as DataFrame for SHAP explanation (preserves feature names)
    return pd.DataFrame(scaled_features, columns=FEATURE_COLUMNS), pd.DataFrame(features_array, columns=FEATURE_COLUMNS)
