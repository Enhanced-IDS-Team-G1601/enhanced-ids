import os
import json
import numpy as np
import tensorflow as tf

from imblearn.over_sampling import SMOTE, RandomOverSampler
from sklearn.metrics import accuracy_score, f1_score, classification_report
from tensorflow.keras import layers, Model
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

from cnn_model import build_cnn
from bigru_attention import build_bigru_attention


# 1. CONFIGURATION
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_FILE = os.path.join(BASE_DIR, "normalized_data", "cicids2017_normalized.npz")
MVO_FILE = os.path.join(BASE_DIR, "mvo_results", "refined", "selected_features.npy")
SPLIT_FILE = os.path.join(BASE_DIR, "prepared_data", "cicids2017_train_val_indices.npz")

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "training_results",
    "refined_hybrid_v2"
)

MODEL_DIR = os.path.join(
    BASE_DIR,
    "saved_models",
    "refined_hybrid_v2"
)
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

RANDOM_STATE = 42
PILOT_TRAIN_SAMPLES = 100000
TARGET_SAMPLES_PER_CLASS = 1000
MIN_SAMPLES_FOR_SMOTE = 100
K_NEIGHBORS = 5
RANDOM_OVERSAMPLING_TARGETS = {
    "Bot": 1000,
    "Web Attack - Brute Force": 1000
}
EPOCHS = 3
BATCH_SIZE = 256
LEARNING_RATE = 0.001

tf.keras.utils.set_random_seed(RANDOM_STATE)


def get_class_distribution(labels, names):
    class_ids, counts = np.unique(labels, return_counts=True)
    return {str(names[int(cid)]): int(count)
            for cid, count in zip(class_ids, counts)}


# 2. LOAD DATA
print("\\nLoading normalized CICIDS-2017 dataset...")
for required_path in (DATA_FILE, MVO_FILE, SPLIT_FILE):
    if not os.path.exists(required_path):
        raise FileNotFoundError(f"Required file not found: {required_path}")

data = np.load(DATA_FILE, allow_pickle=True)
X = data["X_train"]
y = np.asarray(data["y_train"]).reshape(-1)
feature_names = data["feature_names"]
class_names = data["class_names"]

if X.ndim != 2 or len(X) != len(y):
    raise ValueError(f"Unexpected data shapes: X={X.shape}, y={y.shape}")

print("Training dataset:", X.shape)
print("Number of classes:", len(class_names))


# 3. REFINED MVO FEATURE SELECTION
selected_features = np.load(MVO_FILE, allow_pickle=True)

print("\\nRefined MVO feature count:", len(selected_features))
print("Selected features:", selected_features)

if len(selected_features) != 27:
    raise ValueError(
        f"Expected 27 refined MVO features, found {len(selected_features)}."
    )

feature_indices = []
for feature in selected_features:
    matches = np.where(feature_names == feature)[0]
    if len(matches) != 1:
        raise ValueError(
            f"Expected exactly one match for {feature!r}; found {len(matches)}."
        )
    feature_indices.append(int(matches[0]))

feature_indices = np.asarray(feature_indices, dtype=int)
if len(np.unique(feature_indices)) != len(feature_indices):
    raise ValueError("Selected MVO features contain duplicate indices.")

X = X[:, feature_indices]
print("After refined MVO selection:", X.shape)


# 4. LOAD SHARED OUTER TRAIN/VALIDATION SPLIT
print("\\nLoading shared train-validation split...")
with np.load(SPLIT_FILE) as split:
    if not {"train_indices", "val_indices"}.issubset(split.files):
        raise KeyError(
            f"Split file must contain train_indices and val_indices. Found {split.files}"
        )
    train_indices = split["train_indices"].astype(int)
    val_indices = split["val_indices"].astype(int)

if np.intersect1d(train_indices, val_indices).size:
    raise ValueError("Outer train and validation indices overlap.")
if len(train_indices) + len(val_indices) != len(y):
    raise ValueError("Outer split sizes do not match the training dataset.")
all_indices = np.concatenate((train_indices, val_indices))
if (len(np.unique(all_indices)) != len(y)
        or all_indices.min() != 0
        or all_indices.max() != len(y) - 1):
    raise ValueError("Outer split must contain every training index exactly once.")

print("Outer training records:", len(train_indices))
print("Outer validation records:", len(val_indices))


# 5. CREATE PILOT SUBSET FROM OUTER TRAINING ONLY
print("\\nPreparing pilot training subset...")
rng = np.random.default_rng(RANDOM_STATE)
pilot_indices = []

# Preserve all training records for classes with <= 1000 outer-train records.
for class_id in np.unique(y[train_indices]):
    class_indices = train_indices[y[train_indices] == class_id]
    if len(class_indices) <= 1000:
        pilot_indices.extend(class_indices.tolist())

pilot_indices = np.asarray(pilot_indices, dtype=int)
remaining = PILOT_TRAIN_SAMPLES - len(pilot_indices)

if remaining < 0:
    raise ValueError(
        "Preserved rare-class records exceed PILOT_TRAIN_SAMPLES. "
        "Increase PILOT_TRAIN_SAMPLES."
    )

preserved_classes = np.unique(y[pilot_indices])
common_indices = train_indices[
    ~np.isin(y[train_indices], preserved_classes)
]

if remaining > len(common_indices):
    raise ValueError("Not enough common-class records to complete pilot sampling.")

if remaining > 0:
    extra_indices = rng.choice(common_indices, size=remaining, replace=False)
    pilot_indices = np.concatenate((pilot_indices, extra_indices))

rng.shuffle(pilot_indices)
X_train = X[pilot_indices]
y_train = y[pilot_indices]

if len(X_train) == 0:
    raise ValueError("Pilot training subset is empty.")

original_distribution = get_class_distribution(y_train, class_names)
print("Pilot training records before sampling:", len(y_train))
print("Original class distribution:")
for name, count in original_distribution.items():
    print(f"{name}: {count}")


# 6. SMOTE ON TRAINING DATA ONLY
print("\\nApplying SMOTE...")
classes, counts = np.unique(y_train, return_counts=True)
smote_strategy = {
    int(cid): TARGET_SAMPLES_PER_CLASS
    for cid, count in zip(classes, counts)
    if max(MIN_SAMPLES_FOR_SMOTE, K_NEIGHBORS + 1)
       <= count < TARGET_SAMPLES_PER_CLASS
}

for cid, target in smote_strategy.items():
    print(f"{class_names[cid]} -> {target}")

if smote_strategy:
    smote = SMOTE(
        sampling_strategy=smote_strategy,
        random_state=RANDOM_STATE,
        k_neighbors=K_NEIGHBORS
    )
    X_train, y_train = smote.fit_resample(X_train, y_train)
else:
    print("No classes eligible for SMOTE.")


# 7. TARGETED RANDOM OVERSAMPLING ON TRAINING DATA ONLY
print("\\nApplying targeted random oversampling...")
class_name_to_id = {str(name): i for i, name in enumerate(class_names)}
current_classes, current_counts = np.unique(y_train, return_counts=True)
current_distribution = dict(zip(current_classes, current_counts))
random_strategy = {}

for class_name, target_count in RANDOM_OVERSAMPLING_TARGETS.items():
    if class_name not in class_name_to_id:
        raise ValueError(f"Unknown oversampling class: {class_name}")
    cid = class_name_to_id[class_name]
    current_count = int(current_distribution.get(cid, 0))
    if current_count == 0:
        raise ValueError(f"No pilot training samples found for {class_name}.")
    if current_count < target_count:
        random_strategy[cid] = target_count

for cid, target in random_strategy.items():
    print(f"{class_names[cid]} -> {target}")

if random_strategy:
    ros = RandomOverSampler(
        sampling_strategy=random_strategy,
        random_state=RANDOM_STATE
    )
    X_train, y_train = ros.fit_resample(X_train, y_train)

final_distribution = get_class_distribution(y_train, class_names)
print("\\nHybrid sampling completed.")
print("Training records after sampling:", len(y_train))


# 8. KEEP OUTER VALIDATION DATA UNCHANGED
X_val = X[val_indices]
y_val = y[val_indices]
print("Outer validation records:", len(X_val))

sampling_info = {
    "random_state": RANDOM_STATE,
    "pilot_train_samples_requested": PILOT_TRAIN_SAMPLES,
    "pilot_train_samples_before_sampling": int(len(pilot_indices)),
    "train_samples_after_hybrid_sampling": int(len(y_train)),
    "outer_train_records": int(len(train_indices)),
    "outer_validation_records": int(len(val_indices)),
    "selected_feature_count": int(len(selected_features)),
    "selected_features": [str(f) for f in selected_features],
    "smote_targets": {
        str(class_names[cid]): int(target)
        for cid, target in smote_strategy.items()
    },
    "random_oversampling_targets": {
        str(class_names[cid]): int(target)
        for cid, target in random_strategy.items()
    },
    "distribution_before_sampling": original_distribution,
    "distribution_after_sampling": final_distribution
}
sampling_info_path = os.path.join(
    OUTPUT_DIR, "refined_hybrid_sampling_information.json"
)
with open(sampling_info_path, "w", encoding="utf-8") as f:
    json.dump(sampling_info, f, indent=4)


# 9. RESHAPE FOR CNN
X_train = np.asarray(X_train, dtype=np.float32)[..., np.newaxis]
X_val = np.asarray(X_val, dtype=np.float32)[..., np.newaxis]
y_train = np.asarray(y_train, dtype=np.int32)
y_val = np.asarray(y_val, dtype=np.int32)

print("\\nCNN training input:", X_train.shape)
print("CNN validation input:", X_val.shape)

if X_train.shape[1] != len(selected_features):
    raise ValueError("Training feature dimension does not match MVO selection.")
if X_val.shape[1] != len(selected_features):
    raise ValueError("Validation feature dimension does not match MVO selection.")


# 10. BUILD CNN-BiGRU-ATTENTION MODEL
def build_complete_model(input_features, number_of_classes):
    inputs = layers.Input(
        shape=(input_features, 1),
        name="network_traffic_input"
    )

    cnn = build_cnn(
        input_features=input_features,
        filters=64,
        kernel_size=3
    )
    cnn_output = cnn(inputs)

    # Determine sequence dimensions from the actual CNN output.
    cnn_timesteps = int(cnn.output_shape[1])
    cnn_channels = int(cnn.output_shape[2])

    print("\\nCNN output time steps:", cnn_timesteps)
    print("CNN output channels:", cnn_channels)

    bigru_attention, _ = build_bigru_attention(
        input_timesteps=cnn_timesteps,
        input_features=cnn_channels,
        gru_units=64,
        attention_units=64
    )

    x = bigru_attention(cnn_output)
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dropout(0.3)(x)

    outputs = layers.Dense(
        number_of_classes,
        activation="softmax",
        name="classification_output"
    )(x)

    return Model(
        inputs=inputs,
        outputs=outputs,
        name="CNN_BiGRU_Attention_IDS_Refined_Hybrid"
    )


print("\\nBuilding refined CNN-BiGRU-Attention model...")
model = build_complete_model(
    input_features=len(selected_features),
    number_of_classes=len(class_names)
)


# 11. COMPILE
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)
model.summary()


# 12. CALLBACKS AND TRAINING
checkpoint_path = os.path.join(
    MODEL_DIR,
    "cnn_bigru_attention_hybrid_refined.keras"
)

callbacks = [
    EarlyStopping(
        monitor="val_loss",
        patience=2,
        restore_best_weights=True,
        verbose=1
    ),
    ModelCheckpoint(
        filepath=checkpoint_path,
        monitor="val_loss",
        save_best_only=True,
        verbose=1
    )
]

print("\\nStarting refined hybrid CNN-BiGRU-Attention training...")
history = model.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=callbacks,
    shuffle=True,
    verbose=1
)


# 13. SAVE TRAINING HISTORY
history_path = os.path.join(
    OUTPUT_DIR,
    "refined_hybrid_training_history.json"
)
history_data = {
    key: [float(value) for value in values]
    for key, values in history.history.items()
}
with open(history_path, "w", encoding="utf-8") as f:
    json.dump(history_data, f, indent=4)


# 14. EVALUATE ON OUTER VALIDATION ONLY (NOT TEST)
print("\\nEvaluating on outer validation set...")
probabilities = model.predict(X_val, batch_size=BATCH_SIZE, verbose=1)
predictions = np.argmax(probabilities, axis=1)

validation_metrics = {
    "validation_accuracy": float(accuracy_score(y_val, predictions)),
    "validation_macro_f1": float(
        f1_score(y_val, predictions, average="macro", zero_division=0)
    ),
    "validation_records": int(len(y_val)),
    "test_set_used": False,
    "classification_report": classification_report(
        y_val,
        predictions,
        labels=np.arange(len(class_names)),
        target_names=[str(name) for name in class_names],
        output_dict=True,
        zero_division=0
    )
}

metrics_path = os.path.join(
    OUTPUT_DIR,
    "refined_hybrid_validation_metrics.json"
)
with open(metrics_path, "w", encoding="utf-8") as f:
    json.dump(validation_metrics, f, indent=4)


# 15. FINAL SUMMARY
print("\\n==============================================")
print("REFINED HYBRID TRAINING COMPLETED")
print("==============================================")
print("Selected MVO features:", len(selected_features))
print("Training samples before sampling:", len(pilot_indices))
print("Training samples after hybrid sampling:", len(y_train))
print("Validation accuracy:", validation_metrics["validation_accuracy"])
print("Validation macro F1:", validation_metrics["validation_macro_f1"])
print("\\nSaved model:", checkpoint_path)
print("Saved history:", history_path)
print("Saved sampling information:", sampling_info_path)
print("Saved validation metrics:", metrics_path)
print("\\nUntouched CICIDS test set was NOT used.")
print("==============================================")
