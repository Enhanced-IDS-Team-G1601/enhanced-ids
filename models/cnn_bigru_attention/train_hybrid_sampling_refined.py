import os
import json
import numpy as np
import tensorflow as tf

from imblearn.over_sampling import SMOTE, RandomOverSampler
from sklearn.metrics import classification_report, accuracy_score, f1_score
from tensorflow.keras import layers, Model
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

from cnn_model import build_cnn
from bigru_attention import build_bigru_attention

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(BASE_DIR, "normalized_data", "cicids2017_normalized.npz")
MVO_FILE = os.path.join(BASE_DIR, "mvo_results", "refined", "selected_features.npy")
SPLIT_FILE = os.path.join(BASE_DIR, "prepared_data", "cicids2017_train_val_indices.npz")
OUTPUT_DIR = os.path.join(BASE_DIR, "training_results", "refined_hybrid")
MODEL_DIR = os.path.join(BASE_DIR, "saved_models", "refined_hybrid")

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

RANDOM_STATE = 42
PILOT_TRAIN_SAMPLES = 100000
TARGET_SAMPLES_PER_CLASS = 5000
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


def get_distribution(labels, names):
    classes, counts = np.unique(labels, return_counts=True)
    return {str(names[int(c)]): int(n) for c, n in zip(classes, counts)}


# 1. Load normalized data and the shared outer split.
print("\\nLoading normalized CICIDS-2017 data...")
data = np.load(DATA_FILE, allow_pickle=True)
X_all = data["X_train"]
y_all = data["y_train"]
feature_names = data["feature_names"]
class_names = data["class_names"]

split_data = np.load(SPLIT_FILE)
if "train_indices" not in split_data.files or "val_indices" not in split_data.files:
    raise KeyError(f"Expected train_indices and val_indices in split file; found {split_data.files}")

outer_train_indices = split_data["train_indices"]
outer_val_indices = split_data["val_indices"]

if np.intersect1d(outer_train_indices, outer_val_indices).size:
    raise ValueError("Outer train and validation indices overlap.")
if len(outer_train_indices) + len(outer_val_indices) != len(y_all):
    raise ValueError("Outer split does not cover the full normalized training set.")

print("Full data:", X_all.shape)
print("Outer train:", len(outer_train_indices))
print("Outer validation:", len(outer_val_indices))
print("Classes:", len(class_names))


# 2. Apply refined MVO feature selection consistently.
print("\\nLoading refined MVO-selected features...")
selected_features = np.load(MVO_FILE, allow_pickle=True)
feature_indices = []

for feature in selected_features:
    matches = np.where(feature_names == feature)[0]
    if len(matches) != 1:
        raise ValueError(f"Invalid MVO feature {feature!r}: found {len(matches)} matches.")
    feature_indices.append(int(matches[0]))

feature_indices = np.asarray(feature_indices, dtype=int)
if len(np.unique(feature_indices)) != len(feature_indices):
    raise ValueError("MVO selected duplicate feature indices.")

X_selected = X_all[:, feature_indices]
X_outer_train = X_selected[outer_train_indices]
y_outer_train = y_all[outer_train_indices]
X_val = X_selected[outer_val_indices]
y_val = y_all[outer_val_indices]

print("Refined selected features:", len(selected_features))
print("Outer train shape:", X_outer_train.shape)
print("Outer validation shape:", X_val.shape)


# 3. Build a 100,000-record pilot subset from outer training ONLY.
print("\\nPreparing pilot training subset...")
rng = np.random.default_rng(RANDOM_STATE)
pilot_local_indices = []

for class_id in np.unique(y_outer_train):
    class_local_indices = np.flatnonzero(y_outer_train == class_id)
    if len(class_local_indices) <= 1000:
        pilot_local_indices.extend(class_local_indices.tolist())

pilot_local_indices = np.asarray(pilot_local_indices, dtype=int)
remaining = PILOT_TRAIN_SAMPLES - len(pilot_local_indices)
preserved_classes = np.unique(y_outer_train[pilot_local_indices])
common_local_indices = np.flatnonzero(~np.isin(y_outer_train, preserved_classes))

if remaining < 0:
    raise ValueError("Preserved rare-class records exceed pilot sample size; increase PILOT_TRAIN_SAMPLES.")
if remaining > len(common_local_indices):
    raise ValueError("Not enough common-class records to complete pilot sampling.")

if remaining:
    extra = rng.choice(common_local_indices, size=remaining, replace=False)
    pilot_local_indices = np.concatenate([pilot_local_indices, extra])

rng.shuffle(pilot_local_indices)
X_train = X_outer_train[pilot_local_indices]
y_train = y_outer_train[pilot_local_indices]

original_distribution = get_distribution(y_train, class_names)
print("Pilot records before sampling:", len(y_train))
print("Original distribution:", original_distribution)


# 4. Hybrid sampling is performed on training records ONLY.
print("\\nApplying SMOTE...")
classes, counts = np.unique(y_train, return_counts=True)
smote_strategy = {
    int(class_id): TARGET_SAMPLES_PER_CLASS
    for class_id, count in zip(classes, counts)
    if MIN_SAMPLES_FOR_SMOTE <= count < TARGET_SAMPLES_PER_CLASS
}
for class_id, target in smote_strategy.items():
    print(f"{class_names[class_id]} -> {target}")

if smote_strategy:
    smote = SMOTE(
        sampling_strategy=smote_strategy,
        random_state=RANDOM_STATE,
        k_neighbors=K_NEIGHBORS
    )
    X_train, y_train = smote.fit_resample(X_train, y_train)
else:
    print("No classes eligible for SMOTE.")

print("\\nApplying targeted random oversampling...")
class_name_to_id = {str(name): i for i, name in enumerate(class_names)}
current_classes, current_counts = np.unique(y_train, return_counts=True)
current_distribution = dict(zip(current_classes, current_counts))
random_strategy = {}

for class_name, target_count in RANDOM_OVERSAMPLING_TARGETS.items():
    if class_name not in class_name_to_id:
        raise ValueError(f"Unknown class name in configuration: {class_name}")
    class_id = class_name_to_id[class_name]
    current_count = int(current_distribution.get(class_id, 0))
    if current_count == 0:
        raise ValueError(f"No pilot training records found for {class_name}.")
    if current_count < target_count:
        random_strategy[class_id] = target_count

for class_id, target in random_strategy.items():
    print(f"{class_names[class_id]} -> {target}")

if random_strategy:
    ros = RandomOverSampler(random_state=RANDOM_STATE, sampling_strategy=random_strategy)
    X_train, y_train = ros.fit_resample(X_train, y_train)

final_distribution = get_distribution(y_train, class_names)
print("Training records after hybrid sampling:", len(y_train))


# 5. Save sampling configuration and distributions.
sampling_info = {
    "random_state": RANDOM_STATE,
    "pilot_train_samples_requested": PILOT_TRAIN_SAMPLES,
    "pilot_train_samples_before_sampling": int(sum(original_distribution.values())),
    "train_samples_after_hybrid_sampling": int(len(y_train)),
    "outer_train_records": int(len(outer_train_indices)),
    "outer_validation_records": int(len(outer_val_indices)),
    "selected_feature_count": int(len(selected_features)),
    "selected_features": [str(x) for x in selected_features],
    "smote_targets": {str(class_names[k]): int(v) for k, v in smote_strategy.items()},
    "random_oversampling_targets": {str(class_names[k]): int(v) for k, v in random_strategy.items()},
    "distribution_before_sampling": original_distribution,
    "distribution_after_sampling": final_distribution
}
sampling_info_path = os.path.join(OUTPUT_DIR, "refined_hybrid_sampling_information.json")
with open(sampling_info_path, "w", encoding="utf-8") as f:
    json.dump(sampling_info, f, indent=4)


# 6. Prepare CNN inputs. Keep outer validation unchanged.
X_train = X_train.astype(np.float32)[..., np.newaxis]
X_val = X_val.astype(np.float32)[..., np.newaxis]
y_train = y_train.astype(np.int32)
y_val = y_val.astype(np.int32)

print("CNN training input:", X_train.shape)
print("CNN validation input:", X_val.shape)


# 7. Build the same CNN-BiGRU-Attention architecture.
def build_complete_model(input_features, number_of_classes):
    inputs = layers.Input(shape=(input_features, 1), name="network_traffic_input")

    cnn = build_cnn(input_features=input_features, filters=64, kernel_size=3)
    x = cnn(inputs)

    # Derive the sequence length from the CNN output. With 27 input
    # features and the current pooling layer, this is not necessarily 16.
    cnn_timesteps = int(cnn.output_shape[1])
    cnn_channels = int(cnn.output_shape[2])

    bigru_attention, _ = build_bigru_attention(
        input_timesteps=cnn_timesteps,
        input_features=cnn_channels,
        gru_units=64,
        attention_units=64
    )
    x = bigru_attention(x)
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(
        number_of_classes, activation="softmax", name="classification_output"
    )(x)

    return Model(inputs=inputs, outputs=outputs, name="CNN_BiGRU_Attention_IDS_Refined_Hybrid")


print("\\nBuilding refined model...")
model = build_complete_model(len(selected_features), len(class_names))
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)
model.summary()


# 8. Train and save to NEW paths so pilot results are not overwritten.
checkpoint_path = os.path.join(MODEL_DIR, "cnn_bigru_attention_hybrid_refined.keras")
callbacks = [
    EarlyStopping(monitor="val_loss", patience=2, restore_best_weights=True, verbose=1),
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

history_path = os.path.join(OUTPUT_DIR, "refined_hybrid_training_history.json")
history_data = {k: [float(v) for v in values] for k, values in history.history.items()}
with open(history_path, "w", encoding="utf-8") as f:
    json.dump(history_data, f, indent=4)


# 9. Evaluate on outer validation only. Do NOT load/use X_test here.
print("\\nEvaluating on outer validation set...")
probabilities = model.predict(X_val, batch_size=BATCH_SIZE, verbose=1)
predictions = np.argmax(probabilities, axis=1)

validation_metrics = {
    "validation_accuracy": float(accuracy_score(y_val, predictions)),
    "validation_macro_f1": float(f1_score(y_val, predictions, average="macro", zero_division=0)),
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
metrics_path = os.path.join(OUTPUT_DIR, "refined_hybrid_validation_metrics.json")
with open(metrics_path, "w", encoding="utf-8") as f:
    json.dump(validation_metrics, f, indent=4)

print("\\n==============================================")
print("REFINED HYBRID TRAINING COMPLETED")
print("Selected MVO features:", len(selected_features))
print("Training samples before sampling:", sum(original_distribution.values()))
print("Training samples after hybrid sampling:", len(y_train))
print("Validation accuracy:", validation_metrics["validation_accuracy"])
print("Validation macro F1:", validation_metrics["validation_macro_f1"])
print("Saved model:", checkpoint_path)
print("Saved history:", history_path)
print("Saved sampling information:", sampling_info_path)
print("Saved validation metrics:", metrics_path)
print("Untouched test set was NOT used.")
print("==============================================")
