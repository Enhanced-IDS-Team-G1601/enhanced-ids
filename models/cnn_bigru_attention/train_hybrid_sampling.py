import os
import json
import numpy as np
import tensorflow as tf

from imblearn.over_sampling import SMOTE, RandomOverSampler
from sklearn.model_selection import train_test_split

from tensorflow.keras import layers, Model
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

from cnn_model import build_cnn
from bigru_attention import build_bigru_attention


# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_FILE = os.path.join(
    BASE_DIR, "normalized_data", "cicids2017_normalized.npz"
)

MVO_FILE = os.path.join(
    BASE_DIR, "mvo_results", "refined", "selected_features.npy"
)
SPLIT_FILE = os.path.join(
    BASE_DIR, "prepared_data", "cicids2017_train_val_indices.npz"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR, "training_results", "refined_hybrid"
)

MODEL_DIR = os.path.join(
    BASE_DIR, "saved_models", "refined_hybrid"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

RANDOM_STATE = 42

PILOT_TRAIN_SAMPLES = 100000

# SMOTE configuration
TARGET_SAMPLES_PER_CLASS = 5000
MIN_SAMPLES_FOR_SMOTE = 100
K_NEIGHBORS = 5

# Random oversampling configuration
RANDOM_OVERSAMPLING_TARGETS = {
    "Bot": 1000,
    "Web Attack - Brute Force": 1000
}

EPOCHS = 3
BATCH_SIZE = 256
LEARNING_RATE = 0.001

tf.keras.utils.set_random_seed(RANDOM_STATE)


# ==========================================
# 2. LOAD DATA
# ==========================================

print("\nLoading normalized dataset...")

data = np.load(DATA_FILE)

X = data["X_train"]
y = data["y_train"]

feature_names = data["feature_names"]
class_names = data["class_names"]

selected_features = np.load(MVO_FILE)

print("\nRefined MVO feature verification:")
print("Number of selected features:", len(selected_features))
print("Selected features:", selected_features)

if len(selected_features) != 27:
    raise ValueError(
        f"Expected 27 refined MVO features, "
        f"but found {len(selected_features)}"
    )

print("Training dataset:", X.shape)
print("Number of classes:", len(class_names))
print("Selected features:", len(selected_features))


# ==========================================
# 3. SELECT MVO FEATURES
# ==========================================

print("\nSelecting MVO features...")

feature_indices = []

for feature in selected_features:

    matches = np.where(feature_names == feature)[0]

    if len(matches) != 1:
        raise ValueError(f"Invalid selected feature: {feature}")

    feature_indices.append(matches[0])

X = X[:, feature_indices]

print("After MVO selection:", X.shape)


# ==========================================
# 4. LOAD SHARED TRAIN-VALIDATION SPLIT
# ==========================================

print("\nLoading shared train-validation split...")

split_data = np.load(SPLIT_FILE)

train_indices = split_data["train_indices"]
val_indices = split_data["val_indices"]

# Check that there is no overlap
if np.intersect1d(train_indices, val_indices).size > 0:
    raise ValueError("Training and validation indices overlap!")

print("Full training split:", len(train_indices))
print("Full validation split:", len(val_indices))

# ==========================================
# 5. PILOT SAMPLING
# ==========================================

print("\nPreparing pilot training subset...")

rng = np.random.default_rng(RANDOM_STATE)

pilot_indices = []

# Preserve all records for classes having
# 1000 or fewer training samples.

for class_id in np.unique(y[train_indices]):

    class_indices = train_indices[
        y[train_indices] == class_id
    ]

    if len(class_indices) <= 1000:
        pilot_indices.extend(class_indices.tolist())


pilot_indices = np.array(pilot_indices, dtype=int)

remaining = PILOT_TRAIN_SAMPLES - len(pilot_indices)

if len(pilot_indices) > 0:

    preserved_classes = np.unique(y[pilot_indices])

    common_indices = train_indices[
        ~np.isin(y[train_indices], preserved_classes)
    ]

else:

    common_indices = train_indices


if remaining > 0:

    if remaining > len(common_indices):
        raise ValueError(
            "Not enough common-class records "
            "to complete pilot sampling."
        )

    extra_indices = rng.choice(
        common_indices,
        size=remaining,
        replace=False
    )

    pilot_indices = np.concatenate(
        [pilot_indices, extra_indices]
    )

elif remaining < 0:

    raise ValueError(
        "Preserved rare-class records exceed "
        "the configured pilot sample size."
    )


rng.shuffle(pilot_indices)

X_train = X[pilot_indices]
y_train = y[pilot_indices]

print("\nOriginal pilot training samples:", len(X_train))


# ==========================================
# 6. ORIGINAL CLASS DISTRIBUTION
# ==========================================

print("\nOriginal pilot class distribution:")

for class_id, count in zip(
    *np.unique(y_train, return_counts=True)
):

    print(class_names[class_id], count)


# ==========================================
# 7. APPLY SMOTE
# ==========================================

print("\nApplying SMOTE...")

classes, counts = np.unique(
    y_train,
    return_counts=True
)

smote_strategy = {}

for class_id, count in zip(classes, counts):

    if (
        count >= MIN_SAMPLES_FOR_SMOTE
        and count < TARGET_SAMPLES_PER_CLASS
    ):

        smote_strategy[int(class_id)] = (
            TARGET_SAMPLES_PER_CLASS
        )


print("\nSMOTE sampling targets:")

for class_id, target in smote_strategy.items():

    print(class_names[class_id], "->", target)


if smote_strategy:

    smote = SMOTE(
        sampling_strategy=smote_strategy,
        random_state=RANDOM_STATE,
        k_neighbors=K_NEIGHBORS
    )

    X_train, y_train = smote.fit_resample(
        X_train,
        y_train
    )

else:

    print("No eligible classes for SMOTE.")


print("\nSMOTE completed.")


# ==========================================
# 8. APPLY RANDOM OVERSAMPLING
# ==========================================

print("\nApplying Random Oversampling...")

class_name_to_id = {
    str(name): index
    for index, name in enumerate(class_names)
}

random_strategy = {}

current_classes, current_counts = np.unique(
    y_train,
    return_counts=True
)

current_distribution = dict(
    zip(current_classes, current_counts)
)

for class_name, target_count in RANDOM_OVERSAMPLING_TARGETS.items():

    if class_name not in class_name_to_id:
        raise ValueError(
            f"Unknown class name: {class_name}"
        )

    class_id = class_name_to_id[class_name]

    current_count = current_distribution.get(class_id, 0)

    if current_count == 0:
        raise ValueError(
            f"No training samples found for {class_name}"
        )

    if current_count < target_count:

        random_strategy[class_id] = target_count


print("\nRandom oversampling targets:")

for class_id, target in random_strategy.items():

    print(class_names[class_id], "->", target)


if random_strategy:

    random_over = RandomOverSampler(
        sampling_strategy=random_strategy,
        random_state=RANDOM_STATE
    )

    X_train, y_train = random_over.fit_resample(
        X_train,
        y_train
    )

else:

    print("No classes require random oversampling.")


print("\nHybrid sampling completed.")


# ==========================================
# 9. PREPARE VALIDATION DATA
# ==========================================

# Validation data remains completely unchanged.

X_val = X[val_indices]
y_val = y[val_indices]

print("\nHybrid training samples:", len(X_train))
print("Validation samples:", len(X_val))


# ==========================================
# 10. FINAL CLASS DISTRIBUTION
# ==========================================

print("\nFinal hybrid training distribution:")

for class_id, count in zip(
    *np.unique(y_train, return_counts=True)
):

    print(class_names[class_id], count)


# ==========================================
# 11. RESHAPE FOR CNN
# ==========================================

X_train = X_train[..., np.newaxis]
X_val = X_val[..., np.newaxis]

print("\nCNN training input:", X_train.shape)
print("CNN validation input:", X_val.shape)


# ==========================================
# 12. BUILD CNN-BiGRU-ATTENTION MODEL
# ==========================================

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

    x = cnn(inputs)
# Get dimensions dynamically from CNN output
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

    x = layers.Dense(
        64,
        activation="relu"
    )(x)

    x = layers.Dropout(0.3)(x)

    outputs = layers.Dense(
        number_of_classes,
        activation="softmax",
        name="classification_output"
    )(x)

    return Model(
        inputs=inputs,
        outputs=outputs,
        name="CNN_BiGRU_Attention_IDS"
    )


print("\nBuilding complete model...")

model = build_complete_model(
    input_features=len(selected_features),
    number_of_classes=len(class_names)
)


# ==========================================
# 13. COMPILE MODEL
# ==========================================

model.compile(

    optimizer=tf.keras.optimizers.Adam(
        learning_rate=LEARNING_RATE
    ),

    loss="sparse_categorical_crossentropy",

    metrics=["accuracy"]
)

model.summary()


# ==========================================
# 14. CALLBACKS
# ==========================================

checkpoint_path = os.path.join(
    MODEL_DIR,
    "cnn_bigru_attention_hybrid.keras"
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


# ==========================================
# 15. TRAIN MODEL
# ==========================================

print("\nStarting CNN-BiGRU-Attention HYBRID training...")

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


# ==========================================
# 16. SAVE TRAINING HISTORY
# ==========================================

history_path = os.path.join(
    OUTPUT_DIR,
    "hybrid_training_history.json"
)

history_data = {
    key: [float(value) for value in values]
    for key, values in history.history.items()
}

with open(history_path, "w") as file:

    json.dump(
        history_data,
        file,
        indent=4
    )


# ==========================================
# 17. SAVE HYBRID DISTRIBUTION
# ==========================================

distribution_path = os.path.join(
    OUTPUT_DIR,
    "hybrid_class_distribution.json"
)

distribution = {

    str(class_names[class_id]): int(count)

    for class_id, count in zip(
        *np.unique(y_train, return_counts=True)
    )

}

with open(distribution_path, "w") as file:

    json.dump(
        distribution,
        file,
        indent=4
    )


# ==========================================
# 18. FINAL SUMMARY
# ==========================================

print("\n==========================================")
print("HYBRID SAMPLING TRAINING COMPLETED")
print("==========================================")

print("Training accuracy:", history.history["accuracy"][-1])
print("Validation accuracy:", history.history["val_accuracy"][-1])
print("Training loss:", history.history["loss"][-1])
print("Validation loss:", history.history["val_loss"][-1])

print("\nSaved model:", checkpoint_path)
print("Saved history:", history_path)
print("Saved distribution:", distribution_path)

print("\n==========================================")