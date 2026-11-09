import os
import json
import numpy as np
import tensorflow as tf

from imblearn.over_sampling import SMOTE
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
    BASE_DIR,
    "normalized_data",
    "cicids2017_normalized.npz"
)

MVO_FILE = os.path.join(
    BASE_DIR,
    "mvo_results",
    "selected_features.npy"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "training_results"
)

MODEL_DIR = os.path.join(
    BASE_DIR,
    "saved_models"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

RANDOM_STATE = 42

# Pilot configuration
PILOT_TRAIN_SAMPLES = 100000

# SMOTE configuration
TARGET_SAMPLES_PER_CLASS = 5000
MIN_SAMPLES_FOR_SMOTE = 100
K_NEIGHBORS = 5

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

        raise ValueError(
            f"Invalid selected feature: {feature}"
        )

    feature_indices.append(matches[0])

X = X[:, feature_indices]

print("After MVO selection:", X.shape)


# ==========================================
# 4. STRATIFIED TRAIN-VALIDATION SPLIT
# ==========================================

print("\nCreating training and validation sets...")

all_indices = np.arange(len(y))

train_indices, val_indices = train_test_split(
    all_indices,
    test_size=0.10,
    random_state=RANDOM_STATE,
    stratify=y
)

print("Full training split:", len(train_indices))
print("Full validation split:", len(val_indices))


# ==========================================
# 5. PILOT SAMPLING
# ==========================================

print("\nPreparing pilot training subset...")

rng = np.random.default_rng(RANDOM_STATE)

pilot_indices = []

# Preserve all records for classes
# having 1000 or fewer training samples.

for class_id in np.unique(y[train_indices]):

    class_indices = train_indices[
        y[train_indices] == class_id
    ]

    if len(class_indices) <= 1000:

        pilot_indices.extend(
            class_indices.tolist()
        )


pilot_indices = np.array(
    pilot_indices,
    dtype=int
)

remaining = PILOT_TRAIN_SAMPLES - len(pilot_indices)


# Identify larger classes.

if len(pilot_indices) > 0:

    preserved_classes = np.unique(
        y[pilot_indices]
    )

    common_indices = train_indices[
        ~np.isin(
            y[train_indices],
            preserved_classes
        )
    ]

else:

    common_indices = train_indices


# Sample remaining records.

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


# Prepare pilot training data.

X_train = X[pilot_indices]
y_train = y[pilot_indices]


print("\nOriginal pilot training samples:", len(X_train))


# ==========================================
# 6. DISPLAY ORIGINAL DISTRIBUTION
# ==========================================

print("\nOriginal pilot class distribution:")

for class_id, count in zip(
    *np.unique(y_train, return_counts=True)
):

    print(
        class_names[class_id],
        count
    )


# ==========================================
# 7. APPLY SMOTE
# ==========================================

print("\nApplying SMOTE...")

classes, counts = np.unique(
    y_train,
    return_counts=True
)

sampling_strategy = {}

for class_id, count in zip(classes, counts):

    # Only oversample eligible minority classes.
    # Extremely rare classes are retained unchanged.

    if (
        count >= MIN_SAMPLES_FOR_SMOTE
        and count < TARGET_SAMPLES_PER_CLASS
    ):

        sampling_strategy[int(class_id)] = (
            TARGET_SAMPLES_PER_CLASS
        )


print("\nSMOTE sampling targets:")

for class_id, target_count in sampling_strategy.items():

    print(
        class_names[class_id],
        "->",
        target_count
    )


if sampling_strategy:

    smote = SMOTE(
        sampling_strategy=sampling_strategy,
        random_state=RANDOM_STATE,
        k_neighbors=K_NEIGHBORS
    )

    X_train, y_train = smote.fit_resample(
        X_train,
        y_train
    )

else:

    print("\nNo eligible classes for SMOTE.")


print("\nSMOTE completed.")


# ==========================================
# 8. PREPARE VALIDATION DATA
# ==========================================

# Keep the complete validation dataset unchanged.

X_val = X[val_indices]
y_val = y[val_indices]

print("\nSMOTE training samples:", len(X_train))
print("Validation samples:", len(X_val))


# ==========================================
# 9. DISPLAY FINAL DISTRIBUTION
# ==========================================

print("\nFinal SMOTE training distribution:")

for class_id, count in zip(
    *np.unique(y_train, return_counts=True)
):

    print(
        class_names[class_id],
        count
    )


# ==========================================
# 10. RESHAPE FOR CNN
# ==========================================

X_train = X_train[..., np.newaxis]

X_val = X_val[..., np.newaxis]

print("\nCNN training input:", X_train.shape)

print("CNN validation input:", X_val.shape)


# ==========================================
# 11. BUILD CNN-BiGRU-ATTENTION MODEL
# ==========================================

def build_complete_model(
    input_features,
    number_of_classes
):

    inputs = layers.Input(
        shape=(input_features, 1),
        name="network_traffic_input"
    )

    # CNN feature extraction

    cnn = build_cnn(
        input_features=input_features,
        filters=64,
        kernel_size=3
    )

    x = cnn(inputs)

    # BiGRU and Attention

    bigru_attention, _ = build_bigru_attention(
        input_timesteps=16,
        input_features=64,
        gru_units=64,
        attention_units=64
    )

    x = bigru_attention(x)

    # Classification layers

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
# 12. COMPILE MODEL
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
# 13. CALLBACKS
# ==========================================

checkpoint_path = os.path.join(
    MODEL_DIR,
    "cnn_bigru_attention_smote.keras"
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
# 14. TRAIN MODEL
# ==========================================

print("\nStarting CNN-BiGRU-Attention SMOTE training...")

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
# 15. SAVE TRAINING HISTORY
# ==========================================

history_path = os.path.join(
    OUTPUT_DIR,
    "smote_training_history.json"
)

history_data = {

    key: [
        float(value)
        for value in values
    ]

    for key, values in history.history.items()

}

with open(history_path, "w") as file:

    json.dump(
        history_data,
        file,
        indent=4
    )


# ==========================================
# 16. SAVE SMOTE DISTRIBUTION
# ==========================================

distribution_path = os.path.join(
    OUTPUT_DIR,
    "smote_class_distribution.json"
)

distribution = {

    class_names[class_id]: int(count)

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
# 17. FINAL SUMMARY
# ==========================================

print("\n==========================================")
print("SMOTE TRAINING COMPLETED")
print("==========================================")

print(
    "Training accuracy:",
    history.history["accuracy"][-1]
)

print(
    "Validation accuracy:",
    history.history["val_accuracy"][-1]
)

print(
    "Training loss:",
    history.history["loss"][-1]
)

print(
    "Validation loss:",
    history.history["val_loss"][-1]
)

print("\nSaved model:", checkpoint_path)

print("Saved history:", history_path)

print("Saved class distribution:", distribution_path)

print("\n==========================================")