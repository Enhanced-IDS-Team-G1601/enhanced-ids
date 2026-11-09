import os
import json
import numpy as np
import tensorflow as tf

from sklearn.utils.class_weight import compute_class_weight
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

# Pilot training configuration
PILOT_TRAIN_SAMPLES = 100000

EPOCHS = 3
BATCH_SIZE = 256
LEARNING_RATE = 0.001

# Smoothed class-weight configuration
MAX_CLASS_WEIGHT = 20.0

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
# 5. PILOT SAMPLING WITH RARE CLASS PRESERVATION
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

# Calculate remaining samples.

remaining = PILOT_TRAIN_SAMPLES - len(pilot_indices)

# Identify records belonging to larger classes.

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


# Sample remaining records from larger classes.

if remaining > 0:

    if remaining > len(common_indices):

        raise ValueError(
            "Not enough common-class records "
            "to complete the pilot sample."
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


# Shuffle pilot indices.

rng.shuffle(pilot_indices)


# Prepare training data.

X_train = X[pilot_indices]
y_train = y[pilot_indices]


# ==========================================
# 6. SMOOTHED CLASS WEIGHT CALCULATION
# ==========================================

print("\nCalculating balanced class weights...")

classes = np.unique(y_train)

balanced_weights = compute_class_weight(
    class_weight="balanced",
    classes=classes,
    y=y_train
)


# Apply square-root smoothing.

smoothed_weights = np.sqrt(
    balanced_weights
)


# Cap extreme weights.

smoothed_weights = np.clip(
    smoothed_weights,
    1.0,
    MAX_CLASS_WEIGHT
)


# Convert weights into dictionary.

class_weights = {

    int(class_id): float(weight)

    for class_id, weight in zip(
        classes,
        smoothed_weights
    )

}


print("\n==========================================")
print("SMOOTHED CLASS WEIGHTS")
print("==========================================")

for class_id, weight in class_weights.items():

    print(
        class_names[class_id],
        round(weight, 4)
    )


# Check whether any classes are missing.

if len(class_weights) != len(class_names):

    print(
        "\nWARNING: Some classes are missing "
        "from training data."
    )

    missing_classes = (
        set(range(len(class_names)))
        - set(class_weights.keys())
    )

    for class_id in missing_classes:

        print(
            "Missing class:",
            class_names[class_id]
        )


# Retain the complete validation set.

X_val = X[val_indices]
y_val = y[val_indices]


# ==========================================
# 7. DISPLAY CLASS DISTRIBUTION
# ==========================================

print("\nPilot training samples:", len(X_train))

print("Validation samples:", len(X_val))


print("\nTraining class distribution:")

for class_id, count in zip(
    *np.unique(y_train, return_counts=True)
):

    print(
        class_names[class_id],
        count
    )


print("\nValidation class distribution:")

for class_id, count in zip(
    *np.unique(y_val, return_counts=True)
):

    print(
        class_names[class_id],
        count
    )


# ==========================================
# 8. RESHAPE FOR CNN
# ==========================================

X_train = X_train[..., np.newaxis]

X_val = X_val[..., np.newaxis]

print("\nCNN training input:", X_train.shape)

print("CNN validation input:", X_val.shape)


# ==========================================
# 9. BUILD COMPLETE CNN-BiGRU-ATTENTION MODEL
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
# 10. COMPILE MODEL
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
# 11. CALLBACKS
# ==========================================

checkpoint_path = os.path.join(
    MODEL_DIR,
    "cnn_bigru_attention_smoothed.keras"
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
# 12. TRAIN MODEL
# ==========================================

print("\nStarting smoothed class-weighted training...")

history = model.fit(

    X_train,
    y_train,

    validation_data=(X_val, y_val),

    epochs=EPOCHS,

    batch_size=BATCH_SIZE,

    callbacks=callbacks,

    class_weight=class_weights,

    shuffle=True,

    verbose=1
)


# ==========================================
# 13. SAVE TRAINING HISTORY
# ==========================================

history_path = os.path.join(
    OUTPUT_DIR,
    "smoothed_training_history.json"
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
# 14. SAVE CLASS WEIGHTS
# ==========================================

weights_path = os.path.join(
    OUTPUT_DIR,
    "smoothed_class_weights.json"
)

weights_data = {

    class_names[class_id]: weight

    for class_id, weight in class_weights.items()

}

with open(weights_path, "w") as file:

    json.dump(
        weights_data,
        file,
        indent=4
    )


# ==========================================
# 15. FINAL SUMMARY
# ==========================================

print("\n==========================================")
print("SMOOTHED CLASS-WEIGHTED TRAINING COMPLETED")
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

print("Saved class weights:", weights_path)

print("\n==========================================")