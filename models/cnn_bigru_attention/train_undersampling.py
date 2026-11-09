import os
import json
import numpy as np
import tensorflow as tf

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

# Undersampling configuration
MAX_SAMPLES_PER_CLASS = 20000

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
# 5. RANDOM UNDERSAMPLING
# ==========================================

print("\nApplying random undersampling...")

rng = np.random.default_rng(RANDOM_STATE)

undersampled_indices = []

for class_id in np.unique(y[train_indices]):

    class_indices = train_indices[
        y[train_indices] == class_id
    ]

    original_count = len(class_indices)

    # Keep all samples if below the limit.
    if original_count <= MAX_SAMPLES_PER_CLASS:

        selected_indices = class_indices

    else:

        # Randomly select samples from majority classes.
        selected_indices = rng.choice(
            class_indices,
            size=MAX_SAMPLES_PER_CLASS,
            replace=False
        )

    undersampled_indices.extend(
        selected_indices.tolist()
    )

    print(
        f"{class_names[class_id]}: "
        f"{original_count} -> {len(selected_indices)}"
    )


# Convert to NumPy array.

undersampled_indices = np.array(
    undersampled_indices,
    dtype=int
)

# Shuffle selected training records.

rng.shuffle(undersampled_indices)


# Prepare undersampled training data.

X_train = X[undersampled_indices]
y_train = y[undersampled_indices]


# ==========================================
# 6. PREPARE VALIDATION DATA
# ==========================================

# Keep the complete validation set unchanged.

X_val = X[val_indices]
y_val = y[val_indices]

print("\nUndersampled training samples:", len(X_train))
print("Validation samples:", len(X_val))


# ==========================================
# 7. DISPLAY CLASS DISTRIBUTION
# ==========================================

print("\nUndersampled training class distribution:")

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
    "cnn_bigru_attention_undersampling.keras"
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

print("\nStarting CNN-BiGRU-Attention undersampling training...")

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
# 13. SAVE TRAINING HISTORY
# ==========================================

history_path = os.path.join(
    OUTPUT_DIR,
    "undersampling_training_history.json"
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
# 14. SAVE UNDERSAMPLING DISTRIBUTION
# ==========================================

distribution_path = os.path.join(
    OUTPUT_DIR,
    "undersampling_class_distribution.json"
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
# 15. FINAL SUMMARY
# ==========================================

print("\n==========================================")
print("UNDERSAMPLING TRAINING COMPLETED")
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
