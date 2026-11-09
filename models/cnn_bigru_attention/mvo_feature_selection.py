import os
import json
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import f1_score


# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_FILE = os.path.join(
    BASE_DIR,
    "normalized_data",
    "cicids2017_normalized.npz"
)

SPLIT_FILE = os.path.join(
    BASE_DIR,
    "prepared_data",
    "cicids2017_train_val_indices.npz"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "mvo_results",
    "refined"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

RANDOM_STATE = 42

# MVO parameters
POPULATION_SIZE = 10
MAX_ITERATIONS = 15

WEP_MIN = 0.2
WEP_MAX = 1.0

P = 6

ALPHA = 0.9

# Computational evaluation sample
SAMPLE_SIZE = 30000

# Preserve all classes having this many or fewer
PRESERVE_CLASS_LIMIT = 2000


# ==========================================
# 2. LOAD DATA AND SHARED SPLIT
# ==========================================

print("\nLoading normalized dataset...")

data = np.load(DATA_FILE)

X = data["X_train"]
y = data["y_train"]

feature_names = data["feature_names"]

class_names = data["class_names"]

split_data = np.load(SPLIT_FILE)

outer_train_indices = split_data["train_indices"]

outer_val_indices = split_data["val_indices"]

print("Original training shape:", X.shape)

print("Outer training records:", len(outer_train_indices))

print("Outer validation records:", len(outer_val_indices))

print("Total features:", X.shape[1])

print("Number of classes:", len(class_names))


# ==========================================
# 3. CREATE MVO EVALUATION SAMPLE
# ==========================================

print("\nCreating MVO evaluation sample...")

rng = np.random.default_rng(RANDOM_STATE)

X_outer_train = X[outer_train_indices]

y_outer_train = y[outer_train_indices]

classes, counts = np.unique(
    y_outer_train,
    return_counts=True
)

sampled_indices = []

preserved_classes = []

common_classes = []

# Preserve all records from sufficiently small classes.

for class_id, count in zip(classes, counts):

    class_indices = np.where(
        y_outer_train == class_id
    )[0]

    if count <= PRESERVE_CLASS_LIMIT:

        sampled_indices.extend(
            class_indices.tolist()
        )

        preserved_classes.append(class_id)

    else:

        common_classes.append(class_id)


sampled_indices = np.array(
    sampled_indices,
    dtype=int
)

remaining = SAMPLE_SIZE - len(sampled_indices)

if remaining <= 0:

    raise ValueError(
        "Preserved samples exceed the configured "
        "MVO sample size. Increase SAMPLE_SIZE."
    )


# Sample remaining records from common classes.

common_indices = np.where(
    np.isin(y_outer_train, common_classes)
)[0]

if remaining > len(common_indices):

    raise ValueError(
        "Not enough common-class records "
        "to complete MVO sample."
    )


extra_indices = rng.choice(
    common_indices,
    size=remaining,
    replace=False
)

sampled_indices = np.concatenate(
    [sampled_indices, extra_indices]
)

rng.shuffle(sampled_indices)

X_sample = X_outer_train[sampled_indices]

y_sample = y_outer_train[sampled_indices]

print("MVO sample shape:", X_sample.shape)

print("Preserved classes:", len(preserved_classes))


# ==========================================
# 4. INNER TRAINING-VALIDATION SPLIT
# ==========================================

print("\nCreating inner MVO evaluation split...")

X_eval_train, X_eval_val, y_eval_train, y_eval_val = (
    train_test_split(
        X_sample,
        y_sample,
        test_size=0.25,
        random_state=RANDOM_STATE,
        stratify=y_sample
    )
)

print("Inner training samples:", len(X_eval_train))

print("Inner validation samples:", len(X_eval_val))


# ==========================================
# 5. FITNESS FUNCTION
# ==========================================

fitness_cache = {}


def fitness_function(binary_solution):

    selected_indices = np.where(
        binary_solution == 1
    )[0]

    if len(selected_indices) == 0:

        return 1.0

    cache_key = tuple(selected_indices.tolist())

    if cache_key in fitness_cache:

        return fitness_cache[cache_key]

    X_train_selected = X_eval_train[:, selected_indices]

    X_val_selected = X_eval_val[:, selected_indices]

    # Lightweight classifier used only
    # for MVO feature-subset evaluation.

    classifier = DecisionTreeClassifier(
        max_depth=10,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=RANDOM_STATE
    )

    classifier.fit(
        X_train_selected,
        y_eval_train
    )

    predictions = classifier.predict(
        X_val_selected
    )

    macro_f1 = f1_score(
        y_eval_val,
        predictions,
        labels=np.arange(len(class_names)),
        average="macro",
        zero_division=0
    )

    selected_ratio = (
        len(selected_indices) / len(feature_names)
    )

    fitness = (
        ALPHA * (1.0 - macro_f1)
        + (1.0 - ALPHA) * selected_ratio
    )

    fitness_cache[cache_key] = float(fitness)

    return float(fitness)


# ==========================================
# 6. BINARY CONVERSION
# ==========================================

def binary_conversion(world, rng):

    probabilities = 1.0 / (
        1.0 + np.exp(
            -np.clip(world, -50, 50)
        )
    )

    binary = (
        rng.random(len(world)) < probabilities
    ).astype(int)

    if np.sum(binary) == 0:

        binary[np.argmax(probabilities)] = 1

    return binary


# ==========================================
# 7. NORMALIZED INFLATION RATE
# ==========================================

def normalized_inflation(fitness_values):

    # Lower fitness is better.

    scores = 1.0 / (
        fitness_values + 1e-10
    )

    if np.allclose(scores.max(), scores.min()):

        return np.ones(len(scores)) / len(scores)

    scores = (
        scores - scores.min()
    ) / (
        scores.max() - scores.min()
    )

    if scores.sum() == 0:

        return np.ones(len(scores)) / len(scores)

    return scores / scores.sum()


# ==========================================
# 8. MVO OPTIMIZATION
# ==========================================

def run_mvo():

    print("\nStarting refined MVO optimization...")

    rng = np.random.default_rng(RANDOM_STATE)

    number_of_features = X.shape[1]

    # Initialize universes.

    worlds = rng.uniform(
        -1,
        1,
        size=(
            POPULATION_SIZE,
            number_of_features
        )
    )

    binary_worlds = np.array([
        binary_conversion(world, rng)
        for world in worlds
    ])

    fitness_values = np.array([
        fitness_function(solution)
        for solution in binary_worlds
    ])

    best_index = np.argmin(fitness_values)

    best_world = worlds[best_index].copy()

    best_binary = binary_worlds[best_index].copy()

    best_fitness = fitness_values[best_index]

    history = []

    print("\nInitial best fitness:", best_fitness)

    # ======================================
    # MVO ITERATIONS
    # ======================================

    for iteration in range(1, MAX_ITERATIONS + 1):

        print(
            f"\nIteration {iteration}/{MAX_ITERATIONS}"
        )

        inflation_rates = normalized_inflation(
            fitness_values
        )

        sorted_indices = np.argsort(
            fitness_values
        )

        worlds = worlds[sorted_indices]

        binary_worlds = binary_worlds[sorted_indices]

        fitness_values = fitness_values[sorted_indices]

        inflation_rates = inflation_rates[sorted_indices]

        current_best_world = worlds[0].copy()

        current_best_fitness = fitness_values[0]

        if current_best_fitness < best_fitness:

            best_fitness = current_best_fitness

            best_world = current_best_world.copy()

            best_binary = binary_worlds[0].copy()

        # WEP increases with iterations.

        wep = (
            WEP_MIN
            + iteration * (
                (WEP_MAX - WEP_MIN) / MAX_ITERATIONS
            )
        )

        # TDR controls exploitation.

        tdr = 1.0 - (
            iteration ** (1.0 / P)
            / MAX_ITERATIONS ** (1.0 / P)
        )

        new_worlds = worlds.copy()

        new_binary_worlds = binary_worlds.copy()

        for i in range(POPULATION_SIZE):

            for j in range(number_of_features):

                # White-hole / black-hole exchange.

                if rng.random() < inflation_rates[i]:

                    roulette_index = rng.choice(
                        POPULATION_SIZE,
                        p=inflation_rates
                    )

                    new_worlds[i, j] = worlds[
                        roulette_index, j
                    ]

                # Wormhole exploitation.

                if rng.random() < wep:

                    distance = rng.random() * tdr

                    if rng.random() < 0.5:

                        new_worlds[i, j] = (
                            best_world[j] + distance
                        )

                    else:

                        new_worlds[i, j] = (
                            best_world[j] - distance
                        )

        # Binary conversion.

        for i in range(POPULATION_SIZE):

            new_binary_worlds[i] = binary_conversion(
                new_worlds[i],
                rng
            )

        # Evaluate new solutions.

        new_fitness = np.array([
            fitness_function(solution)
            for solution in new_binary_worlds
        ])

        # Greedy population update.

        for i in range(POPULATION_SIZE):

            if new_fitness[i] < fitness_values[i]:

                worlds[i] = new_worlds[i].copy()

                binary_worlds[i] = (
                    new_binary_worlds[i].copy()
                )

                fitness_values[i] = new_fitness[i]

        # Update global best.

        current_index = np.argmin(fitness_values)

        if fitness_values[current_index] < best_fitness:

            best_fitness = fitness_values[current_index]

            best_world = worlds[current_index].copy()

            best_binary = binary_worlds[current_index].copy()

        selected_count = int(
            np.sum(best_binary)
        )

        history.append({

            "iteration": iteration,

            "best_fitness": float(best_fitness),

            "selected_features": selected_count

        })

        print("Best fitness:", best_fitness)

        print("Selected features:", selected_count)

    return best_binary, best_fitness, history


# ==========================================
# 9. SAVE RESULTS
# ==========================================

if __name__ == "__main__":

    selected_mask, best_fitness, history = run_mvo()

    selected_features = feature_names[
        selected_mask == 1
    ]

    print("\n==========================================")

    print("REFINED MVO COMPLETED")

    print("==========================================")

    print("Original features:", len(feature_names))

    print("Selected features:", len(selected_features))

    print("Best fitness:", best_fitness)

    print("\nSelected feature names:")

    for feature in selected_features:

        print("-", feature)

    # Save selected feature names.

    np.save(
        os.path.join(
            OUTPUT_DIR,
            "selected_features.npy"
        ),
        selected_features
    )

    # Save selection mask.

    np.save(
        os.path.join(
            OUTPUT_DIR,
            "selected_mask.npy"
        ),
        selected_mask
    )

    # Save optimization history.

    results = {

        "original_features": int(len(feature_names)),

        "selected_features": int(len(selected_features)),

        "best_fitness": float(best_fitness),

        "alpha": ALPHA,

        "population_size": POPULATION_SIZE,

        "max_iterations": MAX_ITERATIONS,

        "sample_size": SAMPLE_SIZE,

        "fitness_metric": "macro_f1",

        "evaluation_classifier": "DecisionTreeClassifier",

        "history": history

    }

    with open(
        os.path.join(
            OUTPUT_DIR,
            "mvo_results.json"
        ),
        "w"
    ) as file:

        json.dump(
            results,
            file,
            indent=4
        )

    print("\nResults saved in:")

    print(OUTPUT_DIR)