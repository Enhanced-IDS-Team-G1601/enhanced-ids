import tensorflow as tf
from tensorflow.keras import layers, Model


# ==========================================
# CNN MODEL
# ==========================================

def build_cnn(input_features=32, filters=64, kernel_size=3):

    """
    CNN feature extractor for CICIDS2017.

    Input:
        32 selected network traffic features

    Output:
        CNN-extracted feature representations
        for the BiGRU layer.
    """

    inputs = layers.Input(
        shape=(input_features, 1),
        name="cnn_input"
    )

    # 1D Convolution
    x = layers.Conv1D(
        filters=filters,
        kernel_size=kernel_size,
        padding="same",
        name="conv1d"
    )(inputs)

    # ReLU activation
    x = layers.Activation(
        "relu",
        name="relu"
    )(x)

    # Max Pooling
    x = layers.MaxPooling1D(
        pool_size=2,
        name="max_pooling"
    )(x)

    # Additional convolution
    x = layers.Conv1D(
        filters=filters,
        kernel_size=kernel_size,
        padding="same",
        activation="relu",
        name="conv1d_2"
    )(x)

    # Return feature representations
    model = Model(
        inputs=inputs,
        outputs=x,
        name="CNN_Feature_Extractor"
    )

    return model


# ==========================================
# TEST CNN ARCHITECTURE
# ==========================================

if __name__ == "__main__":

    cnn = build_cnn()

    print("\nCNN Architecture")
    print("================")

    cnn.summary()

    dummy_input = tf.random.normal(
        shape=(1, 32, 1)
    )

    output = cnn(dummy_input)

    print("\nInput shape:", dummy_input.shape)

    print("CNN output shape:", output.shape)

    print("\nCNN test completed successfully.")
