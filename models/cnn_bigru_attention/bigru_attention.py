import tensorflow as tf
from tensorflow.keras import layers, Model


# ==========================================
# 1. ATTENTION MECHANISM
# ==========================================

class AttentionLayer(layers.Layer):

    def __init__(self, attention_units=64, **kwargs):
        super().__init__(**kwargs)

        self.W1 = layers.Dense(
            attention_units,
            use_bias=False
        )

        self.W2 = layers.Dense(
            attention_units,
            use_bias=False
        )

        self.W3 = layers.Dense(
            1,
            use_bias=True
        )

    def call(self, inputs):

        # inputs shape:
        # (batch, timesteps, hidden_features)

        # Hidden state h_t
        h_i = tf.expand_dims(inputs, axis=2)

        # Hidden state h_t'
        h_j = tf.expand_dims(inputs, axis=1)

        # Pairwise additive attention
        energy = tf.nn.tanh(
            self.W1(h_i) + self.W2(h_j)
        )

        # Attention scores
        scores = tf.nn.sigmoid(
            self.W3(energy)
        )

        # Normalize attention scores
        attention_weights = tf.nn.softmax(
            scores,
            axis=2
        )

        # Weighted context representation
        context = tf.reduce_sum(
            attention_weights * h_j,
            axis=2
        )

        return context, attention_weights


# ==========================================
# 2. BiGRU MODEL
# ==========================================

def build_bigru_attention(
    input_timesteps=16,
    input_features=64,
    gru_units=64,
    attention_units=64
):

    inputs = layers.Input(
        shape=(input_timesteps, input_features),
        name="bigru_input"
    )

    # Bidirectional GRU
    x = layers.Bidirectional(
        layers.GRU(
            gru_units,
            return_sequences=True
        ),
        name="bidirectional_gru"
    )(inputs)

    # Attention mechanism
    context, attention_weights = AttentionLayer(
        attention_units=attention_units,
        name="attention_layer"
    )(x)

    model = Model(
        inputs=inputs,
        outputs=context,
        name="BiGRU_Attention"
    )

    attention_model = Model(
        inputs=inputs,
        outputs=attention_weights,
        name="Attention_Weights"
    )

    return model, attention_model


# ==========================================
# 3. TEST ARCHITECTURE
# ==========================================

if __name__ == "__main__":

    model, attention_model = build_bigru_attention()

    print("\nBiGRU + Attention Architecture")
    print("================================")

    model.summary()

    # Simulated CNN output
    dummy_input = tf.random.normal(
        shape=(1, 16, 64)
    )

    output = model(dummy_input)

    weights = attention_model(dummy_input)

    print("\nInput shape:", dummy_input.shape)

    print("BiGRU + Attention output:", output.shape)

    print("Attention weights shape:", weights.shape)

    print("\nAttention weight sum for first timestep:",
          tf.reduce_sum(weights[0, 0]).numpy())

    print("\nBiGRU + Attention test completed successfully.")
