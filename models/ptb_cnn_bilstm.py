import tensorflow as tf
from tensorflow.keras import layers, Model


# ============================================================
# PTB CNN-BiLSTM
# ============================================================

def build_ptb_cnn_bilstm(
    input_shape=(5000, 12),
    num_classes=4
):

    inputs = layers.Input(
        shape=input_shape,
        name="ecg_input"
    )

    # --------------------------------------------------------
    # CNN BLOCK 1
    # --------------------------------------------------------

    x = layers.Conv1D(
        filters=64,
        kernel_size=7,
        padding="same",
        activation="relu"
    )(inputs)

    x = layers.BatchNormalization()(x)

    x = layers.MaxPooling1D(
        pool_size=2
    )(x)

    x = layers.Dropout(0.2)(x)

    # --------------------------------------------------------
    # CNN BLOCK 2
    # --------------------------------------------------------

    x = layers.Conv1D(
        filters=128,
        kernel_size=5,
        padding="same",
        activation="relu"
    )(x)

    x = layers.BatchNormalization()(x)

    x = layers.MaxPooling1D(
        pool_size=2
    )(x)

    x = layers.Dropout(0.25)(x)

    # --------------------------------------------------------
    # CNN BLOCK 3
    # --------------------------------------------------------

    x = layers.Conv1D(
        filters=256,
        kernel_size=3,
        padding="same",
        activation="relu"
    )(x)

    x = layers.BatchNormalization()(x)

    x = layers.MaxPooling1D(
        pool_size=2
    )(x)

    x = layers.Dropout(0.3)(x)

    # --------------------------------------------------------
    # BIDIRECTIONAL LSTM
    # --------------------------------------------------------

    x = layers.Bidirectional(
        layers.LSTM(
            128,
            return_sequences=True
        )
    )(x)

    x = layers.Dropout(0.3)(x)

    # --------------------------------------------------------
    # SECOND BiLSTM
    # --------------------------------------------------------

    x = layers.Bidirectional(
        layers.LSTM(
            64,
            return_sequences=False
        )
    )(x)

    x = layers.Dropout(0.4)(x)

    # --------------------------------------------------------
    # DENSE
    # --------------------------------------------------------

    x = layers.Dense(
        128,
        activation="relu"
    )(x)

    x = layers.BatchNormalization()(x)

    x = layers.Dropout(0.4)(x)

    # --------------------------------------------------------
    # OUTPUT
    # --------------------------------------------------------

    outputs = layers.Dense(
        num_classes,
        activation="softmax",
        name="prediction"
    )(x)

    model = Model(
        inputs=inputs,
        outputs=outputs,
        name="PTB_CNN_BiLSTM"
    )

    return model