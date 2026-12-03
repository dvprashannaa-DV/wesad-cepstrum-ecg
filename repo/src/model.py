"""CNN with one residual block (architecture from the paper / notebook)."""
from tensorflow.keras import layers, models, Input


def res_block(x, filters, kernel_size=7, stride=1):
    shortcut = x
    x = layers.Conv1D(filters, kernel_size, strides=stride, padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.Conv1D(filters, kernel_size, strides=1, padding="same")(x)
    x = layers.BatchNormalization()(x)
    if shortcut.shape[-1] != filters:
        shortcut = layers.Conv1D(filters, 1, strides=stride, padding="same")(shortcut)
    x = layers.add([x, shortcut])
    return layers.ReLU()(x)


def build_model(input_len, n_classes=5):
    inp = Input(shape=(input_len, 1))
    x = layers.Conv1D(64, 3, activation="relu", padding="same")(inp)
    x = layers.MaxPooling1D(2)(x)
    x = res_block(x, 64)
    x = layers.Conv1D(128, 3, activation="relu", padding="same")(x)
    x = layers.MaxPooling1D(2)(x)
    x = layers.Flatten()(x)
    x = layers.Dense(128, activation="relu")(x)
    out = layers.Dense(n_classes, activation="softmax")(x)
    return models.Model(inp, out)
