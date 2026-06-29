import numpy as np

try:
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, SimpleRNN, Dense
    from tensorflow.keras.optimizers import Adam
    from tensorflow.keras.callbacks import EarlyStopping
    import tensorflow as tf
    TF_AVAILABLE = True
except ImportError:
    print("WARNING: TensorFlow not available. RNN models will use numpy mock for simulation.")
    TF_AVAILABLE = False


# ─────────────────────────────────────────────
#  Stage-1  (unchanged architecture — SimpleRNN)
# ─────────────────────────────────────────────
def create_rnn_model(input_shape):
    if not TF_AVAILABLE:
        return None
    model = Sequential()
    model.add(SimpleRNN(50, activation='tanh', return_sequences=True, input_shape=input_shape))
    model.add(SimpleRNN(50, activation='tanh', return_sequences=True))
    model.add(SimpleRNN(50, activation='tanh', return_sequences=True))
    model.add(SimpleRNN(50, activation='tanh', return_sequences=True))
    model.add(SimpleRNN(50, activation='tanh', return_sequences=True))
    model.add(SimpleRNN(50, activation='tanh', return_sequences=True))
    model.add(SimpleRNN(50, activation='tanh', return_sequences=False))
    model.add(Dense(1))  # No activation — residuals can be negative
    optimizer = Adam(clipnorm=1.0)
    model.compile(optimizer=optimizer, loss='mse')
    return model


# ─────────────────────────────────────────────
#  Stage-2  Error-Correction Model  (LSTM)
# ─────────────────────────────────────────────
def create_error_correction_model(input_shape):
    """
    Two-layer LSTM that learns the structured residuals left by Stage-1 RNN.

    Design choices
    ──────────────
    * LSTM (not SimpleRNN): better at capturing short-horizon autocorrelation
      in error sequences without vanishing gradients.
    * 64 units -> 32 units: narrowing funnel avoids overfitting on small
      residual datasets.
    * No activation on the Dense output: errors are signed, so ReLU would
      clip negative corrections and bias the final prediction upward.
    * Same clipnorm=1.0 as Stage-1 for consistency with DP clipping.
    """
    if not TF_AVAILABLE:
        return None
    model = Sequential()
    model.add(LSTM(64, activation='tanh', return_sequences=True, input_shape=input_shape))
    model.add(LSTM(32, activation='tanh', return_sequences=False))
    model.add(Dense(1))          # No activation — corrections can be negative
    optimizer = Adam(clipnorm=1.0)
    model.compile(optimizer=optimizer, loss='mse')
    return model


# ─────────────────────────────────────────────
#  Shared training / weight helpers
# ─────────────────────────────────────────────
def train_local_rnn(model, X_train, y_train, epochs=5, batch_size=32):
    """Works for both Stage-1 and Stage-2 models."""
    if not TF_AVAILABLE:
        return model, 0.01

    early_stopping = EarlyStopping(monitor='val_loss', patience=20,
                                   restore_best_weights=True)
    history = model.fit(
        X_train, y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=0.3,
        callbacks=[early_stopping],
        verbose=0
    )
    return model, history.history['loss'][-1]


def get_model_weights(model):
    if not TF_AVAILABLE:
        return [np.random.normal(0, 0.1, (10, 10)) for _ in range(3)]
    return model.get_weights()


def set_model_weights(model, weights):
    if not TF_AVAILABLE:
        return
    model.set_weights(weights)


def predict_rnn(model, X):
    if not TF_AVAILABLE:
        return np.random.normal(0, 0.05, len(X))
    return model.predict(X, verbose=0).flatten()
