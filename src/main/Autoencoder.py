import numpy as np
from keras.models import Model
from keras.layers import Input, Dense
from keras.callbacks import EarlyStopping
from keras.optimizers import Adam
from sklearn.preprocessing import MinMaxScaler

INPUT_DIM: int = 14
ENCODING_DIM: int = 2

# Undercomplete autoencoder architecture:
# 14 -> 5 -> 2 -> 5 -> 14
def _build_autoencoder() -> Model:
    input_layer = Input(shape=(INPUT_DIM,))

    encoder = Dense(5, activation='relu')(input_layer)
    bottleneck = Dense(ENCODING_DIM, activation='relu')(encoder)

    decoder = Dense(5, activation='relu')(bottleneck)
    output_layer = Dense(INPUT_DIM, activation='sigmoid')(decoder)

    autoencoder = Model(inputs=input_layer, outputs=output_layer)
    autoencoder.compile(optimizer=Adam(learning_rate=0.0005), loss='mse')
    return autoencoder

# Trains the autoencoder on safe samples filtered via SOM non-critical BMUs
def train(safe_samples_df):
    autoencoder = _build_autoencoder()
    scaler = MinMaxScaler()

    x_train_safe: np.ndarray = scaler.fit_transform(safe_samples_df)

    early_stopping = EarlyStopping(
        monitor='val_loss',
        patience=15,
        restore_best_weights=True
    )

    autoencoder.fit(
        x_train_safe, x_train_safe,
        epochs=200,
        batch_size=32,
        validation_split=0.1,
        verbose=1,
        callbacks=[early_stopping]
    )
    return autoencoder, scaler

# Computes sample-wise reconstruction error (MSE)
def evaluate_anomaly_score(autoencoder: Model, scaler: MinMaxScaler, new_samples: np.ndarray) -> np.ndarray:
    normalized_samples = scaler.transform(new_samples)
    reconstructed_samples = autoencoder.predict(normalized_samples)
    return np.mean(np.square(normalized_samples - reconstructed_samples), axis=1)