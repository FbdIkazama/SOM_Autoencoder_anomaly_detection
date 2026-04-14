# The undercomplete autoencoder is trained to be used as anomaly detector.
# The training dataset is obtained from PASS samples related to non-critical BMUs of the SOM.
# This method filters the data more precisely than a simple splitting PASS/FAIL over the original dataset.

import numpy as np
from keras.models import Model
from keras.layers import Input, Dense
from keras.callbacks import EarlyStopping
from keras.optimizers import Adam
from sklearn.preprocessing import MinMaxScaler

INPUT_DIM : int = 14
ENCODING_DIM : int = 2

# Creates the layers of the autoencoder. The structure is:
# 14 dims -> 5 dims -> 2 dims -> 5 dims -> 14 dims
def _build_autoencoder() -> Model:
    input_layer = Input(shape=(INPUT_DIM,))

    encoder = Dense(5, activation='relu')(input_layer)
    bottleneck = Dense(ENCODING_DIM, activation='relu')(encoder)

    decoder = Dense(5, activation='relu')(bottleneck)
    output_layer = Dense(INPUT_DIM, activation='sigmoid')(decoder)

    autoencoder = Model(inputs=input_layer, outputs=output_layer)
    custom_adam = Adam(learning_rate=0.0005) 
    autoencoder.compile(optimizer=custom_adam, loss='mse')
    return autoencoder

# The autoencoder learns to predict safe samples characteristics.
# The training is performed by setting the target equal to the sample.
# Error calculation is defined as difference between the original and the reconstructed vector (MSE metric).
def train(safe_samples_df):
    autoencoder = _build_autoencoder()
    scaler = MinMaxScaler()

    x_train_safe : np.ndarray = scaler.fit_transform(safe_samples_df)
    
    # Stop training when the validation loss has stopped improving for 15 consecutive epochs
    early_stopping = EarlyStopping(
        monitor='val_loss', 
        patience=15, 
        restore_best_weights=True
    )
    
    autoencoder.fit(x_train_safe, x_train_safe, epochs=200, batch_size=32, validation_split=0.1, verbose=1, callbacks=[early_stopping])
    return autoencoder, scaler

# Calculates the errors of the samples in new_samples.
# See SOM.TRAINING_FEATURES to understand the new_samples structure.
def evaluate_anomaly_score(autoencoder: Model, scaler: MinMaxScaler, new_samples: np.ndarray) -> np.ndarray:
    normalized_samples = scaler.transform(new_samples)
    reconstructed_samples = autoencoder.predict(normalized_samples)  # Tries to reconstruct the samples

    # Calculates a vector of errors as MSE 
    reconstruction_errors = np.mean(np.square(normalized_samples - reconstructed_samples), axis=1) 
    return reconstruction_errors