import SOM
import Autoencoder
import numpy as np
import matplotlib.pyplot as plt

TRAINING_FEATURES : list[str] = SOM.TRAINING_FEATURES

# Plots error distribution of both pass samples and anomaly samples
# The correct hyperparameters must perfectly separate those curves.
def _show_error_distribution(safe_error_score : np.ndarray, critical_error_score : np.ndarray, threshold : float) -> None:
    plt.figure(figsize=(10, 6))

    plt.hist(safe_error_score, bins=50, alpha=0.6, color='blue', label='Safe Samples (PASS)')

    plt.hist(critical_error_score, bins=50, alpha=0.6, color='red', label='Critical Samples')

    plt.axvline(threshold, color='black', linestyle='dashed', linewidth=2, label=f'Threshold (95th pct): {threshold:.4f}')

    plt.title(f'Autoencoder Reconstruction Error Distribution (Bottleneck: {Autoencoder.ENCODING_DIM})')
    plt.xlabel('Mean Squared Error (MSE)')
    plt.ylabel('Number of Samples')
    plt.legend()
    plt.xlim([0, np.percentile(critical_error_score, 99)]) # Removes outliers to better show the gaussian distributions
    plt.show()

def main() -> None:
    som = SOM.get_som()
    critical_samples_df, safe_samples_df = SOM.split_samples_by_result(som)
    autoencoder, scaler = Autoencoder.train(safe_samples_df[TRAINING_FEATURES])
    safe_error_score : np.ndarray = Autoencoder.evaluate_anomaly_score(autoencoder, scaler, safe_samples_df[TRAINING_FEATURES])

    # A threshold is calculated based on safe_samples reconstruction errors.
    # The value is set as the 99 percentile of the safe_samples mean's reconstruction error
    # It means that 99% of the safe samples has a reconstruction error lower than the threshold
    threshold : float = np.percentile(safe_error_score, 99)

    critical_error_score : np.ndarray = Autoencoder.evaluate_anomaly_score(autoencoder, scaler, critical_samples_df[TRAINING_FEATURES])
    
    anomalies_mask : np.ndarray = critical_error_score > threshold   # Creates a boolean mask which is True only if error > threshold
    anomalous_models = critical_samples_df[anomalies_mask]['MODEL'].value_counts() 

    _show_error_distribution(safe_error_score, critical_error_score, threshold)

    with open("autoencoder_firstDataset_results.txt","w") as fd:
        print(f"Analyzed crytical samples: {len(critical_error_score)}")
        print(f"Found anomalies by autoencoder: {np.sum(anomalies_mask)}")

        print("TOP MODELS LABELED AS ANOMALY: \n", anomalous_models.head(10).to_string())

    SOM.extract_critical_samples(critical_samples_df)

if __name__ == '__main__':
    main()