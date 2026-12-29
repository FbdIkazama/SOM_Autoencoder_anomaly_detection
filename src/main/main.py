import numpy as np
import matplotlib.pyplot as plt
import SOM
import Autoencoder

TRAINING_FEATURES: list[str] = SOM.TRAINING_FEATURES

def _show_error_distribution(safe_error_score: np.ndarray, critical_error_score: np.ndarray, threshold: float) -> None:
    plt.figure(figsize=(10, 6))
    plt.hist(safe_error_score, bins=50, alpha=0.6, color='blue', label='Safe Samples')
    plt.hist(critical_error_score, bins=50, alpha=0.6, color='red', label='Critical Samples')
    plt.axvline(threshold, color='black', linestyle='dashed', linewidth=2, label=f'Threshold (99th pct): {threshold:.4f}')

    plt.title(f'Autoencoder Reconstruction Error Distribution (Bottleneck: {Autoencoder.ENCODING_DIM})')
    plt.xlabel('Mean Squared Error (MSE)')
    plt.ylabel('Number of Samples')
    plt.legend()
    plt.xlim([0, np.percentile(critical_error_score, 99)])
    plt.show()

def main() -> None:
    som = SOM.get_som()
    critical_samples_df, safe_samples_df = SOM.split_samples_by_result(som)

    autoencoder, scaler = Autoencoder.train(safe_samples_df[TRAINING_FEATURES])
    safe_error_score: np.ndarray = Autoencoder.evaluate_anomaly_score(
        autoencoder, scaler, safe_samples_df[TRAINING_FEATURES]
    )

    threshold: float = float(np.percentile(safe_error_score, 99))
    critical_error_score: np.ndarray = Autoencoder.evaluate_anomaly_score(
        autoencoder, scaler, critical_samples_df[TRAINING_FEATURES]
    )

    anomalies_mask: np.ndarray = critical_error_score > threshold
    anomalous_groups = critical_samples_df[anomalies_mask]['GROUP_ID'].value_counts()

    _show_error_distribution(safe_error_score, critical_error_score, threshold)

    with open("autoencoder_results.txt", "w") as fd:
        print(f"Analyzed critical samples: {len(critical_error_score)}", file=fd)
        print(f"Found anomalies by autoencoder: {np.sum(anomalies_mask)}", file=fd)
        print("TOP GROUPS LABELED AS ANOMALY:\n" + anomalous_groups.head(10).to_string(), file=fd)

    SOM.extract_critical_samples(critical_samples_df)

if __name__ == '__main__':
    main()