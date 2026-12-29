# Hybrid SOM-Autoencoder Anomaly Detection (AWIT-Inspired)

A two-stage unsupervised/semi-supervised anomaly detection pipeline combining a **Self-Organizing Map (SOM)** with an **undercomplete Autoencoder**.

> **Note:** This project is currently tailored to a specific laboratory dataset schema (using anonymized feature labels). No proprietary or real data are included in this repository.

---

## Architecture Overview

1. **Topological Aggregation (SOM):**
   - Projects normalized features onto a 2D hexagonal grid.
   - Identifies **critical BMUs** (Best Matching Units) based on statistical significance (`FAIL > 5`) and failure ratio (`FAIL / Total > 30%`).
   - Splits the dataset into **safe samples** (non-critical clusters) and **critical samples**.
   - Generates component-plane heatmaps and a `PASS/FAIL` cluster map.

2. **Reconstruction-Based Anomaly Detection (Autoencoder):**
   - Trained exclusively on the **safe samples** identified by the SOM to learn the normal data manifold.
   - Computes the Mean Squared Error (MSE) reconstruction loss for both safe and critical samples.
   - Flags anomalies using a threshold set at the 99th percentile of the safe samples' reconstruction error distribution.

## Requirements

* **Python:** 3.9+
* **Dependencies:** Listed in `requirements.txt` (`numpy`, `pandas`, `matplotlib`, `scikit-learn`, `minisom`, `tensorflow`, `keras`, `python-dotenv`, `python-calamine`).

## Project Structure

```text
.
├── src/
│   ├── main/
│   │   ├── main.py           # Entry point: runs SOM, trains Autoencoder, evaluates anomalies
│   │   ├── SOM.py            # SOM training, visualization, and cluster-based splitting
│   │   ├── SOM_utils.py      # Critical BMU filtering logic
│   │   ├── Autoencoder.py    # Keras undercomplete autoencoder (14 -> 5 -> 2 -> 5 -> 14)
│   │   └── data_utils.py     # Data ingestion, merging, and feature encoding
│   └── resources/
│       └── .gitkeep          # Placeholder for local dataset and saved model files
├── .env.example              # Template for local environment variables
├── .gitignore
└── README.md
```

---

## Setup and Usage

1. **Configure environment variables:**
   Copy `.env.example` to `.env` and fill in your local paths:
   ```env
   SOURCE_METRICS_DIR=path/to/metrics_dir
   SOURCE_LOC_1=path/to/loc_1.xlsx
   SOURCE_LOC_2=path/to/loc_2.xlsx
   SOURCE_LOC_3=path/to/loc_3.xlsx
   SOURCE_LOC_4=path/to/loc_4.xlsx
   MODEL_PATH=src/resources/som_model.pkl
   ```

2. **Install dependencies:**
   ```bash
   pip install numpy pandas matplotlib scikit-learn minisom tensorflow keras python-dotenv python-calamine
   ```

3. **Run the pipeline:**
   ```bash
   python src/main/main.py
   ```

---

## Outputs

- **Heatmaps and Plots:** Feature distribution maps over the SOM grid, `PASS/FAIL` cluster map, and Autoencoder MSE distribution histogram.
- **`som_results.txt`:** Summary of critical clusters, worst-performing groups, and failure rates per location/category.
- **`autoencoder_results.txt`:** Count of anomalies detected among critical samples and top anomalous groups.

---

## Future Developments

- **Generalized One-Hot Encoding:** Currently, one-hot encoded columns (`LOC_*`, `CAT_*`) and their mappings are hardcoded for a specific laboratory dataset structure. Future iterations should dynamically detect, configure, and encode categorical columns from an external schema or configuration file.
- **AWIT Re-Entry Algorithm:** Integrate iterative Re-Entry ("Forced Mode") to simulate counterfactual scenarios and identify which features drive anomalous or high-value outcomes.
- **Synthetic Test Dataset:** Include a small script to generate anonymized synthetic data for out-of-the-box reproducibility.