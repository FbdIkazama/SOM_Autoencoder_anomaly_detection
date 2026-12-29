import os
import pickle
from typing import List
from minisom import MiniSom
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from sklearn.preprocessing import MinMaxScaler
import SOM_utils as SOMu
import data_utils

dataset_raw: pd.DataFrame = data_utils.load_dataset_from_file(save_csv=False)

TRAINING_FEATURES = [
    'FEATURE_A',
    'IS_ACTIVE_A',
    'FEATURE_B',
    'LOC_1', 'LOC_2', 'LOC_3', 'LOC_4',
    'CAT_01', 'CAT_02', 'CAT_03', 'CAT_04', 'CAT_05', 'CAT_06', 'CAT_OTHER'
]

# Logarithmic scaling on skewed continuous feature: log(1 + x)
dataset_raw['FEATURE_B'] = np.log1p(dataset_raw['FEATURE_B'])
dataset: np.ndarray = dataset_raw[TRAINING_FEATURES].to_numpy()
dataset_normalized: np.ndarray = MinMaxScaler().fit_transform(dataset)

# Grid size heuristic: 5 * sqrt(N_samples)
n_neurons = 5 * np.sqrt(dataset_normalized.shape[0])
grid_side = int(np.ceil(np.sqrt(n_neurons)))
SOM_X_AXIS_NODES = grid_side
SOM_Y_AXIS_NODES = grid_side
SOM_N_VARIABLES = dataset_normalized.shape[1]

ALPHA = 0.4
DECAY_FUNC = 'linear_decay_to_zero'
SIGMA0 = grid_side / 3.0
SIGMA_DECAY_FUNC = 'linear_decay_to_one'
NEIGHBORHOOD_FUNC = 'gaussian'
DISTANCE_FUNC = 'euclidean'
TOPOLOGY = 'hexagonal'
RANDOM_SEED = 42

MODEL_PATH = os.getenv('MODEL_PATH', 'resources/som_model.pkl')

def get_som() -> MiniSom:
    if os.path.exists(MODEL_PATH):
        print("Loading saved SOM model...", flush=True)
        with open(MODEL_PATH, 'rb') as infile:
            som = pickle.load(infile)
    else:
        som = MiniSom(
            SOM_X_AXIS_NODES,
            SOM_Y_AXIS_NODES,
            SOM_N_VARIABLES,
            sigma=SIGMA0,
            learning_rate=ALPHA,
            neighborhood_function=NEIGHBORHOOD_FUNC,
            activation_distance=DISTANCE_FUNC,
            topology=TOPOLOGY,
            sigma_decay_function=SIGMA_DECAY_FUNC,
            decay_function=DECAY_FUNC,
            random_seed=RANDOM_SEED,
        )
        som.random_weights_init(dataset_normalized)

        print("SOM training in progress...", flush=True)
        n_iterations = len(dataset_normalized) * 10
        som.train_random(dataset_normalized, n_iterations, verbose=True)

        print("Saving SOM model...", flush=True)
        os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
        with open(MODEL_PATH, 'wb') as outfile:
            pickle.dump(som, outfile)
    return som

def show_heatmaps(som: MiniSom):
    weights = som.get_weights()
    feature_names = dataset_raw.columns[:]

    plt.figure('Continuous & Binary Features', figsize=(10, 8))
    core_features = ['FEATURE_A', 'IS_ACTIVE_A', 'FEATURE_B']
    for i, feature in enumerate(core_features):
        idx = TRAINING_FEATURES.index(feature)
        plt.subplot(3, 3, i + 1)
        plt.title(feature)
        plt.pcolor(weights[:, :, idx].T, cmap='coolwarm')
        plt.colorbar()
        plt.xticks([])
        plt.yticks([])
    plt.tight_layout()

    plt.figure('Locations', figsize=(10, 8))
    features_loc = [f for f in feature_names if f.startswith('LOC_')]
    for i, feature in enumerate(features_loc):
        idx = TRAINING_FEATURES.index(feature)
        plt.subplot(3, 3, i + 1)
        plt.title(feature)
        plt.pcolor(weights[:, :, idx].T, cmap='coolwarm')
        plt.colorbar()
        plt.xticks([])
        plt.yticks([])
    plt.tight_layout()

    plt.figure('Categories', figsize=(10, 8))
    features_cat = [f for f in feature_names if f.startswith('CAT_')]
    for i, feature in enumerate(features_cat):
        idx = TRAINING_FEATURES.index(feature)
        plt.subplot(3, 3, i + 1)
        plt.title(feature)
        plt.pcolor(weights[:, :, idx].T, cmap='coolwarm')
        plt.colorbar()
        plt.xticks([])
        plt.yticks([])
    plt.tight_layout()

    plt.figure('PASS / FAIL Map', figsize=(10, 10))
    plt.title('Target Status Distribution over SOM Clusters', fontsize=14)
    plt.pcolor(som.distance_map().T, cmap='bone_r', alpha=0.6)
    plt.colorbar(label="Neuron's distance (cluster boundaries)")
    targets = dataset_raw['TARGET_STATUS'].values

    markers = {'PASS': 'o', 'FAIL': 'X'}
    colors = {'PASS': 'green', 'FAIL': 'red'}

    for i, x in enumerate(dataset_normalized):
        w = som.winner(x)
        target = targets[i]
        jitter_x = np.random.uniform(-0.35, 0.35)
        jitter_y = np.random.uniform(-0.35, 0.35)

        plt.plot(
            w[0] + 0.5 + jitter_x,
            w[1] + 0.5 + jitter_y,
            markers.get(target, '.'),
            markerfacecolor='None',
            markeredgecolor=colors.get(target, 'grey'),
            markersize=8,
            markeredgewidth=2
        )

    legend_elements = [
        Line2D([0], [0], marker='o', color='w', label='PASS',
               markerfacecolor='None', markeredgecolor='green', markersize=10, markeredgewidth=2),
        Line2D([0], [0], marker='X', color='w', label='FAIL',
               markerfacecolor='None', markeredgecolor='red', markersize=10, markeredgewidth=2)
    ]
    plt.legend(handles=legend_elements, loc='upper right', bbox_to_anchor=(1.25, 1))
    plt.tight_layout()
    plt.show()

def split_samples_by_result(som: MiniSom) -> tuple[pd.DataFrame, pd.DataFrame]:
    winner_pos: List[tuple[int, int]] = [som.winner(x) for x in dataset_normalized]
    dataset_raw["BMU"] = winner_pos

    critical_bmu: pd.Series = SOMu.get_critical_BMU(dataset_raw)
    critical_samples_df = dataset_raw[dataset_raw['BMU'].isin(critical_bmu.index)].copy()
    safe_samples_df = dataset_raw[~dataset_raw['BMU'].isin(critical_bmu.index)].copy()
    return critical_samples_df, safe_samples_df

def extract_critical_samples(critical_samples_df: pd.DataFrame) -> None:
    with open("som_results.txt", "w") as fd:
        print("=" * 50, file=fd)
        print("Report | Critical Samples", file=fd)
        print("=" * 50, file=fd)

        fails_df = critical_samples_df[critical_samples_df['TARGET_STATUS'] == 'FAIL']
        print(f"Total samples on critical clusters: {len(critical_samples_df)}", file=fd)
        print(f"Actually FAIL: {len(fails_df)}\n", file=fd)

        print("TOP 10 worst groups", file=fd)
        print(fails_df['GROUP_ID'].value_counts().head(10).to_string(), file=fd)
        print("\n", file=fd)

        for prefix, title in [('LOC_', 'Locations related to worst samples'), ('CAT_', 'Category distribution')]:
            print(title, file=fd)
            cols = [col for col in fails_df.columns if col.startswith(prefix)]
            fails_count = fails_df[cols].sum()
            totals_count = dataset_raw[cols].sum()
            stats = pd.DataFrame({'Fails': fails_count, 'Total': totals_count})
            stats['Failure Rate'] = (stats['Fails'] / stats['Total']).fillna(0).round(4)
            stats = stats[stats['Fails'] > 0].sort_values(by='Fails', ascending=False)
            print(stats.to_string(), file=fd)
            print("\n", file=fd)
        print("=" * 50, file=fd)

if __name__ == '__main__':
    som_instance = get_som()
    show_heatmaps(som_instance)