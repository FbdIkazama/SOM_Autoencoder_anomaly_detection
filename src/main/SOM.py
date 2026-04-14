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

dataset_raw : pd.DataFrame = data_utils.load_dataset_from_file(save_csv=False)

TRAINING_FEATURES = [
    'PAINT THICKNESS AVERAGE [µm]', 
    'Measurable paint', 
    'µg/cm²/wk', 
    'Plant_A', 'Plant_R', 'Plant_S', 'Plant_P', 
    'Galv_GP', 'Galv_030', 'Galv_060', 'Galv_080', 'Galv_015', 'Galv_050', 'Galv_Missing'
]

# Logarithmic scaling on nickel release to reduce ouliers impact (most of the results are near 0 except for some values)
# log(1 + x) avoids math error whenever x = 0
dataset_raw['µg/cm²/wk'] = np.log1p(dataset_raw['µg/cm²/wk'])
dataset : np.ndarray = dataset_raw[TRAINING_FEATURES].to_numpy()

dataset_normalized : np.ndarray = MinMaxScaler().fit_transform(dataset)

# Calculate grid size based on heuristic: 5 * sqrt(N_samples)
n_neurons = 5 * np.sqrt(dataset_normalized.shape[0])
grid_side = int(np.ceil(np.sqrt(n_neurons)))
SOM_X_AXIS_NODES  = grid_side
SOM_Y_AXIS_NODES  = grid_side
SOM_N_VARIABLES  = dataset_normalized.shape[1]

ALPHA = 0.4
DECAY_FUNC = 'linear_decay_to_zero'
SIGMA0 = grid_side/3.0
SIGMA_DECAY_FUNC = 'linear_decay_to_one'
NEIGHBORHOOD_FUNC = 'gaussian'
DISTANCE_FUNC = 'euclidean'
TOPOLOGY = 'hexagonal'
RANDOM_SEED = 42

# Saving the model weights avoids unnecessary training on multiple code runs.
# After changing the SOM parameters or dataset, delete the file pointed by MODEL_PATH
MODEL_PATH = os.getenv('MODEL_PATH')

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
            sigma_decay_function = SIGMA_DECAY_FUNC,
            decay_function = DECAY_FUNC,
            random_seed=RANDOM_SEED,
        )
        som.random_weights_init(dataset_normalized)

        print("SOM training in progress...", flush=True)

        # Random training has been chosen to counteract the similarity of the samples.
        # The first samples (from the first plant) changes the neurons more than the last samples.
        # Another solution should be randomizing the dataset before training.
        n_iterations = len(dataset_normalized) * 10
        som.train_random(dataset_normalized, n_iterations, verbose=True)
        
        print("Saving SOM model...", flush=True)
        with open(MODEL_PATH, 'wb') as outfile:
            pickle.dump(som, outfile)
    return som

def show_heatmaps(som : MiniSom):
    weights = som.get_weights()
    feature_names = dataset_raw.columns[:]

    plt.figure('Paint and nickel release', figsize=(10, 8))
    physical_features = ['PAINT THICKNESS AVERAGE [µm]', 'Measurable paint', 'µg/cm²/wk']
    for i, feature in enumerate(physical_features):
        idx = TRAINING_FEATURES.index(feature) 
        plt.subplot(3, 3, i+1)
        plt.title(feature)
        plt.pcolor(weights[:,:,idx].T, cmap='coolwarm')
        plt.colorbar()
        plt.xticks([])
        plt.yticks([])
    plt.tight_layout()

    plt.figure('Plants', figsize=(10, 8))
    features_plant = [f for f in feature_names if f.startswith('Plant_')]
    for i, feature in enumerate(features_plant):
        idx = TRAINING_FEATURES.index(feature)
        plt.subplot(3, 3, i+1)
        plt.title(feature)
        plt.pcolor(weights[:,:,idx].T, cmap='coolwarm')
        plt.colorbar()
        plt.xticks([])
        plt.yticks([])
    plt.tight_layout()

    plt.figure('Galvanic treatment', figsize=(10, 8))
    features_galv = [f for f in feature_names if f.startswith('Galv_')]
    for i, feature in enumerate(features_galv):
        idx = TRAINING_FEATURES.index(feature)
        plt.subplot(3, 3, i+1)
        plt.title(feature)
        plt.pcolor(weights[:,:,idx].T, cmap='coolwarm')
        plt.colorbar()
        plt.xticks([])
        plt.yticks([])
    plt.tight_layout()

    plt.figure('PASS / FAIL Map', figsize=(10, 10))
    plt.title('Total test ISO 16128 distribution over SOM clusters', fontsize=14)
    plt.pcolor(som.distance_map().T, cmap='bone_r', alpha=0.6) 
    plt.colorbar(label="Neuron's distance (cluster boundaries)")
    targets = dataset_raw['TOTAL TEST ISO 16128'].values

    markers = {'PASS': 'o', 'FAIL': 'X'}
    colors = {'PASS': 'green', 'FAIL': 'red'}

    for i, x in enumerate(dataset_normalized):
        w = som.winner(x)
        target = targets[i]
        
        # Adds a small random offset ("jitter").
        # Reduces graphic sample overlapping on the same neuron.
        jitter_x = np.random.uniform(-0.35, 0.35)
        jitter_y = np.random.uniform(-0.35, 0.35)
        
        # Centers the point in the neuron grid
        plt.plot(w[0] + 0.5 + jitter_x, w[1] + 0.5 + jitter_y, 
            markers.get(target, '.'),
            markerfacecolor='None', 
            markeredgecolor=colors.get(target, 'grey'), 
            markersize=8, markeredgewidth=2)

    legend_elements = [
        Line2D([0], [0], marker='o', color='w', label='PASS', 
            markerfacecolor='None', markeredgecolor='green', markersize=10, markeredgewidth=2),
        Line2D([0], [0], marker='X', color='w', label='FAIL', 
            markerfacecolor='None', markeredgecolor='red', markersize=10, markeredgewidth=2)
    ]
    plt.legend(handles=legend_elements, loc='upper right', bbox_to_anchor=(1.25, 1))

    plt.tight_layout()
    plt.show()

def split_samples_by_result(som : MiniSom) -> list[pd.DataFrame]:
    # Adds the sample's position to the dataset (the position is a tuple of x and y pos inside the neurons grid)
    winner_pos : List[tuple[int, int]]= [som.winner(x) for x in dataset_normalized]
    dataset_raw["BMU"] = [(x,y) for (x,y) in winner_pos]

    # Extract the most critical neurons (with higher fail ratio)
    critical_BMU : pd.Series = SOMu.get_critical_BMU(dataset_raw)

    # Extract the samples matched with the most critical BMU
    # The .isin() method creates a boolean mask used to select rows from the original DataFrame.
    critical_samples_df = dataset_raw[dataset_raw['BMU'].isin(critical_BMU.index)].copy()

    # Similar to critical samples, here the ~ operator is used to reverse the boolean mask
    safe_samples_df : pd.DataFrame = dataset_raw[~dataset_raw['BMU'].isin(critical_BMU.index)].copy()
    return critical_samples_df, safe_samples_df

def extract_critical_samples(critical_samples_df : pd.DataFrame) -> None:
    with open("SOM_firstDataset_results.txt", "w") as fd:
        print("=" * 50, file=fd)
        print("Report | Critical Samples", file=fd)
        print("=" * 50, file=fd)

        # Exclude any PASS sample located on critical neurons
        fails_df = critical_samples_df[critical_samples_df['TOTAL TEST ISO 16128'] == 'FAIL']

        print(f"Total samples on critical clusters: {len(critical_samples_df)}", file=fd)
        print(f"Where actually FAIL: {len(fails_df)}\n", file=fd)

        print("TOP 10 worst samples", file=fd)
        top_models = fails_df['MODEL'].value_counts().head(10)
        print(top_models.to_string(), file=fd)
        print("\n", file=fd)

        # The serie includes fails on critical neurons and total fail ratio over original dataset
        print("Plants related to worst samples", file=fd)
        plant_cols = [col for col in fails_df.columns if col.startswith('Plant_')]
        plant_fails = fails_df[plant_cols].sum()
        plant_totals = dataset_raw[plant_cols].sum()
        plant_stats = pd.DataFrame({'Fails': plant_fails, 'Total': plant_totals})
        plant_stats['Failure Rate'] = (plant_stats['Fails'] / plant_stats['Total']).fillna(0).round(4)
        plant_stats = plant_stats[plant_stats['Fails'] > 0].sort_values(by='Fails', ascending=False)
        print(plant_stats.to_string(), file=fd)
        print("\n", file=fd)

        print("Galvanic treatment distribution", file=fd)
        galv_cols = [col for col in fails_df.columns if col.startswith('Galv_')]
        galv_fails = fails_df[galv_cols].sum()
        galv_totals = dataset_raw[galv_cols].sum()
        galv_stats = pd.DataFrame({'Fails': galv_fails, 'Total': galv_totals})
        galv_stats['Failure Rate'] = (galv_stats['Fails'] / galv_stats['Total']).fillna(0).round(4)
        galv_stats = galv_stats[galv_stats['Fails'] > 0].sort_values(by='Fails', ascending=False)
        print(galv_stats.to_string(), file=fd)
        print("=" * 50, file=fd)

som = get_som()
show_heatmaps(som)