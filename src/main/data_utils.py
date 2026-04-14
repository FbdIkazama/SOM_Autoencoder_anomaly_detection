import pandas as pd
from pathlib import Path
from typing import List
import os
from dotenv import load_dotenv
load_dotenv()

DATASET_PATH = Path(__file__).resolve().parent.parent / "resources" / "dataset.csv"

""" Da separare Measurable paint nei vari casi (sempre usando il One Hot Encoding):
    - Vernice assente
    - Vernice opaca
    - Superficie lavorata (non misurabile)
    - Componenti non misurabili (viti, perni, ecc.)"""

""" Aggiungere colonna Galv_Other: Campioni con galvaniche diverse da quelle specificate (attesi pochi campioni)
    In Galv_Missing devono finire solo i campioni SENZA galvanica (attesi pochi campioni)"""

""" Per ogni ID due possibilità:
    - Aggiungere tutti i componenti testati con il relativo rilascio (come su file migration) -> Aumenta dati di addestramento | Difficile da realizzare
    - Sul valore di rilascio scrivere solo il valore massimo (caso peggiore)"""
ADD_COLUMNS : List[str] = "Measurable paint","Plant_A","Plant_R", "Plant_S", "Plant_P", "Galv_ORVER","Galv_GP", "Galv_030", "Galv_060", "Galv_080", "Galv_015", "Galv_050", "Galv_Missing"
mig_path: str = os.getenv("MIG_DIR")  # This path contains multiple data source files that needs to be combined
mig_united_path : str = os.getenv("MIG_ONEFILE_DIR")    # This path contains only 1 data source file instead

plant_dir_names : dict[str, str] = {'Plant_A' : os.getenv("PLANT_A_DIR"),
                                    'Plant_R' : os.getenv("PLANT_R_DIR"),
                                    'Plant_S' : os.getenv("PLANT_S_DIR"),
                                    'Plant_P' : os.getenv("PLANT_P_DIR")}

# Used to combine and match the datas from different Dataframes
def _create_combined_dataframe(plant_path: str, mig_raw_df: pd.DataFrame) -> pd.DataFrame:
    sheet_plant_name : str = "Report" if plant_path == plant_dir_names["Plant_R"] else "Report Finitura"
    plant_df : pd.DataFrame = pd.read_excel(plant_path, sheet_name=sheet_plant_name).copy()[["PAINT THICKNESS AVERAGE [µm]", "ID", "MODEL", "TOTAL TEST ISO 16128", "PLATING COLOR"]]

    combined_df = pd.merge(plant_df, mig_raw_df, on="ID", how="left")
    combined_df.dropna(axis=0, inplace=True, subset='TOTAL TEST ISO 16128')
    combined_df["PAINT THICKNESS AVERAGE [µm]"] = pd.to_numeric(combined_df["PAINT THICKNESS AVERAGE [µm]"], downcast="float", errors='coerce')
    numeric_cols = combined_df.select_dtypes(include=['number']).columns
    combined_df[numeric_cols] = combined_df[numeric_cols].fillna(0)

    for col in ADD_COLUMNS:
        combined_df[col] = 0

    # One hot encoding of production plants for each ID
    for plant_name, plant_dir in plant_dir_names.items():
        if plant_name in ADD_COLUMNS and plant_path == plant_dir: combined_df[plant_name] = 1

    # One hot encoding of galvaning for each ID
    # Extracts the galvaning and matches it with the relative column (set to 1)
    s_plating_color : pd.Series = combined_df["PLATING COLOR"].astype(str)
    matched : pd.Series = pd.Series(False, index=combined_df.index)
    for col in ADD_COLUMNS:
        if col.startswith("Galv_") and col != "Galv_Missing":
            matches = s_plating_color.str.contains(col.split("_")[1], regex=False)
            combined_df.loc[matches, col] = 1
            matched = matched | matches

    # Verify which ID has measurable paint to avoid wrong correlations.
    # The evaluation must be performed overlapping at least 3 colomaps: measurable area, measured value and *feature(s) of interest*
    combined_df["Measurable paint"] = (combined_df["PAINT THICKNESS AVERAGE [µm]"] > 0.0).astype(int)

    if "Galv_Missing" in ADD_COLUMNS:
        combined_df.loc[~matched, "Galv_Missing"] = 1

    combined_df.drop(columns=["PLATING COLOR"], inplace=True)

    return combined_df

def _parsePlantData(plant_path : str, mig_df : pd.DataFrame) -> pd.DataFrame:
    if not plant_path: raise ValueError("Plant file directory not set on .env file")

    if not mig_path: raise ValueError("Operating file not set in .env file")

    #dir_name : str = list(filter(lambda key: plant_dir_names[key] == plant_path, plant_dir_names))[0]
    return _create_combined_dataframe(plant_path, mig_df)

# Gets data from all the files containing the nickel release value for each sample
def _parseMigData(mig_path: str) -> pd.DataFrame:
    mig_df : pd.DataFrame = pd.DataFrame()
    for mig_filename in os.listdir(mig_path):
        # Skip temporary Excel lock files and non-Excel files
        if mig_filename.startswith("~$") or not mig_filename.endswith((".xlsx", ".xls", ".xlsb")):
            continue
            
        file_path = os.path.join(mig_path, mig_filename)
        df = pd.read_excel(file_path, sheet_name="Migration", engine="calamine")[["ID", "µg/cm²/wk"]]
            
        mig_df = pd.concat([mig_df, df])

    mig_df["µg/cm²/wk"] = pd.to_numeric(mig_df["µg/cm²/wk"], errors='coerce').fillna(0)
    mig_df["µg/cm²/wk"] = mig_df["µg/cm²/wk"].clip(lower=0)
    mig_df["ID"] = mig_df["ID"].astype(str).str.strip()
    mig_df = mig_df.groupby(by=["ID"], as_index=False, sort=False).agg({'µg/cm²/wk': 'mean'})

    return mig_df

def _parseAllData() -> pd.DataFrame:
    mig_df : pd.DataFrame = _parseMigData(mig_path)
    plantA_dataset : pd.DataFrame = _parsePlantData(plant_dir_names["Plant_A"], mig_df)
    plantR_dataset : pd.DataFrame = _parsePlantData(plant_dir_names["Plant_R"], mig_df)
    plantS_dataset : pd.DataFrame = _parsePlantData(plant_dir_names["Plant_S"], mig_df)
    plantP_dataset : pd.DataFrame = _parsePlantData(plant_dir_names["Plant_P"], mig_df)

    merged_datasets : pd.DataFrame = pd.concat([plantA_dataset, plantR_dataset, plantS_dataset, plantP_dataset], ignore_index=True)
    merged_datasets = merged_datasets.iloc[:, [0, 5, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 1, 2, 3]]

    return merged_datasets

# Creates the dataset from files. 
def _get_dataset(save_csv: bool, csv_path: str = "C:\\Users\\amarras\\Documents\\Nickel_analytics\\src\\resources\\dataset.csv") -> pd.DataFrame:
    dataset : pd.DataFrame = _parseAllData()
    if save_csv:
        dataset.to_csv(csv_path, index=False, sep=',')
    return dataset

# Load csv containing an already existing formatted dataset, otherwise it will be created.
# Set save_csv to True to save the related .csv dataset.
def load_dataset_from_file(save_csv : bool = False) -> pd.DataFrame:
    if (not DATASET_PATH.exists()): return _get_dataset(save_csv)
    return pd.read_csv(DATASET_PATH)
