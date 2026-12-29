import os
from pathlib import Path
from typing import List
import pandas as pd
from dotenv import load_dotenv

load_dotenv()

DATASET_PATH = Path(__file__).resolve().parent.parent / "resources" / "dataset.csv"

ADD_COLUMNS: List[str] = [
    "IS_ACTIVE_A",
    "LOC_1", "LOC_2", "LOC_3", "LOC_4",
    "CAT_01", "CAT_02", "CAT_03", "CAT_04", "CAT_05", "CAT_06", "CAT_OTHER"
]

metric_dir_path: str = os.getenv("SOURCE_METRICS_DIR", "")
location_dir_names: dict[str, str] = {
    'LOC_1': os.getenv("SOURCE_LOC_1", ""),
    'LOC_2': os.getenv("SOURCE_LOC_2", ""),
    'LOC_3': os.getenv("SOURCE_LOC_3", ""),
    'LOC_4': os.getenv("SOURCE_LOC_4", ""),
}

def _create_combined_dataframe(source_path: str, metrics_raw_df: pd.DataFrame) -> pd.DataFrame:
    sheet_name: str = "Sheet_Alt" if source_path == location_dir_names["LOC_2"] else "Sheet_Main"
    source_df: pd.DataFrame = pd.read_excel(source_path, sheet_name=sheet_name).copy()[
        ["FEATURE_A", "ID", "GROUP_ID", "TARGET_STATUS", "CATEGORY_TAG"]
    ]

    combined_df = pd.merge(source_df, metrics_raw_df, on="ID", how="left")
    combined_df.dropna(axis=0, inplace=True, subset=["TARGET_STATUS"])
    combined_df["FEATURE_A"] = pd.to_numeric(combined_df["FEATURE_A"], downcast="float", errors='coerce')
    
    numeric_cols = combined_df.select_dtypes(include=['number']).columns
    combined_df[numeric_cols] = combined_df[numeric_cols].fillna(0)

    for col in ADD_COLUMNS:
        combined_df[col] = 0

    # One-hot encoding of source locations
    for loc_name, loc_dir in location_dir_names.items():
        if loc_name in ADD_COLUMNS and source_path == loc_dir:
            combined_df[loc_name] = 1

    # One-hot encoding of categorical tags
    s_category: pd.Series = combined_df["CATEGORY_TAG"].astype(str)
    matched: pd.Series = pd.Series(False, index=combined_df.index)
    for col in ADD_COLUMNS:
        if col.startswith("CAT_") and col != "CAT_OTHER":
            tag_token = col.split("_")[1]
            matches = s_category.str.contains(tag_token, regex=False)
            combined_df.loc[matches, col] = 1
            matched = matched | matches

    # Binary flag indicating valid measurement on FEATURE_A
    combined_df["IS_ACTIVE_A"] = (combined_df["FEATURE_A"] > 0.0).astype(int)

    if "CAT_OTHER" in ADD_COLUMNS:
        combined_df.loc[~matched, "CAT_OTHER"] = 1

    combined_df.drop(columns=["CATEGORY_TAG"], inplace=True)
    return combined_df

def _parse_location_data(source_path: str, metrics_df: pd.DataFrame) -> pd.DataFrame:
    if not source_path:
        raise ValueError("Source file path not set in .env file")
    if not metric_dir_path:
        raise ValueError("Metrics directory path not set in .env file")
    return _create_combined_dataframe(source_path, metrics_df)

def _parse_metrics_data(dir_path: str) -> pd.DataFrame:
    metrics_df: pd.DataFrame = pd.DataFrame()
    for filename in os.listdir(dir_path):
        if filename.startswith("~$") or not filename.endswith((".xlsx", ".xls", ".xlsb")):
            continue
        file_path = os.path.join(dir_path, filename)
        df = pd.read_excel(file_path, sheet_name="Metrics", engine="calamine")[["ID", "FEATURE_B"]]
        metrics_df = pd.concat([metrics_df, df])

    metrics_df["FEATURE_B"] = pd.to_numeric(metrics_df["FEATURE_B"], errors='coerce').fillna(0).clip(lower=0)
    metrics_df["ID"] = metrics_df["ID"].astype(str).str.strip()
    metrics_df = metrics_df.groupby(by=["ID"], as_index=False, sort=False).agg({'FEATURE_B': 'mean'})
    return metrics_df

def _parse_all_data() -> pd.DataFrame:
    metrics_df: pd.DataFrame = _parse_metrics_data(metric_dir_path)
    frames = [
        _parse_location_data(location_dir_names[loc], metrics_df)
        for loc in ["LOC_1", "LOC_2", "LOC_3", "LOC_4"]
    ]
    merged_datasets: pd.DataFrame = pd.concat(frames, ignore_index=True)
    
    # Reorder columns: features first, then metadata/target
    feature_order = [
        "FEATURE_A", "IS_ACTIVE_A", "FEATURE_B",
        "LOC_1", "LOC_2", "LOC_3", "LOC_4",
        "CAT_01", "CAT_02", "CAT_03", "CAT_04", "CAT_05", "CAT_06", "CAT_OTHER",
        "ID", "GROUP_ID", "TARGET_STATUS"
    ]
    return merged_datasets[feature_order]

def _get_dataset(save_csv: bool, csv_path: Path = DATASET_PATH) -> pd.DataFrame:
    dataset: pd.DataFrame = _parse_all_data()
    if save_csv:
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        dataset.to_csv(csv_path, index=False, sep=',')
    return dataset

def load_dataset_from_file(save_csv: bool = False) -> pd.DataFrame:
    if not DATASET_PATH.exists():
        return _get_dataset(save_csv)
    return pd.read_csv(DATASET_PATH)