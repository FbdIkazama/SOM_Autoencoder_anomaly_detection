import pandas as pd

# Extract grid coordinates where:
# - there are more than 5 FAIL samples (statistical significance)
# - the FAIL / (PASS + FAIL) ratio is strictly greater than 30%
def get_critical_BMU(dataset_raw: pd.DataFrame) -> pd.Series:
    neurons_pass_fail: dict[tuple[int, int], list[int]] = _BMU_count_result(dataset_raw)
    return _filter_BMU(neurons_pass_fail)

# Returns { (x, y): [pass_count, fail_count] }
def _BMU_count_result(dataset_raw: pd.DataFrame) -> dict[tuple[int, int], list[int]]:
    status_map: dict[str, int] = {"PASS": 0, "FAIL": 1}
    neurons_pass_fail: dict[tuple[int, int], list[int]] = {}

    for _, row in dataset_raw[["BMU", "TARGET_STATUS"]].iterrows():
        bmu = row["BMU"]
        status = row["TARGET_STATUS"]

        if bmu not in neurons_pass_fail:
            neurons_pass_fail[bmu] = [0, 0]

        if status in status_map:
            neurons_pass_fail[bmu][status_map[status]] += 1

    return neurons_pass_fail

def _filter_BMU(neurons_pass_fail: dict[tuple[int, int], list[int]]) -> pd.Series:
    worst_bmu_dict: dict[tuple[int, int], list[int]] = {}
    for k, v in neurons_pass_fail.items():
        total = v[0] + v[1]
        if v[1] > 5 and total > 0:
            fail_ratio: float = v[1] / total
            if fail_ratio > 0.3:
                worst_bmu_dict[k] = v

    return pd.Series(worst_bmu_dict, dtype=object)