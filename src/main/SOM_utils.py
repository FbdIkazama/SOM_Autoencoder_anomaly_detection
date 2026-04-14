import pandas as pd
import locale
locale.setlocale(locale.LC_ALL, '')

# Extract the coordinates on neurons grid where:
# - there are more than 5 fail samples (to handle statistical significance)
# - the FAIL/PASS ratio is higher than 30 %
def get_critical_BMU(dataset_raw : pd.DataFrame) -> pd.Series:
    neurons_pass_fail : dict[tuple[int, int], list[int, int]] = _BMU_count_result(dataset_raw)
    return _filter_BMU(neurons_pass_fail)
    
# For each neuron return the sum of the pass and fails.
# The dict follows the structure -> {*tuple of coordinates* : [*num of pass*, *num of fail*]}.
# All the numbers are integers.
def _BMU_count_result(dataset_raw) -> dict[tuple[int, int], list[int, int]]:
    pass_fail_mask : dict[str, int] = {"PASS" : 0, "FAIL" : 1}
    neurons_pass_fail : dict[tuple[int, int], list[int, int]] = {}
    
    for i, s in dataset_raw[["BMU", "TOTAL TEST ISO 16128"]].iterrows():
        bmu = s["BMU"]
        status = s["TOTAL TEST ISO 16128"]

        if bmu not in neurons_pass_fail:
            neurons_pass_fail[bmu] = [0, 0]

        if status in pass_fail_mask:
            neurons_pass_fail[bmu][pass_fail_mask[status]] += 1

    return neurons_pass_fail

def _filter_BMU(neurons_pass_fail) -> pd.Series:
    worst_BMU_dict : dict[tuple[int, int], list[int, int]] = {}
    for k, v in neurons_pass_fail.items():
        if v[1] > 5:
            fail_ratio : float = v[1] / (v[0] + v[1])
            if fail_ratio > 0.3:
                worst_BMU_dict[k] = v

    return pd.Series(worst_BMU_dict, dtype=object)