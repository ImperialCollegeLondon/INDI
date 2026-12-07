from pathlib import Path

import numpy as np
import pandas as pd

from indi.extensions.final_results_export import export_summary_table


def test_export_summary_table(results_settings: dict):
    """Write the global statistics of each map to results_table.csv, ignoring NaNs."""
    values = np.array([[[0.1, 0.2, 0.3, 0.4, 0.5, np.nan]]])
    names = ("fa", "mode", "md", "frob_norm", "mag_anisotropy", "ha", "e2a", "ta")
    dti = {name: values for name in names}
    dti["ha_line_profiles"] = {0: {"slope": -10.0, "r_sq": 0.9}}
    dti["ha_line_profiles_2"] = {0: {"slope": -12.0, "r_sq": 0.8}}
    dti["snr"] = {0: {"b0": np.array([20.0, np.nan])}}

    export_summary_table(dti, results_settings, np.array([0]))

    table = pd.read_csv(Path(results_settings["results"]) / "results_table.csv").set_index("Parameter")
    columns = ["Mean", "Std", "Median", "Q25", "Q75", "Min", "Max"]
    assert table.loc["FA", columns].tolist() == [0.3, 0.14, 0.3, 0.2, 0.4, 0.1, 0.5]
    # MD is reported in units of 10^-3 mm^2/s
    assert table.loc["MD", "Mean"] == 300.0
    assert table.loc["HAT_1 slope", "Mean"] == -10.0
    assert table.loc["SNR_b0", "Mean"] == 20.0
