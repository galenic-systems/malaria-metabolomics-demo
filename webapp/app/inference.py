import numpy as np
import pandas as pd


def predict_one(sample_row: pd.Series, artifact: dict) -> tuple[float, np.ndarray]:
    prep = artifact["preprocessing"]
    all_metabs = artifact["all_shared_metabolites"]

    sample_row = pd.to_numeric(sample_row, errors="coerce")
    x = sample_row.reindex(all_metabs)

    x_log = np.log2(x + 1)
    quotient = x_log / prep["pqn_reference"]
    dilution_factor = quotient.median()
    x_norm = x_log / dilution_factor

    x_imputed = pd.Series(
        prep["imputer"].transform(x_norm.values.reshape(1, -1))[0],
        index=all_metabs,
    )

    x_zscored = (x_imputed - prep["zscore_mean"]) / prep["zscore_std"]
    x_selected = x_zscored[artifact["feature_contract"]].values.reshape(1, -1)
    proba = artifact["model"].predict_proba(x_selected)[0, 1]

    return float(proba), x_selected
