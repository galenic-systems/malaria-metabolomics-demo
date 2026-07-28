from dataclasses import dataclass
from pathlib import Path
import json
import pickle

import numpy as np

try:
    import shap  # type: ignore
except Exception:  # pragma: no cover
    shap = None


ROOT_DIR = Path(__file__).resolve().parents[2]
MODELS_DIR = ROOT_DIR / "models"
ARTIFACT_PATH = MODELS_DIR / "malaria_pipeline_v1.pkl"
METADATA_PATH = MODELS_DIR / "malaria_pipeline_v1_metadata.json"


@dataclass
class AppState:
    artifact: dict
    metadata: dict
    explainer: object | None
    global_insights: dict
    explainability_mode: str


def _direction(value: float) -> str:
    return "increases predicted risk" if value >= 0 else "decreases predicted risk"


def _build_global_insights(artifact: dict) -> dict:
    coefs = artifact["model"].coef_[0]
    bg = artifact["shap_background"]

    if shap is not None:
        explainer = shap.LinearExplainer(artifact["model"], bg)
        global_shap_values = explainer.shap_values(bg)
        mean_abs_vals = np.abs(global_shap_values).mean(axis=0)
        mean_vals = global_shap_values.mean(axis=0)
        metric_name = "mean_abs_shap"
        signed_metric_name = "mean_shap"
    else:
        # Coefficient-weighted standardized magnitude fallback when SHAP
        # is unavailable in the runtime.
        mean_abs_vals = np.abs(coefs)
        mean_vals = coefs
        metric_name = "mean_abs_proxy"
        signed_metric_name = "mean_proxy"

    features = []
    for idx, metabolite in enumerate(artifact["feature_contract"]):
        features.append(
            {
                "metabolite": metabolite,
                metric_name: float(mean_abs_vals[idx]),
                signed_metric_name: float(mean_vals[idx]),
                "direction": _direction(float(mean_vals[idx])),
                "model_coefficient": float(coefs[idx]),
            }
        )

    features.sort(key=lambda x: x[metric_name], reverse=True)

    return {
        "model_type": type(artifact["model"]).__name__,
        "n_training_samples": int(bg.shape[0]),
        "features": features,
        "importance_metric": metric_name,
    }


def load_state() -> AppState:
    with open(ARTIFACT_PATH, "rb") as f:
        artifact = pickle.load(f)

    metadata = json.loads(METADATA_PATH.read_text())

    explainer = None
    explainability_mode = "proxy"
    if shap is not None:
        explainer = shap.LinearExplainer(artifact["model"], artifact["shap_background"])
        explainability_mode = "shap"

    global_insights = _build_global_insights(artifact)

    return AppState(
        artifact=artifact,
        metadata=metadata,
        explainer=explainer,
        global_insights=global_insights,
        explainability_mode=explainability_mode,
    )
