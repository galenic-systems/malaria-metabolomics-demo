from contextlib import asynccontextmanager
import json
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, Request, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from app.inference import predict_one
from app.state import load_state


APP_ROOT = Path(__file__).resolve().parents[1]
STATIC_DIR = APP_ROOT / "static"
TEMPLATES_DIR = APP_ROOT / "templates"


def _risk_direction(shap_value: float) -> str:
    return "increases predicted risk" if shap_value >= 0 else "decreases predicted risk"


def _linear_proxy_contributions(x_selected, coefs):
    row = x_selected[0]
    return row * coefs


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.loaded = load_state()
    yield


app = FastAPI(title="Malaria Metabolomics Demo", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))


@app.get("/", response_class=HTMLResponse)
def index(request: Request):
    schema = app.state.loaded.artifact["feature_contract"]
    return templates.TemplateResponse(
        request,
        "index.html",
        {
            "feature_contract": schema,
            "metadata": app.state.loaded.metadata,
        },
    )


@app.get("/health")
def health():
    metadata = app.state.loaded.metadata
    return {
        "status": "ok",
        "model_version": metadata.get("model_version", "unknown"),
        "model_loaded": True,
    }


@app.get("/schema")
def schema():
    feature_contract = app.state.loaded.artifact["feature_contract"]
    return {
        "feature_contract": feature_contract,
        "example_row": {k: 12345.0 for k in feature_contract},
    }


@app.get("/model-insights")
def model_insights():
    metadata = app.state.loaded.metadata
    insights = app.state.loaded.global_insights
    return {
        **insights,
        "explainability_mode": app.state.loaded.explainability_mode,
        "note": (
            "These rankings come from training data used to build this model, "
            "not from any individual prediction."
        ),
        "model_choice_rationale": metadata.get("model_choice_rationale", ""),
    }


@app.get("/insights", response_class=HTMLResponse)
def insights_page(request: Request):
    payload = model_insights()
    return templates.TemplateResponse(
        request,
        "insights.html",
        {
            "insights": payload,
            "metadata": app.state.loaded.metadata,
            "features_json": json.dumps(payload["features"]),
        },
    )


@app.post("/predict")
async def predict_json(request: Request):
    try:
        payload = await request.json()
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Invalid JSON body") from exc

    sample = payload.get("sample")
    if not isinstance(sample, dict):
        raise HTTPException(status_code=400, detail="Body must include sample object")

    return _predict_from_mapping(sample)


@app.post("/predict-csv", response_class=HTMLResponse)
async def predict_csv(request: Request, file: UploadFile = File(...)):
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Empty file")

    try:
        df = pd.read_csv(pd.io.common.BytesIO(content))
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Malformed CSV") from exc

    if df.empty:
        raise HTTPException(status_code=400, detail="CSV has no rows")

    sample = df.iloc[0].to_dict()
    response = _predict_from_mapping(sample)
    feature_contract = app.state.loaded.artifact["feature_contract"]

    return templates.TemplateResponse(
        request,
        "partials/prediction_result.html",
        {
            "result": response,
            "metadata": app.state.loaded.metadata,
            "shap_json": json.dumps(response["explanation"]["top_contributors"]),
            "input_values": {f: sample[f] for f in feature_contract if f in sample},
        },
    )


@app.post("/predict-form", response_class=HTMLResponse)
async def predict_form(request: Request):
    form = await request.form()
    sample = {k: v for k, v in form.items()}
    response = _predict_from_mapping(sample)
    feature_contract = app.state.loaded.artifact["feature_contract"]
    return templates.TemplateResponse(
        request,
        "partials/prediction_result.html",
        {
            "result": response,
            "metadata": app.state.loaded.metadata,
            "shap_json": json.dumps(response["explanation"]["top_contributors"]),
            "input_values": {f: sample[f] for f in feature_contract if f in sample},
        },
    )


def _predict_from_mapping(sample: dict):
    artifact = app.state.loaded.artifact
    metadata = app.state.loaded.metadata

    feature_contract = artifact["feature_contract"]
    missing_features = [f for f in feature_contract if f not in sample]
    if missing_features:
        raise HTTPException(
            status_code=400,
            detail={
                "message": "Missing required features",
                "missing_features": missing_features,
            },
        )

    values = pd.Series(sample)
    values = pd.to_numeric(values, errors="coerce")

    if values.isna().all():
        raise HTTPException(status_code=400, detail="No numeric values found")

    if (values.dropna() < 0).any():
        raise HTTPException(status_code=400, detail="Negative intensities are invalid")

    proba, x_selected = predict_one(values, artifact)
    if app.state.loaded.explainer is not None:
        shap_values = app.state.loaded.explainer.shap_values(x_selected)[0]
        explainability_mode = "shap"
    else:
        shap_values = _linear_proxy_contributions(x_selected, artifact["model"].coef_[0])
        explainability_mode = "proxy"

    contributors = []
    for idx, metabolite in enumerate(feature_contract):
        val = float(shap_values[idx])
        contributors.append(
            {
                "metabolite": metabolite,
                "shap_value": val,
                "direction": _risk_direction(val),
            }
        )
    contributors.sort(key=lambda item: abs(item["shap_value"]), reverse=True)

    pred_label = "infected" if proba >= 0.5 else "non-infected"

    honest = metadata.get("honest_performance", {})
    result = {
        "prediction": pred_label,
        "probability": proba,
        "confidence_note": (
            "Research demonstration only — model AUC on held-out cohorts was "
            f"{honest.get('auc_range', [0.5, 0.7])[0]:.2f}-{honest.get('auc_range', [0.5, 0.7])[1]:.2f}. "
            "This number reflects the model's output, not a clinical-grade estimate."
        ),
        "missing_features": [],
        "explanation": {
            "top_contributors": contributors,
            "mode": explainability_mode,
        },
        "model_metadata": {
            "version": metadata.get("model_version"),
            "model_type": metadata.get("model_type"),
            "trained_on": metadata.get("training_data", {}).get("accessions", []),
            "honest_auc_range": honest.get("auc_range", [0.5, 0.7]),
            "caveat": honest.get("caveat", ""),
        },
        "disclaimer": metadata.get(
            "disclaimer",
            "Research demonstration only. NOT a diagnostic tool. Not validated on an independent population.",
        ),
    }
    return result


@app.exception_handler(HTTPException)
async def custom_http_exception_handler(_: Request, exc: HTTPException):
    return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail})
