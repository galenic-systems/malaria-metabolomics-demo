# Malaria Metabolomics Pipeline — Web App Demonstrator

A research-focused web application that estimates malaria-infection probability from blood metabolomics profiles and explains predictions via SHAP (SHapley Additive exPlanations).

**⚠️ Research Demonstration Only**  
This is NOT a diagnostic tool. The underlying model's honest, rigorously cross-validated accuracy is modest (AUC ~0.5–0.7), and this app's purpose is to present that result *transparently* alongside detailed explanations of which metabolites drove each prediction.

---

## Overview

### What This Does

This app serves a machine-learning pipeline that:
1. **Takes metabolomics input** — a user uploads a blood sample with 220+ metabolite measurements
2. **Applies preprocessing** — PQN normalization, KNN imputation, z-score scaling (same as training)
3. **Predicts infection probability** — uses a Logistic Regression classifier trained on 305 malaria samples
4. **Explains via SHAP** — shows which metabolites drove that specific prediction (per-prediction level)
5. **Displays model insights** — shows which metabolites mattered most across the training data (global level)

### Key Metabolite Features (11 total)

The model uses these 11 metabolites to make predictions:
- 2-hydroxyglutarate
- 3-ureidopropionate
- **biliverdin**
- glycylvaline
- isocitrate
- **kynurenine**
- palmitoylcarnitine (C16)
- **phenylalanine**
- **retinol (Vitamin A)**
- sphingosine 1-phosphate
- **taurine**

(Bolded: candidates flagged in biological review for plausibility assessment)

---

## Honest Performance

### Cross-Validation Results (Leave-One-Dataset-Out)

| Metric | Value |
|--------|-------|
| **Mean AUC** | 0.642 |
| **AUC Range** | 0.50 – 0.70 |
| **Training method** | Leave-One-Dataset-Out (LODO-CV) on 2 cohorts |
| **Model type** | Logistic Regression |

**What this means:**  
- The model is **modestly better than random chance** (0.5), but not reliable enough for clinical use
- Both training cohorts are from the same research group (closer to cross-batch than cross-population validation)
- Extensive hyperparameter tuning confirmed this AUC range is likely the ceiling, not an artifact of under-tuning

**Why we show this:** Transparency about limitations is a feature of this demonstrator, not a bug.

---

## Training Data

| Aspect | Details |
|--------|---------|
| **Data source** | Metabolomics Workbench (African cohorts) |
| **Accessions** | ST001516, ST001517 |
| **Total samples** | 305 (153 infected, 152 non-infected) |
| **Disease** | Malaria (Plasmodium infection) |
| **Random seed** | 42 |

---

## Two Levels of Explainability

### 1. Per-Prediction Explanations (`/predict`)

When a user submits a sample:
- The app computes SHAP values *fresh* for that sample
- Shows "why the model predicted this specific outcome for THIS sample"
- Which metabolites pushed the prediction up/down for THIS patient

### 2. Global Model Insights (`/model-insights`)

Shows what the model learned across ALL 305 training samples:
- Which metabolites mattered most overall
- Training-time knowledge already baked into the artifact
- No per-prediction computation required — serves pre-computed findings

**Both must be displayed with equal weight; never conflate them.**

---

## Project Structure

```
.
├── README.md                        # This file
├── docs/
│   └── bertha-biological-review.md  # Biological plausibility assessment
├── models/
│   ├── malaria_pipeline_v1.pkl      # Pickled artifact (dict w/ preprocessing, model, SHAP background)
│   ├── malaria_pipeline_v1_metadata.json  # Performance metrics & provenance
│   └── sample_data/
│       ├── README.md                # Sample data guide
│       ├── ANSWER_KEY.json          # Expected predictions for samples
│       ├── sample_1_confident_infected_full220.csv
│       ├── sample_1_confident_infected_minimal11.csv
│       ├── sample_2_confident_noninfected_full220.csv
│       ├── sample_2_confident_noninfected_minimal11.csv
│       ├── sample_3_ambiguous_true_infected_full220.csv
│       ├── sample_3_ambiguous_true_infected_minimal11.csv
│       ├── sample_4_ambiguous_true_noninfected_full220.csv
│       └── sample_4_ambiguous_true_noninfected_minimal11.csv
└── specs/
    └── webapp-copilot-brief.md      # Full technical build specification
```

---

## Sample Data

Four real patient profiles are included for testing and validation:

1. **Sample 1** — Confident infected (high confidence prediction)
2. **Sample 2** — Confident non-infected (high confidence prediction)
3. **Sample 3** — Ambiguous, true infected (borderline case)
4. **Sample 4** — Ambiguous, true non-infected (genuine model misclassification — kept intentionally)

Each sample has two versions:
- `*_full220.csv` — All 220 metabolites (for development testing)
- `*_minimal11.csv` — Only the 11 model features (for production input)

See [models/sample_data/README.md](models/sample_data/README.md) for detailed profiles.

---

## Key Design Principles

✅ **Transparency** — Always show honest performance numbers and validation methodology, never a footnote  
✅ **Explainability** — Every prediction must explain *why* (SHAP values)  
✅ **Disclaimers** — "Research only" framing visible on every screen  
✅ **Parity with training** — Preprocessing must exactly match what the training pipeline used  
✅ **Modest claims** — Present modestly accurate results as modestly accurate, not as confident findings  

---

## Biological Review

See [docs/bertha-biological-review.md](docs/bertha-biological-review.md) for:
- Candidate metabolites flagged for plausibility
- Biological justification (or lack thereof) for model predictions
- Direction consistency checks across model types
- Artifacts vs. real biomarkers discussion

---

## Technical Details

### Artifact Structure

The pickled model (`malaria_pipeline_v1.pkl`) contains:
- `preprocessing` — PQN reference, KNN imputer, z-score means/stds
- `all_shared_metabolites` — All 220 metabolite names (preprocessing order)
- `feature_contract` — The 11 metabolites the model actually uses
- `model` — Fitted Logistic Regression classifier
- `shap_background` — Training data (305 × 11) for SHAP background

### Required Libraries

```
scikit-learn==1.9.*
shap==0.51.*
pandas
numpy
```

The pickle was built with scikit-learn 1.9 and shap 0.51.
Pin close to these versions to ensure pickle compatibility.

---

## Installation

### Prerequisites

- **Python 3.14+** (tested on 3.14.6)
- **pip** and **uv** (for fast, reproducible installs)
- **Git**

### Quick Start

```bash
# 1. Navigate to the webapp folder
cd webapp

# 2. Create a Python virtual environment
python3 -m venv venv

# 3. Activate the virtual environment
source venv/bin/activate  # on macOS/Linux
# or
venv\Scripts\activate  # on Windows

# 4. Install uv (if not already installed)
python -m pip install uv

# 5. Install the app and dev dependencies
uv pip install -e '.[dev]'
```

### Notes on Python 3.14 Compatibility

- SHAP (for full explainability) does not yet support Python 3.14 due to llvmlite/numba incompatibility.
- The app runs in **proxy mode** on 3.14, using model coefficients as feature importance instead of SHAP values.
- Both modes (shap and proxy) are honest and included in the API response under `explainability_mode`.
- To use full SHAP explanations, switch to **Python 3.11** or **3.12** and install the `explainability` extra:
  ```bash
  uv pip install -e '.[explainability]'
  ```

---

## Running the Web App

### Development Server

```bash
# From the webapp folder with venv activated:
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Then open your browser to: **http://127.0.0.1:8000**

### Production Deployment (Docker)

```bash
# From the repository root:
docker build -f webapp/Dockerfile -t malaria-metabolomics-app .
docker run -p 8000:8000 malaria-metabolomics-app
```

### Running Tests

```bash
# Run parity tests (validates inference correctness)
cd webapp
source venv/bin/activate
python -m pytest tests/test_parity.py -v
```

### Key Routes

| Route | Method | Purpose |
|-------|--------|----------|
| `/` | GET | Landing page with CSV upload and manual entry forms |
| `/predict` | POST | JSON endpoint for programmatic predictions |
| `/predict-csv` | POST | CSV file upload for batch single-sample prediction |
| `/predict-form` | POST | HTML form submission (manual 11-metabolite entry) |
| `/schema` | GET | Returns the 11 required metabolite names + example row |
| `/health` | GET | Readiness check (returns `{"status": "ok", "model_loaded": true}`) |
| `/model-insights` | GET | Global feature importance from training data (JSON) |
| `/insights` | GET | Rendered HTML page of global model insights |

### Example: Manual JSON Prediction

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "sample": {
      "2-hydroxyglutarate": 123456.0,
      "3-ureidopropionate": 54321.0,
      "biliverdin": 1234.0,
      "glycylvaline": 4321.0,
      "isocitrate": 1111.0,
      "kynurenine": 2222.0,
      "palmitoylcarnitine (C16)": 3333.0,
      "phenylalanine": 4444.0,
      "retinol (Vitamin A)": 5555.0,
      "sphingosine 1-phosphate": 6666.0,
      "taurine": 7777.0
    }
  }'
```

---

## Phase 1 → Phase 2

This is **Phase 1** (malaria proof-of-concept) on public data from other countries.  
The validated *method* here will inform **Phase 2** (Giardia classification on wet-lab Indonesian cohort data).

---

## Getting Help

- **Technical spec** → See [specs/webapp-copilot-brief.md](specs/webapp-copilot-brief.md)
- **Performance details** → See [models/malaria_pipeline_v1_metadata.json](models/malaria_pipeline_v1_metadata.json)
- **Biological context** → See [docs/bertha-biological-review.md](docs/bertha-biological-review.md)
- **Sample data guide** → See [models/sample_data/README.md](models/sample_data/README.md)

---

## Scanning with Graphify

Make sure `.graphifyignore` exists.

Run this in the root folder:
```
graphify .
```

This will create a `graphify-out/` directory and the `graph.json` file.

To create HTML graph, run:
```
graphify cluster-only .
```

To create a HTML report based on `graph.json` file, run:
```
uvx --from graphifyy graphify export callflow-html
```

---

**Built by:** Galenic Systems' R&D Team  
**Date:** July 2026  
**Status:** Research Demonstration (Not for Clinical Use)
