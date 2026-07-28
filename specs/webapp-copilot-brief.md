# Web App Build Brief — Malaria Metabolomics Pipeline Demonstrator

**For: GitHub Copilot (agent mode), building in a NEW, separate project folder.**
This document is self-contained — you should not need anything else to start
building, except the two artifact files listed in §1.

---

## 0. What this app is, in one paragraph

This app serves a machine-learning pipeline that estimates malaria-infection
probability from a metabolomics sample, and explains *why* via SHAP. It is a
**research demonstrator, not a diagnostic tool** — the underlying model's honest,
rigorously cross-validated accuracy is modest (AUC ~0.5–0.7), and the app's job is
to present that modest, real result transparently, alongside a clear explanation of
which metabolites drove each prediction. The app's value is in making a validated
*method* inspectable and credible — not in delivering a confident-sounding number.
**Every screen must make the "research only" framing and the honest performance
numbers as visible as the prediction itself — never a footnote.**

The app shows explainability at **two levels**, and they must not be conflated:
1. **Per-prediction** (`/predict`, §6-7): "why did the model say this about THIS
   sample?" — computed fresh for each user submission.
2. **Global / from training** (`/model-insights`, §6-7, NEW): "what did the model
   learn overall from its training data?" — the same kind of finding the research
   notebooks already produced (which metabolites mattered most across all 305
   training samples), served as a static page. This is training-time knowledge,
   already baked into the artifact — the app does not retrain anything to produce
   this, it just runs SHAP once at startup over the bundled training data.

---

## 1. Required input files (copy these from the research repo)

Copy these from `RnD/IPI_metabolomics/models/` (in the separate
`Galenic_virtual_office` repo) into this app's project folder (e.g. `app/models/`):

1. **`malaria_pipeline_v1.pkl`** — a Python pickle containing a `dict` (NOT a single
   sklearn `Pipeline` object — see the exact structure in §2 below).
2. **`malaria_pipeline_v1_metadata.json`** — honest performance numbers and
   provenance; the app must display these, not compute or approximate them.
3. **`sample_data/` (whole folder)** — 4 real patient profiles (CSV) + an answer
   key (`ANSWER_KEY.json`) + a `README.md` explaining each. Use these to build and
   verify the parity test (§3) and as demo/test inputs for the UI. One sample
   (`sample_4_...`) is a genuine misclassification — keep it, it's useful honesty
   material, not something to discard.

If these files are missing or a newer version exists, ask the user (Arie) to
regenerate/provide them — do not attempt to construct a substitute artifact.

---

## 2. The artifact's exact structure (unpickle and inspect if unsure)

`malaria_pipeline_v1.pkl` unpickles to a Python `dict` with these keys:

```python
{
    "version": "1.0.0",
    "preprocessing": {
        "pqn_reference": <pandas.Series>,   # indexed by all_shared_metabolites
        "imputer": <sklearn.impute.KNNImputer>,   # already fitted
        "zscore_mean": <pandas.Series>,     # indexed by all_shared_metabolites
        "zscore_std": <pandas.Series>,      # indexed by all_shared_metabolites
    },
    "all_shared_metabolites": [<str>, ...],   # 220 metabolite names, in order —
                                                # what the imputer/zscore expect
    "feature_contract": [<str>, ...],          # 11 metabolite names — what the
                                                # MODEL actually consumes (a subset
                                                # of all_shared_metabolites)
    "model": <sklearn.linear_model.LogisticRegression>,   # already fitted
    "shap_background": <numpy.ndarray>,        # shape (305, 11) — needed to build
                                                # a shap.LinearExplainer
}
```

**Load it like this:**
```python
import pickle
with open("models/malaria_pipeline_v1.pkl", "rb") as f:
    artifact = pickle.load(f)
```

**Load the metadata sidecar like this:**
```python
import json
metadata = json.loads(open("models/malaria_pipeline_v1_metadata.json").read())
```

Requires `pandas`, `numpy`, `scikit-learn`, and `shap` installed in the app's
environment (same major versions the research repo used: scikit-learn 1.9,
shap 0.51 — pin close to these to avoid pickle-compatibility issues; if unpickling
fails with a version error, ask Arie to re-export the artifact with matching
library versions, don't attempt to hand-patch the pickle).

---

## 3. The ONE rule that makes this app correct (read before writing any inference code)

> **Inference must apply the EXACT preprocessing the training pipeline used, using
> the parameters stored IN THE ARTIFACT — never recomputed from the incoming
> sample.**

If you normalize an uploaded sample against itself (e.g., compute z-score mean/std
from the one uploaded row), predictions will be silently wrong. This is the single
most important correctness property of the whole app. The reference implementation
below is the ground truth — your `/predict` endpoint must reproduce it exactly.

### Reference inference implementation (copy this logic exactly)

```python
import numpy as np
import pandas as pd

def predict_one(sample_row: pd.Series, artifact: dict) -> tuple[float, np.ndarray]:
    """
    sample_row: raw, pre-harmonisation metabolite intensities, indexed by
                metabolite name. May be missing some of all_shared_metabolites.
    Returns: (infection_probability, shap_input_row)
    """
    prep = artifact["preprocessing"]
    all_metabs = artifact["all_shared_metabolites"]

    # 1. Align to the full 220-metabolite contract. Missing metabolites become
    #    NaN, which KNNImputer will fill using the FITTED imputer (fitted on
    #    training data, not on this sample).
    x = sample_row.reindex(all_metabs)

    # 2. log2 transform (stateless)
    x_log = np.log2(x + 1)

    # 3. PQN normalisation using the STORED reference (not recomputed)
    quotient = x_log / prep["pqn_reference"]
    dilution_factor = quotient.median()
    x_norm = x_log / dilution_factor

    # 4. Impute using the FITTED imputer (learned from training data)
    x_imputed = pd.Series(
        prep["imputer"].transform(x_norm.values.reshape(1, -1))[0],
        index=all_metabs,
    )

    # 5. Z-score using the STORED mean/std (not recomputed from this sample)
    x_zscored = (x_imputed - prep["zscore_mean"]) / prep["zscore_std"]

    # 6. Select only the 11 features the model actually uses
    x_selected = x_zscored[artifact["feature_contract"]].values.reshape(1, -1)

    # 7. Predict
    proba = artifact["model"].predict_proba(x_selected)[0, 1]
    return float(proba), x_selected
```

### SHAP explanation (build the explainer once at startup, reuse it)

```python
import shap

# Build ONCE at app startup, not per-request (it's a bit expensive):
explainer = shap.LinearExplainer(artifact["model"], artifact["shap_background"])

# Per-request, reuse `x_selected` from predict_one() above:
shap_values = explainer.shap_values(x_selected)[0]   # shape (11,)
# Pair with artifact["feature_contract"] for metabolite names, and with
# x_selected[0] for direction (positive SHAP = pushes toward "infected").
```

### ★ Parity test — write this FIRST, before any UI

Real sample data + a pre-computed answer key are provided in `sample_data/` (copy
this folder from the research repo's `models/sample_data/` alongside the artifact —
see §1). It contains:
- 4 real patient profiles, as CSVs, both full (220 metabolites, with realistic
  missing values) and minimal (11 metabolites, the `feature_contract`) variants.
- `ANSWER_KEY.json` — the exact expected `predicted_probability` for each sample,
  computed with the reference `predict_one()` implementation.
- `README.md` — explains each sample, including one (`sample_4`) that is a genuine
  misclassification (real non-infected patient predicted as infected, ~0.501) —
  keep this one in your test suite deliberately, it demonstrates the model's honest
  limitations rather than something to "fix."

Before building anything else, write a test that:
1. Loads the artifact.
2. Loads each of the 4 sample CSVs (both full220 and minimal11 variants should
   produce the SAME prediction for the same underlying sample — the extra
   metabolites in the full220 file besides the 11 in `feature_contract` only feed
   the imputer, not the model directly, so predictions should match closely; exact
   match only expected between minimal11 and the true underlying values).
3. Runs each through `predict_one()`.
4. Asserts each output matches `ANSWER_KEY.json`'s `expected_predicted_probability`
   within float tolerance (~1e-4 is reasonable given CSV round-tripping; the
   research notebook's own reload-from-disk parity check achieved ~1e-9 in-memory).

If this test doesn't pass closely (i.e., predictions are wildly different, not just
floating-point noise), STOP and do not proceed to build UI — the whole app is wrong
if this is wrong, no matter how good it looks.

---

## 4. Tech stack (confirmed — do not substitute without asking)

- **Backend: Python FastAPI.** Load the artifact **once at app startup** (e.g. in a
  lifespan/startup event), store it in app state, reuse across all requests. Never
  reload the pickle per-request — it's slow and pointless (nothing about it changes).
- **Frontend: htmx + Alpine.js**, server-rendered Jinja2 templates. No SPA build
  step. htmx handles form submission and swaps in the result fragment; Alpine
  handles small local interactivity (e.g. toggling between CSV-upload and
  manual-entry modes) without a page reload.
- **Charts: Apache ECharts** (via CDN), for the SHAP bar chart — see the
  integration pattern below.
- **Database: NONE.** No user accounts, no saved history, no persistence in this
  version. The artifact file is the only state the app needs. Do not add a database
  speculatively.
- **Packaging:** a single Dockerfile bundling the app + the two artifact files, so
  it's portable and reproducible.

### htmx + ECharts integration pattern (use this, don't reinvent it)

htmx swaps in server-rendered HTML fragments; ECharts needs a live DOM node plus a
JS `init()` call, which a plain HTML swap does not trigger automatically. Fire chart
initialization from Alpine's `x-init`, scoped to the newly-swapped container, with
SHAP data embedded as JSON in that same fragment:

```html
<!-- server-rendered fragment returned by POST /predict via htmx -->
<div id="shap-chart" style="height:400px"
     x-data
     x-init="renderShapChart($el, {{ shap_values_json | safe }})">
</div>
```
```js
// static/charts.js
function renderShapChart(el, data) {
  const chart = echarts.init(el);
  chart.setOption({
    xAxis: { type: 'value' },
    yAxis: { type: 'category', data: data.map(d => d.metabolite) },
    series: [{
      type: 'bar',
      data: data.map(d => ({
        value: d.shap_value,
        itemStyle: { color: d.shap_value > 0 ? '#d62728' : '#1f77b4' }
      }))
    }],
  });
}
```
No React/Vue reactivity needed — `x-init` just runs JS once when the element
appears, which is exactly what an htmx-swapped fragment requires.

---

## 5. Input handling

### Two input modes
- **CSV upload** (primary): one row = one sample, columns = metabolite names +
  raw intensities (non-negative floats). Same format as the research pipeline's
  raw feature matrix — NOT pre-normalized, the app's `predict_one()` does that.
- **Manual entry** (secondary/demo): a form pre-populated with the **11 required
  metabolite names** (`artifact["feature_contract"]`), for teaching/demo purposes.
  Note: even in manual-entry mode, `predict_one()` still needs values for
  imputation to work correctly against all 220 `all_shared_metabolites` — decide
  with Arie whether manual entry should also expose all 220 fields (unwieldy) or
  only the 11 used features with the rest defaulted to NaN-for-imputation (simpler,
  recommended — the imputer will fill the other 209 from the KNN model).

### Missing-feature policy — must be explicit in the UI, never silent
- If required feature-contract metabolites (the 11) are missing from an uploaded
  sample, **tell the user which ones**, and refuse to predict if too many are
  missing (recommend: refuse if any of the 11 `feature_contract` metabolites are
  missing; the other ~209 informational metabolites can be missing freely since
  they only feed the imputer for the ones that matter less directly).
- **Never silently fabricate a complete row.** Confidently-wrong output is the
  worst failure mode here.

### Validation
- Reject non-numeric values, negative intensities, empty files.
- Detect and reject/warn on wrong orientation (metabolites as rows instead of
  columns — check if the header row looks like sample IDs vs. metabolite names).

---

## 6. API specification

### `POST /predict`
Accepts either a JSON body or a multipart CSV upload.

JSON request:
```json
{ "sample": { "2-hydroxyglutarate": 123456.0, "kynurenine": 98765.0, "...": "..." } }
```

Response:
```json
{
  "prediction": "infected",
  "probability": 0.62,
  "confidence_note": "Research demonstration only — model AUC on held-out cohorts was 0.50-0.70. This number reflects the model's output, not a clinical-grade estimate.",
  "missing_features": [],
  "explanation": {
    "top_contributors": [
      { "metabolite": "kynurenine", "shap_value": 0.31, "direction": "increases predicted risk" },
      { "metabolite": "palmitoylcarnitine (C16)", "shap_value": -0.22, "direction": "decreases predicted risk" }
    ]
  },
  "model_metadata": {
    "version": "1.0.0",
    "model_type": "LogisticRegression",
    "trained_on": ["ST001516", "ST001517"],
    "honest_auc_range": [0.50, 0.70],
    "caveat": "Both training cohorts are from the same research group — this is closer to cross-batch than cross-population validation."
  },
  "disclaimer": "Research demonstration only. NOT a diagnostic tool. Not validated on an independent population."
}
```
Populate `model_metadata`, `honest_auc_range`, `caveat`, and `disclaimer` DIRECTLY
from `malaria_pipeline_v1_metadata.json` — do not hardcode these strings separately
from the metadata file, so they can't drift out of sync.

### `GET /health`
Returns `{"status": "ok", "model_version": "...", "model_loaded": true}`.

### `GET /schema`
Returns `artifact["feature_contract"]` (the 11 required metabolite names) plus an
example row, so the frontend can build the manual-entry form and users can prepare
valid CSVs.

### `GET /model-insights` (NEW — global findings from training, not per-prediction)
There are two distinct kinds of "explainability" this app can show, and they answer
different questions — don't conflate them:
- **Per-prediction SHAP** (`/predict`'s `explanation` field, §6 above): "why did the
  model say THIS about THIS ONE sample?"
- **Global model insights** (this endpoint): "what did the model learn overall,
  across all 305 training samples?" — i.e., the findings from the research/training
  phase (notebooks 04-06), independent of any single new prediction.

Compute this ONCE at app startup (it doesn't depend on user input — cache it):
```python
# at startup, after loading the artifact:
explainer = shap.LinearExplainer(artifact["model"], artifact["shap_background"])
global_shap_values = explainer.shap_values(artifact["shap_background"])  # shape (305, 11)
mean_abs_shap = np.abs(global_shap_values).mean(axis=0)   # shape (11,) — overall importance
mean_shap = global_shap_values.mean(axis=0)               # shape (11,) — overall direction
```
Response:
```json
{
  "model_type": "LogisticRegression",
  "n_training_samples": 305,
  "features": [
    {
      "metabolite": "retinol (Vitamin A)",
      "mean_abs_shap": 0.41,
      "mean_shap": 0.18,
      "direction": "increases predicted risk",
      "model_coefficient": 1.21
    }
  ],
  "note": "These rankings come from the training data used to build this model (2 public malaria cohorts, ST001516/ST001517) -- not from any individual prediction. See /predict for per-sample explanations. A biological review of these candidate metabolites by a domain expert is documented separately in the research repository (docs/bertha-biological-review.md) and is NOT reproduced here; do not present this list as clinically validated."
}
```
Sort `features` by `mean_abs_shap` descending. Include `model_coefficient` from
`artifact["model"].coef_[0]` (paired with `artifact["feature_contract"]` by index) —
it's a second, independent view of feature importance/direction that a technical
visitor may find informative alongside SHAP.

---

## 7. Frontend UX

1. **Landing / input screen:**
   - Prominent, permanent disclaimer banner: *"Research demonstration only. Not a
     medical diagnostic. Not validated on an independent population."*
   - CSV upload zone + link to a downloadable template (from `/schema`).
   - Toggle (Alpine) to manual-entry form for the 11 feature-contract metabolites.
2. **Result screen** (htmx-swapped fragment):
   - The probability, shown as a plain number with the `confidence_note` directly
     beside it — not a bare "97% positive" style claim.
   - **SHAP bar chart** (ECharts, §4) — the app's most important, differentiating
     screen. Colour bars by direction (increases/decreases risk). This is the
     PER-PREDICTION explanation (this one sample only).
   - Missing-features warning, if any.
   - Model metadata block (version, training accessions, honest AUC range, caveat)
     — pulled directly from the metadata JSON.
   - The disclaimer banner, still visible.
3. **"Model Insights" page** (NEW — a separate nav item/route, e.g. `/insights`,
   calling `GET /model-insights` from §6):
   - Shows the GLOBAL findings from training — a bar chart (same ECharts pattern as
     the per-prediction one) of all 11 metabolites ranked by overall importance
     (`mean_abs_shap`), coloured by overall direction.
   - Clearly labelled as distinct from a per-sample result — e.g. a header like
     "What did the model learn from its training data? (independent of any single
     prediction below)".
   - Include the model choice rationale from the metadata file (why Logistic
     Regression was chosen over XGBoost/Random Forest) — this is good "show your
     work" content for a research-demonstrator app.
   - Do NOT reproduce Bertha's biological review conclusions here (that's a
     separate, evolving expert-review document in the research repo, not app
     content) — just show the computational findings (importance/direction), not
     any biological interpretation of them.
   - This page has no user input — it's static per app deployment (until the
     artifact version changes), so it's a good candidate for server-side caching.

Keep it functionally clean over polished — the author is an experienced fullstack
engineer and can extend styling later; correctness and honesty of what's displayed
matters far more than visual design for v1.

---

## 8. Testing checklist

1. **★ Parity test (§3) — write and pass this before anything else.**
2. Input validation: malformed CSV, missing feature-contract metabolites, wrong
   orientation, non-numeric/negative values.
3. `/health` and `/schema` return correctly.
4. Artifact loads once at startup; verify (e.g. via a log line or a startup-time
   counter) that it is NOT reloaded per-request.
5. SHAP explainer builds once at startup and is reused (same reasoning as the model).

---

## 9. Deployment

- Single Dockerfile: Python base image, app code, `models/` directory with the two
  artifact files baked in or mounted as a volume (your choice — document whichever
  you pick).
- No GPU needed — inference on this model is near-instant on CPU.
- Log the artifact version on startup so it's visible which model is running.

---

## 10. Explicit non-goals for this version

- No user accounts, saved prediction history, or database.
- No raw mass-spectrometry file ingestion (input is already-quantified data).
- No real clinical-validation workflow — this is a research/portfolio demonstrator.
- No multi-model selector — there is exactly one artifact, `malaria_pipeline_v1`.
  (A future Phase 2 Giardia model, if it materializes, would be a v2 addition with
  its own artifact and a model-selection UI — out of scope now.)

---

## 11. If anything here is ambiguous or seems wrong

This brief was written from a real, executed research pipeline
(`RnD/IPI_metabolomics/notebooks/01`–`06`), not from a hypothetical design. If the
artifact's actual structure (§2) doesn't match what you find when you unpickle it,
**trust the actual pickle contents, and flag the mismatch to Arie** — this document
may be slightly stale relative to a re-exported artifact. Do not guess at a fix to
a structural mismatch; ask.

*— Prepared by Arie with Damon (AI advisor), 2026-07-26. Supersedes the earlier,
more abstract `webapp-prd.md` for actual implementation — that document's
reasoning (why FastAPI, why htmx, why no DB) is still valid background reading, but
this brief reflects the artifact as it was actually built.*
