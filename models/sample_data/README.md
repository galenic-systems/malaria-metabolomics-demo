# Sample Patient Profiles for Web App Testing

Four real patient samples (from the actual research data, not synthetic), chosen to
cover the model's full range of behavior — including one it gets **wrong**. Copy
these into your web app repo to use as test/demo inputs.

## Files

For each of the 4 samples, two CSV variants:
- **`..._full220.csv`** — all 220 metabolites the harmonisation pipeline expects.
  Use this to test the **CSV upload** path, including realistic missing values
  (these files contain real NaNs, 10-25 out of 220 — exactly what the imputer is
  built to handle).
- **`..._minimal11.csv`** — only the 11 metabolites the model actually uses
  (`feature_contract`). Use this to test the **manual-entry** form path, or as a
  minimal smoke test.

Plus:
- **`batch_all4_full220.csv`** — all 4 samples in one file (multi-row), for testing
  batch-style CSV upload if you build that.
- **`ANSWER_KEY.json`** — what the model actually predicts for each sample (see
  below), computed with the exact reference `predict_one()` logic from
  `notebooks/06_finalize_artifact.ipynb` Cell 8. **Use this to verify your app's
  parity test (webapp-copilot-brief.md §3)** — your app's `/predict` output for
  each sample must match these numbers within float tolerance.

## The four samples

| File prefix | Source | True label | Model predicts | Correct? |
|---|---|---|---|---|
| `sample_1_confident_infected` | ST001516 / PAG161_Inf | infected | **0.999999** (infected) | ✅ |
| `sample_2_confident_noninfected` | ST001516 / PAG163_NonInf | non-infected | **0.000232** (non-infected) | ✅ |
| `sample_3_ambiguous_true_infected` | ST001517 / PAM268_Inf | infected | **0.505032** (infected) | ✅ (barely) |
| `sample_4_ambiguous_true_noninfected` | ST001517 / PAM332_NonInf | non-infected | **0.501018** (infected) | ❌ **wrong** |

### Why sample 4 is included deliberately

It's a genuine misclassification — a real non-infected patient the model predicts as
infected, right at the decision boundary (0.50). **Don't treat this as a bug to
fix or hide.** It's honest, useful demo material: it visibly demonstrates what
"modest AUC" (0.50–0.70, see `malaria_pipeline_v1_metadata.json`) actually looks
like in practice — the model is not reliable at the margin, and this is a concrete,
real example of that, not an abstract caveat. Consider using it explicitly in a demo
to show the disclaimer is not just boilerplate.

Samples 1 and 2 are useful for showing the app "working" in the confident cases;
sample 3 shows a correct-but-barely-confident call; sample 4 shows an incorrect
call. Together they give an honest tour of the model's actual behavior across its
full confidence range — don't cherry-pick only the confident, correct ones for demos
or screenshots.

## Regenerating these files

If the artifact (`models/malaria_pipeline_v1.pkl`) is ever retrained/re-exported,
regenerate this sample data from the same source parquet files
(`data/processed/ST001516_X.parquet`, `data/processed/ST001517_X.parquet`) using the
same selection logic (confident-infected / confident-non-infected / two
near-0.5-boundary cases) so the answer key stays consistent with whatever model
version is current.
