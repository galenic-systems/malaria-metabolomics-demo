# Phase 1 Candidate Metabolites (Malaria)
## For Bertha's Review

*Prepared: 2026-07-25*

## In plain terms, before the details

We built a computer program that looks at a blood sample's chemical profile
(metabolites) and tries to guess whether the person has malaria. We tested it the
strict way — training it on one group of patients and checking it on a completely
different group it had never seen, then doing the reverse — to make sure it isn't
just memorizing one hospital's data.

**The honest result: the program's guesses are only modestly better than a coin
flip.** Not useless, but not something anyone should trust as a real test yet.

Along the way, the program also told us *which chemicals it was paying attention to*
when making its guesses — think of it as the program "showing its work." That list
of chemicals is what we need **your** medical/biological judgment on: do any of
them make sense as something the body would produce in response to a malaria
infection? Or do some look more like they reflect diet, or something unrelated to
the disease?

**This is not a finished study.** It is a first pass, on public data from other
countries, meant to build and test the *method*. Your read on the chemical list
below is exactly the missing piece that would tell us whether this is worth pursuing
further — including for our own Giardia project (Phase 2).

You do not need to read any code or run anything to review this — everything
below is just tables, plain descriptions, and a few images.

---

*This is the handoff from the computational side (Arie + Damon, the AI advisor) to the biological/clinical side (Bertha). Everything below is a candidate for your judgment — nothing here is a claimed finding until you've weighed in.*

**What we need from you:** for each candidate metabolite, your read on:

(1) biological plausibility for host response to *Plasmodium* (malaria) infection, 

(2) whether the direction (raises/lowers apparent infection signal) matches known biology, and

(3) anything that looks like an artifact rather than biology (e.g. a diet/supplement marker, not a disease marker).

---

## 1. The one-paragraph context you need

We built an ML pipeline (not yet a paper) that classifies malaria-infected vs.
non-infected using serum/plasma metabolomics from two independent public cohorts.

We validated it with **Leave-One-Dataset-Out cross-validation (LODO-CV)** — train on
one cohort, test on the completely unseen other cohort, then swap — which is a
strict test of whether a signal generalises beyond one lab/batch. **The classifier's
performance was modest** (AUC ~0.50–0.65, barely to moderately better than a coin
flip).

We then used SHAP to ask the classifier "which metabolites did you rely on?"
and that's the list below. **Because the classifier itself is only modestly
accurate, please treat this list as a hypothesis-generation starting point, not a
validated biomarker panel.** Your review is exactly what would separate real signal
from noise the model latched onto.

---

## 2. Two different ways we looked for "robust" candidates

These different ways, they don't fully agree.

- **View A** = consistent across folds — does the same metabolite show up whether ST001516 or ST001517 was the test set? (Only 3 metabolites passed, and 2 of those flipped direction — weak.)
- **View B** = consistent across model types, within one fold — do Logistic Regression and XGBoost (computed independently) agree on the same metabolite? (Stronger in fold ST001517: 8/10 agreed.)

We checked robustness two ways, and they told somewhat different stories. Please see
both rather than just the headline number — I don't want to oversell one view.

### View A

View A is consistent across BOTH folds (the same metabolite ranks high whether ST001516 or ST001517 was held out as the test set).

Only **3 metabolites** cleared this bar:

| Metabolite | Fold ST001516 (LR) | Fold ST001517 (XGBoost) | Consistent direction? |
|---|---|---|---|
| **biliverdin** | ↑ increases risk (weak, SHAP≈0.03) | ↓ decreases risk (weak, SHAP≈−0.05) | ❌ **flips** |
| **gamma-glutamylphenylalanine** | ↓ decreases risk (moderate, SHAP≈−0.66) | ↑ increases risk (weak, SHAP≈0.21) | ❌ **flips** |
| **retinol (Vitamin A)** | ↑ increases risk (weak, SHAP≈0.25) | ↑ increases risk (very weak, SHAP≈0.01) | ✅ agrees, but both weak |

**Honest caveat we want to flag ourselves, not hide:**

Appearing on both lists mostly
means these metabolites weren't crowded out of the top 20 — it does **not** mean a
strong, consistent signal. Two of three actually **flip direction** between folds,
and all three have small SHAP magnitudes relative to the top performers in View B
below. We'd rather you see this plainly than have "consistent across folds" sound
more impressive than it is.

### View B

View B is consistent across BOTH model types (an **independent linear** model and a **tree-based model** agree, within the *SAME* fold)

This is a different and arguably more meaningful check: XGBoost and Logistic
Regression are mathematically very different, so if both — computed completely
independently — point to the same metabolite, that's a stronger signal within that
fold, even if it doesn't carry to the other fold.

**Fold ST001517 (test set)** — 8 of the top 10 metabolites were agreed on by both
models. The five strongest, all cross-model-agreed:

| Metabolite | Direction | Strength (mean [SHAP]) |
| ---------- | --------- | ---------------------- |
| **2-hydroxyglutarate** | ↑ increases risk | 1.02 (highest in this fold) |
| **palmitoylcarnitine (C16)** | ↓ decreases risk | 0.95 |
| **kynurenine** | ↑ increases risk | 0.86 |
| **3-ureidopropionate** | ↓ decreases risk | 0.77 |
| **7-methylguanine** | ↑ increases risk | 0.67 |

**Fold ST001516 (test set)** — only 3 of the top 10 were cross-model-agreed (weaker
signal here). The strongest overall (by either model) was:

| Metabolite | Direction | Strength (mean [SHAP]) |
| ---------- | --------- | ---------------------- |
| **alpha-tocopherol (Vitamin E)** | ↑ increases risk | 3.93 (highest of any metabolite, either fold) |
| N-acetylmethionine sulfoxide | ↓ decreases risk | 2.77 (not cross-model-agreed) |
| cystine | ↑ increases risk | 2.15 (not cross-model-agreed) |
| **beta-cryptoxanthin** | ↓ decreases risk | 2.08 (cross-model-agreed) |
| **cysteine** | ↓ decreases risk | 1.70 (cross-model-agreed) |

**Our read (please correct us):**

Fold ST001517's list — 2-hydroxyglutarate,
palmitoylcarnitine, kynurenine — looks more biologically "clean" to a
non-specialist eye (kynurenine especially is a known inflammation/immune-activation
marker in infectious disease broadly).

Fold ST001516's top hits
(alpha-tocopherol/Vitamin E, beta-cryptoxanthin — a carotenoid) look more like
**diet/nutritional status markers** than infection markers, which makes us wonder if
that fold's model partly learned a dietary or demographic confound rather than pure
infection biology.

This is exactly the kind of judgment call we need your expertise
for — we can see the numbers, we can't independently judge if it's a diet artifact.

---

## 3. Full candidate table

The complete top-20-per-fold list can be seen [here](https://docs.google.com/spreadsheets/d/1WvtDOm4ikKTMbAsBVi8rHUrD1wA3etG0ODyM-t2SGSI/edit?gid=201295434#gid=201295434)

Source: `results/shap_candidate_biomarkers.csv`. **How to read each row and column:**

| Column | What it means | How it helps your judgment |
|---|---|---|
| `held_out_test_fold` | Which cohort was kept unseen for this row's numbers (ST001516 or ST001517) | Tells you which of the two "experiments" this row comes from — compare the same metabolite across both fold values to check View A (fold consistency) |
| `explained_model` | Which model (Logistic Regression or XGBoost) produced this row's SHAP values | The two folds happened to be explained by different model types — a difference in this column is expected, not an error |
| `metabolite` | The chemical name | The thing you're judging biologically |
| `mean_abs_shap` | How *strongly*, on average, this metabolite pushed predictions (ignoring direction) — this is the ranking/sort column | **Higher = the model leaned on it more.** Use this to prioritize which candidates deserve your attention first; very low values (e.g. <0.1) are marginal and probably not worth deep scrutiny |
| `mean_shap` | The *signed* average push — positive means it pushed toward "infected," negative toward "non-infected" | Tells you the direction *and* — combined with `mean_abs_shap` — whether that direction is a strong, confident push or a weak, borderline one |
| `direction` | Plain-English version of `mean_shap`'s sign ("increases/decreases infection risk") | Compare this to what you'd expect biologically — a mismatch (e.g. a known inflammation marker showing "decreases risk") is worth flagging as suspicious |
| `cross_model_agreement` | `True` if this metabolite was *also* in the other model's top-10 for the **same fold** (View B check) | `True` = two independently-computed methods agree it matters — a stronger, more trustworthy signal. `False` doesn't mean it's wrong, just less corroborated |

**A practical way to scan it:** sort by `mean_abs_shap` within each fold, look at the top 5-10, check `direction` against your biological knowledge, and give extra weight to rows where `cross_model_agreement` is `True`. A metabolite that's high-ranked, direction-plausible, *and* cross-model-agreed in **both** folds is about as strong a candidate as this dataset can produce.

### Supporting figures (in `results/`):

- `shap_summary_ST001516.png`, `shap_summary_ST001517.png` — beeswarm plots, one per
  fold. Each row is a metabolite; each dot is one patient sample; position shows
  push toward infected (right) or non-infected (left); colour shows whether that
  patient's level of the metabolite was high (red) or low (blue).

![plot1](../results/shap_summary_ST001516.png)
![plot2](../results/shap_summary_ST001517.png)

- `shap_dependence_ST001516.png`, `shap_dependence_ST001517.png` — a closer look at
  the single top metabolite per fold.

![plot3](../results/shap_dependence_ST001516.png)
![plot4](../results/shap_dependence_ST001517.png)

---

## 4. Specific questions for you

1. **Biliverdin** (heme/haemoglobin breakdown product) — plausible for malaria given
   red blood cell destruction, but its direction flipped between our two folds. Is
   there a known reason biliverdin could go either direction depending on infection
   stage/severity, or does the flip suggest we shouldn't trust this one?
2. **Kynurenine** (fold ST001517, strong, cross-model-agreed) — this is a
   tryptophan-pathway/inflammation marker in several infectious diseases. Does it
   have documented relevance in malaria specifically?
3. **Alpha-tocopherol (Vitamin E) and beta-cryptoxanthin** (fold ST001516, very
   strong) — these read to us as diet/nutritional-status markers rather than
   infection markers. Could differing dietary patterns between the two study cohorts
   be confounding this fold's model? If so, should we treat fold ST001516's top
   hits with extra suspicion?
4. Are there any metabolites conspicuously **absent** from either list that you'd
   have expected to see for malaria host response (e.g. specific lipid or amino
   acid classes)? Their absence might be informative too (or might mean they weren't
   measured/well-annotated in these datasets — worth distinguishing).
5. Given the modest AUC and the fold-to-fold inconsistency shown above — does this
   still feel like a reasonable proof-of-concept methods contribution to you, or
   does it change how you'd want Phase 1 framed/positioned?

---

## 5. What happens next, depending on your read

- If some candidates look biologically solid → they go into the paper's Results
  with your interpretation, and into Phase 2's hypothesis list for the wet-lab
  Giardia cohort (do the same host-response pathways show up there?).
- If the diet/confound concern in fold ST001516 seems real → we may want to note
  that as a specific limitation (something like "results may be sensitive to
  unmeasured dietary covariates") rather than treating both folds' outputs
  symmetrically.
- Either way, this review is what turns a list of numbers into something we can
  defend in front of a reviewer — that's exactly why it matters more than the SHAP
  computation itself.

*— Prepared by Arie with Damon (AI advisor). Source notebook:
`notebooks/05_explainability_shap.ipynb`. Companion docs: `project-status.md`,
`paper-concepts-checklist.md`.*
