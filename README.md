# Frozen LLM Embeddings Need Not Beat TF-IDF for Cuisine Classification from Ingredient Lists

COMP 345 (Fall 2026) term project.

| Member | NetID |
| --- | --- |
| Ruoyu Gu | rg186 |

We predict one of 20 cuisines from a recipe's ingredient list (Kaggle *What's
Cooking*, 39,774 labelled recipes) and ask whether a **frozen foundation-model
embedding** (`gemini-embedding-001`, 768-d, called through the Gemini API) is a
better input to a linear softmax classifier than classical **TF-IDF**, and
whether the two are complementary (probability fusion and feature fusion).

**Quick start (no API key, about one second):**

```powershell
python results.py                     # prints every core table of the report
python predict.py --random 3          # live inference on held-out recipes
python predict.py --ingredients "fish sauce, lime juice, rice vinegar, sugar, garlic, hot chili"
```

## Main findings

1. **Preregistered study (Adam probe, raw inputs).** At 100% training, TF-IDF
   macro-F1 0.705 vs Gemini 0.646; paired group-bootstrap difference
   -0.059 [-0.065, -0.052]. The hypothesis "Gemini does not beat TF-IDF by
   >= 0.02" is supported. Feature fusion is best (0.725).
2. **Why does Gemini trail TF-IDF?** Five post-hoc experiments
   (`scripts/why_embeddings.py`) show the gap is a *probe-conditioning* effect,
   not missing information. Gemini's cuisine signal lives in coordinates of
   scale ~0.01 (average per-coordinate SD 0.009; 81% of the average squared
   norm is one shared direction, which the bias absorbs), so a fixed
   weight-decay grid and a fixed Adam budget leave the probe badly under-fit.
   Fitting the same linear model to convergence gives Gemini 0.711 vs TF-IDF
   0.705 (+0.006 [+0.001, +0.011]) and 0.496 vs 0.421 at 2% training.
   Dimensionality (E3) and non-linearity (E4) are not the problem. The one
   genuine weakness (E5): rare signature ingredients are read out of the
   dense vector far less reliably (average precision 0.31 vs 0.62).
   **Replicated on an independent split** (`scripts/replication.py`, seed
   2027): Gemini +0.051 [+0.045, +0.058] at 2%, tied at 100%
   (+0.003 [-0.002, +0.009]); the preregistered protocol again under-fits it.
3. **Probability fusion's low-data collapse** (macro-F1 0.085 at 2%) is a
   stacker that receives only 60 Adam steps; a converged stacker on the same
   inputs reaches 0.380. With all probes converged, probability fusion is the
   best method (0.728, +0.022 over TF-IDF).
4. **Where Gemini helps and what it encodes** (`scripts/deeper_analysis.py`).
   Gemini's lead is confined to recipes whose rarest ingredient has little or
   no training evidence (+2.5 to +6.2 accuracy points when it was unseen,
   about zero once every ingredient has >= 20 examples); 73% of test recipes
   contain an unseen ingredient at 2% training, 7% at 100%. Its largest
   principal axis is baking vs savoury rather than cuisine, and the hardest
   recipes for every method are cuisine-mixed dish types (cakes, desserts,
   drinks, breads; accuracy 0.60-0.66 vs 0.91 in cuisine-pure clusters).
   `scripts/visualize_overlap.py` draws UMAP maps of both representations and
   a cuisine-overlap (confusion) heatmap: errors form regional blocks
   (Vietnamese -> Thai 22%, French -> Italian 19%, British/Irish/Cajun ->
   Southern US 13-15%), and 60% of a recipe's 15 nearest Gemini neighbours
   share its cuisine vs 56% for TF-IDF.
5. **Does it generalise?** (`scripts/other_embeddings.py`) Three open-source
   embedders (all-MiniLM-L6-v2, bge-base-en-v1.5, e5-base-v2) are also
   anisotropic and are also under-fit by the preregistered protocol, so the
   probing pitfall is general. But even when converged they stay 0.04-0.08
   macro-F1 below TF-IDF: rivalling TF-IDF was seen only for Gemini.

See `report/final_report.pdf` for the full write-up and `results.py` for the numbers.

## Repository layout

| Path | Contents |
| --- | --- |
| `results.py` | **Prints the core numerical results** from committed CSV/JSON files. |
| `predict.py` | Live inference demo (TF-IDF offline; Gemini/fusion on held-out recipes or with an API key). |
| `app/` | Gradio web app (local). |
| `web/` | Static web app hosted as the Hugging Face Space ([huggingface.co/spaces/Karmin77/whats-cooking-cuisine](https://huggingface.co/spaces/Karmin77/whats-cooking-cuisine)); rebuild its data with `python scripts/export_web_model.py`. |
| `models/` | Exported model bundle (`cuisine_linear_probes.npz`, NumPy arrays only) and its model card. |
| `src/comp345/` | Normalisation, group-aware splits, TF-IDF, PyTorch probes, embedding cache, metrics, experiment runner, diagnostics, inference. |
| `scripts/` | Experiment, analysis, diagnostic, export, and figure scripts (listed below). |
| `artifacts/results/` | Preregistered study: `results.json`, summary tables, failure analysis. |
| `artifacts/why/` | Post-hoc diagnostics: per-fold CSVs and `summary/` tables read by `results.py`. |
| `artifacts/deeper/` | Unseen-ingredient and embedding-geometry analyses (A1, A2) read by `results.py`. |
| `artifacts/replication/` | Fresh-split (seed 2027) replication: split manifest, per-fold CSVs, summary. |
| `artifacts/other_embeddings/` | Geometry, probe results, and summaries for three open-source embedders (the embedding caches themselves are regenerated, not committed). |
| `report/` | Final report (`final_report.tex/.pdf`), midterm report, figures. |
| `slides/` | Final presentation on the official course template (`COMP345_final_presentation.pptx` and a PDF copy); rebuild with `python slides/build_template_deck.py` (needs `python-pptx`). The training-loss figure on the Methods: Model Training slide comes from `python scripts/training_curves.py`. An earlier plain-layout version (`*_plain.*`, `build_slides.js`) is kept for reference. |
| `demo/` | Demo notebooks (offline, read saved artifacts only). |
| `tests/` | Pipeline and leakage tests (`pytest -q`). |
| `V1/`, `V2/` | Proposal versions. |

## Computational resources

Everything after embedding generation runs on a CPU. The runs here used a
Windows 11 laptop (32 logical CPUs, CPU-only PyTorch 2.x):

| Stage | Time | Notes |
| --- | --- | --- |
| Gemini embedding cache | >= 40 min of API calls | Only network stage; 39,774 recipes in batches of 100 at the default cap of 1,000 recipes/min; resumable. |
| Preregistered experiment | ~2 h 20 min | 4 methods x 8 proportions x 3 folds, Adam grid. Peak RAM ~4.3 GB. |
| E1 conditioning ablation | ~55 min per fold | Full-batch L-BFGS, 3 folds run in parallel (8 threads each). |
| E2 geometry / E4 non-linear / E5 ingredients | ~20 s / ~2 min per fold / ~7 min | |
| E3 dimension sweep | ~70 min per fold | Parallel with E1. |
| Fusion diagnosis / corrected study | ~2 min / ~1 h 50 min per fold | Corrected study = 4 methods x 8 proportions, converged probes. |
| `results.py`, `predict.py`, app | < 1 s to a few s | No training, no API key. |

The diagnostic timings were measured with all jobs sharing one machine
(CPU at 100%); each process peaked below 1 GB RAM.

Disk: dataset 15 MB; embedding cache 113 MB; preregistered predictions 205 MB
(both excluded from Git); everything committed is about 70 MB (largest: per-recipe error tables and the cached fold-0 test embeddings used by the demo). A machine with
8 GB RAM and 1 GB free disk is sufficient.

## Reproduce the results

Install (Python 3.11+):

```powershell
python -m pip install -e ".[gemini,report]"
```

Download `train.json` from <https://www.kaggle.com/c/whats-cooking> into
`data/whats-cooking/`. The unlabeled Kaggle `test.json` is not used.

1. **Splits** (group-aware, fingerprinted):
   ```powershell
   python scripts/run_project.py prepare-splits --data data/whats-cooking/train.json --output artifacts/splits.json
   ```
2. **Gemini embeddings** (needs `GEMINI_API_KEY`; repeat with the next range until all 39,774 rows are done):
   ```powershell
   $env:GEMINI_API_KEY = "..."
   python scripts/run_project.py generate-embeddings --data data/whats-cooking/train.json --output artifacts/gemini-embedding-001.npz --start-index 0 --end-index 100
   ```
   Fixed configuration: `gemini-embedding-001`, `task_type=CLASSIFICATION`,
   768 dimensions, sorted normalised ingredients joined by newlines. The runner
   caps itself at 1,000 recipes/minute, saves every batch, and stops on HTTP 429.
3. **Preregistered experiment**, summary, and failure analysis:
   ```powershell
   python scripts/run_project.py run-experiment --data data/whats-cooking/train.json --splits artifacts/splits.json --embeddings artifacts/gemini-embedding-001.npz --output-dir artifacts/results
   python scripts/summarize_results.py artifacts/results/results.json --output-dir artifacts/results/summary
   python scripts/analyze_results.py artifacts/results/results.json --data data/whats-cooking/train.json --splits artifacts/splits.json --predictions artifacts/results/predictions.npz --output-dir artifacts/results/failure-analysis
   ```
4. **Why-Gemini diagnostics** (run each fold-level command for `--fold 0 1 2`):
   ```powershell
   python scripts/why_embeddings.py conditioning --fold 0   # E1 scaling x optimiser ablation
   python scripts/why_embeddings.py geometry                # E2 anisotropy / effective dimension
   python scripts/why_embeddings.py dims --fold 0           # E3 compression sweep
   python scripts/why_embeddings.py nonlinear --fold 0      # E4 kNN and MLP read-outs
   python scripts/why_embeddings.py ingredients             # E5 ingredient-presence recovery
   python scripts/fusion_diagnosis.py stacker --fold 0      # probability-fusion diagnosis
   python scripts/fusion_diagnosis.py corrected --fold 0    # four methods, converged probes
   python scripts/summarize_why.py                          # summary CSVs + report figures
   python scripts/deeper_analysis.py oov                    # A1 unseen/rare-ingredient mechanism
   python scripts/deeper_analysis.py axes                   # A2 principal axes and clusters
   python scripts/deeper_analysis.py figures                # A1/A2 report figure
   python scripts/visualize_overlap.py                      # UMAP maps + cuisine-overlap heatmap (pip install umap-learn)
   # open-source embedders: embed on a GPU venv with sentence-transformers==3.3.1, then analyse
   .gpuenv/Scripts/python scripts/other_embeddings.py embed --model bge   # also minilm, e5
   python scripts/other_embeddings.py geometry --model bge
   python scripts/other_embeddings.py probes --model bge --fold 0       # folds 0, 1, 2
   python scripts/other_embeddings.py summary
   python scripts/replication.py run --fold 0               # independent split; folds 0, 1, 2
   python scripts/replication.py summary
   ```
5. **Print everything:** `python results.py`
6. **Export the demo models:** `python scripts/export_models.py` (writes `models/`).

## Demo, web app, and Hugging Face

* `python predict.py --recipe-id 12585` - predictions of all three exported
  models for a recipe from outer fold 0's test set (never used in training or
  selection), with the TF-IDF tokens that drove the decision.
* **Hugging Face model** (weights + model card): https://huggingface.co/Karmin77/comp345-cuisine-linear-probes
* **Web app** (Hugging Face Space): https://huggingface.co/spaces/Karmin77/whats-cooking-cuisine - the TF-IDF model runs
  in the browser on any typed ingredient list (JavaScript port of
  `src/comp345/inference.py`, identical top-1 predictions on 1,500 test
  recipes); all three models are shown on nine held-out recipes. Hugging Face
  now requires a paid plan for Gradio Spaces, so the hosted app is static.
* `python app/app.py` - the same models as a local Gradio app
  (`pip install -r app/requirements.txt`).
* Re-upload with `hf auth login`, then
  `python scripts/upload_to_hf.py --user <hf-username> --space`.

## Design notes

* The Gemini API is called only by `generate-embeddings`; all evaluation reads a
  validated local cache, so results are reproducible without network access.
* Identical normalised ingredient lists form a group that never crosses a split
  boundary; TF-IDF vocabularies, standardisation statistics, and stacking
  out-of-fold predictions are fit on training rows only.
* The preregistered results are reported unchanged; the diagnostics and the
  corrected study are clearly labelled post-hoc analyses.

## Proposal versions

| Version | Document | Notes |
| --- | --- | --- |
| V1 | [English](V1/COMP345_Term_Project_Proposal_EN_v1.pdf), [Chinese](V1/COMP345_Term_Project_Proposal_ZH_v1.pdf) | Original proposal, 6 September 2026. |
| V2 (current) | [English](V2/COMP345_Term_Project_Proposal_EN_v2.pdf) | Revised 23 September 2026: three-fold evaluation, eight training proportions, probability and feature fusion. |
