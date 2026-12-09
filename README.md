# QAOA Image Forensics Research Lab — Stage 2

Stage 2 extends the existing Stage 1 Django application while preserving the original six-feature implementation and its saved experiment history. It adds a 12-descriptor feature set and a repeated QAOA depth/seed study.

## What is included

### Stage 1 preserved

- Original six-feature extractor: `detector/services/features_stage1.py`.
- Original p=1 QAOA implementation: `detector/services/qaoa_stage1.py`.
- Separate Stage 1 training endpoint and model file (`trained_model_stage1.joblib`).
- Existing `Experiment` database model and experiment records are unchanged.

### Stage 2 experiment

- 12 handcrafted image descriptors.
- 12 binary QUBO variables; 4-feature cardinality target.
- QAOA depths p=1, p=2, p=3.
- Ten independent optimizer initializations per depth (seeds 0–9): 30 QAOA optimization runs total.
- 2,048 samples per run and COBYLA with at most 60 objective evaluations per run.
- Exact classical enumeration of all 4,096 bitstrings as the QUBO optimum reference.
- Greedy classical QUBO selection, all-12-feature classifier and random four-feature baseline.
- The same stratified 75/25 holdout split (seed 42) and Logistic Regression classifier for each classification comparison.
- Per-depth feature-selection frequency, energy mean/standard deviation, best sampled energy and count of runs that sampled the exact optimum.
- Stage 2 prediction model stored separately as `trained_model_stage2.joblib`.
- Each run stored as an immutable experiment record with dataset fingerprint and configuration.

The 12 descriptors are brightness mean/std, saturation mean/std, edge density, high-frequency ratio, colorfulness, channel-mean spread, grayscale entropy, local contrast, JPEG blockiness proxy and grayscale skewness. They are handcrafted statistical descriptors, not a validated deepfake detector.

## Exact Windows installation (PowerShell)

Use Python 3.10 x64. Extract the ZIP to (example):

`D:\Django\qaoa_research_django_stage2`

The extracted folder contains `manage.py` at:

`D:\Django\qaoa_research_django_stage2\qaoa_research_django\manage.py`

Open PowerShell and run:

```powershell
cd D:\Django\qaoa_research_django_stage2\qaoa_research_django
py -3.10 --version
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
python manage.py check
python manage.py migrate
python manage.py runserver
```

If PowerShell blocks activation, run in that same window and activate again:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

Open `http://127.0.0.1:8000/`.

### If you are upgrading your existing Stage 1 folder

Do not overwrite your original folder first. Extract Stage 2 into a new folder as above. Copy your data folders from the old project:

```powershell
Copy-Item "D:\Django\qaoa_research_django\datasets\real\*" `
  "D:\Django\qaoa_research_django_stage2\qaoa_research_django\datasets\real\" -Recurse -Force
Copy-Item "D:\Django\qaoa_research_django\datasets\fake\*" `
  "D:\Django\qaoa_research_django_stage2\qaoa_research_django\datasets\fake\" -Recurse -Force
```

If your old folder has a different location, change the source paths. Stage 1's SQLite database is not automatically copied; if you want the old experiment history in the Stage 2 installation, copy `db.sqlite3` from the old project into the new project **before the first `migrate` command**. The database schema has not changed, so existing Stage 1 experiment rows remain readable. Keep a backup of the original database.

## Dataset layout

The app creates these folders automatically:

```text
datasets/
  real/       # genuine camera photographs
  fake/       # AI-generated images
```

Nested folders are supported. Keep exact and near-duplicate images out of the evaluation split where possible. The SHA-256 manifest detects byte-identical duplicates, not resized/recompressed copies. For publication-quality evaluation, record generator/source metadata and reserve entire generators or sources for a final unseen test set; the current built-in split is stratified random, not generator-disjoint.

## Run Stage 2

1. Put real images in `datasets/real/` and AI images in `datasets/fake/`.
2. Open the dashboard and inspect corrupt files and duplicates.
3. Click **Run Stage 2: p=1/2/3 × 10 seeds**.
4. Allow the run to complete. It performs 30 independent QAOA optimizations and can take several minutes on a CPU.
5. Compare classification metrics for all features, exact QUBO optimum, greedy QUBO, random subset and each QAOA depth.
6. Inspect per-depth energy and feature selection frequency, then open the saved experiment record.
7. Use the Stage 2 model to classify two uploaded images.

The Stage 1 six-feature run remains available through **Run preserved Stage 1 six-feature benchmark** and writes its model to a separate file. It does not overwrite the Stage 2 model.

## How to interpret results

- Lower QUBO energy is better for the minimization objective. Energy is not classification accuracy, F1 or probability.
- Exact enumeration is the optimum of this 12-bit QUBO, not an exact solution to image authenticity.
- QAOA is a stochastic approximate optimizer. The 10 seeds measure sensitivity to initialization; they are not 10 independent datasets.
- Feature-selection frequency is a stability diagnostic, not a feature's probability of being causally important.
- The classification holdout is reused across methods for a fair within-dataset comparison. Do not tune hyperparameters repeatedly against that holdout and then report it as an unbiased final test.
- No quantum advantage is demonstrated. The QUBO has only 12 variables and is exactly enumerable classically.

## Troubleshooting

- `No module named qiskit`: activate the project's `.venv`, then `pip install -r requirements.txt`.
- Qiskit import conflicts: use a fresh Python 3.10 virtual environment; do not mix Qiskit 1.x with an old `qiskit-terra` installation.
- Not enough images: add at least five valid files to each class for a basic run; thousands per class are preferable for research.
- Database schema error: run `python manage.py migrate`.
- Port in use: `python manage.py runserver 8001`.
- Long experiment: Stage 2 performs 30 QAOA runs. Test on a small sample first; the configured 60 COBYLA evaluations are a maximum per run, not a guaranteed count.

## Planned Stage 3

IBM Quantum Runtime hardware execution, job IDs, backend calibration context, transpiled depth/gate counts, measured bitstrings, and a simulator-versus-hardware comparison. Stage 2 itself runs only on the local statevector simulator.

## Stage 2.1: repeated classification validation

Stage 2.1 adds a separate **Run Stage 2.1** action to the dashboard. It compares:

- all 12 descriptors;
- exact classical QUBO optimum (4 features);
- greedy classical QUBO (4 features);
- a reproducible random 4-feature subset;
- QAOA p=1, p=2 and p=3 selections.

It uses five stratified folds. Exact SHA-256 duplicate images are grouped into the same fold with `StratifiedGroupKFold` when possible; if grouping cannot produce valid folds, it falls back to ordinary `StratifiedKFold` and records that fact. For every fold, the scaler and classifier are fitted only on the training partition, and QAOA feature selection is rerun using only that partition. Each method is scored on the same untouched test fold. The dashboard reports mean and standard deviation for accuracy, precision, recall, F1 and ROC-AUC, plus the selected features per fold.

For a manageable first validation run, Stage 2.1 uses one QAOA seed per depth, 1,024 shots and up to 40 optimizer iterations per run (15 QAOA optimizations across five folds). This is a validation configuration, not a replacement for the 10-seed Stage 2 optimization study. The new validation record is saved as a separate experiment and does not overwrite Stage 1 or Stage 2 model files.

**Important:** the descriptors remain handcrafted exploratory features. Results do not establish quantum advantage or a validated deepfake detector. For publication-quality claims, increase dataset size, repeat with more seeds, report confidence intervals, and use an independent external test set.

---

# Stage 2.2 – Mixed-source research workflow

Stage 2.2 adds dataset provenance, integrity auditing, near-duplicate screening, and a supervised relevance/redundancy QUBO. It does not download third-party datasets automatically; you must review each dataset's terms and download it from its official source.

## Suggested public data sources

1. **CIFAKE** – 120,000 32×32 images (real and AI-generated). It is a convenient first benchmark, but its low resolution can limit forensic-feature experiments. Dataset landing page: https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images
2. **GenImage** – million-scale benchmark covering multiple generators and real images. Official project: https://genimage-dataset.github.io/ and repository: https://github.com/GenImage-Dataset/GenImage. The official project states CC BY-NC-SA 4.0 / non-commercial research restrictions unless a dataset subset says otherwise. Check terms for the exact copy you download.
3. Your own photographs and generated images – record the generator/model and keep related images grouped. Do not label images based on assumptions; retain provenance evidence.

Do not combine arbitrary real and fake folders without recording the origin. Source and generator identity can become shortcuts that a classifier learns instead of authenticity cues. Stage 2.2 therefore records source names and groups and evaluates grouped splits where possible.

## Importing public or personal images

Prepare two source directories on Windows, one containing only verified real images and one containing only AI-generated images. They may contain nested subdirectories. From the folder containing `manage.py`:

```powershell
python manage.py import_research_dataset `
  --real-source "D:\Datasets\CIFAKE\real" `
  --fake-source "D:\Datasets\CIFAKE\fake" `
  --source-name "CIFAKE" `
  --source-url "https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images" `
  --generator "mixed; record exact generator in separate imports where known"
```

For GenImage, make separate imports per generator (for example Stable Diffusion 1.4, ADM, Midjourney), and pass the corresponding real and fake subdirectories. This preserves generator provenance. You can use `--limit-per-class 1000` for a smaller pilot import. The importer copies files into `datasets/real/` and `datasets/fake/` and writes `datasets/dataset_sources.csv`; it does not delete or overwrite existing files.

Example for a second source:

```powershell
python manage.py import_research_dataset `
  --real-source "D:\Datasets\GenImage\StableDiffusion14\nature" `
  --fake-source "D:\Datasets\GenImage\StableDiffusion14\ai" `
  --source-name "GenImage-SD14" `
  --source-url "https://genimage-dataset.github.io/" `
  --generator "Stable Diffusion 1.4" `
  --group-prefix "genimage-sd14"
```

If your downloaded archive uses different folder names, point the command at the actual real and fake directories. Do not move training/validation/test partitions together without recording their original partition; for a clean independent test, keep the official test split separate from model development.

## Stage 2.2 methodology

- Uses the existing 12 handcrafted image descriptors.
- Computes mutual-information relevance and absolute pairwise correlation redundancy from each training fold only.
- Builds a fixed-cardinality four-feature QUBO and compares exact classical, greedy, random and QAOA p=1/2/3 selections.
- Fits scaling and feature selection only on training folds; the held-out fold is not used to choose features.
- Groups exact duplicates, source-group siblings, and near-duplicate candidates into the same validation group where detected.
- Stores the dataset fingerprint, source manifest, QAOA diagnostics and classification metrics in the experiment history.

## Small-dataset guardrails

- Fewer than 10 valid images per class: Stage 2.2 classification validation is blocked; use the dataset audit and pipeline checks only.
- At least 10 per class: minimum gate for attempting grouped five-fold validation, but this is still exploratory.
- Aim for at least 20–50 independent source groups per class for preliminary work, then 100+ per class or more for stronger evaluation. These are practical targets, not a guarantee of statistical power.
- Keep a final source/generator holdout that is not used for feature selection, tuning or model choice.
- Near-duplicate detection is a perceptual-hash screening heuristic; manually review flagged pairs. Exact duplicate checks use SHA-256.

Stage 2.2 is an experimental research tool, not a validated deepfake detector and not evidence of quantum advantage. QUBO energy is an optimization metric, not classification accuracy.


# Stage 2.3 – fixed-seed random sampling and repeated grouped validation

Stage 2.3 adds two management commands and keeps the Stage 2.2 dataset, models, and experiment records unchanged.

## 1. Build a random 500 + 500 sample from the original Kaggle folders

First extract the complete Kaggle dataset somewhere outside the project, with separate real and fake folders. Then run from the folder containing `manage.py`:

```powershell
python manage.py build_stage23_sample `
  --real-source "D:\Datasets\Kaggle140K\real" `
  --fake-source "D:\Datasets\Kaggle140K\fake" `
  --limit-per-class 500 `
  --seed 2026 `
  --output datasets_stage23 `
  --source-name "Kaggle 140K Real and Fake Faces" `
  --source-url "PASTE_THE_EXACT_KAGGLE_DATASET_URL_HERE"
```

Replace the two source paths and URL with the actual folders and Kaggle page. The command samples without replacement from each complete class folder using a fixed seed. It refuses to overwrite a non-empty output folder. It writes the independent sample to `datasets_stage23/real` and `datasets_stage23/fake`, and records original filenames, SHA-256 hashes, source and sampling details in `datasets_stage23/dataset_sources.csv`.

**Important:** point `--real-source` and `--fake-source` to the full Kaggle folders, not the existing 500 + 500 Stage 2 subset. Otherwise the new sample will only be a reshuffle of the old subset and will not address filename-order bias.

## 2. Run Stage 2.3 validation

```powershell
python manage.py run_stage23_validation `
  --dataset datasets_stage23 `
  --folds 5 `
  --repeats 2 `
  --seed 2026 `
  --shots 512 `
  --maxiter 20 `
  --random-subsets 20
```

This runs repeated stratified group cross-validation. Exact SHA-256 duplicates are kept in the same group. For every fold, scaling and supervised feature selection are fitted on training data only; the test fold is not used for selection. It compares all 12 features, exact and greedy classical QUBO selection, a random four-feature baseline averaged over 20 random subsets per fold, and QAOA p=1/2/3. The JSON report is saved to `reports/stage23_validation.json`.

The default run performs 10 folds × 3 QAOA depths (30 QAOA optimizations), plus classical baselines. It may take time on a CPU. For a quick smoke run use `--repeats 1 --shots 128 --maxiter 5 --random-subsets 3`; do not use smoke-run results in the paper.

## Interpretation and limitations

- The filename-ascending subset remains your Stage 2.2 baseline. Stage 2.3 is a separate fixed-seed random sample.
- A fixed seed makes sampling reproducible; it does not guarantee the sample represents every generator, identity, or source subgroup in the Kaggle collection.
- The current grouping prevents byte-identical files crossing folds. It does not automatically detect all resized/recompressed or same-identity face images. Review the Stage 2.2 perceptual near-duplicate audit and consider identity/source-disjoint evaluation before making generalization claims.
- Repeated CV folds overlap across repeats; do not treat all fold scores as independent observations for a naive significance test.
- These are handcrafted image descriptors and a small 12-variable QUBO evaluated on a local simulator. No quantum advantage or production-ready deepfake-detection capability is established.

---

# Stage 2.4 – Full 140,000-image predefined-split study

Stage 2.4 adds an in-place importer for the Kaggle `real-vs-fake` layout with `train.csv`, `valid.csv`, and `test.csv`. It preserves the official split and the CSV provenance columns (`id`, `original_path`, `label`, `label_str`, and `path`). The unused blank/index column (shown by PowerShell as `H1`) is ignored. Images are referenced in place and are not copied.

Expected layout (the importer searches the common nested variants):

```text
<dataset-root>/
  train.csv
  valid.csv
  test.csv
  real_vs_fake/real-vs-fake/{train,valid,test}/{real,fake}/...
```

Run these commands from the folder containing `manage.py`:

```powershell
# 1. Validate CSV metadata and image paths; hash every image for exact-duplicate audit
python manage.py import_kaggle_splits --dataset-root "E:\datasets" --hash-images

# 2. Extract/cache the 12 handcrafted features for all valid images (can take a long time)
python manage.py extract_stage24_features --manifest datasets_stage24/manifest.jsonl --output datasets_stage24/features.npz --n-jobs 4 --batch-size 1000

# 3. Five-fold CV on TRAIN only, followed by one evaluation on VALIDATION
python manage.py run_stage24_validation --features datasets_stage24/features.npz --folds 5 --seed 2026 --shots 512 --maxiter 20 --random-subsets 20 --evaluation-split valid
```

Review `datasets_stage24/stage24_dataset_audit.json`, `datasets_stage24/stage24_feature_errors.json`, and `reports/stage24_valid_report.json`. Do not proceed if many files are missing, corrupt, or incorrectly labelled. Increase/decrease `--n-jobs` based on available RAM/CPU. The extraction command writes a compressed feature cache and does not need to be repeated unless images or feature code change.

**Final test protocol:** do not use test results to select features, QAOA depth, classifier settings, or thresholds. Freeze all choices after training CV and validation, then run exactly once:

```powershell
python manage.py run_stage24_validation --features datasets_stage24/features.npz --folds 5 --seed 2026 --shots 512 --maxiter 20 --random-subsets 20 --evaluation-split test
```

The command always reruns training-only CV and fits final feature selectors on TRAIN; only the named held-out split is evaluated. The test report is `reports/stage24_test_report.json`.

Research cautions: this dataset's real images are identified in the supplied CSV sample as FFHQ and fake images as 1 Million Fake Faces. Because class and source dataset are confounded, results may reflect dataset/source artefacts rather than general real-versus-generated cues. Zero ID/original-path overlap is not proof of no visual duplicates. SHA-256 detects byte-identical copies only; manually investigate resized/recompressed near-duplicates before publication. The descriptors are exploratory handcrafted features. Local statevector simulation does not demonstrate quantum advantage.
\n\n## Stage 3\nSee `STAGE3_README.md` for CNN embedding extraction, PCA/QAOA comparisons, and perceptual-hash auditing.\n