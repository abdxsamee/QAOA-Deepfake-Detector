# Stage 3 — CNN embeddings + QAOA feature selection

This extends Stage 2.4 without overwriting its manifests, handcrafted features, or reports.

## What is added
- ImageNet-pretrained ResNet18 pooled image embeddings (512 dimensions).
- Train-fold-only scaling and PCA (12 components) to make a small feature-selection problem suitable for the existing 12-variable QAOA implementation.
- Comparison: all 12 PCA components, exact classical, greedy classical, random 4 components, QAOA p=1/2/3.
- Train-only stratified CV and separate validation/test evaluation.
- Perceptual-hash generation plus a bounded cross-split near-duplicate candidate audit.

## Install
First install PyTorch/torchvision for your hardware using the official selector: https://pytorch.org/get-started/locally/ . Then, in the existing `.venv`:

```powershell
pip install imagehash
# Confirm torch and torchvision imports
python -c "import torch, torchvision, imagehash; print(torch.__version__, torchvision.__version__, torch.cuda.is_available())"
```

If you need to install all Stage 3 dependencies from the project file, use `pip install -r requirements-stage3.txt` after selecting the correct PyTorch wheel.

## Extract embeddings

```powershell
python manage.py extract_stage3_embeddings `
  --manifest datasets_stage24/manifest.jsonl `
  --output datasets_stage3/resnet18_embeddings.npz `
  --batch-size 32 `
  --device auto
```

The first run downloads pretrained weights. GPU is strongly recommended for 140,000 images. Start with `--limit 1000` to verify the pipeline and memory use; remove `--limit` for the complete dataset. Do not use the limited cache for final research results.

## Validation first

```powershell
python manage.py run_stage3_validation `
  --embeddings datasets_stage3/resnet18_embeddings.npz `
  --folds 5 --seed 2026 --shots 512 --maxiter 20 `
  --random-subsets 20 --evaluation-split valid
```

Report: `reports/stage3_valid_report.json`. Review this before any test run.

## Perceptual duplicate audit

The extractor stores pHash values. The all-pairs command is deliberately limited to 15,000 records because it is O(N²). Use a diagnostic subset first:

```powershell
python manage.py extract_stage3_embeddings --manifest datasets_stage24/manifest.jsonl --output datasets_stage3/phash_sample.npz --limit 5000 --batch-size 32 --device auto
python manage.py audit_stage3_phash --embeddings datasets_stage3/phash_sample.npz --max-distance 4
```

Candidate pairs are not confirmed duplicates; manually inspect them. For a full 140k audit, use a scalable BK-tree/LSH implementation in a later update.

## Final test (only after freezing choices)

```powershell
python manage.py run_stage3_validation `
  --embeddings datasets_stage3/resnet18_embeddings.npz `
  --folds 5 --seed 2026 --shots 512 --maxiter 20 `
  --random-subsets 20 --evaluation-split test
```

Report: `reports/stage3_test_report.json`. Run once after validation-driven decisions are frozen.

## Critical research caveats
The current Kaggle data has real FFHQ images and fake 1 Million Fake Faces images. Because authenticity class and source dataset are confounded, neither Stage 2.4 nor this CNN extension can establish source-independent deepfake detection. Add multiple real and generated sources, with both labels represented in each source, then hold out entire sources for a meaningful cross-source test. ResNet18 is ImageNet-pretrained and not fine-tuned here. QAOA is a local simulator; no quantum advantage is claimed.
