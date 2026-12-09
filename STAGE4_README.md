# Stage 4 — Fine-tuned ResNet18 + QAOA comparison (existing 140K Kaggle dataset)

This revision deliberately reuses the existing Stage 2.4/3 manifest and images. It does **not** pretend to solve source confounding: the real class comes from FFHQ and the fake class from 1 Million Fake Faces. Treat results as an in-dataset benchmark only.

## 1. Install

Use the existing Stage 3 virtual environment if it already works. From the extracted project folder:

```powershell
pip install -r requirements-stage3.txt
python manage.py check
```

## 2. Confirm the Stage 2.4 manifest exists

Expected file: `datasets_stage24\manifest.jsonl` with 100,000 train, 20,000 valid, 20,000 test records. If missing, rerun the Stage 2.4 importer against your Kaggle dataset root:

```powershell
python manage.py import_kaggle_splits --dataset-root "C:\Users\Lenovo\Downloads\datasets" --output datasets_stage24/manifest.jsonl --hash-images
```

Use the actual folder containing `train.csv`, `valid.csv`, and `test.csv` if different.

## 3. Diagnostic run first (small sample)

```powershell
python manage.py train_stage4_resnet18 --manifest datasets_stage24/manifest.jsonl --output-dir datasets_stage4 --epochs 1 --batch-size 16 --device auto --limit-train 500 --limit-valid 200
```

This is only a pipeline test. It is **not** a research result. Confirm that it creates:
- `datasets_stage4\resnet18_stage4_best.pt`
- `datasets_stage4\resnet18_finetuned_embeddings.npz`
- `datasets_stage4\stage4_training_report.json`

## 4. Full training

After the diagnostic succeeds, remove the diagnostic outputs (or use a fresh output folder) and run:

```powershell
python manage.py train_stage4_resnet18 --manifest datasets_stage24/manifest.jsonl --output-dir datasets_stage4 --epochs 8 --batch-size 32 --lr 0.0001 --patience 2 --device auto --seed 2026
```

If CUDA runs out of memory, use `--batch-size 16`; if CPU-only, use `--batch-size 8` and expect it to take longer. Do not use `--limit-train` or `--limit-valid` for the final run.

## 5. Validation experiment and QAOA comparison

The Stage 3 validation command is retained and accepts the same embedding NPZ structure. First use validation only:

```powershell
python manage.py run_stage3_validation --embeddings datasets_stage4/resnet18_finetuned_embeddings.npz --folds 5 --seed 2026 --shots 512 --maxiter 20 --random-subsets 20 --evaluation-split valid
```

It writes `reports\stage3_valid_report.json`; copy/rename it as `reports\stage4_valid_report.json` after reviewing it. This command compares full 12 PCA components, exact/greedy classical selection, random 4 components, and QAOA p1/p2/p3.

## 6. Final test — only once

Freeze all choices using training CV and validation. Then run exactly once:

```powershell
python manage.py run_stage3_validation --embeddings datasets_stage4/resnet18_finetuned_embeddings.npz --folds 5 --seed 2026 --shots 512 --maxiter 20 --random-subsets 20 --evaluation-split test
```

It writes `reports\stage3_test_report.json`; preserve it as `reports\stage4_test_report.json`. Do not tune based on test results.

## Methodological notes

- Training uses only the manifest `train` split. Validation loss selects the checkpoint; test images are only embedded and are not used in gradient updates or checkpoint selection.
- The embedding exporter keeps `split`, `label`, and paths, so the existing leakage-aware PCA/QAOA evaluator can be reused.
- The Stage 3 evaluator performs train-only CV and then evaluates the chosen pipeline on valid or test. Use valid to make decisions and test once at the end.
- ResNet18 is fine-tuned, not trained from scratch. This experiment is not a source-held-out generalization study.
- QAOA is local simulation. No quantum advantage is implied.
