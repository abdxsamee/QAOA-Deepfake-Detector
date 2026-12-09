
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFile
from torch.utils.data import Dataset, DataLoader
from torchvision.models import resnet18
from torchvision.models import ResNet18_Weights
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
)

ImageFile.LOAD_TRUNCATED_IMAGES = True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--manifest",
        default="datasets_stage24/manifest.jsonl"
    )
    parser.add_argument(
        "--checkpoint",
        default="datasets_stage4_cpu_balanced/resnet18_stage4_best.pt"
    )
    parser.add_argument(
        "--output-dir",
        default="datasets_stage4_cpu_balanced/test_evaluation"
    )
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--num-workers", type=int, default=0)
    args = parser.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available.")

    device = torch.device(args.device)

    manifest = Path(args.manifest)
    checkpoint_path = Path(args.checkpoint)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not manifest.exists():
        raise FileNotFoundError(manifest)

    if not checkpoint_path.exists():
        raise FileNotFoundError(checkpoint_path)

    rows = [
        json.loads(line)
        for line in manifest.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    test_rows = [r for r in rows if r.get("split") == "test"]

    if not test_rows:
        raise RuntimeError("No test images found in manifest.")

    labels = [int(r["label"]) for r in test_rows]

    print("Test images:", len(test_rows))
    print("Test label distribution:", {
        str(label): labels.count(label) for label in sorted(set(labels))
    })

    weights = ResNet18_Weights.DEFAULT
    transform = weights.transforms()

    class TestDataset(Dataset):
        def __len__(self):
            return len(test_rows)

        def __getitem__(self, index):
            record = test_rows[index]
            path = record["image_path"]

            try:
                with Image.open(path) as image:
                    tensor = transform(image.convert("RGB"))

                return tensor, int(record["label"]), index, ""

            except Exception as exc:
                return (
                    torch.zeros(3, 224, 224),
                    int(record["label"]),
                    index,
                    str(exc)[:250],
                )

    loader = DataLoader(
        TestDataset(),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )

    model = resnet18(weights=None)
    model.fc = torch.nn.Linear(model.fc.in_features, 2)

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )

    model.load_state_dict(checkpoint["state_dict"])
    model.to(device)
    model.eval()

    print("Checkpoint epoch:", checkpoint.get("epoch"))
    print("Checkpoint validation loss:", checkpoint.get("valid_loss"))
    print("Evaluation device:", device)

    all_true = []
    all_pred = []
    all_prob_real = []
    prediction_rows = []
    errors = []

    with torch.inference_mode():
        for batch_number, (images, batch_labels, indices, batch_errors) in enumerate(loader):
            valid_positions = [
                i for i, error in enumerate(batch_errors) if not error
            ]

            for i, error in enumerate(batch_errors):
                if error:
                    idx = int(indices[i])
                    errors.append({
                        "image_path": test_rows[idx]["image_path"],
                        "error": error,
                    })

            if not valid_positions:
                continue

            images = images[valid_positions].to(device)
            true_labels = batch_labels[valid_positions].numpy()
            valid_indices = indices[valid_positions].tolist()

            logits = model(images)
            probabilities = torch.softmax(logits, dim=1)

            predictions = probabilities.argmax(dim=1).cpu().numpy()
            real_probabilities = probabilities[:, 1].cpu().numpy()

            all_true.extend(true_labels.tolist())
            all_pred.extend(predictions.tolist())
            all_prob_real.extend(real_probabilities.tolist())

            for i, idx in enumerate(valid_indices):
                record = test_rows[idx]
                prediction_rows.append({
                    "image_path": record["image_path"],
                    "original_path": record.get("original_path", ""),
                    "true_label": int(true_labels[i]),
                    "predicted_label": int(predictions[i]),
                    "probability_fake": float(1 - real_probabilities[i]),
                    "probability_real": float(real_probabilities[i]),
                    "correct": bool(true_labels[i] == predictions[i]),
                })

            completed = len(all_true) + len(errors)
            print(
                f"Processed {completed:,}/{len(test_rows):,} "
                f"| errors={len(errors):,}"
            )

    if not all_true:
        raise RuntimeError("No test images could be evaluated.")

    y_true = np.asarray(all_true)
    y_pred = np.asarray(all_pred)
    y_prob_real = np.asarray(all_prob_real)

    results = {
        "stage": "4",
        "experiment": "Balanced 5000-image ResNet18 diagnostic checkpoint",
        "checkpoint": str(checkpoint_path.resolve()),
        "checkpoint_epoch": int(checkpoint["epoch"]),
        "checkpoint_validation_loss": float(checkpoint["valid_loss"]),
        "device": str(device),
        "test_images_in_manifest": len(test_rows),
        "test_images_evaluated": len(y_true),
        "test_image_errors": len(errors),
        "test_label_distribution": {
            "fake_0": int(np.sum(y_true == 0)),
            "real_1": int(np.sum(y_true == 1)),
        },
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(
            y_true, y_pred, average="macro", zero_division=0
        )),
        "recall_macro": float(recall_score(
            y_true, y_pred, average="macro", zero_division=0
        )),
        "f1_macro": float(f1_score(
            y_true, y_pred, average="macro", zero_division=0
        )),
        "precision_fake": float(precision_score(
            y_true, y_pred, pos_label=0, zero_division=0
        )),
        "recall_fake": float(recall_score(
            y_true, y_pred, pos_label=0, zero_division=0
        )),
        "f1_fake": float(f1_score(
            y_true, y_pred, pos_label=0, zero_division=0
        )),
        "precision_real": float(precision_score(
            y_true, y_pred, pos_label=1, zero_division=0
        )),
        "recall_real": float(recall_score(
            y_true, y_pred, pos_label=1, zero_division=0
        )),
        "f1_real": float(f1_score(
            y_true, y_pred, pos_label=1, zero_division=0
        )),
        "roc_auc": float(roc_auc_score(y_true, y_prob_real)),
        "confusion_matrix_labels": ["fake_0", "real_1"],
        "confusion_matrix": confusion_matrix(
            y_true, y_pred, labels=[0, 1]
        ).tolist(),
        "classification_report": classification_report(
            y_true,
            y_pred,
            labels=[0, 1],
            target_names=["FAKE", "REAL"],
            zero_division=0,
            output_dict=True,
        ),
        "limitations": [
            "This checkpoint was trained on only 5000 balanced training images.",
            "It is a diagnostic model, not the final full-data Stage 4 model.",
            "The Kaggle real and fake classes are confounded with their source datasets.",
            "This evaluation does not establish source-independent deepfake detection.",
        ],
    }

    report_path = output_dir / "stage4_test_evaluation.json"
    predictions_path = output_dir / "stage4_test_predictions.csv"
    errors_path = output_dir / "stage4_test_errors.json"

    report_path.write_text(
        json.dumps(results, indent=2),
        encoding="utf-8",
    )

    import csv

    with predictions_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(prediction_rows[0].keys()),
        )
        writer.writeheader()
        writer.writerows(prediction_rows)

    errors_path.write_text(
        json.dumps(errors, indent=2),
        encoding="utf-8",
    )

    print("\n========== STAGE 4 TEST RESULTS ==========")
    print(f"Accuracy:       {results['accuracy']:.4%}")
    print(f"Precision:      {results['precision_macro']:.4%}")
    print(f"Recall:         {results['recall_macro']:.4%}")
    print(f"F1 macro:       {results['f1_macro']:.4%}")
    print(f"ROC-AUC:        {results['roc_auc']:.4%}")

    print("\nConfusion matrix (rows=true, columns=predicted)")
    print("                 Pred FAKE   Pred REAL")
    cm = results["confusion_matrix"]
    print(f"True FAKE        {cm[0][0]:>9}   {cm[0][1]:>9}")
    print(f"True REAL        {cm[1][0]:>9}   {cm[1][1]:>9}")

    print("\nClassification report:")
    print(classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=["FAKE", "REAL"],
        zero_division=0,
    ))

    print("Image errors:", len(errors))
    print("Report:", report_path.resolve())
    print("Predictions:", predictions_path.resolve())
    print("Errors:", errors_path.resolve())


if __name__ == "__main__":
    main()
