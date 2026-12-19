from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from PIL import Image
import torch
import torch.nn.functional as F
from torchvision import transforms


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from Inference_Test.models import (  # noqa: E402
    ARCH_BUILDERS,
    CLASS_TO_IDX,
    CLASSES,
    IMG_SIZE,
    MEAN,
    STD,
    load_checkpoint_weights,
)


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
CHECKPOINT_EXTS = {".pth", ".pt", ".ckpt"}
ARCHITECTURE_HINTS = {
    "cnn1": "cnn1",
    "scenenet": "scenenet",
    "msrfnet": "msrfnet",
    "vit": "vit_v3",
}
IMAGE_TRANSFORM = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=MEAN, std=STD),
])


def _architecture_for_path(relative_path: Path) -> tuple[str | None, str]:
    matches = {
        architecture
        for part in relative_path.parts
        for hint, architecture in ARCHITECTURE_HINTS.items()
        if hint in part.casefold()
    }
    if len(matches) == 1:
        return matches.pop(), ""
    if not matches:
        return None, "could not identify a supported model family from the path"
    return None, f"ambiguous model-family hints: {', '.join(sorted(matches))}"


def discover_checkpoints(
    weights_dir: str | Path,
) -> tuple[list[tuple[str, str, Path, float]], list[tuple[Path, str]]]:
    root = Path(weights_dir).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Checkpoint directory not found: {root}")

    specs = []
    skipped = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in CHECKPOINT_EXTS:
            continue

        relative_path = path.relative_to(root)
        architecture, reason = _architecture_for_path(relative_path)
        if architecture is None:
            skipped.append((path, reason))
            continue

        name = relative_path.with_suffix("").as_posix().replace("/", "__")
        specs.append((name, architecture, path, 1.0))

    return specs, skipped


def _load_models(
    specs: list[tuple[str, str, Path, float]],
    device: torch.device,
) -> list[tuple[str, torch.nn.Module, float]]:
    models = []
    for name, architecture, checkpoint, weight in specs:
        model = ARCH_BUILDERS[architecture]()
        try:
            load_checkpoint_weights(model, checkpoint, torch.device("cpu"))
        except RuntimeError as error:
            details = [line.strip() for line in str(error).splitlines() if line.strip()]
            detail = next(
                (
                    line
                    for line in details
                    if line.startswith(("Missing key", "Unexpected key", "size mismatch"))
                ),
                details[0] if details else "checkpoint could not be loaded",
            )
            print(
                f"Skipping incompatible checkpoint {checkpoint} ({architecture}): "
                f"{detail[:240]}",
                file=sys.stderr,
            )
            continue
        models.append((name, model.to(device), weight))

    if not models:
        raise RuntimeError("No compatible model checkpoints were loaded.")
    return models


def _collect_images(input_path: str | Path) -> list[Path]:
    path = Path(input_path)
    if path.is_file():
        return [path]
    if path.is_dir():
        images = sorted(
            image
            for image in path.rglob("*")
            if image.is_file() and image.suffix.lower() in IMAGE_EXTS
        )
        if images:
            return images
        raise FileNotFoundError(f"No images found in {path}")
    raise FileNotFoundError(f"Input not found: {path}")


@torch.no_grad()
def _predict_8x_tta(
    model: torch.nn.Module,
    images: torch.Tensor,
    device: torch.device,
) -> np.ndarray:
    images = images.to(device, non_blocking=True)
    probabilities = torch.zeros((images.size(0), len(CLASSES)), device=device)
    use_amp = device.type == "cuda"

    with torch.autocast(
        device_type=device.type,
        dtype=torch.float16,
        enabled=use_amp,
    ):
        for rotation in range(4):
            rotated = torch.rot90(images, k=rotation, dims=[2, 3])
            probabilities += F.softmax(model(rotated).float(), dim=1)
            probabilities += F.softmax(
                model(torch.flip(rotated, dims=[3])).float(),
                dim=1,
            )

    return (probabilities / 8.0).cpu().numpy()


def run_inference(
    input_path: str | Path,
    specs: list[tuple[str, str, Path, float]],
    output_csv: str | Path,
    batch_size: int = 1,
    labels_csv: str | Path | None = None,
) -> Path:
    if batch_size < 1:
        raise ValueError("batch_size must be greater than zero")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = _load_models(specs, device)
    image_paths = _collect_images(input_path)

    ground_truth: dict[str, str] = {}
    if labels_csv is not None:
        labels = pd.read_csv(labels_csv)
        id_column = "image_id" if "image_id" in labels.columns else labels.columns[0]
        ground_truth = {
            str(row[id_column]).removesuffix(".jpg"): str(row["label"]).strip().lower()
            for _, row in labels.iterrows()
        }

    image_ids = []
    actual_labels = []
    tensors = []
    per_model_probabilities = {name: [] for name, _, _ in models}

    def flush_batch() -> None:
        batch = torch.stack(tensors, dim=0)
        for name, model, _ in models:
            per_model_probabilities[name].append(
                _predict_8x_tta(model, batch, device)
            )
        tensors.clear()

    for image_path in image_paths:
        with Image.open(image_path) as image:
            tensors.append(IMAGE_TRANSFORM(image.convert("RGB")))
        image_ids.append(image_path.stem)
        actual_labels.append(ground_truth.get(image_path.stem))
        if len(tensors) == batch_size:
            flush_batch()
    if tensors:
        flush_batch()

    results = pd.DataFrame({"image_id": image_ids})
    blended_log_probabilities = np.zeros(
        (len(image_ids), len(CLASSES)),
        dtype=np.float64,
    )
    total_weight = 0.0
    for name, _, weight in models:
        probabilities = np.vstack(per_model_probabilities[name])
        results[f"pred_{name}"] = [
            CLASSES[index] for index in probabilities.argmax(axis=1)
        ]
        results[f"conf_{name}"] = probabilities.max(axis=1).round(4)
        if weight > 0:
            blended_log_probabilities += weight * np.log(
                np.clip(probabilities, 1e-12, 1.0)
            )
            total_weight += weight

    if total_weight > 0:
        blended_probabilities = np.exp(
            blended_log_probabilities / total_weight
        )
        blended_probabilities /= blended_probabilities.sum(axis=1, keepdims=True)
        results["label"] = [
            CLASSES[index] for index in blended_probabilities.argmax(axis=1)
        ]
        results["confidence"] = blended_probabilities.max(axis=1).round(4)

    if labels_csv is not None and all(label is not None for label in actual_labels):
        actual_indices = np.array([CLASS_TO_IDX[label] for label in actual_labels])
        results["true_label"] = actual_labels
        for name, _, _ in models:
            predictions = np.array(
                [CLASS_TO_IDX[label] for label in results[f"pred_{name}"]]
            )
            accuracy = float((predictions == actual_indices).mean())
            print(f"{name}: accuracy={accuracy:.4f}")
        if "label" in results.columns:
            blended_indices = np.array(
                [CLASS_TO_IDX[label] for label in results["label"]]
            )
            print(
                f"blend: accuracy={(blended_indices == actual_indices).mean():.4f}"
            )

    output_path = Path(output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(output_path, index=False)
    print(f"Saved {output_path} ({results.shape})")
    return output_path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Infer with every compatible checkpoint found under Model_Weights."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=PROJECT_ROOT / "Data" / "test",
        help="Image file or directory (default: Data/test)",
    )
    parser.add_argument(
        "--weights-dir",
        type=Path,
        default=PROJECT_ROOT / "Model_Weights",
        help="Checkpoint directory to scan recursively",
    )
    parser.add_argument(
        "--labels-csv",
        type=Path,
        default=None,
        help="Optional CSV with image_id,label for evaluation",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=PROJECT_ROOT / "all_model_predictions.csv",
        help="Output CSV path",
    )
    parser.add_argument("--batch-size", type=int, default=1)
    args = parser.parse_args(argv)

    specs, skipped = discover_checkpoints(args.weights_dir)
    for checkpoint, reason in skipped:
        print(f"Skipping checkpoint {checkpoint}: {reason}", file=sys.stderr)
    if not specs:
        raise FileNotFoundError(
            f"No supported checkpoint files found under {args.weights_dir}"
        )

    print(f"Found {len(specs)} recognized checkpoint(s) under {args.weights_dir}.")
    run_inference(
        input_path=args.input,
        specs=specs,
        output_csv=args.output_csv,
        batch_size=args.batch_size,
        labels_csv=args.labels_csv,
    )


if __name__ == "__main__":
    main()
