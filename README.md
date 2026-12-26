<div align="center">

# 🛰️ Overhead Scene Classification

### Neural Networks & Deep Learning · FCIS-ASU

**A practical deep-learning project for recognizing scenes in overhead imagery.**
Explore four model families, compare saved checkpoints, and run ensemble-ready inference with shared, reproducible preprocessing.

<p>
  <img src="https://img.shields.io/badge/PyTorch-models-EE4C2C?logo=pytorch&logoColor=white" alt="Built with PyTorch">
  <img src="https://img.shields.io/badge/Scene%20classes-11-2563EB" alt="11 scene classes">
  <img src="https://img.shields.io/badge/Image%20size-256%C3%97256-0F766E" alt="256 by 256 image size">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-7C3AED" alt="MIT License"></a>
</p>

<p>
  <a href="#-data">Data</a> ·
  <a href="#-models">Models</a> ·
  <a href="#-quick-start">Quick start</a> ·
  <a href="#-inference">Inference</a> ·
  <a href="#-project-map">Project map</a> ·
  <a href="#-reports--diagrams">Reports & diagrams</a>
</p>

</div>

---

## ✨ Project at a glance

| 🧠 Four architectures | 🔁 Shared preprocessing | 🔍 Ready-to-run inference |
| --- | --- | --- |
| CNN1, SceneNet, MSRFNet, and Hybrid ViT v3 | Stratified split, consistent image transforms, and class mappings | Standalone model scripts, checkpoint scanning, and weighted ensembles |

The goal is to assign each image to one of 11 overhead-scene categories. Model-specific training augmentations and test-time augmentation workflows build on a shared data pipeline.

## 🧠 Models

| Model | Design | Implementation |
| --- | --- | --- |
| **CNN1** | Convolutional baseline with batch normalization, pooling, dropout, and a dense classification head | [`source/CNN1.py`](source/CNN1.py) |
| **SceneNet** | Residual CNN with global pooling, test-time augmentation, and submission generation | [`source/SceneNetCode.py`](source/SceneNetCode.py) |
| **MSRFNet** | Multiscale residual feature fusion with model-soup and calibrated inference workflows | [`source/MSRFNetCode.py`](source/MSRFNetCode.py) |
| **Hybrid ViT v3** | Residual convolutional features combined with patch embedding and transformer encoder blocks | [`source/Hybrid ViT v3.py`](<source/Hybrid ViT v3.py>) |

## 🏷️ Scene labels

| | | | |
| --- | --- | --- | --- |
| `river` | `dense_residential` | `farmland` | `medium_residential` |
| `sparse_residential` | `storage_tanks` | `forest` | `harbor` |
| `beach` | `parking_lot` | `baseball_field` | **11 classes total** |

The class-to-index mapping is defined centrally in [`source/preprocessing.py`](source/preprocessing.py).

## 📦 Data

The project uses a local overhead-image dataset containing labeled training images and a separate test set. The dataset is not included in this repository.

| Item | Location | Purpose |
| --- | --- | --- |
| Training images | `Data/data/` | Labeled overhead scenes |
| Test images | `Data/test/` | Images to classify |
| Training labels | `Data/labels.csv` | `image_id,label` rows |
| Test index | `Data/test.csv` | Test `image_id` rows |
| Submission example | `Data/sample_submission.csv` | Expected submission format |

The shared preprocessing pipeline:

- Opens each image as RGB.
- Resizes every image to **256 × 256** pixels.
- Uses a stratified **80/20** train-validation split with seed **42**.
- Resolves image filenames from `image_id`, adding `.jpg` when needed.
- Applies dataset-specific mean and standard deviation normalization during validation and test inference.

Place the dataset files under `Data/` using the layout shown in [Quick start](#-quick-start) before running a model.

## 🚀 Quick start

> [!IMPORTANT]
> The dataset is not tracked in Git. Add it under `Data/` using the layout below before running the model scripts.

```bash
git clone https://github.com/TheXpingu1n/NeuralNetworksProject.git
cd NeuralNetworksProject

python -m venv .venv
source .venv/bin/activate                 # Windows: .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Python 3.10 or newer is recommended. A compatible PyTorch/torchvision build is required; use a CUDA- or ROCm-enabled build to accelerate supported hardware, or run on CPU.

### Dataset layout

```text
Data/
├── data/                 # Labeled training images
├── test/                 # Test images
├── labels.csv            # image_id,label
├── test.csv              # image_id
└── sample_submission.csv # Example submission format
```

Image files are resolved from `image_id` (with `.jpg` appended when absent). The shared preprocessing module checks required paths, converts images to RGB, resizes to 256 × 256, and applies the dataset normalization.

By default, labels are split into training and validation sets using a stratified 80/20 split with seed `42`. Each model defines its own training-time augmentation.

## 🎯 Run a model

Run from the repository root:

```bash
python source/CNN1.py
python source/SceneNetCode.py
python source/MSRFNetCode.py
python "source/Hybrid ViT v3.py"
```

Scripts resolve paths relative to the repository and default to inference using their configured local checkpoints. Training is opt-in: set the corresponding flag near the bottom of the model script.

| Workflow | Default | Enable |
| --- | --- | --- |
| CNN1 training | Off | `RUN_TRAINING_CNN1 = True` |
| SceneNet training | Off | `RUN_TRAINING_SCENENET = True` |
| Hybrid ViT v3 training | Off | `RUN_VIT_V3_TRAINING = True` |
| Hybrid ViT v3 five-fold training | Off | `RUN_VIT_V3_5FOLD = True` |
| MSRFNet base training | Off | `RUN_BASE_TRAINING = True` |
| MSRFNet model-soup pipeline | Off | `RUN_MODEL_SOUP_PIPELINE = True` |
| MSRFNet calibrated inference | On | `RUN_CALIBRATED_INFERENCE = True` |
| MSRFNet 8-view evaluation | Off | `RUN_8X_EVALUATION = True` |

Scripts check for required checkpoints and report their expected location when a checkpoint is missing.

## 🔍 Inference

### Scan all saved checkpoints

[`source/infer_all.py`](source/infer_all.py) scans `Model_Weights/`, recognizes supported model families, skips incompatible checkpoints, and writes per-model predictions plus a log-ensemble prediction.

```bash
python source/infer_all.py \
  --input Data/test \
  --weights-dir Model_Weights \
  --output-csv all_model_predictions.csv
```

Add `--labels-csv path/to/labels.csv` to evaluate predictions, or `--batch-size N` to adjust the inference batch size. The weights directory and output path can be changed with `--weights-dir` and `--output-csv`.

### Run a weighted live ensemble

[`Inference_Test/live_infer.py`](Inference_Test/live_infer.py) accepts a single image or directory. Each model uses eight-view TTA (four rotations and their horizontal flips); positive weights contribute to a weighted log-probability ensemble.

```bash
cd Inference_Test
python live_infer.py \
  --input ../Data/test \
  --weights \
    cnn1:cnn1:../Model_Weights/CNN1/cnn1_best.pth:1 \
    scenenet:scenenet:../Model_Weights/SceneNet/scenenet_best.pth:1 \
  --output-csv live_predictions.csv
```

Each weight specification follows `name:architecture:checkpoint[:weight]`. Supported architecture names: `cnn1`, `scenenet`, `msrfnet`, and `vit_v3`. Add `--labels-csv path/to/labels.csv` to report evaluation metrics.

### Evaluate on UC Merced

[`Inference_Test/prepare_ucmerced.py`](Inference_Test/prepare_ucmerced.py) prepares the external UC Merced test set for the project's class labels. Prepared images and labels are under [`external_test_ucmerced/`](external_test_ucmerced/).

```bash
cd Inference_Test
python live_infer.py \
  --input ../external_test_ucmerced/images \
  --weights cnn1:cnn1:../Model_Weights/CNN1/cnn1_best.pth:1 \
  --labels-csv ../external_test_ucmerced/labels.csv \
  --output-csv ucmerced_predictions.csv
```

## 🗺️ Project map

<details>
<summary>Expand repository structure</summary>

```text
NeuralNetworksProject/
├── source/                 # Model scripts, shared preprocessing, checkpoint inference
├── Inference_Test/         # Live inference, model loading, UC Merced preparation
├── Data/                   # Local dataset (not tracked by Git)
├── Model_Weights/          # Checkpoints and saved probability arrays
│   └── msrfnet versions/   # MSRFNet v1–v4 artifacts
├── Models Diagrams/        # Architecture and workflow illustrations
├── external_test_ucmerced/ # Prepared external test images and labels
├── submissions/            # Example and experimental submission files
├── NN-Project.ipynb        # Notebook experiments
├── NN-Report-*.pdf         # Project reports
└── requirements.txt        # Python dependencies
```

</details>

### Key outputs

| Artifact | Location |
| --- | --- |
| CNN1 / SceneNet / ViT checkpoints and probability arrays | `Model_Weights/CNN1/`, `Model_Weights/SceneNet/`, `Model_Weights/ViT/` |
| MSRFNet checkpoints and probability arrays | `Model_Weights/msrfnet versions/` |
| SceneNet submission | `submission_scenenet.csv` |
| Calibrated MSRFNet submission | `submission_msrfnet_calibrated.csv` |
| Batch or live inference results | Selected with `--output-csv` |

## 📊 Reports & diagrams

Project reports:

- [MSRFNet & CNN1 report](NN-Report-MSRFnet%26CNN1.pdf)
- [SceneNet report](NN-Report-SceneNet.pdf)
- [Vision Transformer report](NN-Report-ViT.pdf)

Architecture and workflow diagrams (SVGs and PNG previews):

- [CNN1 illustrations](<Models Diagrams/CNN1 Illustrations/>)
- [SceneNet illustrations](<Models Diagrams/SceneNet Illustration/>)
- [MSRFNet illustrations](<Models Diagrams/MSRFNet Illustration/>)
- [Hybrid ViT v3 illustrations](<Models Diagrams/Hybrid ViT v3 %28without finetuning%29 Illustration/>)

The MSRFNet illustrations include an [interactive architecture and defense-study explorer](<Models Diagrams/MSRFNet Illustration/msrfnet_architecture_defense_explorer %281%29.html>). Notebook experiments are in [`NN-Project.ipynb`](NN-Project.ipynb).

## ♻️ Reproducibility

- Stratified train-validation split: **80/20**, seed **42**
- Image dimensions: **256 × 256**
- Validation/test normalization:
  - Mean: `[0.355286, 0.375926, 0.331709]`
  - Standard deviation: `[0.196077, 0.179657, 0.178323]`
- Training augmentations are defined per model; validation and test transforms are shared.

## 📄 License

Released under the [MIT License](LICENSE).

<div align="center">

---

Made for learning, experimentation, and overhead-scene understanding.

</div>
