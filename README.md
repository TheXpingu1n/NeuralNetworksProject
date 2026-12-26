# Neural Networks Project

A collection of convolutional, hybrid Vision Transformer, residual, and multiscale neural-network experiments for **top-view scene classification**. The project was developed for the *Neural Networks & Deep Learning* course at FCIS-ASU.

The models classify overhead imagery into 11 scene categories using shared preprocessing, saved checkpoints, and model-specific training and test-time augmentation pipelines.

## Highlights

- Four standalone model implementations
- Shared, reproducible 80/20 stratified train-validation split
- 256 x 256 RGB image preprocessing
- Model checkpoints and saved probability arrays
- Test-time augmentation and ensemble-ready inference utilities
- Architecture diagrams and project reports
- Standalone live and external-dataset inference tools

## Class labels

| Index | Label |
| ---: | --- |
| 0 | `river` |
| 1 | `dense_residential` |
| 2 | `farmland` |
| 3 | `medium_residential` |
| 4 | `sparse_residential` |
| 5 | `storage_tanks` |
| 6 | `forest` |
| 7 | `harbor` |
| 8 | `beach` |
| 9 | `parking_lot` |
| 10 | `baseball_field` |

## Model overview

| Model | Implementation | Approach |
| --- | --- | --- |
| CNN1 | [`source/CNN1.py`](source/CNN1.py) | Compact convolutional baseline with batch normalization, pooling, dropout, and a fully connected classifier |
| SceneNet | [`source/SceneNetCode.py`](source/SceneNetCode.py) | Residual CNN with stem, residual blocks, global pooling, test-time augmentation, and submission generation |
| MSRFNet | [`source/MSRFNetCode.py`](source/MSRFNetCode.py) | Multiscale residual fusion network with multiscale feature extraction, model-soup checkpoints, TTA, and calibrated inference |
| Hybrid ViT v3 | [`source/Hybrid ViT v3.py`](<source/Hybrid ViT v3.py>) | Hybrid residual convolution and Vision Transformer architecture with patch embedding, encoder blocks, TTA, and optional five-fold training |

## Repository structure

```text
NeuralNetworksProject/
├── source/
│   ├── CNN1.py
│   ├── SceneNetCode.py
│   ├── MSRFNetCode.py
│   ├── Hybrid ViT v3.py
│   ├── preprocessing.py
│   ├── infer_all.py
│   └── __init__.py
├── Inference_Test/
│   ├── live_infer.py
│   ├── models.py
│   └── prepare_ucmerced.py
├── Model_Weights/
│   ├── CNN1/
│   ├── SceneNet/
│   ├── ViT/
│   └── msrfnet versions/
│       ├── v1/
│       ├── v2/
│       ├── v3/
│       └── v4/
├── Models Diagrams/
│   ├── CNN1 Illustrations/
│   ├── SceneNet Illustration/
│   ├── MSRFNet Illustration/
│   └── Hybrid ViT v3 (without finetuning) Illustration/
├── external_test_ucmerced/
├── submissions/
├── NN-Project.ipynb
├── NN-Report-MSRFnet&CNN1.pdf
├── NN-Report-SceneNet.pdf
├── NN-Report-ViT.pdf
├── requirements.txt
└── README.md
```

## Dataset layout

The training scripts use project-relative paths and expect the following local dataset structure:

```text
Data/
├── data/                 # Labeled training images
├── test/                 # Test images
├── labels.csv            # image_id,label
├── test.csv              # image_id
└── sample_submission.csv # Kaggle-compatible submission example
```

The `Data/` directory is ignored by Git and is not included in this repository. Supply the dataset locally in the layout above before running training or the repository-specific inference scripts.

`source/preprocessing.py` handles:

- Required-path validation
- Image ID-to-filename resolution (`.jpg` is appended when needed)
- Class-name and label-index mappings
- Dataset statistics
- A stratified 80/20 train-validation split with seed `42`
- Resize to 256 x 256
- RGB conversion and dataset normalization
- Shared train, validation, test, and data-loader utilities

## Setup

Python 3.10 or newer is recommended. A CUDA-enabled environment can accelerate training and inference, but CPU execution is also supported.

```bash
git clone https://github.com/TheXpingu1n/NeuralNetworksProject.git
cd NeuralNetworksProject

python -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

For GPU support, install a PyTorch and torchvision build that matches your local CUDA or ROCm environment.

## Running individual models

Run scripts from the repository root:

```bash
python source/CNN1.py
python source/SceneNetCode.py
python source/MSRFNetCode.py
python "source/Hybrid ViT v3.py"
```

Each script:

- Resolves paths relative to the repository
- Uses the shared preprocessing module
- Defaults to inference when a compatible checkpoint is present
- Allows training to be enabled with Boolean flags near the end of the file
- Saves validation/test probabilities where the corresponding model weights are stored

### Training and inference controls

| Script | Default behavior | Opt-in training flag |
| --- | --- | --- |
| CNN1 | Runs inference with `cnn1_best.pth` | `RUN_TRAINING_CNN1 = True` |
| SceneNet | Runs inference with `scenenet_best.pth` | `RUN_TRAINING_SCENENET = True` |
| Hybrid ViT v3 | Runs inference with `vit_v3_hybrid_best.pth` | `RUN_VIT_V3_TRAINING = True` |
| Hybrid ViT v3 | Five-fold workflow is disabled | `RUN_VIT_V3_5FOLD = True` |
| MSRFNet | Runs calibrated v3 inference | `RUN_MODEL_SOUP_PIPELINE = True` or `RUN_CALIBRATED_INFERENCE = True` |
| MSRFNet | Base training and 8-view evaluation are disabled | `RUN_BASE_TRAINING = True` or `RUN_8X_EVALUATION = True` |

Set the relevant flag in the script, not in the preprocessing module. Each script checks for required checkpoints before inference and reports the expected path when a file is missing.

## Batch checkpoint inference

[`source/infer_all.py`](source/infer_all.py) recursively scans `Model_Weights/`, identifies supported checkpoints by folder/name hints, loads compatible state dictionaries, and writes per-model predictions plus an optional log-ensemble prediction.

```bash
python source/infer_all.py \
  --input Data/test \
  --weights-dir Model_Weights \
  --output-csv all_model_predictions.csv
```

Evaluate against labeled images:

```bash
python source/infer_all.py \
  --input Data/test \
  --weights-dir Model_Weights \
  --labels-csv Data/labels.csv \
  --output-csv all_model_predictions.csv
```

Use `--batch-size` to control processing batch size. The utility runs on CPU when loading the discovered models and skips checkpoints that cannot be matched or loaded.

## Live multi-model inference

[`Inference_Test/live_infer.py`](Inference_Test/live_infer.py) supports custom weighted log-ensemble inference for a single image or directory. It uses eight-view TTA: four rotations and a horizontal flip of each rotation.

```bash
cd Inference_Test
python live_infer.py \
  --input ../Data/test \
  --weights \
    cnn1:cnn1:../Model_Weights/CNN1/cnn1_best.pth:1 \
    scenenet:scenenet:../Model_Weights/SceneNet/scenenet_best.pth:1 \
  --output-csv live_predictions.csv
```

Weight specifications use:

```text
name:architecture:checkpoint[:weight]
```

Supported architecture values are `cnn1`, `scenenet`, `msrfnet`, and `vit_v3`.

## External UC Merced preparation

[`Inference_Test/prepare_ucmerced.py`](Inference_Test/prepare_ucmerced.py) prepares the external UC Merced test set for this project's label space. The prepared assets and labels are stored under [`external_test_ucmerced/`](external_test_ucmerced/).

The live inference script can evaluate prepared images when `--labels-csv` is supplied:

```bash
cd Inference_Test
python live_infer.py \
  --input ../external_test_ucmerced/images \
  --weights \
    cnn1:cnn1:../Model_Weights/CNN1/cnn1_best.pth:1 \
  --labels-csv ../external_test_ucmerced/labels.csv \
  --output-csv ucmerced_predictions.csv
```

## Outputs

| Artifact | Location |
| --- | --- |
| CNN1 validation/test probabilities | `Model_Weights/CNN1/` |
| SceneNet validation/test probabilities | `Model_Weights/SceneNet/` |
| Hybrid ViT validation/test probabilities | `Model_Weights/ViT/` |
| MSRFNet v2/v3/v4 probability arrays | Corresponding `Model_Weights/msrfnet versions/` directory |
| SceneNet Kaggle-style submission | Repository root: `submission_scenenet.csv` |
| MSRFNet calibrated submission | Repository root: `submission_msrfnet_calibrated.csv` |
| Additional submission experiments | [`submissions/`](submissions/) |
| Live and batch predictions | Paths selected with the inference command |

## Architecture illustrations

Architecture diagrams are provided as SVG files and PNG previews:

- [`CNN1 Illustrations/`](<Models Diagrams/CNN1 Illustrations/>)
- [`SceneNet Illustration/`](<Models Diagrams/SceneNet Illustration/>)
- [`MSRFNet Illustration/`](<Models Diagrams/MSRFNet Illustration/>)
- [`Hybrid ViT v3 (without finetuning) Illustration/`](<Models Diagrams/Hybrid ViT v3 (without finetuning) Illustration/>)

The MSRFNet folder also contains an [interactive architecture and defense-study explorer](<Models Diagrams/MSRFNet Illustration/msrfnet_architecture_defense_explorer (1).html>) that can be opened in a web browser.

## Project reports

- [`NN-Report-MSRFnet&CNN1.pdf`](NN-Report-MSRFnet%26CNN1.pdf)
- [`NN-Report-SceneNet.pdf`](NN-Report-SceneNet.pdf)
- [`NN-Report-ViT.pdf`](NN-Report-ViT.pdf)

The notebook [`NN-Project.ipynb`](NN-Project.ipynb) contains earlier experimentation and result development.

## Reproducibility

- The shared split is seeded with `42`.
- Validation and test images are resized to 256 x 256.
- Validation/test preprocessing uses the fixed dataset mean and standard deviation:
  - Mean: `[0.355286, 0.375926, 0.331709]`
  - Standard deviation: `[0.196077, 0.179657, 0.178323]`
- Each model defines its own training augmentations.
- Saved checkpoints and probability arrays are included to reproduce inference and ensemble workflows.

## License

This project is licensed under the [MIT License](LICENSE).
