# ==============================================================================
# MSRFNet — standalone local pipeline
# Includes the v2 training and v3 model-soup/calibration workflows.
# ==============================================================================

# --------------------------------------------------------------------------
# Imports and reproducibility
# --------------------------------------------------------------------------
import random

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import softmax
from sklearn.metrics import classification_report, confusion_matrix
from torch.optim.swa_utils import AveragedModel, update_bn
from torchvision import transforms

import torch
import torch.nn as nn
import torch.nn.functional as F

if __package__:
    from .preprocessing import (
        CLASSES,
        DATA_DIR,
        IMG_SIZE,
        PROJECT_DIR,
        SEED,
        class_to_idx,
        create_data_loaders,
        dataset_mean,
        dataset_std,
        idx_to_class,
        test_df,
        train_df,
        val_df,
    )
else:
    from preprocessing import (
        CLASSES,
        DATA_DIR,
        IMG_SIZE,
        PROJECT_DIR,
        SEED,
        class_to_idx,
        create_data_loaders,
        dataset_mean,
        dataset_std,
        idx_to_class,
        test_df,
        train_df,
        val_df,
    )

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)
print("Using device:", DEVICE)


# --------------------------------------------------------------------------
# Dataset paths and basic settings
# --------------------------------------------------------------------------
MODEL_WEIGHTS_DIR = (
    PROJECT_DIR / "Model_Weights" / "msrfnet versions"
)
V2_WEIGHTS_DIR = MODEL_WEIGHTS_DIR / "v2"
V3_WEIGHTS_DIR = MODEL_WEIGHTS_DIR / "v3"
V2_VAL_PROBS_PATH = (
    V2_WEIGHTS_DIR / "msrfnet_v2_256_val_probs.npy"
)
V2_TEST_PROBS_PATH = (
    V2_WEIGHTS_DIR / "msrfnet_v2_256_probs.npy"
)
CALIBRATED_VAL_PROBS_PATH = (
    V3_WEIGHTS_DIR / "msrfnet_v2_calibrated_val_probs.npy"
)
CALIBRATED_TEST_PROBS_PATH = (
    V3_WEIGHTS_DIR / "msrfnet_v2_calibrated_test_probs.npy"
)
SUBMISSION_PATH = (
    PROJECT_DIR / "submission_msrfnet_calibrated.csv"
)

print("Using dataset directory:", DATA_DIR)


print("Training samples:", len(train_df))
print("Validation samples:", len(val_df))
print("Test samples:", len(test_df))
print("Class mapping:", class_to_idx)


# --------------------------------------------------------------------------
# Model-specific training augmentation
# --------------------------------------------------------------------------
train_transform = transforms.Compose([
    transforms.RandomResizedCrop(
        IMG_SIZE,
        scale=(0.8, 1.0),
    ),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomVerticalFlip(p=0.5),
    transforms.RandomApply(
        [transforms.RandomRotation((90, 90))],
        p=0.5,
    ),
    transforms.ColorJitter(
        brightness=0.1,
        contrast=0.1,
    ),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=dataset_mean,
        std=dataset_std,
    ),
])

use_pin_memory = DEVICE.type == "cuda"
train_loader, val_loader, test_loader = create_data_loaders(
    train_transform,
    pin_memory=use_pin_memory,
)


# --------------------------------------------------------------------------
# Stem
# Two stride-2 convolutions reduce the input spatial dimensions by four.
# --------------------------------------------------------------------------
class Stem(nn.Module):
    def __init__(self):
        super().__init__()

        self.net = nn.Sequential(
            nn.Conv2d(
                in_channels=3,
                out_channels=16,
                kernel_size=3,
                stride=2,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(16),
            nn.GELU(),
            nn.Conv2d(
                in_channels=16,
                out_channels=32,
                kernel_size=3,
                stride=2,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(32),
            nn.GELU(),
        )

    def forward(self, x):
        return self.net(x)


# --------------------------------------------------------------------------
# Residual block
# Adds a shortcut connection; projects the shortcut when dimensions change.
# --------------------------------------------------------------------------
class ResBlock(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        stride=1,
    ):
        super().__init__()

        self.main_path = nn.Sequential(
            nn.Conv2d(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=3,
                stride=stride,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
            nn.Conv2d(
                in_channels=out_channels,
                out_channels=out_channels,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
        )

        if (
            stride != 1
            or in_channels != out_channels
        ):
            self.shortcut = nn.Sequential(
                nn.Conv2d(
                    in_channels=in_channels,
                    out_channels=out_channels,
                    kernel_size=1,
                    stride=stride,
                    padding=0,
                    bias=False,
                ),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

        self.gelu = nn.GELU()

    def forward(self, x):
        residual = (
            self.main_path(x)
            + self.shortcut(x)
        )
        return self.gelu(residual)


# --------------------------------------------------------------------------
# MSRFNet backbone
# Returns feature maps from three resolutions for multi-scale classification.
# --------------------------------------------------------------------------
class MSRFBackbone(nn.Module):
    def __init__(self):
        super().__init__()

        self.stem = Stem()

        self.stage1 = nn.Sequential(
            ResBlock(32, 32, stride=1),
            ResBlock(32, 32, stride=1),
        )

        self.stage2 = self.make_stage(
            32,
            64,
            stride=2,
        )
        self.stage3 = self.make_stage(
            64,
            128,
            stride=2,
        )
        self.stage4 = self.make_stage(
            128,
            256,
            stride=2,
        )

        self.out_channels = (
            64,
            128,
            256,
        )

    @staticmethod
    def make_stage(
        in_channels,
        out_channels,
        stride,
    ):
        return nn.Sequential(
            ResBlock(
                in_channels,
                out_channels,
                stride,
            ),
            ResBlock(
                out_channels,
                out_channels,
                stride=1,
            ),
        )

    def forward(self, x):
        x = self.stem(x)
        stage1_features = self.stage1(x)

        stage2_features = self.stage2(
            stage1_features
        )
        stage3_features = self.stage3(
            stage2_features
        )
        stage4_features = self.stage4(
            stage3_features
        )

        return (
            stage2_features,
            stage3_features,
            stage4_features,
        )


# --------------------------------------------------------------------------
# MSRFNet neck
# Pools each backbone scale, batch-normalizes, then concatenates features.
# --------------------------------------------------------------------------
class MSRFNeck(nn.Module):
    def __init__(
        self,
        in_channels=(64, 128, 256),
    ):
        super().__init__()

        self.avg_pool = nn.AdaptiveAvgPool2d(
            (1, 1)
        )

        channels2, channels3, channels4 = (
            in_channels
        )

        self.bn2 = nn.BatchNorm1d(channels2)
        self.bn3 = nn.BatchNorm1d(channels3)
        self.bn4 = nn.BatchNorm1d(channels4)

        self.out_features = sum(in_channels)

    def forward(
        self,
        stage2_features,
        stage3_features,
        stage4_features,
    ):
        # Global-average-pool each feature map.
        pooled2 = self.avg_pool(
            stage2_features
        )
        pooled3 = self.avg_pool(
            stage3_features
        )
        pooled4 = self.avg_pool(
            stage4_features
        )

        # Flatten to one feature vector per input image.
        features2 = torch.flatten(
            pooled2,
            1,
        )
        features3 = torch.flatten(
            pooled3,
            1,
        )
        features4 = torch.flatten(
            pooled4,
            1,
        )

        # Normalize each scale independently.
        features2 = self.bn2(features2)
        features3 = self.bn3(features3)
        features4 = self.bn4(features4)

        # Concatenate multi-scale features into a 448-value vector.
        return torch.cat(
            [
                features2,
                features3,
                features4,
            ],
            dim=1,
        )


# --------------------------------------------------------------------------
# MSRFNet classifier head
# Applies dropout and projects the concatenated feature vector to class logits.
# --------------------------------------------------------------------------
class MSRFClassifierHead(nn.Module):
    def __init__(
        self,
        in_features,
        out_classes,
        dropout_p=0.4,
    ):
        super().__init__()

        self.head = nn.Sequential(
            nn.Dropout(dropout_p),
            nn.Linear(
                in_features,
                out_classes,
            ),
        )

    def forward(self, features):
        return self.head(features)


# --------------------------------------------------------------------------
# Complete MSRFNet model
# Connects the backbone, multi-scale neck, and classification head.
# --------------------------------------------------------------------------
class MSRFNet(nn.Module):
    def __init__(
        self,
        num_classes=11,
        dropout_p=0.4,
    ):
        super().__init__()

        self.backbone = MSRFBackbone()

        self.neck = MSRFNeck(
            in_channels=self.backbone.out_channels
        )

        self.head = MSRFClassifierHead(
            in_features=self.neck.out_features,
            out_classes=num_classes,
            dropout_p=dropout_p,
        )

    def forward(self, x):
        stage2, stage3, stage4 = (
            self.backbone(x)
        )

        features = self.neck(
            stage2,
            stage3,
            stage4,
        )

        return self.head(features)


# --------------------------------------------------------------------------
# Model shape and parameter-count check
# --------------------------------------------------------------------------
model = MSRFNet(
    num_classes=len(CLASSES),
    dropout_p=0.4,
)

dummy_images = torch.randn(
    2,
    3,
    IMG_SIZE,
    IMG_SIZE,
)

dummy_logits = model(dummy_images)

total_params = sum(
    parameter.numel()
    for parameter in model.parameters()
)

trainable_params = sum(
    parameter.numel()
    for parameter in model.parameters()
    if parameter.requires_grad
)

print("Final output shape:", dummy_logits.shape)
print(f"Total parameters: {total_params:,}")
print(f"Trainable parameters: {trainable_params:,}")


# --------------------------------------------------------------------------
# MixUp and CutMix helpers
# Mixes images within a batch and returns both labels and the mix ratio.
# --------------------------------------------------------------------------
def rand_bbox(size, lam):
    width = size[2]
    height = size[3]

    cut_ratio = np.sqrt(1.0 - lam)
    cut_width = int(width * cut_ratio)
    cut_height = int(height * cut_ratio)

    center_x = np.random.randint(width)
    center_y = np.random.randint(height)

    x1 = np.clip(
        center_x - cut_width // 2,
        0,
        width,
    )
    y1 = np.clip(
        center_y - cut_height // 2,
        0,
        height,
    )
    x2 = np.clip(
        center_x + cut_width // 2,
        0,
        width,
    )
    y2 = np.clip(
        center_y + cut_height // 2,
        0,
        height,
    )

    return x1, y1, x2, y2


def apply_mixup_or_cutmix(
    images,
    labels,
    p=0.5,
    mixup_alpha=0.2,
    cutmix_alpha=1.0,
):
    # Leave some batches unchanged.
    if np.random.rand() > p:
        return images, labels, labels, 1.0

    permutation = torch.randperm(
        images.size(0),
        device=images.device,
    )

    if np.random.rand() < 0.5:
        # MixUp blends each image with another image.
        lam = np.random.beta(
            mixup_alpha,
            mixup_alpha,
        )

        mixed_images = (
            lam * images
            + (1.0 - lam)
            * images[permutation]
        )
    else:
        # CutMix replaces a rectangle with pixels from another image.
        lam = np.random.beta(
            cutmix_alpha,
            cutmix_alpha,
        )

        x1, y1, x2, y2 = rand_bbox(
            images.size(),
            lam,
        )

        mixed_images = images.clone()
        mixed_images[
            :,
            :,
            x1:x2,
            y1:y2,
        ] = images[
            permutation,
            :,
            x1:x2,
            y1:y2,
        ]

        # Recompute lambda from the actual replaced area.
        lam = 1.0 - (
            (x2 - x1)
            * (y2 - y1)
            / (
                images.size(-1)
                * images.size(-2)
            )
        )

    return (
        mixed_images,
        labels,
        labels[permutation],
        lam,
    )


# --------------------------------------------------------------------------
# One training epoch
# Trains using MixUp/CutMix and tracks weighted accuracy for mixed targets.
# --------------------------------------------------------------------------
def train_one_epoch(
    model,
    dataloader,
    criterion,
    optimizer,
    device,
):
    model.train()

    running_loss = 0.0
    correct_predictions = 0.0
    total_samples = 0

    for images, labels in dataloader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        mixed_images, targets_a, targets_b, lam = (
            apply_mixup_or_cutmix(
                images,
                labels,
            )
        )

        logits = model(mixed_images)

        loss = (
            lam * criterion(logits, targets_a)
            + (1.0 - lam)
            * criterion(logits, targets_b)
        )

        loss.backward()
        optimizer.step()

        running_loss += (
            loss.item()
            * images.size(0)
        )

        predictions = logits.argmax(dim=1)

        correct_predictions += (
            lam
            * (predictions == targets_a)
            .sum()
            .item()
            + (1.0 - lam)
            * (predictions == targets_b)
            .sum()
            .item()
        )

        total_samples += images.size(0)

    epoch_loss = (
        running_loss
        / total_samples
    )
    epoch_accuracy = (
        correct_predictions
        / total_samples
    )

    return epoch_loss, epoch_accuracy


# --------------------------------------------------------------------------
# Validation epoch
# Evaluates standard, unmixed images and labels.
# --------------------------------------------------------------------------
def validate_one_epoch(
    model,
    dataloader,
    criterion,
    device,
):
    model.eval()

    running_loss = 0.0
    correct_predictions = 0
    total_samples = 0

    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(device)
            labels = labels.to(device)

            logits = model(images)
            loss = criterion(logits, labels)

            running_loss += (
                loss.item()
                * images.size(0)
            )

            predictions = logits.argmax(dim=1)

            correct_predictions += (
                predictions == labels
            ).sum().item()

            total_samples += images.size(0)

    epoch_loss = (
        running_loss
        / total_samples
    )
    epoch_accuracy = (
        correct_predictions
        / total_samples
    )

    return epoch_loss, epoch_accuracy


# --------------------------------------------------------------------------
# Original MSRFNet v2 training setup
# Set RUN_BASE_TRAINING=True to train from scratch and save the best checkpoint.
# --------------------------------------------------------------------------
RUN_BASE_TRAINING = False

EPOCHS = 80
BASE_CHECKPOINT = (
    V2_WEIGHTS_DIR / "best_msrfnet_v2_256.pth"
)

if RUN_BASE_TRAINING:
    model = MSRFNet(
        num_classes=len(CLASSES),
        dropout_p=0.4,
    ).to(DEVICE)

    criterion = nn.CrossEntropyLoss(
        label_smoothing=0.05
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-3,
        weight_decay=1e-2,
    )

    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=EPOCHS,
            eta_min=1e-6,
        )
    )

    best_val_acc = 0.0
    history = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
    }

    for epoch in range(EPOCHS):
        train_loss, train_acc = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            DEVICE,
        )

        val_loss, val_acc = validate_one_epoch(
            model,
            val_loader,
            criterion,
            DEVICE,
        )

        scheduler.step()
        current_lr = optimizer.param_groups[0]["lr"]

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        print(
            f"Epoch [{epoch + 1:02d}/{EPOCHS:02d}] "
            f"| Train Loss: {train_loss:.4f} "
            f"| Train Acc: {train_acc * 100:.2f}% "
            f"| Val Loss: {val_loss:.4f} "
            f"| Val Acc: {val_acc * 100:.2f}% "
            f"| LR: {current_lr:.6f}"
        )

        # Keep the checkpoint with the best validation accuracy.
        if val_acc > best_val_acc:
            best_val_acc = val_acc

            torch.save(
                model.state_dict(),
                BASE_CHECKPOINT,
            )

            print(
                "  --> Saved best model "
                f"(Val Acc: {best_val_acc * 100:.2f}%)"
            )

    print(
        "Training complete. Best validation accuracy:"
        f" {best_val_acc * 100:.2f}%"
    )


# --------------------------------------------------------------------------
# Eight-view dihedral TTA
# Averages softmax probabilities from four rotations and horizontal flips.
# --------------------------------------------------------------------------
@torch.no_grad()
def extract_8x_tta_probs(
    model,
    loader,
    num_classes,
    device,
    is_test=False,
):
    model.eval()

    probability_batches = []
    target_batches = []
    image_ids = []

    use_amp = device.type == "cuda"

    for batch in loader:
        images = batch[0].to(
            device,
            non_blocking=True,
        )

        if is_test:
            image_ids.extend(batch[1])
        else:
            target_batches.append(
                batch[1].numpy()
            )

        batch_probs = torch.zeros(
            (
                images.size(0),
                num_classes,
            ),
            device=device,
        )

        with torch.autocast(
            device_type=device.type,
            enabled=use_amp,
        ):
            for rotation_index in range(4):
                rotated = torch.rot90(
                    images,
                    k=rotation_index,
                    dims=[2, 3],
                )

                batch_probs += torch.softmax(
                    model(rotated).float(),
                    dim=1,
                )

                flipped = torch.flip(
                    rotated,
                    dims=[3],
                )

                batch_probs += torch.softmax(
                    model(flipped).float(),
                    dim=1,
                )

        batch_probs /= 8.0
        probability_batches.append(
            batch_probs.cpu().numpy()
        )

    probabilities = np.concatenate(
        probability_batches,
        axis=0,
    )

    if is_test:
        return probabilities, image_ids

    targets = np.concatenate(
        target_batches,
        axis=0,
    )

    return probabilities, targets


# --------------------------------------------------------------------------
# Optional 8-view evaluation of a trained checkpoint
# Set RUN_8X_EVALUATION=True after a checkpoint exists.
# --------------------------------------------------------------------------
RUN_8X_EVALUATION = False

if RUN_8X_EVALUATION:
    inference_model = MSRFNet(
        num_classes=len(CLASSES)
    ).to(DEVICE)

    inference_model.load_state_dict(
        torch.load(
            BASE_CHECKPOINT,
            map_location=DEVICE,
            weights_only=True,
        )
    )

    val_probs, val_targets = extract_8x_tta_probs(
        inference_model,
        val_loader,
        len(CLASSES),
        DEVICE,
        is_test=False,
    )

    test_probs, test_image_ids = extract_8x_tta_probs(
        inference_model,
        test_loader,
        len(CLASSES),
        DEVICE,
        is_test=True,
    )

    val_predictions = val_probs.argmax(axis=1)

    print(
        "MSRFNet 8x TTA validation accuracy:"
        f" {(val_predictions == val_targets).mean() * 100:.2f}%"
    )

    print(
        classification_report(
            val_targets,
            val_predictions,
            target_names=CLASSES,
            digits=4,
        )
    )

    confusion = confusion_matrix(
        val_targets,
        val_predictions,
    )

    confused_pairs = []

    for true_index in range(len(CLASSES)):
        for predicted_index in range(len(CLASSES)):
            if (
                true_index != predicted_index
                and confusion[
                    true_index,
                    predicted_index,
                ] > 0
            ):
                confused_pairs.append(
                    (
                        confusion[
                            true_index,
                            predicted_index,
                        ],
                        CLASSES[true_index],
                        CLASSES[predicted_index],
                    )
                )

    confused_pairs.sort(reverse=True)

    print("Top misclassified pairs (count | true -> predicted):")
    for count, true_class, predicted_class in confused_pairs[:10]:
        print(
            f"{count:3d} | "
            f"{true_class} -> {predicted_class}"
        )

    np.save(
        V2_VAL_PROBS_PATH,
        val_probs,
    )
    np.save(
        V2_TEST_PROBS_PATH,
        test_probs,
    )


# --------------------------------------------------------------------------
# Model-soup fine-tuning
# Loads a trained base checkpoint, fine-tunes for six epochs, and averages
# the weights using Stochastic Weight Averaging.
# --------------------------------------------------------------------------
RUN_MODEL_SOUP_PIPELINE = False
RUN_CALIBRATED_INFERENCE = True

# Change this path if using a checkpoint stored elsewhere.
BASE_WEIGHTS = BASE_CHECKPOINT
SOUP_WEIGHTS = V3_WEIGHTS_DIR / "msrfnet_v2_soup_256.pth"

if RUN_MODEL_SOUP_PIPELINE:
    if not BASE_WEIGHTS.is_file():
        raise FileNotFoundError(
            f"Base checkpoint not found: {BASE_WEIGHTS}"
        )

    soup_base = MSRFNet(
        num_classes=len(CLASSES)
    ).to(DEVICE)

    soup_base.load_state_dict(
        torch.load(
            BASE_WEIGHTS,
            map_location=DEVICE,
            weights_only=True,
        )
    )

    # SWA tracks an average of the fine-tuned model weights.
    swa_model = AveragedModel(soup_base)

    optimizer = torch.optim.AdamW(
        soup_base.parameters(),
        lr=2e-5,
        weight_decay=1e-4,
    )

    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=6,
            eta_min=2e-6,
        )
    )

    criterion = nn.CrossEntropyLoss(
        label_smoothing=0.05
    )

    print("Starting 6-epoch model-soup fine-tuning...")

    for epoch in range(1, 7):
        soup_base.train()
        running_loss = 0.0

        for images, labels in train_loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad()

            outputs = soup_base(images)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            running_loss += (
                loss.item()
                * images.size(0)
            )

        scheduler.step()

        # Add this epoch's model weights to the SWA average.
        swa_model.update_parameters(soup_base)

        average_train_loss = (
            running_loss
            / len(train_loader.dataset)
        )

        print(
            f"Soup Epoch [{epoch}/6] "
            f"| Train Loss: {average_train_loss:.4f}"
        )

    # Recalculate BatchNorm statistics for the averaged model.
    print("Updating BatchNorm statistics for model soup...")

    update_bn(
        train_loader,
        swa_model,
        device=DEVICE,
    )

    # Save the averaged model without the SWA wrapper.
    torch.save(
        swa_model.module.state_dict(),
        SOUP_WEIGHTS,
    )

    print(
        f"Saved model-soup checkpoint: {SOUP_WEIGHTS}"
    )


# --------------------------------------------------------------------------
# Sixteen-view multiscale inference
# Averages raw logits over two image sizes and eight dihedral transforms.
# --------------------------------------------------------------------------
@torch.no_grad()
def predict_16x_multiscale_logits(
    model,
    loader,
    scales=(256, 288),
    is_test=False,
):
    model.eval()

    all_logits = []
    all_targets = []

    for batch in loader:
        images = batch[0].to(
            DEVICE,
            non_blocking=True,
        )

        if not is_test:
            all_targets.append(
                batch[1].numpy()
            )

        batch_logits = torch.zeros(
            (
                images.size(0),
                len(CLASSES),
            ),
            device=DEVICE,
        )

        total_views = len(scales) * 8

        for scale in scales:
            # Resize normalized images when evaluating at another scale.
            if images.shape[-1] != scale:
                scaled_images = F.interpolate(
                    images,
                    size=(scale, scale),
                    mode="bilinear",
                    align_corners=False,
                )
            else:
                scaled_images = images

            # Four rotations plus their horizontal flips.
            for rotation_index in range(4):
                rotated = torch.rot90(
                    scaled_images,
                    k=rotation_index,
                    dims=[2, 3],
                )

                batch_logits += model(rotated)

                flipped = torch.flip(
                    rotated,
                    dims=[3],
                )

                batch_logits += model(flipped)

        batch_logits /= total_views
        all_logits.append(
            batch_logits.cpu().numpy()
        )

    logits = np.vstack(all_logits)

    if is_test:
        return logits

    targets = np.concatenate(
        all_targets,
        axis=0,
    )

    return logits, targets


# --------------------------------------------------------------------------
# Calibration and submission
# Loads the model-soup checkpoint, performs 16-view TTA, then calibrates
# validation/test probabilities using temperature scaling and class weights.
# --------------------------------------------------------------------------
if RUN_CALIBRATED_INFERENCE:
    if not SOUP_WEIGHTS.is_file():
        raise FileNotFoundError(
            f"Model-soup checkpoint not found: {SOUP_WEIGHTS}"
        )

    eval_model = MSRFNet(
        num_classes=len(CLASSES)
    ).to(DEVICE)

    eval_model.load_state_dict(
        torch.load(
            SOUP_WEIGHTS,
            map_location=DEVICE,
            weights_only=True,
        )
    )

    eval_model.eval()

    # Collect multiscale TTA logits for validation and test.
    val_logits, val_targets = (
        predict_16x_multiscale_logits(
            eval_model,
            val_loader,
            scales=(256, 288),
            is_test=False,
        )
    )

    test_logits = predict_16x_multiscale_logits(
        eval_model,
        test_loader,
        scales=(256, 288),
        is_test=True,
    )

    raw_val_accuracy = (
        val_logits.argmax(axis=1)
        == val_targets
    ).mean()

    print(
        "16x multiscale TTA validation accuracy "
        f"before calibration: {raw_val_accuracy * 100:.2f}%"
    )

    # Fit one temperature parameter by minimizing validation NLL.
    def nll_loss(temperature, logits, targets):
        temperature_value = temperature[0]

        probabilities = softmax(
            logits / temperature_value,
            axis=1,
        )

        probabilities = np.clip(
            probabilities,
            1e-12,
            1.0,
        )

        return -np.mean(
            np.log(
                probabilities[
                    np.arange(len(targets)),
                    targets,
                ]
            )
        )

    temperature_result = minimize(
        nll_loss,
        x0=[1.0],
        args=(val_logits, val_targets),
        bounds=[(0.1, 10.0)],
    )

    best_temperature = temperature_result.x[0]

    print(
        f"Optimal temperature: {best_temperature:.4f}"
    )

    calibrated_val_probs = softmax(
        val_logits / best_temperature,
        axis=1,
    )

    calibrated_test_probs = softmax(
        test_logits / best_temperature,
        axis=1,
    )

    # Fit small, regularized per-class probability multipliers.
    def class_calibration_loss(
        alpha,
        probabilities,
        targets,
        l2_reg=0.05,
    ):
        scaled = probabilities * alpha
        scaled /= scaled.sum(
            axis=1,
            keepdims=True,
        )

        scaled = np.clip(
            scaled,
            1e-12,
            1.0,
        )

        nll = -np.mean(
            np.log(
                scaled[
                    np.arange(len(targets)),
                    targets,
                ]
            )
        )

        regularization = l2_reg * np.sum(
            (alpha - 1.0) ** 2
        )

        return nll + regularization

    num_classes = calibrated_val_probs.shape[1]

    alpha_result = minimize(
        class_calibration_loss,
        x0=np.ones(num_classes),
        args=(
            calibrated_val_probs,
            val_targets,
            0.05,
        ),
        bounds=[
            (0.7, 1.3)
            for _ in range(num_classes)
        ],
    )

    best_alpha = alpha_result.x

    # Apply class multipliers and normalize rows back to probabilities.
    final_val_probs = (
        calibrated_val_probs
        * best_alpha
    )
    final_val_probs /= final_val_probs.sum(
        axis=1,
        keepdims=True,
    )

    final_test_probs = (
        calibrated_test_probs
        * best_alpha
    )
    final_test_probs /= final_test_probs.sum(
        axis=1,
        keepdims=True,
    )

    final_val_accuracy = (
        final_val_probs.argmax(axis=1)
        == val_targets
    ).mean()

    print(
        "Final calibrated 16x TTA validation accuracy:"
        f" {final_val_accuracy * 100:.2f}%"
    )

    # Save the calibrated arrays for later use or ensembling.
    np.save(
        CALIBRATED_VAL_PROBS_PATH,
        final_val_probs,
    )
    np.save(
        CALIBRATED_TEST_PROBS_PATH,
        final_test_probs,
    )

    # Convert predictions to class labels and write the submission file.
    test_predictions = [
        idx_to_class[index]
        for index in final_test_probs.argmax(axis=1)
    ]

    submission = pd.DataFrame({
        "image_id": test_df["image_id"],
        "label": test_predictions,
    })

    submission.to_csv(
        SUBMISSION_PATH,
        index=False,
    )

    print(
        "Saved calibrated probability files and "
        "submission_msrfnet_calibrated.csv"
    )