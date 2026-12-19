"""Standalone SceneNet training and inference script."""

import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torchvision import transforms

if __package__:
    from .preprocessing import (
        BATCH_SIZE,
        CLASSES,
        IMG_SIZE,
        NUM_WORKERS,
        PROJECT_DIR,
        SEED,
        TEST_DIR,
        TRAIN_DIR,
        create_loader,
        dataset_mean,
        dataset_std,
        idx_to_class,
        test_df,
        train_df,
        val_df,
        val_transform,
    )
else:
    from preprocessing import (
        BATCH_SIZE,
        CLASSES,
        IMG_SIZE,
        NUM_WORKERS,
        PROJECT_DIR,
        SEED,
        TEST_DIR,
        TRAIN_DIR,
        create_loader,
        dataset_mean,
        dataset_std,
        idx_to_class,
        test_df,
        train_df,
        val_df,
        val_transform,
    )

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)
MODEL_DIR = PROJECT_DIR / "Model_Weights" / "SceneNet"
CHECKPOINT_PATH = MODEL_DIR / "scenenet_best.pth"
VAL_PROBS_PATH = MODEL_DIR / "scenenet_val_probs.npy"
TEST_PROBS_PATH = MODEL_DIR / "scenenet_test_probs.npy"
use_pin_memory = DEVICE.type == "cuda"
SUBMISSION_PATH = PROJECT_DIR / "submission_scenenet.csv"
val_loader = create_loader(
    val_df,
    TRAIN_DIR,
    val_transform,
    batch_size=BATCH_SIZE,
    num_workers=NUM_WORKERS,
    pin_memory=use_pin_memory,
)
test_loader = create_loader(
    test_df,
    TEST_DIR,
    val_transform,
    batch_size=BATCH_SIZE,
    num_workers=NUM_WORKERS,
    pin_memory=use_pin_memory,
    is_test=True,
)

# --------------------------------------------------------------------------
# Stem block
# Reduces a 224x224 RGB image to 32x56x56 using two strided convolutions.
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
# Learns a residual correction while a projection shortcut handles channel
# or spatial-size changes.
# --------------------------------------------------------------------------
class ResBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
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

        # Project the shortcut when spatial dimensions or channel counts differ.
        if stride != 1 or in_channels != out_channels:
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
        residual = self.main_path(x) + self.shortcut(x)
        return self.gelu(residual)


# --------------------------------------------------------------------------
# SceneNet model
# Stem -> four residual stages -> global average pooling -> classifier.
# --------------------------------------------------------------------------
class SceneNet(nn.Module):
    def __init__(
        self,
        num_classes=11,
        widths=(32, 64, 128, 256),
        blocks_per_stage=(2, 2, 2, 2),
        dropout=0.3,
    ):
        super().__init__()

        # 224/256x224/256 -> 32x56x56
        self.stem = Stem()

        # Build the four residual stages.
        layers = []
        in_ch = 32

        for stage_index, (out_ch, n_blocks) in enumerate(
            zip(widths, blocks_per_stage)
        ):
            # Only later stages reduce spatial resolution:
            # 56 -> 28 -> 14 -> 7.
            stride = 1 if stage_index == 0 else 2
            layers.append(
                ResBlock(
                    in_ch,
                    out_ch,
                    stride=stride,
                )
            )

            # Add the remaining residual blocks without downsampling.
            for _ in range(n_blocks - 1):
                layers.append(
                    ResBlock(
                        out_ch,
                        out_ch,
                        stride=1,
                    )
                )

            in_ch = out_ch

        self.stages = nn.Sequential(*layers)

        # Convert the final feature map to class logits.
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(in_ch, num_classes),
        )

        # Initialize convolution weights using Kaiming initialization.
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(
                    module.weight,
                    mode="fan_out",
                    nonlinearity="relu",
                )

    def forward(self, x):
        x = self.stem(x)
        x = self.stages(x)
        return self.head(x)


# --------------------------------------------------------------------------
# MixUp and CutMix augmentation
# Creates mixed batches and simultaneously returns the two target labels.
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
    # Keep the batch unchanged with probability p; useful for clean batches.
    if np.random.rand() > p:
        return images, labels, labels, 1.0

    batch_size = images.size(0)
    permuted_indices = torch.randperm(
        batch_size,
        device=images.device,
    )

    # Choose MixUp or CutMix with equal probability.
    if np.random.rand() < 0.5:
        # MixUp: blend every image with a second randomly permuted image.
        lam = np.random.beta(
            mixup_alpha,
            mixup_alpha,
        )
        mixed_images = (
            lam * images
            + (1.0 - lam)
            * images[permuted_indices]
        )
    else:
        # CutMix: copy a rectangular region from a randomly permuted image.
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
            permuted_indices,
            :,
            x1:x2,
            y1:y2,
        ]

        # Correct lambda using the exact copied image-area ratio.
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
        labels[permuted_indices],
        lam,
    )


# --------------------------------------------------------------------------
# Enhanced training transform
# Applies stronger geometric and color augmentation to training images.
# --------------------------------------------------------------------------
enhanced_train_transform = transforms.Compose([
    transforms.RandomResizedCrop(
        IMG_SIZE,
        scale=(0.8, 1.0),
        ratio=(0.9, 1.1),
    ),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomVerticalFlip(p=0.5),
    transforms.RandomApply(
        [transforms.RandomRotation((90, 90))],
        p=0.5,
    ),
    transforms.ColorJitter(
        brightness=0.2,
        contrast=0.2,
        saturation=0.2,
        hue=0.05,
    ),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=dataset_mean,
        std=dataset_std,
    ),
    transforms.RandomErasing(
        p=0.25,
        scale=(0.02, 0.15),
    ),
])

enhanced_train_loader = create_loader(
    train_df,
    TRAIN_DIR,
    enhanced_train_transform,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=NUM_WORKERS,
    pin_memory=(DEVICE.type == "cuda"),
    drop_last=True,
)


# --------------------------------------------------------------------------
# Eight-view test-time augmentation
# Tests rotations and horizontal flips, averages probabilities, and extracts
# validation targets or test image IDs.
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
            target_batches.append(batch[1].numpy())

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
            # Four rotations combined with original/horizontally-flipped views.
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

        # Divide by the eight generated predictions.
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
# SceneNet training configuration
# Set RUN_TRAINING_SCENENET to True to perform training.
# --------------------------------------------------------------------------
RUN_TRAINING_SCENENET = False
RUN_INFERENCE_SCENENET = True
SCENENET_BEST_PATH = CHECKPOINT_PATH

SCENENET_HPARAMS = {
    "epochs": 60,
    "lr": 2e-3,
    "weight_decay": 5e-2,
    "label_smoothing": 0.05,
    "dropout": 0.3,
    "grad_clip": 1.0,
    "patience": 10,
    "use_amp": True,
}

if RUN_TRAINING_SCENENET:
    scenenet_model = SceneNet(
        num_classes=len(CLASSES),
        dropout=SCENENET_HPARAMS["dropout"],
    ).to(DEVICE)

    criterion = nn.CrossEntropyLoss(
        label_smoothing=(
            SCENENET_HPARAMS["label_smoothing"]
        )
    )

    optimizer = torch.optim.AdamW(
        scenenet_model.parameters(),
        lr=SCENENET_HPARAMS["lr"],
        weight_decay=(
            SCENENET_HPARAMS["weight_decay"]
        ),
    )

    scheduler = (
        torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=SCENENET_HPARAMS["lr"],
            epochs=SCENENET_HPARAMS["epochs"],
            steps_per_epoch=(
                len(enhanced_train_loader)
            ),
            pct_start=0.2,
        )
    )

    use_amp = (
        SCENENET_HPARAMS["use_amp"]
        and DEVICE.type == "cuda"
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=use_amp,
    )

    best_scenenet_acc = 0.0
    epochs_no_improve = 0
    # ----------------------------------------------------------------------
    # Training and validation loop
    # ----------------------------------------------------------------------
    for epoch in range(
        1,
        SCENENET_HPARAMS["epochs"] + 1,
    ):
        scenenet_model.train()

        train_loss = 0.0
        train_correct = 0
        train_total = 0

        for images, labels in enhanced_train_loader:
            images = images.to(
                DEVICE,
                non_blocking=True,
            )
            labels = labels.to(
                DEVICE,
                non_blocking=True,
            )

            # Generate the mixed batch and the two corresponding targets.
            (
                mixed_images,
                targets_a,
                targets_b,
                lam,
            ) = apply_mixup_or_cutmix(
                images,
                labels,
                p=0.5,
            )

            optimizer.zero_grad(set_to_none=True)

            # Mixed precision is enabled when AMP and CUDA are available.
            with torch.autocast(
                device_type=DEVICE.type,
                enabled=use_amp,
            ):
                outputs = scenenet_model(mixed_images)

                loss = (
                    lam
                    * criterion(
                        outputs,
                        targets_a,
                    )
                    + (1.0 - lam)
                    * criterion(
                        outputs,
                        targets_b,
                    )
                )

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)

            nn.utils.clip_grad_norm_(
                scenenet_model.parameters(),
                SCENENET_HPARAMS["grad_clip"],
            )

            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            train_loss += loss.item() * images.size(0)

            predictions = outputs.argmax(dim=1)

            # Track approximate accuracy using the mixing ratio.
            train_correct += (
                lam
                * (
                    predictions
                    == targets_a
                ).sum().item()
                + (1.0 - lam)
                * (
                    predictions
                    == targets_b
                ).sum().item()
            )
            train_total += images.size(0)

        # ------------------------------------------------------------------
        # Validation
        # ------------------------------------------------------------------
        scenenet_model.eval()

        val_loss = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(
                    DEVICE,
                    non_blocking=True,
                )
                labels = labels.to(
                    DEVICE,
                    non_blocking=True,
                )

                with torch.autocast(
                    device_type=DEVICE.type,
                    enabled=use_amp,
                ):
                    outputs = scenenet_model(images)
                    loss = criterion(
                        outputs,
                        labels,
                    )

                val_loss += (
                    loss.item()
                    * images.size(0)
                )
                val_correct += (
                    outputs.argmax(dim=1)
                    == labels
                ).sum().item()
                val_total += labels.size(0)

        train_loss /= train_total
        train_accuracy = (
            train_correct
            / train_total
        )
        val_loss /= val_total
        val_accuracy = (
            val_correct
            / val_total
        )

        print(
            f"SceneNet Epoch "
            f"[{epoch:02d}/"
            f"{SCENENET_HPARAMS['epochs']}] "
            f"| Train Loss: {train_loss:.4f} "
            f"Acc: {train_accuracy * 100:.2f}% "
            f"| Val Loss: {val_loss:.4f} "
            f"Acc: {val_accuracy * 100:.2f}%"
        )

        # Save the model only after an improved validation result.
        if val_accuracy > best_scenenet_acc:
            best_scenenet_acc = val_accuracy
            epochs_no_improve = 0

            torch.save(
                scenenet_model.state_dict(),
                SCENENET_BEST_PATH,
            )
        else:
            epochs_no_improve += 1

            # Stop if validation accuracy has not improved for the patience period.
            if (
                epochs_no_improve
                >= SCENENET_HPARAMS["patience"]
            ):
                print(
                    "Early stopping triggered "
                    "for SceneNet."
                )
                break

    print(
        "Best SceneNet Single-Crop "
        f"Val Acc: "
        f"{best_scenenet_acc * 100:.2f}%"
    )

    # Restore the checkpoint with the best validation accuracy.
    scenenet_model.load_state_dict(
        torch.load(
            SCENENET_BEST_PATH,
            map_location=DEVICE,
            weights_only=True,
        )
    )

    # ------------------------------------------------------------------
    # Generate eight-view TTA probabilities
    # ------------------------------------------------------------------
    (
        scenenet_val_probs,
        scenenet_val_targets,
    ) = extract_8x_tta_probs(
        scenenet_model,
        val_loader,
        len(CLASSES),
        DEVICE,
        is_test=False,
    )

    (
        scenenet_test_probs,
        _,
    ) = extract_8x_tta_probs(
        scenenet_model,
        test_loader,
        len(CLASSES),
        DEVICE,
        is_test=True,
    )

    scenenet_val_accuracy = (
        scenenet_val_probs.argmax(axis=1)
        == scenenet_val_targets
    ).mean()

    print(
        "SceneNet 8x TTA Val Acc:"
        f" {scenenet_val_accuracy * 100:.2f}%"
    )

    # Persist probability arrays for later ensemble/submission steps.
    np.save(
        VAL_PROBS_PATH,
        scenenet_val_probs,
    )
    np.save(
        TEST_PROBS_PATH,
        scenenet_test_probs,
    )


# --------------------------------------------------------------------------
# Run inference using the existing SceneNet checkpoint.
# --------------------------------------------------------------------------
if RUN_INFERENCE_SCENENET and not RUN_TRAINING_SCENENET:
    if not CHECKPOINT_PATH.is_file():
        raise FileNotFoundError(
            f"SceneNet checkpoint not found: {CHECKPOINT_PATH}"
        )

    scenenet_model = SceneNet(
        num_classes=len(CLASSES),
        dropout=SCENENET_HPARAMS["dropout"],
    ).to(DEVICE)
    scenenet_model.load_state_dict(
        torch.load(
            CHECKPOINT_PATH,
            map_location=DEVICE,
            weights_only=True,
        )
    )

    scenenet_val_probs, scenenet_val_targets = (
        extract_8x_tta_probs(
            scenenet_model,
            val_loader,
            len(CLASSES),
            DEVICE,
            is_test=False,
        )
    )
    scenenet_test_probs, _ = extract_8x_tta_probs(
        scenenet_model,
        test_loader,
        len(CLASSES),
        DEVICE,
        is_test=True,
    )
    scenenet_val_accuracy = (
        scenenet_val_probs.argmax(axis=1)
        == scenenet_val_targets
    ).mean()
    print(
        "SceneNet 8x TTA Val Acc:"
        f" {scenenet_val_accuracy * 100:.2f}%"
    )
    np.save(VAL_PROBS_PATH, scenenet_val_probs)
    np.save(TEST_PROBS_PATH, scenenet_test_probs)


# --------------------------------------------------------------------------
# Submission generation
# --------------------------------------------------------------------------
if RUN_TRAINING_SCENENET or RUN_INFERENCE_SCENENET:
    if not TEST_PROBS_PATH.is_file():
        raise FileNotFoundError(
            f"SceneNet test probabilities not found: {TEST_PROBS_PATH}"
        )

    scenenet_test_probs = np.load(
        TEST_PROBS_PATH
    )

    # Recalculate validation accuracy from the saved probability array.
    if VAL_PROBS_PATH.is_file():
        scenenet_val_probs = np.load(
            VAL_PROBS_PATH
        )

        val_targets = (
            val_df["label"]
            .map({
                class_name: index
                for index, class_name
                in enumerate(CLASSES)
            })
            .values
        )

        val_accuracy = (
            scenenet_val_probs.argmax(axis=1)
            == val_targets
        ).mean() * 100

        print(
            "Verified SceneNet 8x TTA "
            f"Val Acc: "
            f"{val_accuracy:.2f}%"
        )

    # Remove the .jpg suffix consistently with test.csv image IDs.
    csv_ids = (
        test_df["image_id"]
        .astype(str)
        .str.removesuffix(".jpg")
        .tolist()
    )

    loader_ids = (
        test_loader.dataset.dataframe[
            "image_id"
        ]
        .astype(str)
        .str.removesuffix(".jpg")
        .tolist()
    )

    assert (
        len(csv_ids)
        == len(scenenet_test_probs)
    ), (
        f"Row mismatch:"
        f" {len(csv_ids)} "
        f"vs {len(scenenet_test_probs)}"
    )

    # Convert probability columns into human-readable class names.
    predicted_indices = (
        scenenet_test_probs.argmax(axis=1)
    )
    predicted_labels = [
        idx_to_class[index]
        for index in predicted_indices
    ]

    # Preserve test.csv ordering even if loader ordering differs.
    if loader_ids == csv_ids:
        aligned_labels = predicted_labels
    else:
        predictions_by_id = dict(
            zip(
                loader_ids,
                predicted_labels,
            )
        )
        aligned_labels = [
            predictions_by_id[image_id]
            for image_id in csv_ids
        ]

    submission_scenenet = pd.DataFrame({
        "image_id": csv_ids,
        "label": aligned_labels,
    })

    submission_scenenet.to_csv(
        SUBMISSION_PATH,
        index=False,
    )

    print(
        "\nSaved submission_scenenet.csv"
        f" successfully!"
        f" Shape:"
        f" {submission_scenenet.shape}"
    )
    print(
        "Null values:\n",
        submission_scenenet.isnull().sum(),
    )
    print(
        "\nPredicted class distribution:"
    )
    print(
        submission_scenenet["label"]
        .value_counts()
    )
    print(
        "\nFirst 10 rows:"
    )
    print(
        submission_scenenet.head(10)
    )