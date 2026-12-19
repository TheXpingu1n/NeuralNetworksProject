# ==============================================================================
# CNN1 — standalone training and inference script
# ==============================================================================
import random

import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms
from tqdm import tqdm

if __package__:
    from .preprocessing import (
        BATCH_SIZE,
        CLASSES,
        IMG_SIZE,
        NUM_WORKERS,
        PROJECT_DIR,
        SEED,
        TRAIN_DIR,
        create_data_loaders,
        create_loader,
        dataset_mean,
        dataset_std,
        train_df,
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
        TRAIN_DIR,
        create_data_loaders,
        create_loader,
        dataset_mean,
        dataset_std,
        train_df,
        val_transform,
    )

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)
MODEL_DIR = PROJECT_DIR / "Model_Weights" / "CNN1"
CHECKPOINT_PATH = MODEL_DIR / "cnn1_best.pth"
VAL_PROBS_PATH = MODEL_DIR / "cnn1_val_probs.npy"
TEST_PROBS_PATH = MODEL_DIR / "cnn1_test_probs.npy"

use_pin_memory = DEVICE.type == "cuda"
train_loader, val_loader, test_loader = create_data_loaders(
    val_transform,
    pin_memory=use_pin_memory,
    shuffle_train=False,
)

# --------------------------------------------------------------------------
# CNN1 architecture
# A four-block convolutional encoder followed by global pooling and a
# small fully connected classifier.
# --------------------------------------------------------------------------
class CNN1(nn.Module):
    def __init__(self, num_classes=11):
        super().__init__()

        self.features = nn.Sequential(
            # Convolution block 1: 3 -> 32 channels.
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),

            # Convolution block 2: 32 -> 64 channels.
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),

            # Convolution block 3: 64 -> 128 channels.
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),

            # Convolution block 4: 128 -> 256 channels.
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
        )

        self.classifier = nn.Sequential(
            # Convert each 256-channel feature map to one value per channel.
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),

            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.4),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


# --------------------------------------------------------------------------
# Model initialization and parameter summary
# --------------------------------------------------------------------------
model = CNN1(
    num_classes=len(CLASSES)
).to(DEVICE)

total_params = sum(
    parameter.numel()
    for parameter in model.parameters()
)

trainable_params = sum(
    parameter.numel()
    for parameter in model.parameters()
    if parameter.requires_grad
)

print(model)
print("Total parameters:", total_params)
print("Trainable parameters:", trainable_params)

# --------------------------------------------------------------------------
# Small forward-pass sanity check
# --------------------------------------------------------------------------
images, labels = next(
    iter(train_loader)
)
images = images.to(DEVICE)

outputs = model(images)

print("Input shape:", images.shape)
print("Output shape:", outputs.shape)


# --------------------------------------------------------------------------
# MixUp and CutMix
# Both methods create synthetic training samples and return two labels.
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
    # Keep the original batch with probability p.
    if np.random.rand() > p:
        return images, labels, labels, 1.0

    batch_size = images.size(0)
    permutation = torch.randperm(
        batch_size,
        device=images.device,
    )

    # Split between MixUp and CutMix.
    if np.random.rand() < 0.5:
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

        # Correct lambda using the exact copied rectangular area.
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
# Enhanced CNN1 training transform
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
    pin_memory=use_pin_memory,
    drop_last=True,
)


# --------------------------------------------------------------------------
# Eight-view test-time augmentation
# Averages predictions for four rotations and their horizontal flips.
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

        with torch.amp.autocast(
            "cuda",
            dtype=torch.float16,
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
# Modified CNN1 training function
# Uses:
# - 35 epochs
# - MixUp/CutMix probability 0.4
# - AdamW
# - Cosine annealing
# - AMP mixed precision
# - Gradient clipping
# - Label smoothing
# - Early stopping
# --------------------------------------------------------------------------
def train_cnn1(
    model,
    train_loader,
    val_loader,
    device,
    epochs=35,
    lr=1e-3,
):
    # Smooth labels to reduce overconfidence.
    criterion = nn.CrossEntropyLoss(
        label_smoothing=0.05
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=1e-3,
    )

    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=epochs,
            eta_min=1e-6,
        )
    )

    use_amp = device.type == "cuda"

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=use_amp,
    )

    model.to(device)

    best_val_acc = 0.0
    patience_counter = 0

    for epoch in range(1, epochs + 1):
        model.train()

        running_loss = 0.0
        total_train = 0

        for images, labels in tqdm(
            train_loader,
            desc=(
                f"CNN1 "
                f"[{epoch:02d}/{epochs}]"
            ),
            leave=False,
        ):
            images = images.to(
                device,
                non_blocking=True,
            )
            labels = labels.to(
                device,
                non_blocking=True,
            )

            # Apply MixUp or CutMix to 40% of batches.
            (
                mixed_images,
                targets_a,
                targets_b,
                lam,
            ) = apply_mixup_or_cutmix(
                images,
                labels,
                p=0.4,
            )

            optimizer.zero_grad(
                set_to_none=True
            )

            with torch.amp.autocast(
                "cuda",
                dtype=torch.float16,
                enabled=use_amp,
            ):
                outputs = model(
                    mixed_images
                )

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
                model.parameters(),
                1.0,
            )

            scaler.step(optimizer)
            scaler.update()

            running_loss += (
                loss.item()
                * images.size(0)
            )

            total_train += (
                images.size(0)
            )

        # Cosine learning-rate schedule advances once per epoch.
        scheduler.step()

        train_loss = (
            running_loss
            / total_train
        )

        # Validation does not use MixUp or CutMix.
        model.eval()

        val_loss = 0.0
        correct = 0
        total_val = 0

        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(
                    device,
                    non_blocking=True,
                )
                labels = labels.to(
                    device,
                    non_blocking=True,
                )

                with torch.amp.autocast(
                    "cuda",
                    dtype=torch.float16,
                    enabled=use_amp,
                ):
                    outputs = model(images)
                    loss = criterion(
                        outputs,
                        labels,
                    )

                val_loss += (
                    loss.item()
                    * images.size(0)
                )

                correct += (
                    outputs.argmax(dim=1)
                    == labels
                ).sum().item()

                total_val += (
                    labels.size(0)
                )

        val_loss /= total_val
        val_acc = (
            correct
            / total_val
        )

        print(
            f"CNN1 Epoch "
            f"[{epoch:02d}/{epochs}] "
            f"| Train Loss:"
            f" {train_loss:.4f} "
            f"| Val Loss:"
            f" {val_loss:.4f} "
            f"| Val Acc:"
            f" {val_acc * 100:.2f}%"
        )

        # Save CNN1 only when validation accuracy improves.
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0

            torch.save(
                model.state_dict(),
                CHECKPOINT_PATH,
            )
        else:
            patience_counter += 1

            # Stop after six validation epochs without improvement.
            if patience_counter >= 6:
                print(
                    "Early stopping "
                    "triggered for CNN1."
                )
                break

    print(
        "Best CNN1 "
        "Single-Crop Val Acc:"
        f" {best_val_acc * 100:.2f}%"
    )


# --------------------------------------------------------------------------
# Run controls. Training is opt-in; inference uses the saved checkpoint.
# --------------------------------------------------------------------------
RUN_TRAINING_CNN1 = False
RUN_INFERENCE_CNN1 = True

if RUN_TRAINING_CNN1:
    cnn1_model = CNN1(
        num_classes=len(CLASSES)
    ).to(DEVICE)

    train_cnn1(
        cnn1_model,
        enhanced_train_loader,
        val_loader,
        DEVICE,
        epochs=35,
        lr=1e-3,
    )

if RUN_INFERENCE_CNN1:
    if not CHECKPOINT_PATH.is_file():
        raise FileNotFoundError(
            f"CNN1 checkpoint not found: {CHECKPOINT_PATH}"
        )

    if not RUN_TRAINING_CNN1:
        cnn1_model = CNN1(
            num_classes=len(CLASSES)
        ).to(DEVICE)

    cnn1_model.load_state_dict(
        torch.load(
            CHECKPOINT_PATH,
            map_location=DEVICE,
            weights_only=True,
        )
    )

    (
        cnn1_val_probs,
        cnn1_val_targets,
    ) = extract_8x_tta_probs(
        cnn1_model,
        val_loader,
        len(CLASSES),
        DEVICE,
        is_test=False,
    )

    (
        cnn1_test_probs,
        _,
    ) = extract_8x_tta_probs(
        cnn1_model,
        test_loader,
        len(CLASSES),
        DEVICE,
        is_test=True,
    )

    cnn1_val_acc = (
        cnn1_val_probs.argmax(axis=1)
        == cnn1_val_targets
    ).mean()

    print(
        "CNN1 8x TTA Val Acc:"
        f" {cnn1_val_acc * 100:.2f}%"
    )

    np.save(
        VAL_PROBS_PATH,
        cnn1_val_probs,
    )

    np.save(
        TEST_PROBS_PATH,
        cnn1_test_probs,
    )