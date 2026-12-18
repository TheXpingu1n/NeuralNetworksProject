# ==============================================================================
# Hybrid Vision Transformer v3
# Extracted from the notebook; excludes later finetuning and post-v3 modifications.
# ==============================================================================
import os
import gc
import random
import numpy as np
import pandas as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from sklearn.model_selection import train_test_split, StratifiedKFold

# --------------------------------------------------------------------------
# Reproducibility and device
# --------------------------------------------------------------------------
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", DEVICE)

# --------------------------------------------------------------------------
# Dataset paths
# --------------------------------------------------------------------------
DATA_DIR = None

for root, dirs, files in os.walk(
    "/kaggle/input",
    followlinks=True,
):
    if "labels.csv" in files:
        DATA_DIR = root
        break

if DATA_DIR is None:
    possible_paths = [
        "/kaggle/input/fcis-2026-nn-top-view-scene-classification/Data",
        "/kaggle/input/datasets/azadmohammed/fcis-2026-nn-top-view-scene-classification/Data",
        "/kaggle/input/fcis-2026-nn-top-view-scene-classification",
    ]

    for path in possible_paths:
        if os.path.exists(
            os.path.join(path, "labels.csv")
        ):
            DATA_DIR = path
            break

if DATA_DIR is None:
    raise FileNotFoundError(
        "labels.csv was not found."
    )

TRAIN_DIR = os.path.join(DATA_DIR, "data")
TEST_DIR = os.path.join(DATA_DIR, "test")
LABELS_FILE = os.path.join(DATA_DIR, "labels.csv")
TEST_FILE = os.path.join(DATA_DIR, "test.csv")

IMG_SIZE = 256
BATCH_SIZE = 32
NUM_WORKERS = 2

labels_df = pd.read_csv(LABELS_FILE)
test_df = pd.read_csv(TEST_FILE)

# --------------------------------------------------------------------------
# Dataset split and class mapping
# --------------------------------------------------------------------------
train_df, val_df = train_test_split(
    labels_df,
    test_size=0.20,
    random_state=SEED,
    stratify=labels_df["label"],
)

train_df = train_df.reset_index(drop=True)
val_df = val_df.reset_index(drop=True)

CLASSES = [
    "river",
    "dense_residential",
    "farmland",
    "medium_residential",
    "sparse_residential",
    "storage_tanks",
    "forest",
    "harbor",
    "beach",
    "parking_lot",
    "baseball_field",
]

class_to_idx = {
    class_name: index
    for index, class_name in enumerate(CLASSES)
}

idx_to_class = {
    index: class_name
    for class_name, index in class_to_idx.items()
}

# --------------------------------------------------------------------------
# Dataset object
# --------------------------------------------------------------------------
class OverheadDataset(Dataset):
    def __init__(
        self,
        dataframe,
        image_dir,
        transform=None,
        is_test=False,
    ):
        self.dataframe = dataframe.reset_index(
            drop=True
        )
        self.image_dir = image_dir
        self.transform = transform
        self.is_test = is_test

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, index):
        row = self.dataframe.iloc[index]
        image_id = str(row["image_id"])

        filename = (
            image_id
            if image_id.endswith(".jpg")
            else f"{image_id}.jpg"
        )

        image_path = os.path.join(
            self.image_dir,
            filename,
        )

        image = Image.open(
            image_path
        ).convert("RGB")

        if self.transform:
            image = self.transform(image)

        if self.is_test:
            return image, image_id

        label = class_to_idx[row["label"]]
        return image, label

# --------------------------------------------------------------------------
# Dataset normalization statistics
# --------------------------------------------------------------------------
dataset_mean = torch.tensor([
    0.3552861213684082,
    0.3759264051914215,
    0.3317086696624756,
])

dataset_std = torch.tensor([
    0.19607725739479065,
    0.1796567738056183,
    0.17832298576831818,
])

# Standard image augmentation for the ViT.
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

# Stronger augmentation used by ViT v3.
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

# Validation and test images receive only resizing and normalization.
val_transform = transforms.Compose([
    transforms.Resize(
        (IMG_SIZE, IMG_SIZE)
    ),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=dataset_mean,
        std=dataset_std,
    ),
])

# --------------------------------------------------------------------------
# Standard train, validation and test loaders
# --------------------------------------------------------------------------
train_dataset = OverheadDataset(
    dataframe=train_df,
    image_dir=TRAIN_DIR,
    transform=train_transform,
)

val_dataset = OverheadDataset(
    dataframe=val_df,
    image_dir=TRAIN_DIR,
    transform=val_transform,
)

test_dataset = OverheadDataset(
    dataframe=test_df,
    image_dir=TEST_DIR,
    transform=val_transform,
    is_test=True,
)

use_pin_memory = (
    DEVICE.type == "cuda"
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=NUM_WORKERS,
    pin_memory=use_pin_memory,
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=use_pin_memory,
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=use_pin_memory,
)

# Enhanced training loader used by ViT v3.
enhanced_train_dataset = OverheadDataset(
    dataframe=train_df,
    image_dir=TRAIN_DIR,
    transform=enhanced_train_transform,
)

enhanced_train_loader = DataLoader(
    enhanced_train_dataset,
    batch_size=32,
    shuffle=True,
    num_workers=NUM_WORKERS,
    pin_memory=use_pin_memory,
    drop_last=True,
)

# --------------------------------------------------------------------------
# MixUp and CutMix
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
    if np.random.rand() > p:
        return images, labels, labels, 1.0

    permutation = torch.randperm(
        images.size(0),
        device=images.device,
    )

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
# Residual convolution stage
# Acts as the hybrid CNN stem before transformer token processing.
# --------------------------------------------------------------------------
class ResidualConvStage(nn.Module):
    def __init__(
        self,
        in_ch,
        out_ch,
        stride=2,
    ):
        super().__init__()

        self.conv = nn.Sequential(
            nn.Conv2d(
                in_ch,
                out_ch,
                kernel_size=3,
                stride=stride,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
            nn.Conv2d(
                out_ch,
                out_ch,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(out_ch),
        )

        self.shortcut = nn.Sequential(
            nn.Conv2d(
                in_ch,
                out_ch,
                kernel_size=1,
                stride=stride,
                bias=False,
            ),
            nn.BatchNorm2d(out_ch),
        )

        self.act = nn.GELU()

    def forward(self, x):
        return self.act(
            self.conv(x)
            + self.shortcut(x)
        )

# --------------------------------------------------------------------------
# Hybrid patch embedding
# Four residual convolution stages reduce 256x256 to 16x16.
# --------------------------------------------------------------------------
class HybridPatchEmbedding(nn.Module):
    def __init__(
        self,
        img_size=256,
        patch_size=16,
        in_channels=3,
        embed_dim=384,
    ):
        super().__init__()

        assert (
            patch_size == 16
        ), "The hybrid stem requires patch_size=16."

        self.img_size = img_size
        self.patch_size = patch_size
        self.num_patches = (
            img_size // patch_size
        ) ** 2

        self.stem = nn.Sequential(
            ResidualConvStage(
                in_channels,
                64,
                stride=2,
            ),
            ResidualConvStage(
                64,
                128,
                stride=2,
            ),
            ResidualConvStage(
                128,
                256,
                stride=2,
            ),
            ResidualConvStage(
                256,
                embed_dim,
                stride=2,
            ),
        )

    def forward(self, x):
        x = self.stem(x)
        x = x.flatten(2)
        x = x.transpose(1, 2)
        return x

# --------------------------------------------------------------------------
# Multi-head self-attention
# --------------------------------------------------------------------------
class MultiHeadSelfAttention(nn.Module):
    def __init__(
        self,
        embed_dim=768,
        num_heads=6,
        attn_drop=0.2,
        proj_drop=0.2,
    ):
        super().__init__()

        assert embed_dim % num_heads == 0

        self.num_heads = num_heads
        self.head_dim = (
            embed_dim // num_heads
        )
        self.scale = (
            self.head_dim ** -0.5
        )

        self.qkv = nn.Linear(
            embed_dim,
            embed_dim * 3,
            bias=False,
        )

        self.attn_drop = nn.Dropout(
            attn_drop
        )

        self.proj = nn.Linear(
            embed_dim,
            embed_dim,
        )

        self.proj_drop = nn.Dropout(
            proj_drop
        )

    def forward(self, x):
        batch_size, num_tokens, dim = x.shape

        qkv = (
            self.qkv(x)
            .reshape(
                batch_size,
                num_tokens,
                3,
                self.num_heads,
                self.head_dim,
            )
            .permute(
                2,
                0,
                3,
                1,
                4,
            )
        )

        q, k, v = (
            qkv[0],
            qkv[1],
            qkv[2],
        )

        attention_scores = (
            q @ k.transpose(-2, -1)
        ) * self.scale

        attention_probs = F.softmax(
            attention_scores,
            dim=-1,
        )

        attention_probs = (
            self.attn_drop(
                attention_probs
            )
        )

        out = (
            attention_probs @ v
        ).transpose(1, 2)

        out = out.reshape(
            batch_size,
            num_tokens,
            dim,
        )

        return self.proj_drop(
            self.proj(out)
        )

# --------------------------------------------------------------------------
# Transformer MLP block
# --------------------------------------------------------------------------
class MLPBlock(nn.Module):
    def __init__(
        self,
        embed_dim=768,
        mlp_ratio=4.0,
        drop=0.2,
    ):
        super().__init__()

        hidden_dim = int(
            embed_dim * mlp_ratio
        )

        self.fc1 = nn.Linear(
            embed_dim,
            hidden_dim,
        )
        self.act = nn.GELU()
        self.drop1 = nn.Dropout(drop)

        self.fc2 = nn.Linear(
            hidden_dim,
            embed_dim,
        )
        self.drop2 = nn.Dropout(drop)

    def forward(self, x):
        x = self.drop1(
            self.act(
                self.fc1(x)
            )
        )

        return self.drop2(
            self.fc2(x)
        )

# --------------------------------------------------------------------------
# Stochastic depth
# Randomly skips residual branches during training.
# --------------------------------------------------------------------------
class DropPath(nn.Module):
    def __init__(
        self,
        drop_prob=0.0,
    ):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        if (
            self.drop_prob == 0.0
            or not self.training
        ):
            return x

        keep_prob = (
            1.0 - self.drop_prob
        )

        random_shape = (
            x.shape[0],
        ) + (1,) * (x.ndim - 1)

        random_tensor = (
            keep_prob
            + torch.rand(
                random_shape,
                dtype=x.dtype,
                device=x.device,
            )
        )

        random_tensor.floor_()

        return (
            x
            / keep_prob
            * random_tensor
        )

# --------------------------------------------------------------------------
# Transformer encoder block
# Uses pre-normalization and stochastic-depth residual connections.
# --------------------------------------------------------------------------
class TransformerEncoderBlock(nn.Module):
    def __init__(
        self,
        embed_dim=768,
        num_heads=6,
        mlp_ratio=4.0,
        drop=0.1,
        drop_path=0.0,
    ):
        super().__init__()

        self.norm1 = nn.LayerNorm(
            embed_dim
        )

        self.attn = MultiHeadSelfAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            attn_drop=drop,
            proj_drop=drop,
        )

        self.drop_path1 = DropPath(
            drop_path
        )

        self.norm2 = nn.LayerNorm(
            embed_dim
        )

        self.mlp = MLPBlock(
            embed_dim=embed_dim,
            mlp_ratio=mlp_ratio,
            drop=drop,
        )

        self.drop_path2 = DropPath(
            drop_path
        )

    def forward(self, x):
        x = (
            x
            + self.drop_path1(
                self.attn(
                    self.norm1(x)
                )
            )
        )

        x = (
            x
            + self.drop_path2(
                self.mlp(
                    self.norm2(x)
                )
            )
        )

        return x

# --------------------------------------------------------------------------
# Hybrid Vision Transformer v3
# Combines CLS-token output and mean patch-token output.
# --------------------------------------------------------------------------
class VisionTransformerModel(nn.Module):
    def __init__(
        self,
        img_size=256,
        patch_size=16,
        in_channels=3,
        num_classes=11,
        embed_dim=384,
        depth=6,
        num_heads=6,
        mlp_ratio=4.0,
        drop_rate=0.1,
        drop_path_rate=0.15,
    ):
        super().__init__()

        self.patch_embed = (
            HybridPatchEmbedding(
                img_size,
                patch_size,
                in_channels,
                embed_dim,
            )
        )

        num_patches = (
            self.patch_embed.num_patches
        )

        self.cls_token = nn.Parameter(
            torch.zeros(
                1,
                1,
                embed_dim,
            )
        )

        self.pos_embed = nn.Parameter(
            torch.zeros(
                1,
                num_patches + 1,
                embed_dim,
            )
        )

        self.pos_drop = nn.Dropout(
            drop_rate
        )

        drop_paths = [
            value.item()
            for value in torch.linspace(
                0,
                drop_path_rate,
                depth,
            )
        ]

        self.blocks = nn.ModuleList([
            TransformerEncoderBlock(
                embed_dim=embed_dim,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                drop=drop_rate,
                drop_path=drop_paths[index],
            )
            for index in range(depth)
        ])

        self.norm = nn.LayerNorm(
            embed_dim
        )

        self.head = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(
                embed_dim * 2,
                num_classes,
            ),
        )

        nn.init.trunc_normal_(
            self.pos_embed,
            std=0.02,
        )
        nn.init.trunc_normal_(
            self.cls_token,
            std=0.02,
        )

        self.apply(
            self._init_weights
        )

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.trunc_normal_(
                module.weight,
                std=0.02,
            )

            if module.bias is not None:
                nn.init.zeros_(
                    module.bias
                )
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(
                module.weight
            )
            nn.init.zeros_(
                module.bias
            )
        elif isinstance(
            module,
            nn.Conv2d,
        ):
            nn.init.kaiming_normal_(
                module.weight,
                mode="fan_out",
                nonlinearity="relu",
            )

    def forward(self, x):
        batch_size = x.shape[0]

        x = self.patch_embed(x)

        cls_tokens = (
            self.cls_token.expand(
                batch_size,
                -1,
                -1,
            )
        )

        x = torch.cat(
            (cls_tokens, x),
            dim=1,
        )

        x = self.pos_drop(
            x + self.pos_embed
        )

        for block in self.blocks:
            x = block(x)

        x = self.norm(x)

        cls_output = x[:, 0]
        mean_patch_output = (
            x[:, 1:].mean(dim=1)
        )

        combined_output = torch.cat(
            (
                cls_output,
                mean_patch_output,
            ),
            dim=1,
        )

        return self.head(
            combined_output
        )

# --------------------------------------------------------------------------
# Eight-view test-time augmentation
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

    use_amp = (
        device.type == "cuda"
    )

    for batch in loader:
        images = batch[0].to(
            device,
            non_blocking=True,
        )

        if is_test:
            image_ids.extend(
                batch[1]
            )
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
# Original Hybrid ViT v3 single-model training
# --------------------------------------------------------------------------
RUN_VIT_V3_TRAINING = False

if RUN_VIT_V3_TRAINING:
    vit_model = VisionTransformerModel(
        img_size=IMG_SIZE,
        patch_size=16,
        in_channels=3,
        num_classes=len(CLASSES),
        embed_dim=384,
        depth=6,
        num_heads=6,
        mlp_ratio=4.0,
        drop_rate=0.1,
        drop_path_rate=0.15,
    ).to(DEVICE)

    criterion = nn.CrossEntropyLoss(
        label_smoothing=0.1
    )

    optimizer = torch.optim.AdamW(
        vit_model.parameters(),
        lr=1.5e-3,
        weight_decay=5e-2,
    )

    scheduler = (
        torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=1.5e-3,
            epochs=60,
            steps_per_epoch=(
                len(enhanced_train_loader)
            ),
            pct_start=0.2,
        )
    )

    use_amp = (
        DEVICE.type == "cuda"
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=use_amp,
    )

    best_validation_accuracy = 0.0
    best_checkpoint = (
        "vit_v3_hybrid_best.pt"
    )

    for epoch in range(1, 61):
        vit_model.train()

        train_loss = 0.0
        train_correct = 0
        train_total = 0

        for images, targets in enhanced_train_loader:
            images = images.to(
                DEVICE,
                non_blocking=True,
            )

            targets = targets.to(
                DEVICE,
                non_blocking=True,
            )

            (
                mixed_images,
                targets_a,
                targets_b,
                lam,
            ) = apply_mixup_or_cutmix(
                images,
                targets,
                p=0.5,
            )

            optimizer.zero_grad(
                set_to_none=True
            )

            with torch.amp.autocast(
                "cuda",
                dtype=torch.float16,
                enabled=use_amp,
            ):
                outputs = vit_model(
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

            torch.nn.utils.clip_grad_norm_(
                vit_model.parameters(),
                max_norm=1.0,
            )

            scaler.step(optimizer)
            scaler.update()

            scheduler.step()

            train_loss += (
                loss.item()
                * targets.size(0)
            )

            predictions = (
                outputs.argmax(dim=1)
            )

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

            train_total += (
                targets.size(0)
            )

        vit_model.eval()

        validation_loss = 0.0
        validation_correct = 0
        validation_total = 0

        with torch.no_grad():
            for images, targets in val_loader:
                images = images.to(
                    DEVICE,
                    non_blocking=True,
                )

                targets = targets.to(
                    DEVICE,
                    non_blocking=True,
                )

                with torch.amp.autocast(
                    "cuda",
                    dtype=torch.float16,
                    enabled=use_amp,
                ):
                    outputs = vit_model(
                        images
                    )

                    loss = criterion(
                        outputs,
                        targets,
                    )

                validation_loss += (
                    loss.item()
                    * targets.size(0)
                )

                validation_correct += (
                    outputs.argmax(dim=1)
                    == targets
                ).sum().item()

                validation_total += (
                    targets.size(0)
                )

        train_loss /= train_total
        train_accuracy = (
            train_correct
            / train_total
        )

        validation_loss /= (
            validation_total
        )
        validation_accuracy = (
            validation_correct
            / validation_total
        )

        if (
            validation_accuracy
            > best_validation_accuracy
        ):
            best_validation_accuracy = (
                validation_accuracy
            )

            torch.save(
                vit_model.state_dict(),
                best_checkpoint,
            )

        print(
            f"[vit_v3_hybrid] "
            f"Epoch {epoch:02d}/60 | "
            f"Train Loss: {train_loss:.4f} "
            f"Acc: {train_accuracy * 100:.2f}% | "
            f"Val Loss: {validation_loss:.4f} "
            f"Acc: "
            f"{validation_accuracy * 100:.2f}%"
        )

    vit_model.load_state_dict(
        torch.load(
            best_checkpoint,
            map_location=DEVICE,
            weights_only=True,
        )
    )

    print(
        "HybridViT v3 Best "
        "Single-Crop Val Acc:"
        f" {best_validation_accuracy * 100:.2f}%"
    )

    val_probs, val_targets = (
        extract_8x_tta_probs(
            vit_model,
            val_loader,
            len(CLASSES),
            DEVICE,
            is_test=False,
        )
    )

    test_probs, _ = (
        extract_8x_tta_probs(
            vit_model,
            test_loader,
            len(CLASSES),
            DEVICE,
            is_test=True,
        )
    )

    print(
        "Hybrid ViT v3 8x TTA "
        "Val Acc:"
        f" {
            (
                val_probs.argmax(axis=1)
                == val_targets
            ).mean() * 100
        :.2f}%"
    )

    np.save(
        "val_probs_vit_v3_hybrid_tta.npy",
        val_probs,
    )

    np.save(
        "test_probs_vit_v3_hybrid_tta.npy",
        test_probs,
    )

# --------------------------------------------------------------------------
# Hybrid ViT v3 five-fold cross-validation
# --------------------------------------------------------------------------
RUN_VIT_V3_5FOLD = False

if RUN_VIT_V3_5FOLD:
    N_SPLITS = 5
    EPOCHS = 60
    MAX_LR = 1.5e-3
    WEIGHT_DECAY = 5e-2
    CV_BATCH_SIZE = 32

    stratified_kfold = (
        StratifiedKFold(
            n_splits=N_SPLITS,
            shuffle=True,
            random_state=SEED,
        )
    )

    oof_probs = np.zeros(
        (
            len(labels_df),
            len(CLASSES),
        ),
        dtype=np.float32,
    )

    oof_targets = (
        labels_df["label"]
        .map(class_to_idx)
        .values
    )

    test_probs_folds = np.zeros(
        (
            len(test_df),
            len(CLASSES),
        ),
        dtype=np.float32,
    )

    fold_single_accuracies = []
    fold_tta_accuracies = []

    use_amp = (
        DEVICE.type == "cuda"
    )

    for fold, (
        train_indices,
        validation_indices,
    ) in enumerate(
        stratified_kfold.split(
            labels_df,
            labels_df["label"],
        ),
        start=1,
    ):
        print(
            f"\n{'=' * 60}"
        )
        print(
            "Training Hybrid ViT v3"
            f" — Fold {fold}/{N_SPLITS}"
        )
        print(
            f"{'=' * 60}"
        )

        gc.collect()

        if use_amp:
            torch.cuda.empty_cache()

        fold_train_df = (
            labels_df
            .iloc[train_indices]
            .reset_index(drop=True)
        )

        fold_validation_df = (
            labels_df
            .iloc[validation_indices]
            .reset_index(drop=True)
        )

        fold_train_dataset = (
            OverheadDataset(
                dataframe=fold_train_df,
                image_dir=TRAIN_DIR,
                transform=(
                    enhanced_train_transform
                ),
            )
        )

        fold_validation_dataset = (
            OverheadDataset(
                dataframe=fold_validation_df,
                image_dir=TRAIN_DIR,
                transform=val_transform,
            )
        )

        fold_train_loader = DataLoader(
            fold_train_dataset,
            batch_size=CV_BATCH_SIZE,
            shuffle=True,
            num_workers=NUM_WORKERS,
            pin_memory=use_amp,
            drop_last=True,
        )

        fold_validation_loader = (
            DataLoader(
                fold_validation_dataset,
                batch_size=CV_BATCH_SIZE,
                shuffle=False,
                num_workers=NUM_WORKERS,
                pin_memory=use_amp,
            )
        )

        fold_model = (
            VisionTransformerModel(
                img_size=IMG_SIZE,
                patch_size=16,
                in_channels=3,
                num_classes=len(CLASSES),
                embed_dim=384,
                depth=6,
                num_heads=6,
                mlp_ratio=4.0,
                drop_rate=0.1,
                drop_path_rate=0.15,
            ).to(DEVICE)
        )

        criterion = (
            nn.CrossEntropyLoss(
                label_smoothing=0.1
            )
        )

        optimizer = (
            torch.optim.AdamW(
                fold_model.parameters(),
                lr=MAX_LR,
                weight_decay=WEIGHT_DECAY,
            )
        )

        scheduler = (
            torch.optim.lr_scheduler.OneCycleLR(
                optimizer,
                max_lr=MAX_LR,
                epochs=EPOCHS,
                steps_per_epoch=(
                    len(fold_train_loader)
                ),
                pct_start=0.2,
            )
        )

        scaler = torch.amp.GradScaler(
            "cuda",
            enabled=use_amp,
        )

        best_validation_accuracy = 0.0

        best_weights_path = (
            f"vit_v3_hybrid_fold"
            f"{fold}_best.pt"
        )

        for epoch in range(
            1,
            EPOCHS + 1,
        ):
            fold_model.train()

            train_loss = 0.0
            train_correct = 0
            train_total = 0

            for images, targets in fold_train_loader:
                images = images.to(
                    DEVICE,
                    non_blocking=True,
                )

                targets = targets.to(
                    DEVICE,
                    non_blocking=True,
                )

                (
                    mixed_images,
                    targets_a,
                    targets_b,
                    lam,
                ) = apply_mixup_or_cutmix(
                    images,
                    targets,
                    p=0.5,
                )

                optimizer.zero_grad(
                    set_to_none=True
                )

                with torch.amp.autocast(
                    "cuda",
                    dtype=torch.float16,
                    enabled=use_amp,
                ):
                    outputs = (
                        fold_model(
                            mixed_images
                        )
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

                torch.nn.utils.clip_grad_norm_(
                    fold_model.parameters(),
                    max_norm=1.0,
                )

                scaler.step(optimizer)
                scaler.update()
                scheduler.step()

                train_loss += (
                    loss.item()
                    * targets.size(0)
                )

                predictions = (
                    outputs.argmax(dim=1)
                )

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

                train_total += (
                    targets.size(0)
                )

            fold_model.eval()

            validation_loss = 0.0
            validation_correct = 0
            validation_total = 0

            with torch.no_grad():
                for images, targets in fold_validation_loader:
                    images = images.to(
                        DEVICE,
                        non_blocking=True,
                    )

                    targets = targets.to(
                        DEVICE,
                        non_blocking=True,
                    )

                    with torch.amp.autocast(
                        "cuda",
                        dtype=torch.float16,
                        enabled=use_amp,
                    ):
                        outputs = (
                            fold_model(
                                images
                            )
                        )

                        loss = criterion(
                            outputs,
                            targets,
                        )

                    validation_loss += (
                        loss.item()
                        * targets.size(0)
                    )

                    validation_correct += (
                        outputs.argmax(dim=1)
                        == targets
                    ).sum().item()

                    validation_total += (
                        targets.size(0)
                    )

            train_loss /= train_total
            train_accuracy = (
                train_correct
                / train_total
            )

            validation_loss /= (
                validation_total
            )
            validation_accuracy = (
                validation_correct
                / validation_total
            )

            if (
                validation_accuracy
                > best_validation_accuracy
            ):
                best_validation_accuracy = (
                    validation_accuracy
                )

                torch.save(
                    fold_model.state_dict(),
                    best_weights_path,
                )

            if (
                epoch % 10 == 0
                or epoch == EPOCHS
            ):
                print(
                    f"[Fold {fold} | "
                    f"Epoch "
                    f"{epoch:02d}/{EPOCHS:02d}] "
                    f"Train Loss:"
                    f" {train_loss:.4f} "
                    f"Acc:"
                    f" {train_accuracy * 100:.2f}% "
                    f"| Val Loss:"
                    f" {validation_loss:.4f} "
                    f"Acc:"
                    f" {validation_accuracy * 100:.2f}%"
                )

        fold_model.load_state_dict(
            torch.load(
                best_weights_path,
                map_location=DEVICE,
                weights_only=True,
            )
        )

        fold_model.eval()

        (
            fold_validation_tta_probs,
            _,
        ) = extract_8x_tta_probs(
            fold_model,
            fold_validation_loader,
            len(CLASSES),
            DEVICE,
            is_test=False,
        )

        (
            fold_test_tta_probs,
            _,
        ) = extract_8x_tta_probs(
            fold_model,
            test_loader,
            len(CLASSES),
            DEVICE,
            is_test=True,
        )

        oof_probs[
            validation_indices
        ] = fold_validation_tta_probs

        test_probs_folds += (
            fold_test_tta_probs
            / N_SPLITS
        )

        fold_tta_accuracy = (
            fold_validation_tta_probs
            .argmax(axis=1)
            == oof_targets[
                validation_indices
            ]
        ).mean()

        fold_single_accuracies.append(
            best_validation_accuracy
        )

        fold_tta_accuracies.append(
            fold_tta_accuracy
        )

        print(
            f"--> Fold {fold} "
            f"Best Single-Crop Val Acc:"
            f" "
            f"{best_validation_accuracy * 100:.2f}%"
            f" | 8x TTA Val Acc:"
            f" "
            f"{fold_tta_accuracy * 100:.2f}%"
        )

    overall_oof_accuracy = (
        oof_probs.argmax(axis=1)
        == oof_targets
    ).mean()

    print(
        f"\n{'=' * 60}"
    )
    print(
        "5-Fold Mean "
        "Single-Crop Val Acc:"
        f" "
        f"{np.mean(fold_single_accuracies) * 100:.2f}%"
        f" ± "
        f"{np.std(fold_single_accuracies) * 100:.2f}%"
    )
    print(
        "5-Fold Mean "
        "8x TTA Val Acc:"
        f" "
        f"{np.mean(fold_tta_accuracies) * 100:.2f}%"
        f" ± "
        f"{np.std(fold_tta_accuracies) * 100:.2f}%"
    )
    print(
        "Overall Out-Of-Fold "
        f"(OOF) Acc:"
        f" {overall_oof_accuracy * 100:.2f}%"
    )
    print(
        f"{'=' * 60}"
    )

    np.save(
        "oof_probs_vit_v3_hybrid_tta.npy",
        oof_probs,
    )

    np.save(
        "test_probs_vit_v3_hybrid_5fold_tta.npy",
        test_probs_folds,
    )