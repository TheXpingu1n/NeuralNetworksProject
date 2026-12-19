from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

SEED = 42
IMG_SIZE = 256
BATCH_SIZE = 32
NUM_WORKERS = 2

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "Data"
TRAIN_DIR = DATA_DIR / "data"
TEST_DIR = DATA_DIR / "test"
LABELS_FILE = DATA_DIR / "labels.csv"
TEST_FILE = DATA_DIR / "test.csv"

for required_path in (
    TRAIN_DIR,
    TEST_DIR,
    LABELS_FILE,
    TEST_FILE,
):
    if not required_path.exists():
        raise FileNotFoundError(
            f"Required dataset path not found: {required_path}"
        )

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

labels_df = pd.read_csv(LABELS_FILE)
test_df = pd.read_csv(TEST_FILE)
train_df, val_df = train_test_split(
    labels_df,
    test_size=0.20,
    random_state=SEED,
    stratify=labels_df["label"],
)
train_df = train_df.reset_index(drop=True)
val_df = val_df.reset_index(drop=True)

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
val_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=dataset_mean,
        std=dataset_std,
    ),
])


class OverheadDataset(Dataset):
    def __init__(
        self,
        dataframe,
        image_dir,
        transform=None,
        is_test=False,
    ):
        self.dataframe = dataframe.reset_index(drop=True)
        self.image_dir = Path(image_dir)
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
        image = Image.open(
            self.image_dir / filename
        ).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        if self.is_test:
            return image, image_id
        return image, class_to_idx[row["label"]]


def create_loader(
    dataframe,
    image_dir,
    transform,
    *,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=False,
    drop_last=False,
    is_test=False,
):
    dataset = OverheadDataset(
        dataframe,
        image_dir,
        transform=transform,
        is_test=is_test,
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=drop_last,
    )


def create_data_loaders(
    train_transform,
    *,
    pin_memory=False,
    batch_size=BATCH_SIZE,
    num_workers=NUM_WORKERS,
    drop_last_train=False,
    shuffle_train=True,
):
    return (
        create_loader(
            train_df,
            TRAIN_DIR,
            train_transform,
            batch_size=batch_size,
            shuffle=shuffle_train,
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=drop_last_train,
        ),
        create_loader(
            val_df,
            TRAIN_DIR,
            val_transform,
            batch_size=batch_size,
            num_workers=num_workers,
            pin_memory=pin_memory,
        ),
        create_loader(
            test_df,
            TEST_DIR,
            val_transform,
            batch_size=batch_size,
            num_workers=num_workers,
            pin_memory=pin_memory,
            is_test=True,
        ),
    )
