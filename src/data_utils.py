"""
Data utilities for the Parkinson's Disease Detection project.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms


@dataclass
class DatasetSample:
    path: Path
    label: int
    split: str
    modality: str


class ParkinsonImageDataset(Dataset):
    """
    Torch dataset for loading Parkinson drawing images.
    """

    def __init__(
        self,
        samples: List[DatasetSample],
        class_names: List[str],
        transform: Optional[transforms.Compose] = None,
    ) -> None:
        self.samples = samples
        self.class_names = class_names
        self.transform = transform

    def __len__(self) -> int:  # pragma: no cover - trivial
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        sample = self.samples[idx]
        image = cv2.imread(str(sample.path))
        if image is None:
            raise FileNotFoundError(f"Unable to read image at {sample.path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = image.astype(np.float32) / 255.0
        if self.transform:
            image = self.transform(image)
        else:
            image = torch.from_numpy(image.transpose(2, 0, 1))
        return image, sample.label


def set_global_seed(seed: int) -> None:
    """
    Set random seeds for reproducibility.
    """

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def discover_image_samples(data_root: Path) -> Tuple[List[DatasetSample], List[str], pd.DataFrame]:
    """
    Discover image files and construct structured metadata.
    """

    dataset_dir = data_root / "dataset"
    if not dataset_dir.exists():
        raise FileNotFoundError(f"Dataset directory not found at {dataset_dir}")

    class_name_to_idx: Dict[str, int] = {}
    samples: List[DatasetSample] = []
    records: List[Dict[str, str]] = []

    for modality_dir in sorted(dataset_dir.iterdir()):
        if not modality_dir.is_dir():
            continue
        for split_dir in ("training", "testing"):
            split_path = modality_dir / split_dir
            if not split_path.exists():
                continue
            split_name = "train" if split_dir == "training" else "test"
            for class_dir in sorted(split_path.iterdir()):
                if not class_dir.is_dir():
                    continue
                class_name = class_dir.name
                if class_name not in class_name_to_idx:
                    class_name_to_idx[class_name] = len(class_name_to_idx)
                for image_path in sorted(class_dir.glob("*.png")):
                    if image_path.stat().st_size == 0:
                        continue
                    label = class_name_to_idx[class_name]
                    samples.append(
                        DatasetSample(
                            path=image_path,
                            label=label,
                            split=split_name,
                            modality=modality_dir.name,
                        )
                    )
                    records.append(
                        {
                            "path": image_path.as_posix(),
                            "label": class_name,
                            "split": split_name,
                            "modality": modality_dir.name,
                        }
                    )

    class_names = sorted(class_name_to_idx, key=lambda name: class_name_to_idx[name])
    metadata_df = pd.DataFrame(records)
    return samples, class_names, metadata_df


def summarize_dataset(metadata_df: pd.DataFrame) -> pd.DataFrame:
    """
    Produce summary statistics for the dataset.
    """

    if metadata_df.empty:
        raise ValueError("Dataset metadata is empty.")

    summary = (
        metadata_df.groupby(["split", "label"])
        .size()
        .rename("count")
        .reset_index()
        .sort_values(["split", "label"])
    )

    missing_values = metadata_df.isna().sum().rename("missing_values")
    mv_df = missing_values.reset_index().rename(columns={"index": "column"})

    return summary, mv_df


def create_transforms(image_size: int) -> Dict[str, transforms.Compose]:
    """
    Create torchvision transforms for train/validation/test.
    """

    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

    train_transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(degrees=10),
            normalize,
        ]
    )

    eval_transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Resize((image_size, image_size)),
            normalize,
        ]
    )

    return {"train": train_transform, "val": eval_transform, "test": eval_transform}


def split_datasets(
    samples: List[DatasetSample],
    class_names: List[str],
    val_split: float,
    seed: int,
) -> Dict[str, List[DatasetSample]]:
    """
    Split dataset into train/val/test lists.
    """

    train_samples = [s for s in samples if s.split == "train"]
    test_samples = [s for s in samples if s.split == "test"]

    labels = [s.label for s in train_samples]
    train_subset, val_subset = train_test_split(
        train_samples,
        test_size=val_split,
        random_state=seed,
        stratify=labels if len(set(labels)) > 1 else None,
    )

    return {"train": train_subset, "val": val_subset, "test": test_samples, "class_names": class_names}


def create_dataloaders(
    dataset_splits: Dict[str, List[DatasetSample]],
    class_names: List[str],
    transforms_map: Dict[str, transforms.Compose],
    batch_size: int,
    num_workers: int,
) -> Dict[str, DataLoader]:
    """
    Create PyTorch dataloaders for each split.
    """

    loaders = {}
    for split in ("train", "val", "test"):
        dataset = ParkinsonImageDataset(
            samples=dataset_splits[split],
            class_names=class_names,
            transform=transforms_map["train" if split == "train" else "val"],
        )
        shuffle = split == "train"
        loaders[split] = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            pin_memory=True,
        )
    return loaders

