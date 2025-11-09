"""
Configuration dataclasses and constants for the Parkinson's Disease Detection project.
"""

from dataclasses import dataclass
from pathlib import Path


@dataclass
class ProjectPaths:
    root: Path = Path("/Users/aryanrongli/Desktop/Parkinson_CV_Project")
    data_root: Path = root / "Data"
    processed_data_dir: Path = root / "data"
    models_dir: Path = root / "models"
    outputs_dir: Path = root / "outputs"
    reports_dir: Path = outputs_dir / "reports"
    gradcam_dir: Path = outputs_dir / "gradcam"


@dataclass
class TrainingConfig:
    image_size: int = 224
    batch_size: int = 16
    num_epochs: int = 20
    learning_rate: float = 1e-4
    weight_decay: float = 1e-4
    seed: int = 42
    val_split: float = 0.2
    num_workers: int = 2


@dataclass
class ModelConfig:
    num_classes: int = 2
    dropout: float = 0.3
    base_model: str = "baseline_cnn"
    transfer_model: str = "resnet50"


paths = ProjectPaths()
train_cfg = TrainingConfig()
model_cfg = ModelConfig()

