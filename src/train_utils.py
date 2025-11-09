"""
Training and evaluation helpers for the Parkinson's Disease Detection project.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc
from torch.utils.data import DataLoader
from tqdm.auto import tqdm


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def train_model(
    model: nn.Module,
    dataloaders: Dict[str, DataLoader],
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    num_epochs: int,
    model_dir: Path,
    scheduler: torch.optim.lr_scheduler._LRScheduler | None = None,
) -> Tuple[nn.Module, Dict[str, List[float]], Path]:
    """
    Train a model and persist the best checkpoint.
    """

    ensure_dir(model_dir)
    best_weights = copy.deepcopy(model.state_dict())
    best_loss = float("inf")
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_model_path = model_dir / "baseline_cnn_best.pt"

    for epoch in range(num_epochs):
        epoch_train_loss = epoch_train_correct = epoch_train_count = 0.0
        epoch_val_loss = epoch_val_correct = epoch_val_count = 0.0

        # Training phase
        model.train()
        train_bar = tqdm(dataloaders["train"], desc=f"Epoch {epoch+1}/{num_epochs} [train]", leave=False)
        for inputs, targets in train_bar:
            inputs = inputs.to(device)
            targets = targets.to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

            preds = torch.argmax(outputs, dim=1)
            epoch_train_loss += loss.item() * inputs.size(0)
            epoch_train_correct += torch.sum(preds == targets).item()
            epoch_train_count += inputs.size(0)
            train_bar.set_postfix(loss=loss.item())

        if scheduler:
            scheduler.step()

        train_loss = epoch_train_loss / epoch_train_count
        train_acc = epoch_train_correct / epoch_train_count

        # Validation phase
        model.eval()
        with torch.no_grad():
            val_bar = tqdm(dataloaders["val"], desc=f"Epoch {epoch+1}/{num_epochs} [val]", leave=False)
            for inputs, targets in val_bar:
                inputs = inputs.to(device)
                targets = targets.to(device)

                outputs = model(inputs)
                loss = criterion(outputs, targets)

                preds = torch.argmax(outputs, dim=1)
                epoch_val_loss += loss.item() * inputs.size(0)
                epoch_val_correct += torch.sum(preds == targets).item()
                epoch_val_count += inputs.size(0)
                val_bar.set_postfix(loss=loss.item())

        val_loss = epoch_val_loss / epoch_val_count
        val_acc = epoch_val_correct / epoch_val_count

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        if val_loss < best_loss:
            best_loss = val_loss
            best_weights = copy.deepcopy(model.state_dict())
            torch.save(best_weights, best_model_path)

    model.load_state_dict(best_weights)
    return model, history, best_model_path


def evaluate_model(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Evaluate the model and return predictions, probabilities, and labels.
    """

    model.eval()
    preds_list: List[int] = []
    probs_list: List[float] = []
    labels_list: List[int] = []
    softmax = nn.Softmax(dim=1)

    with torch.no_grad():
        for inputs, targets in dataloader:
            inputs = inputs.to(device)
            outputs = model(inputs)
            probs = softmax(outputs)
            preds = torch.argmax(probs, dim=1)
            preds_list.extend(preds.cpu().numpy())
            labels_list.extend(targets.numpy())
            probs_list.extend(probs[:, 1].cpu().numpy())

    return np.array(preds_list), np.array(probs_list), np.array(labels_list)


def generate_reports(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    target_names: List[str],
) -> Dict[str, object]:
    """
    Generate classification report and confusion matrix.
    """

    report = classification_report(y_true, y_pred, target_names=target_names, output_dict=True)
    matrix = confusion_matrix(y_true, y_pred)
    return {"classification_report": report, "confusion_matrix": matrix}


def compute_roc_metrics(y_true: np.ndarray, y_score: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Compute ROC curve metrics for binary classification.
    """

    fpr, tpr, _ = roc_curve(y_true, y_score)
    roc_auc = auc(fpr, tpr)
    return fpr, tpr, roc_auc

