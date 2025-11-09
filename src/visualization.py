"""
Visualization utilities for the Parkinson's Disease Detection project.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from matplotlib.figure import Figure
from torch import nn
from torch.utils.data import DataLoader


def plot_dataset_summary(summary_df, missing_df) -> Figure:
    """
    Plot dataset distribution across splits and classes.
    """

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    sns.barplot(data=summary_df, x="label", hue="split", y="count", ax=axes[0])
    axes[0].set_title("Dataset Distribution")
    axes[0].set_ylabel("Number of Samples")
    axes[0].set_xlabel("Class")
    axes[0].legend(title="Split")

    sns.barplot(data=missing_df, x="column", y="missing_values", ax=axes[1])
    axes[1].set_title("Missing Values per Column")
    axes[1].set_ylabel("Count")
    axes[1].set_xlabel("Column")
    axes[1].tick_params(axis="x", rotation=45)
    plt.tight_layout()
    return fig


def plot_training_curves(history: Dict[str, Sequence[float]]) -> Figure:
    """
    Plot training and validation loss/accuracy curves.
    """

    epochs = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(epochs, history["train_loss"], label="Train Loss")
    axes[0].plot(epochs, history["val_loss"], label="Val Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Training vs Validation Loss")
    axes[0].legend()

    axes[1].plot(epochs, history["train_acc"], label="Train Acc")
    axes[1].plot(epochs, history["val_acc"], label="Val Acc")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_title("Training vs Validation Accuracy")
    axes[1].legend()

    plt.tight_layout()
    return fig


def plot_confusion_matrix(matrix: np.ndarray, class_names: List[str]) -> Figure:
    """
    Plot confusion matrix heatmap.
    """

    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names, ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion Matrix")
    plt.tight_layout()
    return fig


def plot_roc_curve(fpr: np.ndarray, tpr: np.ndarray, roc_auc: float) -> Figure:
    """
    Plot ROC curve for binary classification.
    """

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, color="darkorange", lw=2, label=f"ROC curve (AUC = {roc_auc:.2f})")
    ax.plot([0, 1], [0, 1], color="navy", lw=2, linestyle="--")
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("Receiver Operating Characteristic")
    ax.legend(loc="lower right")
    plt.tight_layout()
    return fig


def show_sample_predictions(
    images: torch.Tensor,
    true_labels: Sequence[int],
    pred_labels: Sequence[int],
    class_names: Sequence[str],
    max_samples: int = 6,
) -> Figure:
    """
    Display sample predictions.
    """

    images = images.cpu()
    n_samples = min(images.size(0), max_samples)
    fig, axes = plt.subplots(1, n_samples, figsize=(4 * n_samples, 4))
    if n_samples == 1:
        axes = [axes]

    for idx in range(n_samples):
        img = images[idx].permute(1, 2, 0).numpy()
        img = (img - img.min()) / (img.max() - img.min() + 1e-6)
        axes[idx].imshow(img)
        axes[idx].axis("off")
        axes[idx].set_title(f"True: {class_names[true_labels[idx]]}\nPred: {class_names[pred_labels[idx]]}")

    plt.tight_layout()
    return fig


def generate_gradcam(
    model: nn.Module,
    target_layer: nn.Module,
    input_tensor: torch.Tensor,
    class_idx: int | None = None,
) -> np.ndarray:
    """
    Compute Grad-CAM heatmap for a single image tensor.
    """

    model.eval()
    gradients = []
    activations = []

    def forward_hook(_, __, output):
        activations.append(output.detach())

    def backward_hook(_, grad_in, grad_out):
        gradients.append(grad_out[0].detach())

    handle_forward = target_layer.register_forward_hook(forward_hook)
    handle_backward = target_layer.register_full_backward_hook(backward_hook)

    try:
        output = model(input_tensor)
        if class_idx is None:
            class_idx = output.argmax(dim=1).item()
        loss = output[:, class_idx].sum()
        model.zero_grad()
        loss.backward()

        grads = gradients[-1]
        acts = activations[-1]
        weights = grads.mean(dim=(2, 3), keepdim=True)
        cam = (weights * acts).sum(dim=1)
        cam = torch.relu(cam)
        heatmap = cam.squeeze().cpu().numpy()
        heatmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min() + 1e-8)
    finally:
        handle_forward.remove()
        handle_backward.remove()

    return heatmap


def overlay_gradcam_on_image(
    original_image: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.4,
) -> np.ndarray:
    """
    Overlay Grad-CAM heatmap on an RGB image.
    """

    heatmap = cv2.resize(heatmap, (original_image.shape[1], original_image.shape[0]))
    heatmap = np.uint8(255 * heatmap)
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(heatmap, alpha, (original_image * 255).astype(np.uint8), 1 - alpha, 0)
    return cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)


def create_gradcam_grid(
    model: nn.Module,
    target_layer: nn.Module,
    dataloader: DataLoader,
    class_names: Sequence[str],
    device: torch.device,
    output_dir: Path,
    num_samples: int = 5,
) -> List[Path]:
    """
    Generate Grad-CAM visualisations for random samples from the dataloader.
    """

    output_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: List[Path] = []
    collected_samples: List[Tuple[torch.Tensor, int]] = []

    for images, labels in dataloader:
        for idx in range(images.size(0)):
            collected_samples.append((images[idx], labels[idx]))
        if len(collected_samples) >= num_samples:
            break

    sampled = random.sample(collected_samples, k=min(num_samples, len(collected_samples)))

    for idx, (image, label) in enumerate(sampled, start=1):
        input_tensor = image.unsqueeze(0).to(device)
        heatmap = generate_gradcam(model, target_layer, input_tensor)
        original = image.permute(1, 2, 0).cpu().numpy()
        original = (original - original.min()) / (original.max() - original.min() + 1e-6)
        overlay = overlay_gradcam_on_image(original, heatmap)

        fig, axes = plt.subplots(1, 2, figsize=(8, 4))
        axes[0].imshow(original)
        axes[0].axis("off")
        axes[0].set_title(f"Original ({class_names[label]})")
        axes[1].imshow(overlay)
        axes[1].axis("off")
        axes[1].set_title("Grad-CAM Overlay")
        plt.tight_layout()

        save_path = output_dir / f"gradcam_sample_{idx}.png"
        fig.savefig(save_path, dpi=200)
        plt.close(fig)
        saved_paths.append(save_path)

    return saved_paths

