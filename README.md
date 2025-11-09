# Parkinson's Disease Detection (Computer Vision)

This repository provides a complete deep learning workflow for detecting Parkinson's disease from digitised spiral and wave drawings. The project targets academic and clinical research use-cases by coupling rigorous data preparation, CNN and transfer learning models, rich evaluation, and explainable AI.

## Directory Layout

```
├── Data/                  # Provided dataset (spiral and wave drawings)
├── data/                  # Placeholder for processed artefacts (created automatically)
├── models/                # Saved model checkpoints
├── outputs/               # Figures, reports, Grad-CAM overlays
├── src/                   # Reusable Python modules
├── Parkinson_Disease_Detection.ipynb
├── README.md
└── requirements.txt
```

## Getting Started

1. **Create environment**
   ```bash
   python -m venv .venv
   source .venv/bin/activate
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

2. **Verify dataset**
   Place the extracted dataset inside `./Data/` (already satisfied for this workspace). The notebook automatically profiles and loads images from this location.

3. **Run the notebook**
   - Open `Parkinson_Disease_Detection.ipynb` in JupyterLab, VS Code, or Colab.
   - Execute all cells to reproduce preprocessing, training (20 epochs per model), evaluation, Grad-CAM explainability, and reporting.

## Notebook Highlights

- **Dataset profiling:** Displays class distributions, missing-value diagnostics, and qualitative samples.
- **Preprocessing:** Normalises images, applies augmentation, and builds stratified train/val/test splits.
- **Models:** Benchmarks a custom CNN and a ResNet50/MobileNetV2 transfer learning variant with dropout, batch norm, and adaptive pooling.
- **Training:** Logs metrics each epoch, saves best checkpoints, and plots training/validation curves.
- **Evaluation:** Outputs accuracy, precision, recall, F1-score, confusion matrix heatmaps, ROC curves, and illustrative predictions.
- **Explainability:** Generates Grad-CAM overlays for five random test images per model.
- **Reporting:** Auto-writes a two-paragraph summary plus archival PNGs and TXT reports under `outputs/`.

## Results Snapshot

| Model            | Accuracy | Weighted F1 |
|------------------|----------|-------------|
| Baseline CNN     | *see notebook* | *see notebook* |
| ResNet50 (TL)    | *see notebook* | *see notebook* |

Exact metrics depend on hardware, random seeds, and whether pretrained weights can be downloaded locally. Refer to the notebook's `Results and Analysis` section for the precise numbers generated in your environment.

## Future Work

- Expand dataset diversity (demographics, acquisition devices) to reduce bias.
- Explore multimodal fusion with voice or gait signals for holistic assessment.
- Conduct prospective clinical validation with neurologist feedback.
- Investigate lightweight edge deployment via knowledge distillation or quantisation.

## Ethical Notice

This project is intended for research support, not automated diagnosis. Always keep a clinician in the loop, obtain informed consent for data collection, and comply with data privacy regulations when deploying similar workflows.

