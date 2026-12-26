# 🧠 NeuroDecide-GAN: Adversarial Multimodal Learning for Neurocognitive Analysis

NeuroDecide-GAN is a multimodal deep learning framework that explores adversarial representation learning across three data modalities: MRI images, EEG signals, and clinical data. Using modality-specific neural network encoders, the framework maps heterogeneous data into a shared 64-dimensional latent space and applies adversarial learning to encourage modality-invariant representations.

---

## 📌 Key Features

- **Multimodal Feature Extraction:** Uses separate neural network encoders for MRI, EEG, and clinical data.
- **Shared Latent Representation:** Maps all three modalities into a common 64-dimensional feature space.
- **Adversarial Learning:** Uses a modality discriminator to encourage modality-invariant feature representations.
- **Modality-Specific Classification:** Implements separate classification branches for MRI, EEG, and clinical data.
- **Comprehensive Evaluation & Visualizations:**
  - Automated dataset summary and class distribution analysis.
  - Training and loss curves.
  - Confusion matrices and ROC curves.
  - t-SNE visualization of learned representations.
  - EEG feature profiles and clinical correlation heatmap.
  - Classification performance comparison.

---

## 🏗️ Model Architecture & Pipeline

```text
       [ MRI Images ]       [ EEG Signals ]       [ Clinical Data ]
              │                    │                     │
              ▼                    ▼                     ▼
       [ CNN Encoder ]      [ EEG Encoder ]      [ Clinical Encoder ]
              │                    │                     │
              ▼                    ▼                     ▼
              └────────────────────┼─────────────────────┘
                                   ▼
                    [ Shared 64-D Latent Space ]
                                   │
                    ┌──────────────┴──────────────┐
                    ▼                             ▼
          [ Modality Discriminator ]    [ Classification Heads ]
                    │                    │         │         │
                    ▼                    ▼         ▼         ▼
            [ Adversarial Loss ]       [ MRI ]   [ EEG ] [ Clinical ]
```

---

## 📂 Project Structure

```text
NeuroDecide-Multimodal-GAN/
│
├── neuro.ipynb       # Complete training and evaluation pipeline
│
└── NeuroDecideGAN_outputs/
    ├── figures/                # Generated plots and visualizations
    ├── tables/                 # Classification results
    └── NeuroDecideGAN_outputs.zip
```

---

## 🚀 Getting Started

### 1. Prerequisites & Installation

Install the required dependencies:

```bash
pip install -U kagglehub
pip install numpy pandas matplotlib seaborn scikit-learn tensorflow
```

### 2. Dataset Setup

This project uses three Kaggle datasets. The pipeline downloads them using `kagglehub`.

- [Augmented Alzheimer MRI Dataset](https://www.kaggle.com/datasets/uraninjo/augmented-alzheimer-mri-dataset)
- [MRI and Alzheimer's Dataset](https://www.kaggle.com/datasets/jboysen/mri-and-alzheimers)
- [EEG Brainwave Dataset](https://www.kaggle.com/datasets/birdy654/eeg-brainwave-dataset-mental-state)

Configure Kaggle API access if required.

### 3. Execution

Open the notebook in Google Colab and run the cells sequentially.

The pipeline performs:

**Dataset Download → Preprocessing → Model Training → Evaluation → Visualization**

---

## 📊 Experimental Results & Figures

The pipeline automatically generates the following visualizations:

- MRI sample images and class distribution.
- Model architecture diagram.
- Training and loss curves.
- t-SNE visualizations before and after training.
- Confusion matrices for MRI, EEG, and clinical classification.
- ROC curves for each modality.
- EEG feature profiles.
- Clinical correlation heatmap.
- Classification performance comparison and results table.

The generated figures and CSV results are saved in the output directory and packaged into a ZIP file.

---

## ⚙️ Model Configuration

| Parameter | Value |
|---|---|
| Latent Dimension | 64 |
| Optimizer | Adam |
| Learning Rate | 0.001 |
| Batch Size | 16 |
| Epochs | 15 |
| Adversarial Weight (λ) | 0.3 |
| Train-Test Split | 80:20 |

---

## ⚠️ Note

The three datasets are independently sourced and do not provide verified subject-level pairing. The implementation uses separate modality-specific classification branches rather than a jointly trained multimodal prediction head.

Synthetic fallback data is included if dataset loading fails. Results generated using synthetic data should not be interpreted as real dataset results.

---

## 📄 License

Add the appropriate license information here if the repository includes a LICENSE file.
