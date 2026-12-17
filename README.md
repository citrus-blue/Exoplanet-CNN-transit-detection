# Exoplanet Finder – Detecting Planet Candidates Using Machine Learning

A machine learning project that analyses NASA Kepler light-curve data to distinguish potential exoplanet candidates from false-positive signals.

## Project Overview

The **Exoplanet Finder** project uses data from the Kepler space telescope to classify Threshold Crossing Events (TCEs) as either:

- **Planet Candidate (PC):** A signal that may indicate the presence of an exoplanet.
- **False Positive:** A signal that resembles a planetary transit but is caused by another phenomenon.

The project processes stellar brightness measurements, extracts transit-related features, and uses machine learning and a Two-Branch Convolutional Neural Network (CNN) for classification.

## Objectives

- Process and analyse Kepler light-curve data.
- Identify patterns associated with planetary transits.
- Extract global and local views of light curves.
- Build a baseline machine learning classifier.
- Develop a Two-Branch 1D CNN for exoplanet candidate classification.
- Evaluate model performance using ROC-AUC and precision-recall analysis.

## Dataset

The project uses the **Kepler Q1–Q17 DR24 Threshold Crossing Event (TCE) dataset**.

Each TCE represents a signal detected by the Kepler pipeline that may correspond to a transiting planet.

### Dataset labels

| Original Label | Meaning | Binary Label |
|---|---|---:|
| PC | Planet Candidate | 1 |
| AFP | Astrophysical False Positive | 0 |
| NTP | Non-Transiting Phenomenon | 0 |

Records with other or unknown training labels are excluded.

### Important features

- `kepid` – Unique Kepler star identifier.
- `tce_period` – Estimated orbital period in days.
- `tce_time0bk` – Reference transit time.
- `tce_duration` – Transit duration in hours.
- `av_training_set` – Original training classification.

**Data sources:**
- [NASA Exoplanet Archive](https://exoplanetarchive.ipac.caltech.edu/)
- [MAST – Mikulski Archive for Space Telescopes](https://mast.stsci.edu/)

The TCE CSV file is expected to be available in the Google Drive cache directory described below. Individual Kepler light curves are retrieved using Lightkurve.

## Methodology

### 1. Environment Setup

The notebook uses Python, Google Colab, and the following libraries:

- Lightkurve
- NumPy
- Pandas
- Scikit-learn
- PyTorch
- Matplotlib
- Boto3 and Botocore

### 2. Data Loading and Preprocessing

- Load the Kepler TCE CSV dataset.
- Retain PC, AFP, and NTP records.
- Convert the original labels into binary classification labels.
- Divide the dataset into training, validation, and testing sets.
- Use `GroupShuffleSplit` with `kepid` as the grouping variable to prevent the same star from appearing across different splits.

### 3. Light-Curve Retrieval

Light curves are retrieved using the Lightkurve library.

The notebook:
- Searches for Kepler long-cadence light curves.
- Downloads available observations.
- Combines observations using `stitch()`.
- Removes missing values.
- Stores downloaded light curves in a cache to avoid repeated downloads.

### 4. Light-Curve Processing

The downloaded light curves are flattened to reduce long-term stellar variability while masking the expected transit regions.

The transit signal is then folded using the estimated orbital period.

Two representations are generated:

| Representation | Number of Bins | Purpose |
|---|---:|---|
| Global View | 2001 | Captures the overall phase-folded light curve |
| Local View | 201 | Focuses on the transit region |

Transit depth is also calculated as an additional numerical feature.

### 5. Baseline Machine Learning Model

A `HistGradientBoostingClassifier` is trained using three features:

- Orbital period
- Transit duration
- Transit depth

This model provides a baseline for comparison with the CNN.

### 6. Two-Branch CNN Architecture

The main deep-learning model uses two separate 1D convolutional branches.

**Global Branch**
- Receives the 2001-point global light-curve representation.
- Uses three convolutional blocks.
- Extracts features from the overall transit pattern.

**Local Branch**
- Receives the 201-point local light-curve representation.
- Uses the same convolutional architecture.
- Extracts detailed features around the transit region.

The extracted features from both branches are concatenated and passed through a classification head.

**Architecture overview:**

```text
                  Input Light Curves
                         |
              +----------+----------+
              |                     |
        Global View             Local View
         (2001 bins)             (201 bins)
              |                     |
         1D CNN Branch         1D CNN Branch
              |                     |
        Feature Vector         Feature Vector
              |                     |
              +----------+----------+
                         |
                   Concatenation
                         |
                   Fully Connected
                       Layer
                         |
                       ReLU
                         |
                      Dropout
                         |
                   Output Layer
                         |
                 Planet / False Positive
```

### 7. Model Training

The CNN is trained using:

- **Optimizer:** Adam
- **Learning Rate:** 0.001
- **Loss Function:** Binary Cross Entropy with Logits (`BCEWithLogitsLoss`)
- **Batch Size:** 64 for training
- **Epochs:** 20
- **Validation Metric:** ROC-AUC

The model with the best validation ROC-AUC is saved as `best_model.pt`.

### 8. Model Evaluation

The trained CNN is evaluated on the test dataset.

Evaluation includes:

- Test ROC-AUC
- Baseline versus CNN ROC-AUC comparison
- Precision-recall curve
- Inspection of false-positive predictions

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Google Colab | Development environment |
| Lightkurve | Kepler light-curve retrieval and processing |
| NumPy | Numerical computations |
| Pandas | Dataset manipulation |
| Scikit-learn | Data splitting and baseline classification |
| PyTorch | CNN implementation and training |
| Matplotlib | Visualisation |

## Installation and Setup

### 1. Open the notebook

Upload `ExoplanetFinder_Proj-3.ipynb` to Google Colab.

### 2. Install dependencies

Run the installation cell:

```python
!pip install -q lightkurve boto3 botocore
```

The notebook also uses NumPy, Pandas, Scikit-learn, Matplotlib, and PyTorch. Google Colab commonly provides these libraries, but install any missing dependencies if necessary.

### 3. Mount Google Drive

The notebook uses Google Drive for storing the dataset and cached files.

```python
from google.colab import drive
drive.mount('/content/drive')
```

### 4. Prepare the dataset

Place the TCE CSV file in:

```text
MyDrive/
└── exoplanet_cache/
    └── q1_q17_dr24_tce_2026.12.11_07.07.55.csv
```

The filename and directory must match the paths configured in the notebook.

### 5. Run the notebook

Execute the cells in order:

1. Install and import dependencies.
2. Mount Google Drive and load the TCE dataset.
3. Prepare labels and split the dataset.
4. Download and cache light curves.
5. Flatten and phase-fold light curves.
6. Generate global and local representations.
7. Train the baseline classifier.
8. Build and train the Two-Branch CNN.
9. Evaluate predictions and inspect false positives.

## Repository Structure

```text
Exoplanet-Finder/
│
├── ExoplanetFinder_Proj-3.ipynb
├── README.md
│
└── (Generated during execution)
    ├── exoplanet_cache/
    │   ├── light_curves/
    │   ├── dataset_train.npz
    │   ├── dataset_val.npz
    │   ├── dataset_test.npz
    │   └── best_model.pt
```

The cache and model files are generated during execution and are not required to be committed to GitHub.

## Current Implementation Notes and Limitations

- The notebook currently sets `LIMIT_STARS = 200`, limiting light-curve downloads to the first 200 unique Kepler IDs.
- Dataset splits are created before this download limit is applied. Consequently, only TCE records with successfully cached light curves can contribute to the generated model datasets.
- Some light-curve downloads may fail because of unavailable or corrupted archive products.
- The dataset-building function skips records when processing errors occur.
- Model performance should be interpreted in the context of the number of successfully processed examples and the class distribution.
- Results may vary depending on data availability, preprocessing, and training conditions.

For a more reliable scientific evaluation, the project should be run with a larger successfully processed sample and independently verified test results.

## Future Improvements

- Increase the number of successfully processed Kepler stars.
- Improve handling and logging of failed light-curve downloads.
- Experiment with CNN architecture and hyperparameters.
- Explore additional transit-related features.
- Address class imbalance.
- Evaluate generalisation on a larger independent test dataset.
- Investigate false-positive predictions in greater detail.

## Project Goal

The goal of this project is to explore how machine learning and deep learning can assist in analysing astronomical observations and identifying promising exoplanet candidates from Kepler light-curve data.

---

**Project:** Exoplanet Finder  
**Domain:** Machine Learning | Deep Learning | Astronomy  
**Primary Model:** Two-Branch 1D Convolutional Neural Network  
**Dataset:** NASA Kepler Q1–Q17 DR24 TCEs
