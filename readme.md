# Can a Transmissive Ring Teach a Reflective Ring?

### Motion-Dependent PPG Signal Analysis and Cross-Geometry Knowledge Transfer for Wearable Vital-Sign Estimation

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626)
![Machine Learning](https://img.shields.io/badge/Machine-Learning-blue)
![Dataset](https://img.shields.io/badge/HealthRing-V2.1.1-green)
![Status](https://img.shields.io/badge/Status-Research%20in%20Progress-orange)

## Project Overview

This project investigates physiological signals collected from reflective and transmissive finger-worn PPG sensors under controlled physiological conditions, daily-life activities, and treadmill running.

The primary objective is to understand the relationship between motion, PPG signal quality, sensor geometry, and vital-sign estimation performance. The project also investigates whether knowledge acquired from a transmissive ring can improve a reflective-ring model through prediction-level knowledge distillation.

The implementation follows a complete data science workflow, from dataset verification and exploratory data analysis to signal preprocessing, feature engineering, dimensionality reduction, statistical testing, and machine learning.

## Research Objectives

- Investigate differences between reflective and transmissive PPG signals.
- Analyze the relationship between physical motion and signal quality.
- Prepare a reliable, synchronized physiological dataset.
- Extract meaningful statistical, spectral, optical, and motion features.
- Compare conventional signal-processing and machine-learning approaches.
- Evaluate feature selection and dimensionality reduction.
- Investigate cross-geometry teacher–student knowledge transfer.
- Evaluate generalization across unseen participants and experimental conditions.

## Dataset

**HealthRing RingDataset V2.1.1**

Source: [Zenodo — HealthRing Dataset](https://zenodo.org/records/24684562)

Dataset license: CC BY 4.0, as stated in the dataset documentation.

| Parameter | Value |
|---|---:|
| ZIP archives | 18 |
| Pickle files | 85 |
| Successfully loaded files | 85 |
| Original recording windows | 7,062 |
| Observed unique participant IDs | 53 |
| Experimental studies | 3 |
| Nominal sampling frequency | 100 Hz |
| Nominal window duration | 30 seconds |

### Experimental Studies

| Study | Condition | Participants | Windows |
|---|---|---:|---:|
| Study 1 | Controlled physiological experiments | 26 | 1,980 |
| Study 2 | Daily-life activities | 14 | 2,495 |
| Study 3 | Treadmill running | 20 | 2,587 |

Seven participant IDs are shared between Studies 1 and 2.

### Recorded Signals

- Infrared PPG
- Red PPG
- Three-axis accelerometer
- ECG and additional signals in the treadmill cohort

### Physiological Targets

- Heart Rate (HR)
- Respiratory Rate (RR)
- Blood Oxygen Saturation (SpO₂)
- Systolic Blood Pressure (SBP)
- Diastolic Blood Pressure (DBP)

Blood pressure is included in exploratory analysis but excluded from the primary prediction experiments because of limited reference availability.

## Project Pipeline

Dataset Acquisition → Integrity Verification → Exploratory Data Analysis → Data Cleaning → Temporal Synchronization → Signal Validation → Feature Extraction → Data Transformation → Feature Selection → Machine Learning → Knowledge Transfer → Research Evaluation

## Notebook Workflow

| Notebook | Description |
|---|---|
| 01 — Data Understanding and EDA | Dataset verification, schema analysis, descriptive statistics, missingness, distributions and outlier detection |
| 02 — Data Cleaning and Preprocessing | Duplicate handling, temporal synchronization, signal integrity and data selection |
| 03 — Feature Extraction and Transformation | Statistical, spectral, optical and motion features, imputation, scaling, encoding and discretization |
| 04 — Feature Selection and Final Analysis | Correlation filtering, mutual information, RFE, Random Forest importance, PCA and statistical testing |
| 05 — Modelling and Research Results | Regression baselines, ring comparison, feature selection evaluation and knowledge distillation |

## Data Analysis and Visualization

The project implements the following data visualization and analysis techniques:

- Univariate, bivariate and multivariate analysis
- Histograms and distribution plots
- Boxplots and outlier visualization
- Missing-value matrices
- Correlation heatmaps
- Activity and participant distributions
- Signal waveform visualization
- Before-and-after preprocessing comparison
- Feature importance visualization
- PCA scatter plots and explained variance
- Motion-dependent signal quality analysis
- Regression performance comparison

## Data Preprocessing

### Data Integrity and Cleaning

All 85 pickle files were successfully loaded. Session-aware duplicate detection established that repeated window identifiers were associated with different recording sessions.

The reported sampling frequencies were consistent with raw infrared waveform lengths and recording durations under the selected validation threshold.

### Cross-Ring Synchronization

A one-to-one temporal matching algorithm was implemented to synchronize reflective and transmissive recording windows.

| Temporal overlap threshold | Matched pairs |
|---|---:|
| 70% | 1,792 |
| 80% | 1,718 |
| 90% | 1,703 |
| 95% | 1,701 |

A 95% overlap threshold was selected for the primary paired analysis, with an average overlap of approximately 99.55%.

Following activity-label compatibility and signal integrity checks, 1,687 synchronized pairs were retained.

### Data Transformation

The following techniques were implemented and evaluated:

- Mean, median and KNN imputation
- IQR-based outlier capping
- Min-Max normalization
- Z-score standardization
- Robust scaling
- Label encoding
- One-hot encoding
- Ordinal encoding
- Equal-width discretization
- Equal-frequency discretization
- K-Means discretization

The extracted features contained no missing values. Therefore, imputation was evaluated through a controlled masking experiment rather than applied unnecessarily to the complete feature dataset.

Missing physiological reference labels were not artificially imputed.

## Feature Engineering

A total of 38 numerical features were extracted from each selected recording window.

| Feature category | Number of features |
|---|---:|
| Infrared PPG | 15 |
| Red PPG | 15 |
| Accelerometer | 6 |
| Cross-wavelength optical features | 2 |
| Total | 38 |

Extracted features include statistical descriptors, dominant frequencies, peak-based heart-rate estimates, respiratory-frequency estimates, spectral concentration, acceleration RMS, jerk, optical ratios and cross-wavelength correlation.

Feature extraction was completed successfully for all 5,938 selected recording windows.

## Feature Selection

Three major feature selection approaches were investigated.

**Filter methods:** Variance threshold, Pearson correlation and mutual information.

**Wrapper method:** Recursive Feature Elimination (RFE).

**Embedded method:** Random Forest feature importance.

| Stage | Features |
|---|---:|
| Original extracted features | 38 |
| After variance filtering | 38 |
| After correlation filtering | 27 |
| Selected HR features | 9 |
| Selected RR features | 8 |
| Selected SpO₂ features | 10 |

Principal Component Analysis was also performed. Sixteen principal components preserved approximately 95% of the training feature variance.

## Final Dataset

| Cohort | Recording windows | Participants |
|---|---:|---:|
| Training | 2,724 | 24 |
| Internal testing | 650 | 6 |
| External treadmill evaluation | 2,564 | 20 |
| Total | 5,938 | 50 |

Participant-wise splitting was used to prevent observations from the same individual appearing in both training and testing datasets.

## Machine Learning Models

- Median Predictor
- Classical Spectral Estimation
- Peak-Based Estimation
- Linear Regression
- Random Forest Regression
- Random Forest Teacher–Student Knowledge Distillation

### Evaluation Metrics

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- Coefficient of Determination (R²)
- Pearson Correlation Coefficient
- Prediction Bias

## Preliminary Research Results

### Reflective Ring Prediction Performance

The following results summarize the median baseline and Random Forest using all 38 extracted features.

| Target | Median baseline MAE | Random Forest MAE | R² |
|---|---:|---:|---:|
| Heart Rate | 10.1428 | 5.2300 | 0.5478 |
| Respiratory Rate | 4.8683 | 4.4143 | 0.1199 |
| SpO₂ | 1.7978 | 2.0831 | 0.0327 |

MAE is reported in BPM for HR, breaths/min for RR, and percentage points for SpO₂.

Heart-rate estimation demonstrated the strongest improvement over the median baseline. Respiratory-rate estimation showed modest improvement, while SpO₂ prediction did not outperform the median baseline in MAE.

### Feature Selection Performance

Reflective heart-rate estimation using nine selected features achieved an MAE of 5.1512 BPM, compared with 5.2300 BPM using all 38 features.

This demonstrates that a substantially smaller feature representation can preserve comparable prediction performance.

### Signal Quality Analysis

Both ring geometries exhibited decreasing median PPG quality scores across increasing relative motion categories.

Participant-level Wilcoxon signed-rank testing produced the following results after Bonferroni correction:

| Wavelength | Adjusted p-value | Result |
|---|---:|---|
| Infrared | 0.012390 | Statistically significant |
| Red | 0.168131 | Not statistically significant |

The reflective ring exhibited higher infrared signal quality scores under the evaluated conditions.

### Cross-Geometry Knowledge Transfer

Prediction-level knowledge distillation was implemented using a transmissive Random Forest teacher and a reflective Random Forest student.

The student training target combined 70% reference measurements and 30% out-of-fold teacher predictions.

| Target | Reflective-only MAE | Distilled MAE | MAE increase |
|---|---:|---:|---:|
| HR | 5.2337 | 5.9045 | 12.82% |
| RR | 4.4413 | 4.4631 | 0.49% |
| SpO₂ | 2.0859 | 2.1346 | 2.33% |

The evaluated knowledge-transfer approach did not improve prediction performance. These results provide preliminary evidence of negative transfer under the selected experimental configuration.

## Key Visualizations

### Missing Data Analysis

![Missing Data Analysis](outputs/figures/34_motion_vs_ring_quality.png)

### Signal Preprocessing

![Signal Preprocessing](outputs/figures/25_signal_preprocessing_comparison.png)

### Principal Component Analysis

![PCA Analysis](outputs/figures/38_pca_analysis.png)

### Paired Ring Quality Comparison

![Paired Ring Quality](outputs/figures/40_paired_quality_comparison.png)

### Feature Selection Performance

![Feature Selection](outputs/figures/42_feature_selection_performance.png)

### Cross-Geometry Knowledge Transfer

![Knowledge Distillation](outputs/figures/44_knowledge_distillation.png)

## Technology Stack

| Category | Tools |
|---|---|
| Programming | Python |
| Data processing | NumPy, Pandas |
| Signal processing | SciPy |
| Data visualization | Matplotlib, Seaborn |
| Machine learning | Scikit-learn |
| Development | Jupyter Notebook, VS Code |
| Version control | Git, GitHub |

## Installation and Execution

1. Clone this repository.
2. Create a Python virtual environment.
3. Install dependencies using `pip install -r requirements.txt`.
4. Download the complete HealthRing V2.1.1 dataset from Zenodo.
5. Place the downloaded dataset in the appropriate local data directory according to the notebook configuration.
6. Execute Notebooks 01–05 sequentially.

Raw datasets, participant-level generated tables, and trained model files are excluded from version control.

## Current Project Status

- [x] Dataset acquisition and verification
- [x] Exploratory data analysis
- [x] Data cleaning and synchronization
- [x] Signal preprocessing
- [x] Feature extraction
- [x] Data transformation
- [x] Feature selection
- [x] Principal Component Analysis
- [x] Statistical hypothesis testing
- [x] Baseline machine learning models
- [x] Cross-geometry knowledge distillation
- [ ] Final external treadmill evaluation review
- [ ] Motion-wise prediction error analysis
- [ ] Participant-wise performance analysis
- [ ] Final research paper and presentation

## Limitations

- The primary paired analysis includes 30 participants, with six held-out test participants.
- Blood pressure references have limited coverage.
- SpO₂ values are concentrated within a relatively narrow range.
- Relative motion categories are analytical proxies rather than calibrated physical acceleration levels.
- Only one prediction-level distillation weighting configuration has been evaluated.
- Clinical validation and microcontroller deployment have not been performed.

## Future Work

- Subject-wise cross-validation across additional experimental splits.
- Motion-aware and confidence-aware knowledge transfer.
- Dual-ring teacher models.
- Improved respiratory and oxygen-saturation feature extraction.
- Lightweight deep-learning architectures.
- Embedded-device deployment and evaluation.

## Research Disclaimer

This project is intended for academic research and educational purposes. The developed models have not been clinically validated and must not be used for medical diagnosis or treatment.

## Dataset Attribution

HealthRing RingDataset V2.1.1 — Tang et al.

Dataset: https://zenodo.org/records/24684562

Original dataset ownership and licensing remain with the respective authors.

## Contributors

Developed as an M.Tech Data Visualization and Analysis research project.
