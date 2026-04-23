# World Happiness Classification
### Predicting National Happiness Tiers from Socioeconomic Indicators using Machine Learning

[![Python](https://img.shields.io/badge/Python-3.10-blue)](https://python.org)
[![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.x-orange)](https://scikit-learn.org)
[![Keras](https://img.shields.io/badge/Keras-TensorFlow-red)](https://keras.io)
[![SHAP](https://img.shields.io/badge/Explainability-SHAP-green)](https://shap.readthedocs.io)

---

## Overview

This project frames national well-being as a **multi-class classification problem**: given a country's socioeconomic profile, can a machine learning model accurately predict which happiness tier it falls into?

Using the **World Happiness Report 2023** (137 countries, 9 features) merged with supplementary country-level indicators — HDI, GNI, poverty rate, life expectancy, and years of schooling — we train, tune, and compare three model families, then apply SHAP explainability analysis to surface the features that drive predictions.

### Target variable
Happiness scores are binned into 5 ordinal classes via quintile segmentation:

| Class | Happiness Score Range |
|---|---|
| Very Low | ~1.9 – 4.0 |
| Low | ~4.0 – 5.0 |
| Average | ~5.0 – 5.8 |
| High | ~5.8 – 6.5 |
| Very High | ~6.5 – 7.8 |

---

## Models Compared

| Model | Best Test Accuracy | Notes |
|---|---|---|
| SVM (baseline) | — | RBF kernel, StandardScaler |
| **Random Forest** | **~52%** | GridSearchCV tuned; best performer |
| Neural Network (Keras) | — | 3-layer MLP, SGD optimizer, 300 epochs — overfits on small N |

> **Note on accuracy:** 52% on a balanced 5-class task with only 137 samples significantly outperforms the 20% random baseline. Adjacent class confusion (e.g., "Low" vs "Average") is expected given score proximity at quintile boundaries.

---

## Key Findings

### Feature importance (SHAP)
- **GDP per capita**, **social support**, and **HDI** show the strongest monotonic relationship with happiness class — consistent with economic well-being theory
- **Healthy life expectancy** and **freedom to make life choices** contribute meaningfully but overlap substantially between adjacent classes
- **Generosity** shows minimal class separation — its contribution to the classification task is near-zero

### Model behavior
- Random Forest with class-weight balancing and GridSearchCV tuning (n_estimators, max_depth, min_samples_leaf, max_features) consistently outperformed baseline SVM and the deep learning approach
- The Keras MLP trained on 300 epochs severely overfits: training accuracy exceeds 97% while validation accuracy plateaus around 37–42%, reflecting the classic small-data problem for neural networks
- Switching from SGD to Adam optimizer and adding early stopping would likely improve neural network generalization

---

## Dataset

### Primary: World Happiness Report 2023
- **Source:** [Kaggle — WHR 2023](https://www.kaggle.com/datasets/ajaypalsinghlo/world-happiness-report-2023)
- 137 countries, 9 columns
- Features: `gdp_per_capita`, `social_support`, `healthy_life_expectancy`, `freedom_to_make_life_choices`, `generosity`, `perceptions_of_corruption`, `region`

### Supplementary: Country Development Indicators
- **Source:** `newcountryvars.csv` (merged in notebook)
- Features added: `hdi`, `gni`, `life_expectancy`, `expected_years_of_schooling`, `mean_years_of_schooling`, `population_below_poverty_line`

Place both CSV files in the project root before running the notebook.

---

## Project Structure

```
.
├── world_happiness_classification.ipynb   # Main analysis notebook
├── WHR_2023.csv                           # Primary dataset
├── newcountryvars.csv                     # Supplementary country indicators
└── README.md
```

---

## Methodology

```
1. Data Loading & Merging
   └── Join WHR 2023 with country development indicators on country name

2. Target Engineering
   └── Bin happiness_score into 5 quintile classes (Very Low → Very High)

3. Exploratory Data Analysis
   ├── Feature distributions by happiness class (box plots)
   ├── Correlation analysis
   └── Outlier detection (IQR, z-score)

4. Preprocessing Pipeline (sklearn ColumnTransformer)
   ├── Numerical: StandardScaler + median imputation
   └── Categorical: OneHotEncoder (region)

5. Model Training & Evaluation
   ├── SVM (baseline)
   ├── Random Forest
   └── Keras MLP (ReLU hidden layers, Softmax output, categorical crossentropy)

6. Hyperparameter Tuning
   └── GridSearchCV on Random Forest (3-fold CV, macro F1 scoring)
      ├── n_estimators: [300, 600]
      ├── max_depth: [10, None]
      ├── min_samples_leaf: [1, 2]
      └── max_features: [sqrt, log2]

7. Model Explainability
   └── SHAP summary plot — feature importance across all 5 classes
```

---

## Setup

### Requirements
```
pandas
numpy
scikit-learn
tensorflow
keras
shap
matplotlib
seaborn
```

Install with:
```bash
pip install pandas numpy scikit-learn tensorflow shap matplotlib seaborn
```

### Run
```bash
jupyter notebook world_happiness_classification.ipynb
```

Or open in [Google Colab](https://colab.research.google.com/) — no local setup required.

---

## Results Summary

The tuned **Random Forest** is the best-performing model, achieving ~52% test accuracy (macro F1: ~0.53) on a 5-class problem with a 137-country dataset. SHAP analysis confirms that **GDP per capita, social support, and HDI** are the dominant predictors — aligning with established well-being research. Generosity, by contrast, contributes minimally and may be a candidate for feature removal in future iterations.

The neural network experiment demonstrates the limits of deep learning on small tabular datasets: without regularization or early stopping, a 3-layer MLP trained for 300 epochs memorizes the training set (97% train accuracy) while generalizing poorly (37–42% validation accuracy).

---

## Authors

**Sirui Zhang, Yueshan Wu, Haoxuan Lu**  
Columbia University — M.A. Quantitative Methods in the Social Sciences (Data Science)
