# Investigating the Effect of Training Data Quality on Machine Learning Performance

## Research question

How do different forms of training-data degradation affect the predictive performance and generalisation of machine learning models?

**Follow-up question:** why did Logistic Regression do better with missing values *and* label noise than with label noise alone?

## Motivation

Real training data often has missing values and wrong labels. This project measures how much these problems hurt two common models, and whether simple cleaning helps.

## Dataset

Breast Cancer Wisconsin (Diagnostic), included with Scikit-learn: 569 observations, 30 numeric features, two classes (0 = malignant: 212, 1 = benign: 357), no missing values.

## Models

Both use fixed settings with no tuning.

- **Logistic Regression**: median imputation, standard scaling, L2 regularisation, `C=1.0`.
- **Random Forest**: median imputation, 100 trees, `max_features="sqrt"`, bootstrap sampling.

## Experimental design

- Stratified 80/20 split of the clean data, then degradation of the training data only. The test set stays clean.
- Five seeds: 42, 123, 2026, 7, 21.

| Experiment | Levels |
|---|---|
| Baseline | clean training data |
| Missing feature values (completely at random) | 10%, 20%, 30% |
| Label noise (random flips) | 5%, 10%, 20% |
| Combined (missing + noise) | 10+5%, 20+10%, 30+20% |
| Mitigation | KNN imputation, cross-validated label filtering, both together |

### Follow-up experiment

Run on 30 seeds (the five above plus 200–224):

1. Every combination of 0, 10, 20, 30% missing values and 0, 5, 10, 20% label noise, for both models.
2. Logistic Regression with `C` from 0.001 to 100, with 0% and 30% missing values. If missing values act like extra regularisation, their benefit should shrink as `C` gets smaller.

## Evaluation metrics

Accuracy, precision, recall and F1-score for the **malignant** class (`pos_label=0`), ROC-AUC using the probability of class 0, and the confusion matrix.

## Results summary

### Main experiments

Means over five seeds.

| Training data | LR accuracy | LR malignant recall | RF accuracy | RF malignant recall |
|---|---|---|---|---|
| Clean | 0.977 | 0.967 | 0.958 | 0.952 |
| 30% missing | 0.961 | 0.981 | 0.947 | 0.971 |
| 20% label noise | 0.930 | 0.867 | 0.932 | 0.919 |
| 30% missing + 20% noise | 0.958 | 0.938 | 0.937 | 0.948 |

- Logistic Regression had higher accuracy on clean data.
- Random missing values had a small effect. Recall held up, but false alarms increased.
- Label noise caused the largest losses, especially for Logistic Regression.
- The effects did not simply add up: Logistic Regression did better with missing values plus label noise than with noise alone. The follow-up below looks into this.
- Label filtering helped Logistic Regression but mostly not Random Forest. KNN imputation gave mixed results.

![Effect of label noise](results/figures/performance_vs_label_noise.png)

### Follow-up: missing values under label noise

Logistic Regression, means over 30 seeds.

| Training data | No missing values | 30% missing |
|---|---|---|
| Accuracy, no label noise | 0.980 | 0.966 |
| Accuracy, 20% label noise | 0.936 | 0.949 |
| Malignant recall, no label noise | 0.964 | 0.979 |
| Malignant recall, 20% label noise | 0.883 | 0.931 |

- **The effect holds up.** Under 20% noise, accuracy rose in 20 seeds, fell in 4 and was unchanged in 6. The 25 new seeds agree.
- **Regularisation explains it only partly.** The accuracy benefit shrank from +0.031 to +0.006 as `C` went from 100 to 0.1, but grew again at `C=0.001`. The recall benefit never disappeared.
- **Recall also rises without label noise**, so missing values make the models predict "malignant" more readily. Higher recall alone is not protection against wrong labels.

Under heavy label noise, median-imputed missing values acted *partly* like extra regularisation. This is not a reason to delete data, and it was tested on one dataset only.

![Effect of C](results/figures/followup_regularisation.png)

Discussion of the main experiments: [research report](results/report/research_report.md) and [two-page draft](results/report/draft_report.pdf). The follow-up is in section 13 of the notebook and is not yet in either report.



## Limitations

One small dataset, few repetitions (5 main, 30 follow-up) with overlapping test sets, random (not realistic) missingness and noise, no hyperparameter tuning and no significance tests. **This is an educational experiment, not a medical diagnostic system.**

## Reproducibility

In the main experiments, each seed controls the train-test split, the removed cells, the flipped labels, the filtering folds and the Random Forest. Package versions are pinned in `requirements.txt`. Other versions may give slightly different numbers.
