# Adult Census Income Prediction

A binary classification project to predict whether an individual earns more or less than $50K per year, using the UCI Adult Census dataset. The goal is to correctly identify high earners rather than simply maximizing overall accuracy on an imbalanced target.

---

## Results

**Final Model: XGBoost Classifier (Threshold = 0.4)**

| Metric | Default Threshold (0.5) | Tuned Threshold (0.4) |
|---|---|---|
| Accuracy | 87% | 86% |
| Recall (>50K) | 0.63 | **0.72** |
| Precision (>50K) | 0.77 | 0.71 |
| F1 (>50K) | 0.69 | **0.72** |

Threshold tuning was the most impactful step. Lowering the decision threshold from 0.5 to 0.4 brought recall from 0.63 to 0.72, meaning the model correctly identifies far more actual high earners. The one-point drop in accuracy is an acceptable tradeoff given the class imbalance.

---

## Dataset

- **Source:** [UCI Adult Census Income on Kaggle](https://www.kaggle.com/datasets/uciml/adult-census-income)
- **Size:** 32,537 rows, 15 features
- **Target:** Income bracket, `<=50K` or `>50K`
- **Class split:** 76% earn <=50K, 24% earn >50K

---

## Folder Structure

```
adult-census-income/
├── data/
│   └── adult.csv
├── models/
│   ├── xgboost_adult_census.pkl
│   └── encoder.pkl
├── notebooks/
│   └── notebook.ipynb
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Project Walkthrough

### 1. Data Cleaning

- Detected and replaced `?` placeholder values in `workclass`, `occupation`, and `native.country` - these were missed by standard null checks since pandas does not treat string literals as missing
- Both affected columns were around 5.7% missing and were filled with the column mode
- Dropped the `education` text column since `education.num` already encodes it numerically, making the string version redundant

### 2. Outlier Analysis

Visualized all 6 numerical columns with boxplots. All outliers were retained since `capital.gain`, `capital.loss`, and `hours.per.week` are skewed by nature and tree-based models are unaffected by extreme values - no split-based model gets thrown off by a high capital gain outlier the way a linear model would.

### 3. Feature Engineering

Two features were created and tested:

- **`age_edu`** - Multiplies age by education level to capture the combined signal of experience and qualification. Someone older with higher education should skew strongly toward higher income.
- **`has_capital`** - Binary flag for anyone with any capital gain or loss, since capital activity is a reliable proxy for investor status.

Neither feature produced a meaningful improvement in model performance. This is expected behavior on a well-structured census dataset where XGBoost already learns interaction terms between columns internally.

### 4. Encoding

- Label encoded `sex` and `income` since each had only 2 unique values
- Simplified `marital.status` into married vs not married to reduce cardinality without losing the main signal
- Grouped `native.country` from 42 unique values into 5 geographic regions to avoid creating 42 dummy columns and introducing noise
- Applied `ColumnTransformer` with `OneHotEncoder` after the train/test split to prevent data leakage

---

## Modeling

### Model Selection

Both Random Forest and XGBoost were evaluated as baselines before any tuning.

```
Random Forest - Train accuracy: 1.00 | Test accuracy: 0.85
XGBoost       - Train accuracy: 0.91 | Test accuracy: 0.87
```

Random Forest overfit immediately with a perfect train score and 85% test accuracy. XGBoost generalized well out of the box with no modifications. `class_weight='balanced'` was tested on Random Forest and produced no meaningful improvement, so XGBoost was selected as the model to develop further.

### Why accuracy doesn't matter here

With 76% of records in the `<=50K` class, a model that predicts everyone as low income would achieve 76% accuracy while being completely useless. F1 score balances precision and recall for the minority class and is the meaningful metric for this problem.

---

## Cross Validation

5-fold cross validation on XGBoost with F1 scoring:

```
Mean F1:  0.713
Std Dev:  0.002
```

Consistent performance across all folds with no signs of overfitting. The low standard deviation confirms the model is stable and not sensitive to which fold it trains on.

---

## Hyperparameter Tuning

`RandomizedSearchCV` with 20 iterations over `n_estimators`, `max_depth`, `learning_rate`, `subsample`, and `colsample_bytree`.

| Parameter | Best Value |
|---|---|
| n_estimators | 300 |
| max_depth | 6 |
| learning_rate | 0.05 |
| subsample | 0.7 |
| colsample_bytree | 1.0 |

No improvement over the default configuration. The model had already reached its ceiling on this dataset, which cross validation had already suggested given the tight standard deviation.

---

## Threshold Tuning

The default scikit-learn threshold of 0.5 was shifted to 0.4 by sweeping the precision-recall curve and selecting the point that maximized F1.

**Best Threshold: 0.4**

| Metric | Default (0.5) | Tuned (0.4) |
|---|---|---|
| Recall (>50K) | 0.63 | 0.72 |
| Precision (>50K) | 0.77 | 0.71 |
| F1 (>50K) | 0.69 | 0.72 |
| Accuracy | 0.87 | 0.86 |

Recall improvement was the primary goal. Correctly identifying more actual high earners is worth a marginal drop in precision and accuracy.

---

## Saved Files

| File | Description |
|---|---|
| `models/xgboost_adult_census.pkl` | Trained XGBoost classifier |
| `models/encoder.pkl` | Fitted ColumnTransformer for preprocessing new data |
| `notebooks/notebook.ipynb` | Full notebook with code and outputs |

---

## Requirements

```
pandas
numpy
scikit-learn
xgboost
matplotlib
seaborn
joblib
```

Install with:

```bash
pip install pandas numpy scikit-learn xgboost matplotlib seaborn joblib
```

---

## How to Run

1. Clone the repo:
```bash
git clone https://github.com/ammartech-sol/adult-census-income-classification
cd adult-census-income-classification
```
2. Install dependencies with `pip install -r requirements.txt`
3. Open and run `notebooks/notebook.ipynb` from top to bottom

---

## Key Takeaways

- Accuracy is a misleading metric on imbalanced classification problems - always report F1 for the minority class
- XGBoost generalized significantly better than Random Forest on this dataset with zero tuning required
- Hyperparameter tuning produced no gain once cross validation confirmed the model was already stable
- Threshold tuning was the highest-leverage step, pushing recall from 0.63 to 0.72
- Feature engineering on well-structured tabular data often yields no improvement because tree-based models already learn feature interactions internally
