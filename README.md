# Adult Census Income Prediction

A binary classification project to predict whether an individual earns more or less than $50K per year, using the UCI Adult Census dataset.

## Results

| Metric | Default Threshold (0.5) | Tuned Threshold (0.4) |
|---|---|---|
| Accuracy | 87% | 86% |
| F1 (>50K) | 0.69 | 0.72 |
| Recall (>50K) | 0.63 | 0.72 |
| Precision (>50K) | 0.77 | 0.71 |

## Dataset

- **Source:** [UCI Adult Census Income on Kaggle](https://www.kaggle.com/datasets/uciml/adult-census-income)
- **Size:** 32,537 rows, 15 features
- **Target:** Income bracket, `<=50K` or `>50K`
- **Class split:** 76% earn <=50K, 24% earn >50K

## Project Structure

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

## Pipeline

**1. Data Cleaning**

Detected and replaced `?` placeholder values in `workclass`, `occupation`, and `native.country`. These were missed by standard null checks since pandas does not treat strings as missing. Both columns were around 5.7% missing so they were filled with the mode. The `education` text column was dropped since `education.num` already encodes it numerically.

**2. Outlier Analysis**

Visualized all 6 numerical columns with boxplots. All outliers were kept since `capital.gain`, `capital.loss`, and `hours.per.week` are skewed by nature and tree based models are not affected by extreme values.

**3. Feature Engineering**

Two features were created and tested. `age_edu` multiplies age by education level to capture the combined effect of experience and qualification. `has_capital` flags anyone with any capital gain or loss as likely an investor. Neither feature produced a meaningful improvement, confirming the dataset is already well structured for tree based models.

**4. Encoding**

Label encoded `sex` and `income` which had 2 unique values each. Simplified `marital.status` into married vs not married. Grouped `native.country` from 42 unique values into 5 regions to avoid creating 42 dummy columns. Applied `ColumnTransformer` with `OneHotEncoder` after the train/test split to prevent data leakage.

**5. Model Selection**

Compared Random Forest and XGBoost baselines. Random Forest overfit immediately with train accuracy of 100% and test accuracy of 85%. XGBoost generalized well with train at 90.7% and test at 87% without any modifications. Tried `class_weight='balanced'` on Random Forest and saw no meaningful improvement.

**6. Cross Validation**

5 fold cross validation on XGBoost with F1 scoring returned a mean F1 of 0.713 with a standard deviation of 0.002, showing consistent performance across all folds with no signs of overfitting.

**7. Hyperparameter Tuning**

`RandomizedSearchCV` with 20 iterations over `n_estimators`, `max_depth`, `learning_rate`, `subsample`, and `colsample_bytree`. Best params were `subsample=0.7`, `n_estimators=300`, `max_depth=6`, `learning_rate=0.05`, `colsample_bytree=1.0`. No improvement over the default, confirming the model had already reached its ceiling on this dataset.

**8. Threshold Tuning**

Shifted the decision threshold from 0.5 to 0.4. Recall improved from 0.63 to 0.72, correctly identifying more actual >50K earners in the test set. The small drop in accuracy from 87% to 86% is an acceptable tradeoff.

## Why F1 Over Accuracy

The dataset is imbalanced with 76% of records in the `<=50K` class. A model predicting everyone as `<=50K` would score 76% accuracy while being completely useless. F1 score balances precision and recall for the minority class and is the meaningful metric here.

## Key Decisions

No feature scaling was applied since tree based models make decisions through splits rather than distance calculations. Feature engineering was attempted but produced no gain, which is expected on a well structured census dataset where the model already learns interactions between columns itself. Threshold tuning was prioritized over further hyperparameter search once cross validation showed a stable, consistent model.

## Tech Stack

- Python 3.x
- pandas, numpy
- scikit-learn
- XGBoost
- seaborn, matplotlib
- joblib

## How to Run

```bash
git clone https://github.com/ammartech-sol/adult-census-income-classification
cd adult-census-income-classification
pip install -r requirements.txt
jupyter notebook notebooks/notebook.ipynb
```

Download the dataset from [Kaggle](https://www.kaggle.com/datasets/uciml/adult-census-income) and place `adult.csv` inside the `data/` folder before running the notebook.
