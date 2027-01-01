# ad_click_probability_prediction

# Advertisement Click-Through Probability Prediction

## Project Overview

This project focuses on predicting the probability that a user clicks
on an online advertisement using machine learning techniques in R.

The objective was to minimize log loss by generating accurate click
probability estimates for previously unseen advertisements.

## My Contribution

As part of a four-person team, I was responsible for developing,
tuning, and evaluating tree-based machine learning models.

My responsibilities included:

- Preparing categorical predictors for tree-based models
- Developing classification trees, bagging models, and random forests
- Conducting hyperparameter tuning
- Evaluating model performance using validation log loss
- Investigating regression-based approaches to probability estimation

The regression random forest I developed was selected for the team's
final submission.

## Dataset

The dataset originated from a Kaggle click-through rate prediction
competition.

| Dataset | Observations |
|---|---:|
| Training | 19,194,654 |
| Validation | 12,796,436 |
| Test | 13,015,341 |
| Training sample used for modeling | 100,000 |
| Validation sample used for evaluation | 100,000 |

The prepared dataset contained 19 categorical predictors and a binary
target variable indicating whether an advertisement was clicked.

Approximately 17% of advertisements received clicks.

## Data Preprocessing

Following the team's initial data cleaning and feature engineering,
I performed additional preprocessing for the tree-based models.

- Reduced predictors with more than 32 categories to the 31 most
  frequent categories and an additional "Other" category.
- Maintained consistent factor levels across training and validation
  datasets.
- Preserved the original class distribution to avoid distorting
  predicted click probabilities.
- Used smaller training and validation samples to manage memory
  consumption and computational runtime.

## Modeling Approach

Five tree-based modeling approaches were evaluated:

1. Classification Tree
2. Classification Bagging
3. Regression Bagging
4. Classification Random Forest
5. Regression Random Forest

Hyperparameter tuning was performed to evaluate different tree sizes,
numbers of trees, and predictor sampling configurations.

### Regression-Based Probability Estimation

Classification-based bagging and random forests frequently assigned
zero click probabilities to advertisements that received clicks,
resulting in substantial log loss penalties.

To address this issue, I converted the binary target variable into
numeric values of 0 and 1.

Each regression tree estimated click probabilities by calculating
the average target value within its terminal nodes. Predictions were
then averaged across trees to obtain the final probability estimates.

## Model Performance

Log loss was used as the primary evaluation metric. Lower values
indicate better predictive performance.

| Model | Validation Log Loss |
|---|---:|
| Baseline | 0.4562 |
| Classification Tree | 0.4247 |
| Classification Bagging | 2.2995 |
| Regression Bagging | 0.4130 |
| Classification Random Forest | 2.3200 |
| **Regression Random Forest** | **0.4114** |

The regression random forest achieved a 9.8% reduction in validation
log loss relative to the baseline.

### Selected Model Parameters

| Hyperparameter | Value |
|---|---:|
| Number of trees (ntree) | 100 |
| Predictors considered per split (mtry) | 6 |
| Maximum terminal nodes per tree (maxnodes) | 1,000 |

## Independent Test Results

The selected model generated predictions for approximately
13 million unseen advertisement impressions.

The predictions were independently evaluated across three test
datasets by the course instructor.

| Test Dataset | Log Loss | AUC |
|---|---:|---:|
| In-Period | 0.4102 | 0.7213 |
| Next Day | 0.4185 | 0.7021 |
| Kaggle Private | 0.4134 | N/A |
| **Weighted Overall** | **0.4122** | N/A |

The final model achieved a 9.2% reduction in weighted test log loss
relative to the marginal probability benchmark of 0.4538.

![Model Performance Comparison](model_comparison.png)

## Limitations and Potential Improvements

- Training sample size was constrained by computational resources.
- Category reduction may have removed useful predictive information.
- Future experiments could evaluate larger training samples,
  additional feature engineering, and ensemble approaches.
- A time-based validation strategy could provide additional insight
  into performance on future advertisement data.

## Tools and Technologies

- R
- RStudio
- randomForest
- tree

## Repository Contents

| File | Description |
|---|---|
| RandomForestAndTrees_Team1.r | Model development, hyperparameter tuning, and evaluation |
| LogLoss.r | Course-provided log loss evaluation function |
| Tree_Based_Models.pdf | Individual methodology and results report |

## Data Availability

The original datasets are excluded from this repository due to
their size.

Running the modeling script requires Team1MLProjectData_v2.RData,
which contains the prepared training and validation datasets.

The modeling script and LogLoss.r should be placed in the R working
directory alongside the prepared dataset.
