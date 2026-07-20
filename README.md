# Used Car Price Prediction — Two-Stage Stacking Ensemble

Regression pipeline predicting used car prices, built around a two-stage strategy: a classifier first identifies likely price outliers, and its output becomes a feature for the regression ensemble.

**Results:** validation RMSE **73,225** → private leaderboard score **63,159** · outlier classifier AUC **0.8877**

---

## Problem

Used car price data has a long right tail. A handful of rare, expensive, or unusually-specced vehicles dominate the squared error, and a single regressor trained on everything gets pulled toward them — degrading predictions on the ordinary cars that make up most of the data.

The core idea here: instead of clipping or dropping outliers, **teach the model to recognize them** and let the regressors condition on that signal.

## Approach

**1. Feature engineering**

The raw features carry a lot of information locked inside free-text fields. Built a RegEx-based extraction layer that pulls structured signal out of them:

- **Engine specifications** parsed from text descriptions (displacement, cylinder count, configuration, fuel type) into numeric and categorical features.
- **Brand tiers** — a custom grouping of manufacturers into market segments, so the model can generalize across brands with similar positioning instead of treating each as an unrelated category.

**2. Stage one — outlier meta-feature**

Trained a CatBoost **classifier** to predict whether a given car falls in the price-outlier regime. Its out-of-fold predicted probability (**AUC 0.8877**) becomes a new feature — `price_outlier_probability` — appended to the feature set.

Using out-of-fold predictions rather than in-fold ones is what keeps this honest: an in-fold meta-feature leaks the target and inflates validation while failing on the test set.

**3. Stage two — regression ensemble**

The enriched feature set feeds a **10-fold ensemble of LightGBM and CatBoost regressors**. Two gradient boosting implementations with different categorical handling and split strategies make different errors, which is what makes them worth combining.

**4. Stacking**

Out-of-fold predictions from both model families are combined by a **Ridge regression meta-learner**. Ridge is deliberate: with only a few highly-correlated base predictions, a regularized linear blender is more stable than another tree model, which would overfit the meta-level.

**5. Hyperparameter tuning**

**Optuna** for both the classifier and the regressors, optimizing against the cross-validated metric rather than a single holdout split.

## Pipeline

```
raw data
   ↓
RegEx feature engineering (engine specs, brand tiers)
   ↓
CatBoost outlier classifier  →  out-of-fold probability (AUC 0.8877)
   ↓                                        │
   └──────────── enriched features ←────────┘
   ↓
10-fold LightGBM  +  10-fold CatBoost
   ↓
Ridge stacking meta-learner
   ↓
final prediction  (val RMSE 73,225 · private 63,159)
```

Used Car Price Prediction using Stacking Ensemble: I developed a comprehensive ML pipeline to predict used car prices by integrating Kaggle competition data with the original dataset. I performed extensive feature engineering, utilizing Regex to extract engine specifications (HP, liters, cylinders) and creating custom brand tiers. I implemented a two-stage modeling strategy, starting with a CatBoost classifier to generate a "price outlier" probability meta-feature, which achieved an AUC of 0.8877. Subsequently, I trained a bagged ensemble (3 bags, 10 folds) where individual models yielded the following OOF RMSE scores: LightGBM (Model 1) – 73,441, LightGBM (Model 2) – 73,561, and CatBoost Regressor – 73,358. I optimized hyperparameters using Optuna and aggregated final predictions using Ridge Regression stacking, which improved the validation RMSE to 73,225. Ultimately, I achieved a Private Score of 63159.07806.Technologies: Python, Pandas, Scikit-learn, LightGBM, CatBoost

## Tech Stack

Python · LightGBM · CatBoost · scikit-learn · Optuna · Pandas · NumPy · Matplotlib

## Key Takeaways

- The outlier meta-feature was the single largest improvement in the pipeline — larger than any hyperparameter tuning gain.
- Out-of-fold generation for the meta-feature is not optional. An earlier in-fold version showed a much better validation score and a much worse test score.
- Ridge as the meta-learner outperformed a gradient boosting blender, which overfit the small meta-level dataset.

## What I'd Do Next

- Target transformation (log-price) to address the skew directly and compare against the outlier-classifier approach.
- Quantile regression to produce prediction intervals rather than point estimates — for a pricing tool, a range is more actionable than a number.
- SHAP analysis on the final ensemble to verify the engineered brand tiers behave as intended.
