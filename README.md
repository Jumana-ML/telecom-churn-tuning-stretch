# Module 5 Week B — Hyperparameter Tuning & Nested Cross-Validation

## Project Overview
This project explores systematic hyperparameter optimization for churn prediction and investigates selection bias using Nested Cross-Validation.

## Part 1: GridSearchCV Analysis
- **Best Parameters:** `{'max_depth': 5, 'min_samples_split': 5, 'n_estimators': 50}`
- **Best F1 Score:** 0.505
- **Observation:** Max depth had the most significant impact. Increasing depth beyond 5 led to a sharp decline in F1 score (as seen in the heatmap), indicating that deeper trees overfit the training data significantly. The "sweet spot" is clearly at a moderate depth of 5.

## Part 2: Nested CV Comparison
| Model | Inner Best Score | Outer Nested Score | Gap (Selection Bias) |
| :--- | :--- | :--- | :--- |
| Random Forest | 0.491 | 0.488 | 0.003 |
| Decision Tree | 0.467 | 0.464 | 0.002 |

**Analysis:**
In this specific run, both models showed very small gaps (0.002-0.003), suggesting that the cross-validation estimates were quite reliable and selection bias was minimal for this dataset. 

While Decision Trees usually show more variance, the use of `class_weight='balanced'` and a constrained grid helped keep the selection bias low. The Nested CV confirms that our tuning process is robust and that the performance we see is what we can expect on truly unseen data.

## Visualizations
![RF Heatmap](results/rf_grid_heatmap.png)