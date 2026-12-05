# Customer Churn Prediction: LR vs Random Forest vs XGBoost, explained with SHAP

A reproducible Python version of the research paper *"A Machine Learning-Based Framework
for Customer Churn Prediction"* (Rok & Jayagopalan). It covers data cleaning, tuned model
comparison and SHAP explainability, and it fixes an evaluation issue in the paper's
original R workflow.

**Dataset:** IBM Telco Customer Churn, 7,043 customers and 21 columns
([source](https://github.com/IBM/telco-customer-churn-on-icp4d)), saved in `data/telco_churn.csv`.

## Run

Tested with Python 3.12. `requirements.txt` pins the exact versions used for the results below.

```bash
pip install -r requirements.txt
python src/train_compare.py   # clean -> tune -> compare -> figures + metrics
python src/explain_shap.py    # SHAP global + local explanations
```

## Pipeline

| Step | What it does | Why |
|---|---|---|
| Cleaning | Drops `customerID`, converts `TotalCharges` from text to numbers (11 blanks for new customers with tenure 0), removes 22 duplicate rows, maps the target to 1/0 | Fixes data-type problems in the raw file |
| Split | Stratified 80/20 split with seed 123 (5,616 train / 1,405 test) | Same setup as the paper |
| Preprocessing | Median imputation, one-hot encoding, scaling (LR only) inside a `Pipeline` | Learns imputation and encoding from the training data only, so no information leaks from the test set |
| Imbalance (26% churn) | Cost-sensitive learning: `class_weight="balanced"` and XGBoost `scale_pos_weight` | Balances the classes without creating synthetic test rows |
| Tuning | `GridSearchCV`, 5-fold stratified CV, scored on ROC-AUC | |
| Evaluation | Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC, and a 95% bootstrap CI for AUC | PR-AUC is a better guide than accuracy when classes are imbalanced |

## Results (held-out test set)

| Model | CV ROC-AUC | Accuracy | Precision | Recall | F1 | ROC-AUC (95% CI) | PR-AUC |
|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.839 ± 0.013 | 0.762 | 0.531 | **0.841** | 0.651 | **0.869** [0.849, 0.887] | 0.685 |
| Random Forest | 0.844 ± 0.013 | 0.763 | 0.534 | 0.820 | 0.647 | 0.865 [0.846, 0.885] | 0.686 |
| XGBoost | **0.845** ± 0.013 | **0.764** | **0.534** | 0.839 | **0.653** | 0.868 [0.848, 0.887] | **0.691** |

**Finding:** the three models are statistically tied. Their AUC confidence intervals almost
completely overlap. On this dataset the signal is mostly additive (contract, tenure,
internet type), so Logistic Regression is as good as XGBoost and much easier to explain.
Recall is high (~84%) because of the class weighting. You can trade recall for precision
by moving the decision threshold to match the cost of a retention offer.

![comparison](reports/figures/03_model_comparison.png)

### Why the paper reported ~90%: a leakage check

The paper balanced the data with ROSE/oversampling. If oversampling happens before the
train/test split, copies of the same churners end up in both sets. The model is then
tested partly on customers it has already seen. `train_compare.py` reproduces this:

| Setup | Accuracy | Recall | ROC-AUC |
|---|---|---|---|
| Correct (balance inside training only) | 0.764 | 0.839 | 0.868 |
| Oversample **then** split | 0.881 | 0.941 | 0.947 |

The leaky setup gives the paper's ~90% range. The scores rise because of the duplicated
rows, not because the model is better.

## SHAP explanations (XGBoost)

Global importance (mean |SHAP|, in probability units, with one-hot columns grouped back to
their original features):

| Rank | Feature | Mean \|SHAP\| | Direction |
|---|---|---|---|
| 1 | Contract | 0.134 | Month-to-month raises risk the most; a two-year contract strongly protects |
| 2 | tenure | 0.066 | Customers in their first ~12 months have the highest risk |
| 3 | InternetService | 0.050 | Fiber optic raises risk |
| 4 | OnlineSecurity | 0.039 | No security add-on raises risk |
| 5 | MonthlyCharges | 0.036 | High monthly bills raise risk |
| 6 | PaymentMethod | 0.026 | Electronic check raises risk |
| 7 | TechSupport | 0.022 | No tech support raises risk |

`gender`, `Partner` and `Dependents` contribute almost nothing (< 0.002). This supports
the paper's fairness discussion: the predictions come from behavior and contract
attributes, not demographics.

![beeswarm](reports/figures/06_shap_beeswarm.png)

**Local explanation:** all 10 highest-risk test customers (predicted churn probability
91–92%, and all of them actually churned) share the same profile: month-to-month
contract, fiber optic, electronic check and tenure of 1 month. See
`reports/top10_high_risk.csv` for each customer's top-3 SHAP reasons and
`reports/figures/09_shap_waterfall_top.png`.

## Outputs

```
reports/metrics.csv              test + CV metrics per model
reports/extra_results.json       best hyperparameters + leakage experiment
reports/shap_importance.csv      grouped SHAP importance
reports/top10_high_risk.csv      highest-risk customers with reasons
reports/figures/01..09_*.png     EDA, comparison, ROC, confusion matrices, SHAP plots
models/*.joblib                  fitted pipelines (preprocessing + model)
```

## Possible next steps
- Threshold tuning by business cost (cost of an offer vs value of a saved customer)
- Probability calibration (`CalibratedClassifierCV`) before ranking customers
- A small Streamlit app that scores one customer and shows their SHAP waterfall

## Citation

This project extends the following paper:

> Abdallah I A Rok and Santhosh Jayagopalan. *A Machine Learning-Based Framework for
> Customer Churn Prediction.* Department of Computing, British Applied College,
> Umm Al Quwain, UAE.

```bibtex
@article{rok_churn_framework,
  title   = {A Machine Learning-Based Framework for Customer Churn Prediction},
  author  = {Rok, Abdallah I A and Jayagopalan, Santhosh},
  note    = {Department of Computing, British Applied College, Umm Al Quwain, UAE}
}
```

## License

Code is released under the [MIT License](LICENSE). The Telco dataset is IBM sample
data from [IBM/telco-customer-churn-on-icp4d](https://github.com/IBM/telco-customer-churn-on-icp4d).
