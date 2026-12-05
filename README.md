# Customer Churn Prediction: LR vs Random Forest vs XGBoost, explained with SHAP

[![tests](https://github.com/abdullahrock403-ops/customer-churn-prediction/actions/workflows/tests.yml/badge.svg)](https://github.com/abdullahrock403-ops/customer-churn-prediction/actions/workflows/tests.yml)
[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://customer-churn-prediction-frxpcegkdczzrsrboxgpxj.streamlit.app/)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

**[▶ Try the live demo](https://customer-churn-prediction-frxpcegkdczzrsrboxgpxj.streamlit.app/)**: score a customer, see why, and get a contact decision.

A reproducible Python version of the research paper *"A Machine Learning-Based Framework
for Customer Churn Prediction"* (Rok & Jayagopalan). It covers data cleaning, tuned model
comparison and SHAP explainability, and it fixes an evaluation issue in the paper's
original R workflow.

**Dataset:** IBM Telco Customer Churn, 7,043 customers and 21 columns
([source](https://github.com/IBM/telco-customer-churn-on-icp4d)), saved in `data/telco_churn.csv`.

## Key results

- **Business value:** on 1,405 held-out customers, the model-targeted campaign earns an expected
  **$57.9k profit**. Contacting everyone earns $29.8k, and contacting the same number of customers
  at random earns $13.7k. That is about **2x** and **4x** better (under the stated assumptions;
  see [Business value](#business-value-who-should-get-a-retention-offer)).
- **Models:** Logistic Regression, Random Forest and XGBoost reach almost the same score
  (ROC-AUC 0.865–0.869, with overlapping 95% CIs). The simple, interpretable model is enough here.
- **Methodology:** oversampling *before* the train/test split inflates XGBoost from AUC 0.868 to
  0.947. This explains the ~90% scores in the original paper.
- **Drivers (SHAP):** month-to-month contract, short tenure, fiber optic, no online security and
  high monthly charges. Gender and family status have almost no effect.

## Interactive demo

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://customer-churn-prediction-frxpcegkdczzrsrboxgpxj.streamlit.app/)

**Live app:** https://customer-churn-prediction-frxpcegkdczzrsrboxgpxj.streamlit.app/

`app/streamlit_app.py` scores a single customer and explains the result:

- **Risk score** from the tuned XGBoost model, plus the **observed churn rate of similar
  customers** (training customers with a close out-of-fold score). The second number is the one
  to read as a probability, because class weighting makes the raw score overstate churn.
- **Contact / don't contact** decision, using the same profit rule as
  [Business value](#business-value-who-should-get-a-retention-offer). Change the offer cost,
  acceptance rate or horizon, and the threshold is re-optimised on training data.
- **Why this score?** The customer's main risk factors in plain language, plus a SHAP waterfall.
- Buttons to load the highest-risk, lowest-risk or a random test customer.

The app loads the exact model behind the reported results from `app/artifacts/` (built by
`app/build_artifacts.py`, about 230 KB). It does not retrain, because retraining XGBoost on another
platform can give slightly different trees: the first Linux deployment showed 84% instead of 83%
for the same customer. On start-up the app re-predicts the test set and compares it with the saved
predictions. The **Reproducibility** panel shows the result (test ROC-AUC 0.868, threshold 0.44).

![demo](reports/figures/12_demo_app.png)

## Run

Tested with Python 3.12. `requirements.txt` pins the exact versions used for the results below.

```bash
pip install -r requirements.txt
python src/train_compare.py   # clean -> tune -> compare -> figures + metrics
python src/explain_shap.py    # SHAP global + local explanations
python src/business_value.py  # profit-maximising retention campaign + sensitivity
streamlit run app/streamlit_app.py   # interactive demo (works without the steps above)
```

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

25 tests run on every push via GitHub Actions (Ubuntu, Python 3.12), in about 20 seconds:

| File | What it guarantees |
|---|---|
| `tests/test_data_prep.py` | Known data fixes (11 blank `TotalCharges`, 22 duplicates), a reproducible stratified split, and imputation learned **from training data only** |
| `tests/test_business_value.py` | Campaign profit maths checked against hand-computed examples, including the "no one is worth contacting" case |
| `tests/test_models.py` | The shipped model reproduces the published metrics, threshold 0.44 and $57,932 profit; retraining still gives an equivalent model |
| `tests/test_app.py` | The real Streamlit app, run headlessly: default customer, example loading, disabled inputs, threshold re-optimisation, readable explanations |

Running these tests on Linux in CI also catches the kind of platform drift that affected the
first deployment of the demo.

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

## Business value: who should get a retention offer?

A churn score is only useful once it becomes a decision. `src/business_value.py` turns each
customer's score into a "contact / don't contact" decision for a retention campaign, using a
simple expected-profit model. Every assumption is a constant at the top of the script:

| Assumption | Default |
|---|---|
| Cost per contacted customer (incentive + contact) | $50 |
| Share of would-be churners who accept the offer and stay | 30% |
| Value of a saved customer | `MonthlyCharges` × 12 months |

The expected profit of contacting a customer is `0.30 × MonthlyCharges × 12 − 50` if they would
have churned, and `−50` if they would have stayed anyway.

**No-leakage protocol:** the threshold is chosen on 5-fold *out-of-fold* predictions on the
training set only. It is then applied once to the untouched test set. The model is also selected
on training-data profit (XGBoost, though all three are within 2%).

### Test-set results (1,405 customers, 372 churners)

| Strategy | Contacted | Churners reached | Campaign cost | Expected profit |
|---|---|---|---|---|
| **XGBoost, threshold 0.44 (chosen on train)** | 645 (46%) | 327 (88%) | $32,250 | **$57,932** |
| XGBoost, default threshold 0.50 | 584 | 312 | $29,200 | $56,451 |
| Contact everyone | 1,405 | 372 | $70,250 | $29,761 |
| Contact 645 customers at random (mean of 1,000 draws) | 645 | ~171 | $32,250 | $13,737 |
| Contact no one | 0 | 0 | $0 | $0 |

Logistic Regression ($58,300 at its chosen threshold of 0.48) and Random Forest ($57,630 at 0.41)
reach almost the same profit. The ranking quality of the model matters much more than which
algorithm produces it.

![profit curve](reports/figures/10_profit_curve.png)

### Do the conclusions depend on the assumptions?

The analysis is repeated for 25 combinations of offer cost ($25–$200) and acceptance rate
(10–50%). Each time the threshold is re-chosen on training data and profit is measured on the
test set (`reports/business_sensitivity.csv`):

- The best threshold **moves a lot** with the economics, from 0.15 (cheap offer, high
  acceptance) to above 0.9 (expensive offer, low acceptance). A fixed 0.5 cut-off is not a
  safe default.
- The tuned threshold beats the fixed 0.5 threshold in **all 25 scenarios**. With the default
  assumptions the gain is small (+$1.5k), because class weighting already moves the cut-off near
  the optimum. When offers are expensive the gain is large: at 10% acceptance and $200 per offer,
  a 0.5 threshold **loses $88k**, while the tuned rule correctly contacts no one.
- In 4 of 25 scenarios no customer is worth contacting. For example, at 10% acceptance a saved
  churner is worth about 0.1 × 12 × $75 ≈ $90, which is less than a $100 offer.

![sensitivity](reports/figures/11_profit_sensitivity.png)

**Caveats:** these are *expected* profits under simple assumptions. In particular, the
acceptance rate is assumed to be the same for every churner. A real campaign would estimate it
with an A/B test, and could use uplift modelling to target customers whose decision the offer
can actually change.

## Outputs

```
reports/metrics.csv              test + CV metrics per model
reports/extra_results.json       best hyperparameters + leakage experiment
reports/shap_importance.csv      grouped SHAP importance
reports/top10_high_risk.csv      highest-risk customers with reasons
reports/business_results.csv     campaign strategies compared on the test set
reports/business_sensitivity.csv 25 cost/acceptance scenarios (threshold, profit, gain vs 0.5)
reports/business_summary.json    assumptions, chosen thresholds, selected model
reports/figures/01..09_*.png     EDA, comparison, ROC, confusion matrices, SHAP plots
reports/figures/10..11_*.png     profit curve and sensitivity heatmap
reports/figures/12_demo_app.png  screenshot of the Streamlit demo
app/streamlit_app.py             interactive demo
app/artifacts/                   frozen model, OOF scores and reference predictions for the demo
models/*.joblib                  fitted pipelines (preprocessing + model)
```

## Possible next steps
- Uplift modelling, to target customers the offer can actually persuade
- Probability calibration (`CalibratedClassifierCV`) before ranking customers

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
