# Final Report Framework: Customer Retention Prediction

## 1. Executive Summary

**Purpose:** Briefly state that this project compared baseline and nonlinear models across IBM telecom, Iranian churn, and online retail, with development validation and reserved telecom tests.

**Recommended summary structure:**
1. Project goal: identify customer retention/churn risk and evaluate whether ranking, probability quality, calibration, targeting and drift affect operational use.
2. Main decision: use dataset-specific models rather than a universal model.
3. Final telecom findings: IBM and Iranian models were frozen after development validation and evaluated once on reserved test sets.
4. Main practical finding: predictive ranking can help prioritize customers for limited-budget outreach, but it does not establish that outreach prevents churn.
5. Retail finding: raw Logistic Regression remains the development reference; calibration and probability performance remain unstable across time windows.
6. Scope boundary: no Retail reserved final test was constructed, no causal or intervention effect is claimed.

**Draft executive-summary paragraph:**

This project evaluated customer-churn and customer-retention models across three datasets using leakage-controlled development validation and separate reserved telecom test sets. Logistic Regression and XGBoost were compared on ranking, probability accuracy, targeting capacity and, for retail, probability calibration and temporal drift. The analysis found that model usefulness is dataset-specific: XGBoost provided the strongest development and final-test ranking performance for Iranian churn and a smaller but positive advantage for IBM telecom, while the Retail analysis did not support historical probability calibration as a reliable default. The frozen telecom models were evaluated once on 2,038 reserved test rows. The results support prioritizing customers under a frozen, monitored and pilot-tested protocol, but they do not show that any outreach or intervention would cause additional retention.

---

## 2. Project Background and Research Questions

### 2.1 Business problem
- Customer churn creates acquisition and revenue risk.
- A fixed outreach budget creates ranking and capacity-constrained decisions.
- The relevant question is not only “What is the predicted outcome?” but “Which customers should receive limited attention first?”

### 2.2 Research questions
1. How accurately do Logistic Regression and XGBoost rank at-risk customers across datasets?
2. How much probability-quality and calibration differences affect interpretation and deployment?
3. How stable are predictions across telecom folds and Retail time windows?
4. How does a 10% or other capacity-constrained contact rule change captured churn and lift?
5. What conclusions can be made about operational use without a causal intervention study?

### 2.3 Scope boundary
- This is a retrospective predictive study.
- It does not estimate treatment effects or prevented churn.
- SHAP explanations are predictive associations, not causal mechanisms.
- Retail final labels at 2011-09-01 remain reserved and unlabeled.

---

## 3. Data and Cohort Construction

### 3.1 IBM Telco
- 7,043 source records.
- Customer-churn classification.
- 5,634 development records and 1,409 reserved test records.
- Numeric and categorical preprocessing is fitted only inside each training partition.

### 3.2 Iranian churn
- 3,150 source records.
- 2,521 development records and 629 reserved test records.
- Profile-based grouping protects repeated candidate profiles.
- Status and Customer Value are excluded from the primary feature set because of uncertainty and derivation concerns.

### 3.3 Online Retail
- Customer-level 180-day purchase-history snapshots.
- Positive outcome is no repeat purchase in the following 90 days.
- Four expanding forward validation origins: 2010-09, 2010-12, 2011-03 and 2011-06.
- Customer recurrence across time windows is intentionally allowed.
- 2011-09-01 final test cutoff remains reserved.

### 3.4 Data-quality and leakage controls
- Reserved test outcomes are separated from development fitting and model selection.
- Telecom groups are kept apart across splits.
- Retail labels close before validation cutoffs.
- Preprocessing, calibration and model fitting use only the corresponding training partition.
- SHA-256 hashes and run metadata document execution inputs.

---

## 4. Methods

### 4.1 Baselines
- Prior/majority baseline.
- Logistic Regression with fold-local preprocessing.
- Fixed 0.5 classification threshold.

### 4.2 XGBoost
- Nested tuning on development validation for Weeks 5–6.
- Candidate configurations remain fixed for later experiments.
- Final telecom protocol:
  - IBM: candidate 0.
  - Iranian: candidate 3.
  - Both fitted once on all development rows before reserved-test evaluation.

### 4.3 Metrics
- Ranking: ROC-AUC and average precision.
- Probability quality: Brier score and log loss.
- Fixed-threshold classification: accuracy, precision, recall and F1.
- Capacity: Top-10 precision, recall and lift.
- Retail probability comparison: raw, sigmoid and isotonic methods.

### 4.4 Calibration protocol
- Training-only sigmoid and isotonic calibration.
- Outer calibration and outer scoring are kept disjoint.
- Retail earliest origin uses an identity fallback because no earlier calibration history exists.
- Calibration methods were not selected from outer validation.
- Fixed XGBoost calibration results do not replace the earlier nested-selected model.

### 4.5 Drift protocol
- Retail feature means, medians and standardized mean differences.
- Population stability index by first origin and expanding training history.
- Customer overlap, cohort outcome rates and forecast errors.
- Drift findings are descriptive, not evidence of a specific mechanism or causal concept drift.

### 4.6 Final-test protocol
- Freeze models after development validation.
- Train once on all development rows.
- Evaluate once on each telecom reserved test set.
- Do not repeat model selection after observing test results.
- Keep Retail final testing reserved.

---

## 5. Development Results

### 5.1 Baseline comparison

| Dataset | Logistic Regression AP | XGBoost nested AP | Interpretation |
|---|---:|---:|---|
| IBM | 0.6502 | 0.6602 | Small development gain |
| Iranian | 0.7546 | 0.8751 | Large development gain |
| Retail | 0.7082 | 0.7086 | No meaningful development ranking advantage |

**Result interpretation:**
- No model dominates all datasets.
- XGBoost is most valuable for Iranian churn.
- IBM receives only a limited ranking improvement.
- Retail does not support selecting XGBoost over Logistic Regression based on development ranking.

### 5.2 Telecom top-10 targeting

| Dataset | XGBoost final / development evidence | Practical interpretation |
|---|---:|---|
| IBM | 2.99× Top-10 lift | The top 10% contains nearly three times the observed churn concentration of the fold prevalence |
| Iranian | 5.50× Top-10 lift | The top 10% contains about five times the observed churn concentration |

**Caution:** This is ranking concentration, not prevented churn or financial benefit.

### 5.3 Retail probability calibration

| Retail Logistic Regression method | Brier | Log loss | Absolute retention error |
|---|---:|---:|---:|
| Raw | 0.2131 | 0.6133 | 10.57 pp |
| Sigmoid | 0.2308 | 0.6543 | 13.53 pp |
| Isotonic | 0.2326 | 0.6607 | 13.57 pp |

**Interpretation:**
- Sigmoid and isotonic calibration did not improve aggregate Retail probability quality under this protocol.
- A better cohort-average correction may coexist with worse individual probabilities.
- Historical calibration should not be treated as an automatic deployment step.

### 5.4 Retail temporal behavior
- Development retained shares changed across 2010–2011 origins: approximately 49.9%, 61.9%, 37.9%, 42.3%, and 50.1%.
- December showed substantial absolute cohort-retention error.
- March 2011 had the largest observed feature changes compared with June 2010.
- Largest March feature shifts: recency, recent-90-day frequency and previous-90-day frequency.
- These observations indicate instability and drift concerns, but do not establish a unique cause.

### 5.5 SHAP and feature explanation
- IBM tenure, MonthlyCharges and Fiber optic-related patterns were among the important predictive contributors.
- SHAP values explain model ranking behavior, not causal effects.
- The report must not claim that changing these features will prevent churn.

---

## 6. Final Reserved-Test Results

### 6.1 IBM
- Frozen model: XGBoost candidate 0.
- Training rows: 5,634.
- Reserved test rows: 1,409.
- ROC-AUC: 0.8547.
- Average precision: 0.6937.
- Brier: 0.1309.
- Top-10 precision: 79.43%.
- Top-10 churn capture: 29.95%.
- Top-10 lift: 2.99×.

### 6.2 Iranian
- Frozen model: XGBoost candidate 3.
- Training rows: 2,521.
- Reserved test rows: 629.
- ROC-AUC: 0.9665.
- Average precision: 0.8675.
- Brier: 0.0482.
- Top-10 precision: 85.71%.
- Top-10 churn capture: 55.10%.
- Top-10 lift: 5.50×.

### 6.3 Retail
- Development-only Logistic Regression reference retains raw probabilities.
- No reserved final test label was constructed at the 2011-09-01 cutoff.
- Therefore, no final Retail accuracy, AP or ROC-AUC claim is made.

### 6.4 Final-test interpretation
- The two telecom final results support one-time predictive ranking performance.
- They do not establish intervention effectiveness.
- The model protocol was frozen before test evaluation, reducing post-test reselection risk.

---

## 7. Operational and Practical Interpretation

### Finding 1: Prioritization has more evidence than prevention
**Evidence:** Top-10 precision and lift show concentration of observed churn in a ranked subset.

**Operational interpretation:** Use the model to reduce the size of the customer population receiving attention.

**Do not claim:** The model prevents churn or that outreach causes the observed lift.

### Finding 2: Deployment should be dataset-specific
- IBM and Iranian: frozen XGBoost policies.
- Retail: raw Logistic Regression remains the conservative development reference.
- A universal model or threshold is not justified by the evidence.

### Finding 3: Calibration should remain conditional
- Do not automatically calibrate all deployed probabilities.
- Require sustained development or monitoring evidence in the same population and time period.
- Preserve ranking and probability metrics separately.

### Finding 4: Monitoring is required
- Retail outcome rates and feature distributions change over time.
- Telecom and Retail deployment should include drift, calibration and ranking review.
- A frozen model should trigger retraining or review instead of silent reuse.

### Finding 5: Explanations support review, not intervention selection
- SHAP can identify which inputs influence a prediction.
- It should be used to support analyst review and customer-risk review.
- It should not be used alone to select a causal retention intervention.

### Finding 6: A defensible deployment workflow
1. Select the customer population and outreach budget.
2. Generate frozen-model predictions.
3. Rank customers by predicted risk.
4. Human review excludes unsuitable or duplicate contacts.
5. Randomize or otherwise evaluate the intervention in a pilot.
6. Measure incremental retention, cost and response.
7. Continue monitoring probability quality, ranking and drift.

---

## 8. Limitations

### 8.1 Data limitations
- IBM is a retrospective cross-sectional telecom benchmark and lacks the original timestamp needed for true temporal deployment validation.
- Iranian customer identities are not verified; profile-based grouping is conservative but not customer-identifying.
- Retail final labels and reserved test evaluation remain unavailable.
- Retail recurrent customers across windows violate independent-sample assumptions.

### 8.2 Method limitations
- Telecom reserved tests include no post-test model revisions.
- Final XGBoost candidates differ from the nested-selected development winners in scope and, for Iranian, configuration.
- Calibration was limited to fixed base models and historical cross-fit.
- Fold means and ranges describe observed development variation, not population confidence intervals.

### 8.3 Business limitations
- No actual outreach or treatment experiment was conducted.
- Top-10 lift does not represent saved customers or incremental revenue.
- Cost, break-even value and willingness-to-contact assumptions were not measured outcomes.
- Feature explanations are predictive, not causal.

---

## 9. Conclusions

### 9.1 Core conclusion
Customer-retention usefulness depends on data structure and deployment goal. A single universal model and calibration rule are not supported by the evidence.

### 9.2 Model conclusion
- IBM: XGBoost candidate 0 is frozen and tested; the improvement over Logistic Regression is meaningful but limited.
- Iranian: XGBoost candidate 3 has strong retained ranking performance and is the strongest validated telecom model.
- Retail: Logistic Regression with raw probabilities remains the development reference; calibration did not improve overall probability accuracy in the fixed protocol.

### 9.3 Practical conclusion
The project provides useful prioritization evidence. The next step is controlled pilot outreach, not immediate automation or a claim of revenue impact.

### 9.4 Final report sentence
“Use predictive models to decide which customers deserve attention first, not to claim that a model or outreach intervention will prevent churn.”

---

## 10. Future Work

1. Complete an actual Retail final-test protocol once the 2011-09-01 label is available.
2. Re-test nested-selected telecom models inside a correctly nested calibration protocol.
3. Compare model ranking stability across customer subgroups and time periods.
4. Conduct an A/B test or randomized outreach pilot with incremental retention and cost outcomes.
5. Add explicit monitoring thresholds for probability drift, ranking drift and calibration degradation.
6. Create a maintained interactive demo that reads from versioned result files rather than an external temporary site.

---

## 11. Appendix and Reproducibility

- Data splits: `outputs/tables/ibm_split_assignments.csv`
- Iranian splits: `outputs/tables/iranian_split_assignments.csv`
- Week 5–6 development: `outputs/weeks5_6/summary.csv`
- Week 7–8 calibration/drift: `outputs/weeks7_8/summary.csv`
- Frozen final test: `outputs/weeks9_10/final_test_metrics.csv`
- Final-test predictions: `outputs/weeks9_10/final_test_predictions.csv`
- Protocol: `config/weeks9_10_final_protocol.json`
- Metadata: `outputs/weeks9_10/run_metadata.json`
- Validation: `validate_final_test.py`

## 12. Suggested Report Sequence

1. Executive Summary
2. Problem and Research Questions
3. Data and Cohort Construction
4. Validation and Frozen Protocol
5. Development Findings
6. Final Telecom Test Findings
7. Retail Calibration and Temporal Drift
8. Operational Interpretation
9. Limitations
10. Conclusions and Next Steps
