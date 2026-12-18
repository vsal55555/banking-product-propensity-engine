# Architecture and ML Methodology

## Purpose

The Banking Product Propensity Prediction & Recommendation Engine is a portfolio prototype that estimates the probability of a synthetic customer adopting a banking product within 90 days. The architecture separates data preparation, model development, scoring, governance, and reporting.

## Logical components

1. **Synthetic source generation:** `src/data_generation.py` generates customer profiles, accounts, dated transactions, monthly account balances, product ownership, and adoption events.
2. **Historical feature engineering:** `src/feature_engineering.py`, `src/multi_product_day12.py`, and `src/product_feature_engineering_day13.py` construct as-of-date features and 90-day future labels. A customer is excluded if they already owned the target product on the prediction date.
3. **Modeling:** `src/train_model.py`, `src/compare_models.py`, and `src/compare_enhanced_models.py` train and compare classifiers on historical snapshots.
4. **Calibration:** `src/model_explainability.py` and the multi-product scripts fit sigmoid calibrators on a separate December 2025 snapshot, without refitting the underlying model on that period.
5. **Selection and evaluation:** March 2026 validation results guide model selection; the June 2026 snapshot is reserved for holdout evaluation. Mobile Banking final holdout testing is implemented in `src/final_model_selection.py`.
6. **Explainability:** Permutation importance provides global model-level explanations. `src/customer_explainability.py` provides underlying Logistic Regression log-odds contributions for selected Mobile Banking customers, distinct from the calibrated probability.
7. **Recommendations:** `src/recommendation_engine.py` loads selected product models, scores historically eligible customers, and ranks products.
8. **Governance:** `src/recommendation_governance.py` separates Candidate and Experimental outputs and explicitly records unverified eligibility, consent, and approval.
9. **Reporting and monitoring:** CSV exports feed Power BI; `src/model_monitoring.py` checks recommendation integrity and reports historical metrics.
10. **Testing:** `tests/` contains 18 automated pytest checks covering data quality, snapshot structure, predictions, recommendations, and governance.

## Historical windows

- Feature lookback: preceding 90 days through the prediction date.
- Label horizon: following 90 days, excluding customers who already own the target product.
- Training snapshots: 2025-03-31, 2025-06-30, 2025-09-30.
- Calibration: 2025-12-31.
- Validation: 2026-03-31.
- Reserved test: 2026-06-30.

**Leakage safeguards:** Historical transactions and balances are filtered by prediction date, as are product ownership features. The 90-day label window must be fully observable. Preprocessing is fitted only on training data. Existing tests check snapshot structure but do not yet independently reconstruct every historical feature to prove the absence of leakage.

## Model outputs and business interpretation

- **AdoptionProbability:** Calibrated model estimate of 90-day adoption for an eligible synthetic customer.
- **RecommendationRank:** Descending probability within the set of products for which the customer was historically a non-owner.
- **ModelStatus:** Project-level Candidate or Experimental label based on validation evidence, not formal approval.
- **EligibilityStatus:** Not Evaluated.
- **MarketingConsentStatus:** Unknown.
- **CampaignApprovalStatus:** Not Approved.

Separate product models have different prevalence and eligible populations. Raw cross-product probability ranking is an analytical prototype, not an optimized bank campaign decision. Production use would require eligibility rules, consent, value/cost optimization, additional validation, and governance review.

## SQL Server status

An initial SQL Server staging ETL was developed using SQLAlchemy and pyodbc. The updated monthly balance-history table and ETL integration were deferred. The final multi-product pipeline currently reads synthetic CSV files. SQL Server should not be represented as the live model feature store.

## Known risk and monitoring gaps

- Some product models have weak ranking performance; Credit Card and Savings Products require more representative features and data.
- An extreme Fixed Deposit balance was associated with a 68.64% prediction. Sensitivity analysis reduced it to 4.12% when the balance was replaced with the validation 99th percentile. The proposed log-balance model experiment is pending.
- Initial monitoring checks missing IDs, duplicate customer-product rows, invalid probabilities, missing model status, and validation metrics. It does not yet calculate drift across comparable prediction periods or monitor real campaign outcomes.
- Model artifacts must be loaded only from trusted sources; real customer data and secrets must never be committed to a public repository.

## Suggested production-oriented evolution

1. Ingest authorized banking data into a controlled warehouse with historical snapshots, lineage, and access controls.
2. Add verified product ownership, suitability, consent, and eligibility policies.
3. Expand time-based backtesting and calibration across multiple periods and products.
4. Implement drift detection, alerting, model registry, retraining controls, and human review.
5. Evaluate marketing impact through controlled experiments rather than assuming propensity ranking causes adoption.
