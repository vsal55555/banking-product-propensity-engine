# Banking Product Propensity Prediction & Recommendation Engine

An end-to-end **banking analytics and machine learning portfolio project** that estimates 90-day adoption propensity for six banking products and generates ranked, governance-labeled recommendations. Built with Python, Pandas, scikit-learn, historical synthetic banking data, and Power BI.

> **Portfolio demonstration only.** All customer data is synthetic. Model outputs are not validated for real bank customers and are not approved marketing, eligibility, or credit decisions.

## Business problem

Banks offer multiple products, but customers have different needs and adoption patterns. This project explores whether historical customer behavior can help prioritize relevant products while keeping prediction quality and governance visible to stakeholders.

**Products modeled:** Mobile Banking, Debit Card, Credit Card, Fixed Deposit, Savings Products, and Remittance Services.

## Key capabilities

- Generate behavior-driven synthetic customers, accounts, transactions, dated balances, and product adoption events.
- Build customer-level features from historical 90-day windows and predict adoption in the following 90 days.
- Train Logistic Regression, Random Forest, and Gradient Boosting classifiers; compare against a dummy baseline.
- Use chronological training, separate calibration and validation periods, and a reserved final holdout.
- Evaluate ROC-AUC, Average Precision, Brier score, Precision@500, and Lift@500.
- Calibrate probabilities with sigmoid calibration and inspect feature importance and customer-level Logistic Regression contributions.
- Generate ranked recommendations for eligible non-owners in the historical snapshot.
- Separate **Candidate** and **Experimental** product models, and mark eligibility, consent, and campaign approval as unverified.
- Export CSV reports for Power BI and run data-quality/model-monitoring checks.
- Run 18 automated tests with pytest.

## Technology stack

| Area | Technologies |
|---|---|
| Language and processing | Python 3.12, Pandas, NumPy |
| Modeling | scikit-learn, Joblib |
| Visualization | Matplotlib, Power BI, DAX |
| Database/ETL prototype | SQL Server, SQLAlchemy, pyodbc |
| Testing | pytest |
| Version control | Git, GitHub |

**Database scope:** An initial SQL Server staging ETL was developed, but the later historical-balance and multi-product modeling pipeline currently reads CSV files directly. SQL Server is not yet the authoritative source for the final ML workflow.

## Architecture

```text
Synthetic banking data generator
   |-- customers, accounts, transactions
   |-- monthly account balance history
   `-- dated product adoption history
                  |
                  v
Historical feature engineering (as-of prediction date)
                  |
                  v
Six product-specific training datasets
                  |
                  v
Training -> separate calibration -> validation
                  |
                  v
Model comparison and product-level selection
                  |
                  v
Unified customer-product propensity scoring
                  |
                  v
Governance labels and ranked recommendations
                  |
                  +--> CSV reports / Power BI
                  `--> quality and monitoring reports

Reserved chronological holdout -> final Mobile Banking evaluation
```

See [Architecture documentation](ARCHITECTURE.md) for details.

## Historical modeling design

| Prediction snapshot | Purpose |
|---|---|
| 2025-03-31, 2025-06-30, 2025-09-30 | Training |
| 2025-12-31 | Calibration |
| 2026-03-31 | Validation |
| 2026-06-30 | Reserved final holdout |

Features use transactions, balances, and existing products known on or before each snapshot. The label indicates whether an eligible non-owner adopted the target product in the following 90 days. Customer IDs and dates identify records but are excluded from predictive features.

## Results

### Mobile Banking: final chronological holdout

**Selected model:** Sigmoid-calibrated Logistic Regression, chosen using validation performance.

| Metric | Holdout result |
|---|---:|
| Test customer observations | 5,840 |
| Observed adopters | 456 |
| ROC-AUC | 0.6654 |
| Average Precision | 0.1423 |
| Brier score | 0.0701 |
| Precision@500 | 16.20% |
| Lift@500 | 2.07x |

Among the top 500 ranked customers, **81 adopted** within the historical outcome window. This is a ranking association, **not evidence that contacting those customers would cause adoption**. The default 0.50 classification threshold predicted no positive cases; the prototype therefore emphasizes ranking rather than binary campaign decisions.

### Multi-product validation

| Product | Selected validation configuration | ROC-AUC | Precision@500 | Lift@500 | Governance status |
|---|---|---:|---:|---:|---|
| Mobile Banking | Original Logistic Regression | 0.6700 | 17.60% | 2.19x | Candidate |
| Debit Card | Original Logistic Regression | 0.5687 | 11.00% | 1.42x | Experimental |
| Credit Card | Original Gradient Boosting | 0.5373 | 1.80% | 2.07x | Experimental |
| Fixed Deposit | Original Logistic Regression* | 0.5448 | 3.60% | 2.64x | Experimental |
| Savings Products | Enhanced Logistic Regression | 0.5228 | 7.60% | 1.26x | Experimental |
| Remittance Services | Original Logistic Regression | 0.6192 | 7.80% | 2.40x | Candidate |

*Fixed Deposit uses the original configuration for the unified prototype because it performed better at Precision@500; the enhanced configuration had slightly higher Average Precision. All product choices remain provisional and are based on synthetic validation data. The final holdout has not been evaluated for all six products.*

### Recommendation and governance output

- **10,000** unique synthetic customers
- **46,896** eligible customer-product predictions on the March 2026 validation snapshot
- **14,626** candidate-model predictions
- **32,270** experimental-model predictions
- Ranked recommendations, model status, and model-quality indicators exported to CSV
- Eligibility **Not Evaluated**, marketing consent **Unknown**, campaign approval **Not Approved**

Cross-product ranking is exploratory: separate product models have different eligible populations, base rates, and business values.

## Power BI dashboard

The Executive Overview includes customer and recommendation KPIs, product distributions, top-ranked products, and candidate/experimental status. Product propensity and model governance pages are designed as additional report views.

```markdown
## Executive overview
<img width="896" height="502" alt="Executive Overview" src="https://github.com/user-attachments/assets/d34f5d15-5c0b-4bd8-92f2-bbfb3c0ac8bf" />

## Model Performance & Governance
<img width="889" height="504" alt="Model Performance   Governance" src="https://github.com/user-attachments/assets/0062258c-9d35-4c4a-90a2-7c060df35c07" />

## Product Propensity Analytics
<img width="892" height="503" alt="Product Propensity Analytics" src="https://github.com/user-attachments/assets/b7d22768-3fe8-4cd7-b7c9-141491a1700a" />

```

## Repository structure

```text
BankingProductRecommendationEngine/
├── config/
├── data/
│   ├── raw/
│   └── processed/
│       ├── day12/
│       └── day13/
├── database/
├── models/
│   ├── day12/
│   └── day14/
├── notebooks/
├── powerbi/
├── reports/
│   ├── day10/
│   ├── day11/
│   ├── day14/
│   ├── day15/
│   ├── day16/
│   └── day18/
├── src/
│   ├── data_generation.py
│   ├── etl.py
│   ├── feature_engineering.py
│   ├── train_model.py
│   ├── compare_models.py
│   ├── model_explainability.py
│   ├── final_model_selection.py
│   ├── customer_explainability.py
│   ├── multi_product_day12.py
│   ├── product_feature_engineering_day13.py
│   ├── compare_enhanced_models.py
│   ├── recommendation_engine.py
│   ├── recommendation_governance.py
│   └── model_monitoring.py
├── tests/
├── ARCHITECTURE.md
├── requirements.txt
└── README.md
```

This represents the developed project layout; check your local repository before committing, as some optional folders may not exist.

## Run locally

**Prerequisites:** Python 3.12, project dependencies, and sufficient disk space for synthetic datasets. SQL Server is optional for the current CSV-based ML pipeline.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Generate synthetic data and features:

```powershell
python src/data_generation.py
python src/feature_engineering.py
python src/multi_product_day12.py
python src/product_feature_engineering_day13.py
```

Train, compare, and score:

```powershell
python src/train_model.py
python src/compare_models.py
python src/model_explainability.py
python src/final_model_selection.py
python src/compare_enhanced_models.py
python src/recommendation_engine.py
python src/recommendation_governance.py
python src/model_monitoring.py
```

Run tests:

```powershell
python -m pytest -v
```

**Last reported test result:** 18 passed in 28.79 seconds on Python 3.12.7 / pytest 9.2.0. This verifies the implemented checks, not full production readiness.

### Reproducibility notes

- The generator uses a fixed random seed, but results can still depend on package versions.
- Preserve the original validation/holdout protocol; do not tune models using the reserved holdout.
- Only load trusted Joblib model artifacts.
- The data generator and feature engineering scripts overwrite generated CSVs; back up previous experiments first.

## Limitations and next improvements

1. **Synthetic data:** Simulated adoption relationships are not empirical banking findings.
2. **Weak models:** Several products show near-random discrimination; Credit Card and Savings Products remain experimental.
3. **Fixed Deposit outlier:** Customer C02017 had a 68.64% model score, strongly driven by an extreme balance; a log-balance robustness experiment is pending.
4. **Eligibility and privacy:** No verified marketing consent, credit eligibility, suitability, or campaign approval checks are implemented.
5. **Monitoring:** Initial data-quality and historical metric reporting is implemented; automated drift detection and live outcome monitoring are not.
6. **Testing:** 18 tests passed, but independent historical leakage reconstruction and complete integration tests remain future work.
7. **SQL Server:** Full historical balance ETL integration and SQL-driven feature generation remain optional future work.
8. **Multi-product holdout:** Final chronological holdout evaluation is completed for Mobile Banking, not all six products.

## Responsible use

Do not upload real bank customer data, account numbers, internal system configuration, database credentials, `.env` files, or confidential Finacle information. Use synthetic data only in public examples. Do not interpret propensity as credit approval, product eligibility, customer consent, or causal campaign impact.

## Author

**Bishal Shrestha**  
Banking Technology Professional | Data Engineering & Analytics Enthusiast

---
If this project is useful, consider starring the repository.
