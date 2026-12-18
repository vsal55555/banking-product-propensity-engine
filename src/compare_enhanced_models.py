"""Day 14: Compare original and enhanced features on identical historical cohorts.
Place in src/compare_enhanced_models.py; run: python src/compare_enhanced_models.py
Does not access the final June 2026 test labels.
"""
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss

ROOT = Path(__file__).resolve().parent.parent
INPUT = ROOT / 'data' / 'processed' / 'day13'
REPORT = ROOT / 'reports' / 'day14'
MODELS = ROOT / 'models' / 'day14'
REPORT.mkdir(parents=True, exist_ok=True)
MODELS.mkdir(parents=True, exist_ok=True)
TARGET = 'AdoptedWithin90Days'
BASE_NUM = ['AccountTenureMonths', 'AverageBalance', 'TransactionCount90Days',
            'TransactionAmount90Days', 'AverageTransactionAmount90Days',
            'RemittanceCount90Days', 'DebitCardActive', 'FixedDepositActive',
            'RemittanceServiceActive']
CATS = ['CustomerSegment', 'AccountType']
EXTRA = {
    'Mobile Banking': ['TransferCount90Days', 'BillPaymentCount90Days'],
    'Debit Card': ['WithdrawalCount90Days', 'WithdrawalAmount90Days'],
    'Credit Card': ['DepositCount90Days', 'DepositAmount90Days', 'BalanceStability90Days'],
    'Fixed Deposit': ['BalanceGrowth90Days', 'AverageBalance90Days', 'BalanceVolatility90Days'],
    'Savings Products': ['DepositCount90Days', 'DepositAmount90Days', 'BalanceGrowth90Days'],
    'Remittance Services': ['RemittanceAmount90Days', 'DaysSinceLastRemittance'],
}
TRAIN_DATES = pd.to_datetime(['2025-03-31', '2025-06-30', '2025-09-30'])
CAL_DATE = pd.Timestamp('2025-12-31')
VAL_DATE = pd.Timestamp('2026-03-31')
TEST_DATE = pd.Timestamp('2026-06-30')


def build_model(kind, numeric):
    preprocessor = ColumnTransformer([
        ('numeric', Pipeline([('impute', SimpleImputer(strategy='median')),
                              ('scale', StandardScaler())]), numeric),
        ('categorical', Pipeline([('impute', SimpleImputer(strategy='most_frequent')),
                                  ('encode', OneHotEncoder(handle_unknown='ignore'))]), CATS)
    ])
    if kind == 'LogisticRegression':
        classifier = LogisticRegression(max_iter=2000, class_weight='balanced', random_state=42)
    else:
        classifier = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05,
                    max_leaf_nodes=15, l2_regularization=1.0, random_state=42)
    return Pipeline([('preprocessor', preprocessor), ('classifier', classifier)])


def calibrate(fitted, x, y):
    try:
        from sklearn.frozen import FrozenEstimator
        calibrated = CalibratedClassifierCV(FrozenEstimator(fitted), method='sigmoid')
    except ImportError:
        calibrated = CalibratedClassifierCV(estimator=fitted, method='sigmoid', cv='prefit')
    calibrated.fit(x, y)
    return calibrated


def evaluate(y, probability, k=500):
    y = np.asarray(y, dtype=int)
    if len(np.unique(y)) != 2:
        raise ValueError('Validation requires both outcome classes')
    if not np.isfinite(probability).all():
        raise ValueError('Non-finite probabilities')
    order = np.argsort(-probability, kind='stable')
    precision_k = float(y[order[:min(k, len(y))]].mean())
    prevalence = float(y.mean())
    return {
        'ValidationAdoptionRate': prevalence,
        'ROC_AUC': float(roc_auc_score(y, probability)),
        'AveragePrecision': float(average_precision_score(y, probability)),
        'BrierScore': float(brier_score_loss(y, probability)),
        'PrecisionAt500': precision_k,
        'LiftAt500': precision_k / prevalence if prevalence else np.nan
    }


def main():
    rows = []
    for product, extra in EXTRA.items():
        slug = product.lower().replace(' ', '_')
        path = INPUT / f'{slug}_historical_enhanced.csv'
        if not path.exists():
            raise FileNotFoundError(path)
        df = pd.read_csv(path, parse_dates=['PredictionDate'])
        required = ['CustomerID', 'PredictionDate', TARGET] + BASE_NUM + CATS + extra
        missing = sorted(set(required) - set(df.columns))
        if missing:
            raise ValueError(f'{product}: missing columns {missing}')
        if df.duplicated(['CustomerID', 'PredictionDate']).any():
            raise ValueError(f'{product}: duplicate customer-date rows')
        if df[TARGET].isna().any() or not df[TARGET].isin([0, 1]).all():
            raise ValueError(f'{product}: invalid target')
        train = df[df.PredictionDate.isin(TRAIN_DATES)]
        cal = df[df.PredictionDate.eq(CAL_DATE)]
        val = df[df.PredictionDate.eq(VAL_DATE)]
        holdout = df[df.PredictionDate.eq(TEST_DATE)]
        print(f'\n{product}: train={len(train)}, calibration={len(cal)}, '
              f'validation={len(val)}, reserved_test={len(holdout)}', flush=True)
        if any(part.empty or part[TARGET].nunique() != 2 for part in (train, cal, val)):
            rows.append({'Product': product, 'Status': 'Skipped: missing class in split'})
            continue
        if TRAIN_DATES.max() + pd.Timedelta(days=90) > CAL_DATE or CAL_DATE + pd.Timedelta(days=90) > VAL_DATE:
            raise ValueError('Label-window leakage across periods')
        for feature_set, numeric in [('Original', BASE_NUM), ('Enhanced', BASE_NUM + extra)]:
            columns = numeric + CATS
            for kind in ('LogisticRegression', 'GradientBoosting'):
                print(f'  Training {feature_set} {kind}...', flush=True)
                fitted = build_model(kind, numeric)
                fitted.fit(train[columns], train[TARGET])
                calibrated = calibrate(fitted, cal[columns], cal[TARGET])
                probs = calibrated.predict_proba(val[columns])[:, list(calibrated.classes_).index(1)]
                stats = evaluate(val[TARGET], probs)
                rows.append({'Product': product, 'Status': 'Trained', 'FeatureSet': feature_set,
                             'Model': kind, 'TrainRows': len(train), 'CalibrationRows': len(cal),
                             'ValidationRows': len(val), **stats})
                model_path = MODELS / f'{slug}_{feature_set.lower()}_{kind}.joblib'
                joblib.dump(calibrated, model_path)
                predictions = val[['CustomerID', 'PredictionDate', TARGET]].copy()
                predictions['Probability'] = probs
                predictions.to_csv(REPORT / f'{slug}_{feature_set.lower()}_{kind}_validation.csv', index=False)
    result = pd.DataFrame(rows)
    result.to_csv(REPORT / 'enhanced_model_comparison.csv', index=False)
    print('\nVALIDATION RESULTS')
    print(result.to_string(index=False, float_format=lambda x: f'{x:.4f}'))
    if not result.empty and 'Status' in result and (result.Status == 'Trained').any():
        trained = result[result.Status == 'Trained']
        best = (trained.sort_values(['Product', 'AveragePrecision', 'BrierScore'],
                 ascending=[True, False, True]).groupby('Product', sort=False).head(1))
        best.to_csv(REPORT / 'provisional_winners.csv', index=False)
        print('\nPROVISIONAL VALIDATION WINNERS')
        print(best[['Product', 'FeatureSet', 'Model', 'AveragePrecision', 'PrecisionAt500', 'LiftAt500']].to_string(index=False))
    print('\nFinal test snapshot not evaluated. Day 14 complete.')


if __name__ == '__main__':
    main()
