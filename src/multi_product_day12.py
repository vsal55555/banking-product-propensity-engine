"""Day 12: historical features and calibrated product propensity models.
Run from project root: python src/multi_product_day12.py
Uses synthetic CSV data. Never trains on final test snapshot.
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
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / 'data' / 'raw'
OUT = ROOT / 'data' / 'processed' / 'day12'
MODELS = ROOT / 'models' / 'day12'
REPORTS = ROOT / 'reports' / 'day12'
for folder in (OUT, MODELS, REPORTS):
    folder.mkdir(parents=True, exist_ok=True)

PRODUCTS = ['Mobile Banking', 'Debit Card', 'Credit Card', 'Fixed Deposit', 'Savings Products', 'Remittance Services']
DATES = pd.to_datetime(['2025-03-31','2025-06-30','2025-09-30','2025-12-31','2026-03-31','2026-06-30'])
TRAIN_DATES = DATES[:3]
CAL_DATE, VAL_DATE, TEST_DATE = DATES[3:]
HORIZON = 90
NUMERIC = ['AccountTenureMonths','AverageBalance','TransactionCount90Days','TransactionAmount90Days',
           'AverageTransactionAmount90Days','RemittanceCount90Days','DebitCardActive',
           'FixedDepositActive','RemittanceServiceActive']
CATEGORICAL = ['CustomerSegment','AccountType']
FEATURES = NUMERIC + CATEGORICAL
TARGET = 'AdoptedWithin90Days'

def read_data():
    c = pd.read_csv(RAW/'customers.csv', parse_dates=['AccountOpenDate'])
    a = pd.read_csv(RAW/'accounts.csv')
    t = pd.read_csv(RAW/'transactions.csv', parse_dates=['TransactionDate'])
    p = pd.read_csv(RAW/'customer_products.csv', parse_dates=['ActivationDate'])
    h = pd.read_csv(RAW/'product_adoption_history.csv', parse_dates=['AdoptionDate'])
    b = pd.read_csv(RAW/'account_balance_history.csv', parse_dates=['BalanceDate'])
    for name, df, keys in [('customers',c,['CustomerID']),('accounts',a,['CustomerID']),
                            ('transactions',t,['TransactionID']),('products',p,['CustomerID','ProductName']),
                            ('adoptions',h,['CustomerID','ProductName']),('balances',b,['CustomerID','BalanceDate'])]:
        if df.duplicated(keys).any():
            raise ValueError(f'Duplicate keys in {name}')
    if (t['Amount'] <= 0).any() or (b['AverageBalance'] < 0).any():
        raise ValueError('Invalid transaction amount or balance')
    return c,a,t,p,h,b

def snapshot(date, product, data):
    c,a,t,p,h,b = data
    end = date + pd.Timedelta(days=HORIZON)
    if end > pd.Timestamp('2026-09-30'):
        raise ValueError('Incomplete label window')
    owned = set(h.loc[(h.ProductName == product) & (h.AdoptionDate <= date),'CustomerID'])
    eligible = c.loc[(c.AccountOpenDate <= date) & (~c.CustomerID.isin(owned))].copy()
    eligible['AccountTenureMonths'] = ((date.year-eligible.AccountOpenDate.dt.year)*12 +
        date.month-eligible.AccountOpenDate.dt.month -
        (date.day < eligible.AccountOpenDate.dt.day).astype(int))
    tx = t.loc[(t.TransactionDate >= date-pd.Timedelta(days=89)) & (t.TransactionDate <= date)].copy()
    tx['IsRemittance'] = tx.TransactionType.eq('Remittance').astype(int)
    agg = tx.groupby('CustomerID').agg(
        TransactionCount90Days=('TransactionID','count'),
        TransactionAmount90Days=('Amount','sum'),
        AverageTransactionAmount90Days=('Amount','mean'),
        RemittanceCount90Days=('IsRemittance','sum')).reset_index()
    bal = (b.loc[b.BalanceDate <= date].sort_values(['CustomerID','BalanceDate'])
             .drop_duplicates('CustomerID',keep='last')[['CustomerID','AverageBalance']])
    owned_p = p.loc[p.ActivationDate <= date]
    names = {'Debit Card':'DebitCardActive','Fixed Deposit':'FixedDepositActive',
             'Remittance Services':'RemittanceServiceActive'}
    if owned_p.empty:
        pivot = pd.DataFrame(columns=['CustomerID']+list(names.values()))
    else:
        pivot = pd.crosstab(owned_p.CustomerID,owned_p.ProductName).gt(0).astype(int)
        pivot = pivot.rename(columns=names).reindex(columns=list(names.values()),fill_value=0).reset_index()
    df = eligible.merge(a[['CustomerID','AccountType']],on='CustomerID',how='left',validate='one_to_one')
    df = df.merge(bal,on='CustomerID',how='left',validate='one_to_one')
    df = df.merge(agg,on='CustomerID',how='left',validate='one_to_one')
    df = df.merge(pivot,on='CustomerID',how='left',validate='one_to_one')
    df[['TransactionCount90Days','TransactionAmount90Days','AverageTransactionAmount90Days',
        'RemittanceCount90Days','DebitCardActive','FixedDepositActive','RemittanceServiceActive']] = df[[
        'TransactionCount90Days','TransactionAmount90Days','AverageTransactionAmount90Days',
        'RemittanceCount90Days','DebitCardActive','FixedDepositActive','RemittanceServiceActive']].fillna(0)
    if df[FEATURES].isna().any().any():
        raise ValueError(f'Missing historical features for {product} {date.date()}')
    adopters = set(h.loc[(h.ProductName == product) & (h.AdoptionDate > date) &
                         (h.AdoptionDate <= end),'CustomerID'])
    df[TARGET] = df.CustomerID.isin(adopters).astype(int)
    df['PredictionDate'] = date
    df['ProductName'] = product
    return df[['CustomerID','PredictionDate','ProductName']+FEATURES+[TARGET]]

def make_pipeline():
    prep = ColumnTransformer([
        ('num',Pipeline([('imputer',SimpleImputer(strategy='median')),('scale',StandardScaler())]),NUMERIC),
        ('cat',Pipeline([('imputer',SimpleImputer(strategy='most_frequent')),
                         ('encode',OneHotEncoder(handle_unknown='ignore'))]),CATEGORICAL)])
    return Pipeline([('preprocessor',prep),('classifier',LogisticRegression(
        max_iter=2000, class_weight='balanced', random_state=42))])

def calibrate(fitted, X, y):
    try:
        from sklearn.frozen import FrozenEstimator
        calibrated = CalibratedClassifierCV(FrozenEstimator(fitted),method='sigmoid')
    except ImportError:
        calibrated = CalibratedClassifierCV(estimator=fitted,method='sigmoid',cv='prefit')
    calibrated.fit(X,y)
    return calibrated

def metrics(y, prob, k=500):
    y = np.asarray(y)
    if len(np.unique(y)) < 2:
        return {'ROC_AUC':None,'AveragePrecision':None,'BrierScore':None,'PrecisionAt500':None,'LiftAt500':None}
    order = np.argsort(-prob,kind='stable')
    top = y[order[:min(k,len(y))]]
    p_at_k = float(top.mean())
    rate = float(y.mean())
    return {'ROC_AUC':float(roc_auc_score(y,prob)),
            'AveragePrecision':float(average_precision_score(y,prob)),
            'BrierScore':float(brier_score_loss(y,prob)),
            'PrecisionAt500':p_at_k,'LiftAt500':p_at_k/rate if rate else None}

def main():
    data = read_data()
    summary = []
    recommendations = []
    for product in PRODUCTS:
        print(f'\n=== {product} ===',flush=True)
        df = pd.concat([snapshot(date,product,data) for date in DATES],ignore_index=True)
        if df.duplicated(['CustomerID','PredictionDate']).any():
            raise ValueError('Duplicate customer-date')
        slug = product.lower().replace(' ','_')
        df.to_csv(OUT/f'{slug}_historical.csv',index=False)
        train = df[df.PredictionDate.isin(TRAIN_DATES)]
        cal = df[df.PredictionDate == CAL_DATE]
        val = df[df.PredictionDate == VAL_DATE]
        test = df[df.PredictionDate == TEST_DATE]
        print('Rows train/cal/val/test:',*[len(s) for s in (train,cal,val,test)])
        # Do not use test labels for fitting, calibration, selection or reporting today.
        if any(s.empty or s[TARGET].nunique() < 2 for s in (train,cal,val)):
            print('SKIPPED: insufficient positive/negative examples in a split')
            summary.append({'Product':product,'Status':'Skipped: insufficient class variation'})
            continue
        model = make_pipeline()
        model.fit(train[FEATURES],train[TARGET])
        model = calibrate(model,cal[FEATURES],cal[TARGET])
        prob = model.predict_proba(val[FEATURES])[:,list(model.classes_).index(1)]
        result = metrics(val[TARGET],prob)
        summary.append({'Product':product,'Status':'Trained',
                        'TrainRows':len(train),'CalibrationRows':len(cal),'ValidationRows':len(val),
                        'ValidationAdoptionRate':float(val[TARGET].mean()),**result})
        joblib.dump(model,MODELS/f'{slug}_calibrated.joblib')
        ranked = val[['CustomerID','PredictionDate']].copy()
        ranked['RecommendedProduct'] = product
        ranked['AdoptionProbability'] = prob
        ranked = ranked.sort_values(['AdoptionProbability','CustomerID'],ascending=[False,True])
        ranked['ProductRank'] = np.arange(1,len(ranked)+1)
        ranked.to_csv(REPORTS/f'{slug}_validation_predictions.csv',index=False)
        recommendations.append(ranked)
        print('Validation:',result)
    pd.DataFrame(summary).to_csv(REPORTS/'product_model_comparison.csv',index=False)
    if recommendations:
        combined = pd.concat(recommendations,ignore_index=True)
        combined = combined.sort_values(['CustomerID','AdoptionProbability','RecommendedProduct'],
                                        ascending=[True,False,True])
        combined['CustomerRecommendationRank'] = combined.groupby('CustomerID').cumcount()+1
        combined.to_csv(REPORTS/'multi_product_validation_recommendations.csv',index=False)
        print('\nSaved validation recommendations; final test untouched.')
    print('\nDay 12 complete. See reports/day12/product_model_comparison.csv')

if __name__ == '__main__':
    main()
