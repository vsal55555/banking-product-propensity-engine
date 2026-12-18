"""Day 13: Create leakage-aware, product-specific historical features.
Place in src/product_feature_engineering_day13.py and run from project root.
Requires existing src/multi_product_day12.py and six raw CSV datasets.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from multi_product_day12 import read_data, snapshot, PRODUCTS, DATES, FEATURES, TARGET

ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / 'data' / 'processed' / 'day13'
OUTPUT.mkdir(parents=True, exist_ok=True)

PRODUCT_FEATURES = {
    'Mobile Banking': ['TransferCount90Days', 'BillPaymentCount90Days'],
    'Debit Card': ['WithdrawalCount90Days', 'WithdrawalAmount90Days'],
    'Credit Card': ['DepositCount90Days', 'DepositAmount90Days', 'BalanceStability90Days'],
    'Fixed Deposit': ['BalanceGrowth90Days', 'AverageBalance90Days', 'BalanceVolatility90Days'],
    'Savings Products': ['DepositCount90Days', 'DepositAmount90Days', 'BalanceGrowth90Days'],
    'Remittance Services': ['RemittanceAmount90Days', 'DaysSinceLastRemittance'],
}

def transaction_features(transactions, date):
    start = date - pd.Timedelta(days=89)
    tx = transactions.loc[transactions.TransactionDate.between(start, date)].copy()
    if tx.empty:
        return pd.DataFrame(columns=['CustomerID'])
    for kind, label in [('Transfer','Transfer'),('Bill Payment','BillPayment'),
                        ('Withdrawal','Withdrawal'),('Deposit','Deposit'),('Remittance','Remittance')]:
        mask = tx.TransactionType.eq(kind)
        tx[f'{label}Count90Days'] = mask.astype(int)
        tx[f'{label}Amount90Days'] = tx.Amount.where(mask, 0)
    tx['RemittanceDate'] = tx.TransactionDate.where(tx.TransactionType.eq('Remittance'))
    columns = [c for c in tx.columns if c.endswith('Count90Days') or c.endswith('Amount90Days')]
    agg = tx.groupby('CustomerID').agg({**{c:'sum' for c in columns}, 'RemittanceDate':'max'}).reset_index()
    agg['DaysSinceLastRemittance'] = (date - agg.RemittanceDate).dt.days
    return agg.drop(columns=['RemittanceDate'])

def balance_features(balances, date):
    # Monthly snapshots: use at most the last three calendar months available at prediction date.
    dates = pd.date_range(end=date, periods=3, freq='ME')
    b = balances.loc[balances.BalanceDate.isin(dates), ['CustomerID','BalanceDate','AverageBalance']].copy()
    if b.empty:
        return pd.DataFrame(columns=['CustomerID'])
    b = b.sort_values(['CustomerID','BalanceDate'])
    agg = b.groupby('CustomerID').agg(
        AverageBalance90Days=('AverageBalance','mean'),
        BalanceVolatility90Days=('AverageBalance','std'),
        FirstBalance=('AverageBalance','first'),
        LastBalance=('AverageBalance','last'),
        BalanceObservationCount=('AverageBalance','size')
    ).reset_index()
    # Growth only meaningful with at least two observed months.
    agg['BalanceGrowth90Days'] = np.where(
        (agg.BalanceObservationCount >= 2) & (agg.FirstBalance > 0),
        (agg.LastBalance - agg.FirstBalance) / agg.FirstBalance.clip(lower=1),
        np.nan
    )
    agg['BalanceStability90Days'] = 1 / (1 + agg['BalanceVolatility90Days'].fillna(0) / agg['AverageBalance90Days'].clip(lower=1))
    return agg.drop(columns=['FirstBalance','LastBalance','BalanceObservationCount'])

def build_enhanced_snapshot(date, product, data):
    base = snapshot(date, product, data)
    transactions = data[2]
    balances = data[5]
    tx = transaction_features(transactions, date)
    # Existing common features are already present in the Day 12 snapshot.
    tx = tx.drop(columns=[c for c in tx.columns if c in FEATURES and c != 'CustomerID'], errors='ignore')
    bal = balance_features(balances, date)
    enhanced = base.merge(tx, on='CustomerID', how='left', validate='one_to_one')
    enhanced = enhanced.merge(bal, on='CustomerID', how='left', validate='one_to_one')
    # No observed transaction of a given type means count/amount zero.
    for col in [c for c in enhanced.columns if c.endswith('Count90Days') or
                (c.endswith('Amount90Days') and c not in FEATURES)]:
        enhanced[col] = enhanced[col].fillna(0)
    # Missing remittance recency means no remittance in the 90-day window.
    enhanced['DaysSinceLastRemittance'] = enhanced['DaysSinceLastRemittance'].fillna(91)
    # Balance-derived missing values stay missing for training-time imputation.
    selected = ['CustomerID','PredictionDate','ProductName'] + FEATURES + PRODUCT_FEATURES[product] + [TARGET]
    result = enhanced[selected]
    if result.duplicated(['CustomerID','PredictionDate']).any():
        raise ValueError(f'Duplicate customer-date keys for {product}')
    if not result[TARGET].isin([0,1]).all():
        raise ValueError(f'Invalid target for {product}')
    return result

def main():
    data = read_data()
    for product in PRODUCTS:
        print(f'\nProcessing: {product}', flush=True)
        frames = [build_enhanced_snapshot(date, product, data) for date in DATES]
        result = pd.concat(frames, ignore_index=True)
        slug = product.lower().replace(' ', '_')
        path = OUTPUT / f'{slug}_historical_enhanced.csv'
        result.to_csv(path, index=False)
        print(f'Saved {len(result):,} rows, {len(result.columns)} columns: {path}')
        print(result.groupby('PredictionDate')[TARGET].agg(['size','sum']).to_string())
    print('\nDay 13 feature engineering completed. Existing Day 12 models unchanged.')

if __name__ == '__main__':
    main()
