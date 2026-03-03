import pandas as pd
import numpy as np
from statsmodels.tsa.arima.model import ARIMA
import warnings

warnings.filterwarnings('ignore')


def financial_forecast_arima(csv_file_path):
    df = pd.read_csv(csv_file_path)
    df['date'] = pd.to_datetime(df['date'])
    df = df.sort_values('date').set_index('date')

    metrics = ['revenue', 'net_income', 'free_cashflow']
    df['net_margin'] = (df['net_income'] / df['revenue']) * 100
    df['fcf_margin'] = (df['free_cashflow'] / df['revenue']) * 100

    for metric in metrics:
        df[f'{metric}_yoy'] = df[metric].pct_change(4) * 100

    forecast_results = {}
    quarters = ['2025-Q1', '2025-Q2', '2025-Q3', '2025-Q4']

    for metric in metrics:
        model = ARIMA(df[metric], order=(1, 1, 1))
        fitted = model.fit()
        forecast = fitted.forecast(steps=4)
        last_val = df[metric].iloc[-1]

        forecast_results[metric] = pd.DataFrame({
            'Quarter': quarters,
            f'{metric}_forecast': np.round(forecast, 0),
            'YoY_vs_last_%': [round(((f - last_val) / last_val * 100), 1) for f in forecast]
        })

    forecast_results['margins'] = pd.DataFrame({
        'Quarter': quarters,
        'Net_Margin_%': (forecast_results['net_income']['net_income_forecast'] /
                         forecast_results['revenue']['revenue_forecast'] * 100).round(1),
        'FCF_Margin_%': (forecast_results['free_cashflow']['free_cashflow_forecast'] /
                         forecast_results['revenue']['revenue_forecast'] * 100).round(1)
    })

    forecast_results['historical'] = df
    forecast_results['ticker'] = df['ticker'].iloc[0] if 'ticker' in df.columns else 'Company'

    return forecast_results
