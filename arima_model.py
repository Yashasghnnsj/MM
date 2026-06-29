import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
from sklearn.metrics import mean_squared_error

def auto_arima_fit(train_series, max_p=5, max_d=2, max_q=5):
    best_aic = float("inf")
    best_order = None
    best_model = None
    
    # Minimal grid search for speed (baseline only)
    p_vals = [0, 1, 2]
    d_vals = [0, 1]
    q_vals = [0, 1, 2]
    
    for p in p_vals:
        if p > max_p: continue
        for d in d_vals:
            if d > max_d: continue
            for q in q_vals:
                if q > max_q: continue
                try:
                    model = ARIMA(train_series, order=(p, d, q))
                    results = model.fit()
                    if results.aic < best_aic:
                        best_aic = results.aic
                        best_order = (p, d, q)
                        best_model = results
                except:
                    continue
                    
    if best_model is None:
        best_order = (1, 1, 1)
        try:
            best_model = ARIMA(train_series, order=best_order).fit()
        except:
            # Absolute fallback
            best_order = (0, 0, 0)
            best_model = ARIMA(train_series, order=best_order).fit()
            
    return best_model, best_order

def process_client_arima(client_data):
    
    for client_id, coins_data in client_data.items():
        print(f"Fitting ARIMA for Client {client_id}...")
        for ticker, data in coins_data.items():
            raw_train = data['raw_train']
            raw_test = data['raw_test']
            y_train = data['y_train']
            y_test = data['y_test']
            window_size = 20
            
            train_series = raw_train.values if isinstance(raw_train, pd.Series) else raw_train
            test_series = raw_test.values if isinstance(raw_test, pd.Series) else raw_test
            
            model, order = auto_arima_fit(train_series)
            
            fitted = model.fittedvalues
            train_preds = fitted[window_size : window_size + len(y_train)]
            
            if len(train_preds) != len(y_train):
                min_len = min(len(train_preds), len(y_train))
                train_preds = train_preds[:min_len]
                y_train_adj = y_train[:min_len]
                train_residuals = y_train_adj - train_preds
            else:
                train_residuals = y_train - train_preds
                
            try:
                test_model = ARIMA(test_series, order=order).fit()
                test_preds = test_model.fittedvalues[window_size : window_size + len(y_test)]
            except:
                test_preds = np.zeros_like(y_test)
                
            if len(test_preds) != len(y_test):
                min_len = min(len(test_preds), len(y_test))
                test_preds = test_preds[:min_len]
                y_test_adj = y_test[:min_len]
                test_residuals = y_test_adj - test_preds
            else:
                test_residuals = y_test - test_preds
                
            test_mse = mean_squared_error(y_test[:len(test_preds)], test_preds)
            
            data['train_residuals'] = train_residuals
            data['test_residuals'] = test_residuals
            data['arima_preds_train'] = train_preds
            data['arima_preds_test'] = test_preds
            data['arima_mse'] = test_mse
            data['arima_order'] = order
            
    return client_data
