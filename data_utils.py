import pandas as pd
import numpy as np
import os
import warnings
from sklearn.preprocessing import MinMaxScaler
warnings.filterwarnings("ignore")

COINS = ['BTC', 'ETH', 'ADA', 'DOT', 'XRP', 'LTC', 'LINK', 'DOGE', 'BNB', 'AAVE', 
         'XMR', 'TRON', 'WBTC', 'XLM', 'UNI', 'IOTA', 'EOS', 'SOLANA', 'NEM', 
         'USDCOIN', 'TETHER', 'CRYPTODOM']

# Map coin tickers to Yahoo Finance symbols
YF_TICKERS = {
    'BTC': 'BTC-USD', 'ETH': 'ETH-USD', 'ADA': 'ADA-USD', 'DOT': 'DOT-USD',
    'XRP': 'XRP-USD', 'LTC': 'LTC-USD', 'LINK': 'LINK-USD', 'DOGE': 'DOGE-USD',
    'BNB': 'BNB-USD', 'AAVE': 'AAVE-USD', 'XMR': 'XMR-USD', 'TRON': 'TRX-USD',
    'WBTC': 'WBTC-USD', 'XLM': 'XLM-USD', 'UNI': 'UNI-USD', 'IOTA': 'IOTA-USD',
    'EOS': 'EOS-USD', 'SOLANA': 'SOL-USD', 'NEM': 'XEM-USD',
    'USDCOIN': 'USDC-USD', 'TETHER': 'USDT-USD', 'CRYPTODOM': 'CRPT-USD'
}

CACHE_PATH = 'crypto_prices_cache.csv'

def generate_synthetic_data(start_date='2020-10-05', end_date='2024-02-27'):
    print("WARNING: Using synthetic data generation as a fallback.")
    dates = pd.date_range(start=start_date, end=end_date, freq='D')
    n_days = len(dates)
    data = {'Date': dates}
    
    np.random.seed(42)
    for coin in COINS:
        initial_price = np.random.uniform(10, 1000) if coin not in ['DOGE', 'TRON', 'USDCOIN', 'TETHER'] else 1.0
        drift = np.random.normal(0.0001, 0.001)
        volatility = np.random.uniform(0.02, 0.05)
        
        returns = np.random.normal(drift, volatility, n_days)
        prices = initial_price * np.exp(np.cumsum(returns))
        data[coin] = prices
        
    df = pd.DataFrame(data)
    df_long = df.melt(id_vars=['Date'], value_vars=COINS, var_name='Ticker', value_name='Close')
    return df_long

def fetch_from_yfinance():
    """Download crypto OHLCV data from Yahoo Finance (free, no auth needed)."""
    import yfinance as yf
    
    all_data = []
    ticker_map = {v: k for k, v in YF_TICKERS.items()}
    yf_symbols = list(YF_TICKERS.values())
    
    print(f"Downloading {len(yf_symbols)} cryptos from Yahoo Finance...")
    data = yf.download(yf_symbols, start='2020-10-05', end='2024-02-28',
                       group_by='ticker', auto_adjust=True, progress=False)
    
    for yf_ticker in yf_symbols:
        coin = ticker_map[yf_ticker]
        try:
            closes = data[yf_ticker]['Close'].dropna()
            for date, price in closes.items():
                all_data.append({'Date': date, 'Ticker': coin, 'Close': price})
        except (KeyError, TypeError):
            print(f"  Warning: {coin} ({yf_ticker}) not available, skipping")
            continue
    
    if not all_data:
        raise RuntimeError("No data fetched from Yahoo Finance")
    
    df = pd.DataFrame(all_data)
    df['Date'] = pd.to_datetime(df['Date'])
    df = df.sort_values(['Ticker', 'Date']).reset_index(drop=True)
    print(f"Fetched {len(df)} rows for {df['Ticker'].nunique()} coins from Yahoo Finance.")
    return df

def fetch_from_huggingface():
    """Download from HuggingFace Hub (requires accepted terms + login)."""
    from datasets import load_dataset
    dataset = load_dataset('paperswithbacktest/Cryptocurrencies-Daily-Price', split='train')
    df = dataset.to_pandas()
    df.columns = [c.strip() for c in df.columns]
    if 'Ticker' not in df.columns:
        date_col = 'Date' if 'Date' in df.columns else 'date'
        available_coins = [c for c in df.columns if c in COINS]
        df = df[[date_col] + available_coins]
        df = df.melt(id_vars=[date_col], value_vars=available_coins,
                     var_name='Ticker', value_name='Close')
        df.rename(columns={date_col: 'Date'}, inplace=True)
    df['Date'] = pd.to_datetime(df['Date'])
    df = df[(df['Date'] >= '2020-10-05') & (df['Date'] <= '2024-02-27')]
    df = df[df['Ticker'].isin(COINS)]
    return df

def load_and_preprocess_data():
    # 1. Try local cache first (fastest)
    if os.path.exists(CACHE_PATH):
        print(f"Loading from local cache: {CACHE_PATH}")
        df = pd.read_csv(CACHE_PATH)
        df['Date'] = pd.to_datetime(df['Date'])
        df = df[df['Ticker'].isin(COINS)]
        print(f"Loaded {len(df)} rows from cache.")
        return df

    # 2. Try Yahoo Finance (free, no login needed)
    try:
        df = fetch_from_yfinance()
        df.to_csv(CACHE_PATH, index=False)
        print(f"Downloaded & cached {len(df)} rows -> {CACHE_PATH}")
        return df
    except Exception as e:
        print(f"Yahoo Finance download failed: {e}")

    # 3. Try HuggingFace Hub
    try:
        print("Trying HuggingFace Hub...")
        df = fetch_from_huggingface()
        df.to_csv(CACHE_PATH, index=False)
        print(f"Downloaded & cached {len(df)} rows -> {CACHE_PATH}")
        return df
    except Exception as e:
        print(f"HuggingFace download failed: {e}")

    # 4. Fallback to synthetic data
    print("Falling back to synthetic data...\n")
    return generate_synthetic_data()

def create_sliding_windows(series, window_size=20):
    X, y = [], []
    for i in range(len(series) - window_size):
        X.append(series.iloc[i:(i + window_size)].values)
        y.append(series.iloc[i + window_size])
    return np.array(X), np.array(y)

def partition_data(df, window_size=20):
    """
    Splits the data per paper specifications:
    - First 102 rows -> train
    - Remaining -> test
    Applies sliding window of 20 to the splits.
    Then partitions into 5 clients.
    """
    # Create client distributions
    client_coins = {
        0: COINS, # Client 1: All 22 coins, full history
        1: COINS[:14], # Client 2: 14 coins, full history
        2: COINS[:10], # Client 3: 10 coins, last 60% only
        3: COINS[8:16], # Client 4: 8 coins, full history
        4: ['USDCOIN', 'TETHER', 'BTC', 'ETH', 'BNB', 'XRP'] # Client 5: 6 coins
    }
    
    # Store processed data:
    # client_data[client_id][ticker] = {'X_train': ..., 'y_train': ..., 'X_test': ..., 'y_test': ..., 'raw_train': ..., 'raw_test': ...}
    client_data = {i: {} for i in range(5)}
    
    for ticker in COINS:
        ticker_data = df[df['Ticker'] == ticker].sort_values('Date').copy()
        if len(ticker_data) < 103:
            print(f"  Warning: {ticker} only has {len(ticker_data)} rows, need >= 103. Skipping.")
            continue
            
        prices = ticker_data['Close'].reset_index(drop=True)
        
        for client_id, coins in client_coins.items():
            if ticker in coins:
                client_prices = prices.copy()
                
                if client_id == 2:
                    # Client 3: last 60% of history only
                    start_idx = int(len(client_prices) * 0.4)
                    client_prices = client_prices.iloc[start_idx:].reset_index(drop=True)
                
                # Normalize prices to [0,1] per coin/client (Fix 1)
                scaler = MinMaxScaler()
                client_prices_scaled = pd.Series(
                    scaler.fit_transform(client_prices.values.reshape(-1, 1)).flatten()
                )
                
                # Split train/test
                # The paper states: first 102 rows -> train, remaining -> test
                # We need at least 102 rows for train, and some for test
                if len(client_prices_scaled) > 102:
                    train_prices = client_prices_scaled.iloc[:102]
                    test_prices = client_prices_scaled.iloc[102:]
                else:
                    # If shortened history, use 80/20 split
                    split_idx = int(len(client_prices_scaled) * 0.8)
                    train_prices = client_prices_scaled.iloc[:split_idx]
                    test_prices = client_prices_scaled.iloc[split_idx:]
                
                # Sliding windows
                X_train, y_train = create_sliding_windows(train_prices, window_size)
                X_test, y_test = create_sliding_windows(test_prices, window_size)
                
                # Reshape for RNN: (samples, time_steps, 1)
                if len(X_train) > 0:
                    X_train = X_train.reshape(-1, window_size, 1)
                if len(X_test) > 0:
                    X_test = X_test.reshape(-1, window_size, 1)
                
                client_data[client_id][ticker] = {
                    'X_train': X_train,
                    'y_train': y_train,
                    'X_test': X_test,
                    'y_test': y_test,
                    'raw_train': train_prices,
                    'raw_test': test_prices,
                    'scaler': scaler
                }
                
    return client_data

if __name__ == "__main__":
    df = load_and_preprocess_data()
    print(f"Data shape: {df.shape}")
    client_data = partition_data(df)
    for c in client_data:
        print(f"Client {c} has {len(client_data[c])} coins.")
