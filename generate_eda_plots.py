import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from data_utils import load_and_preprocess_data

def generate_eda_plots():
    print("Loading data for EDA plots...")
    df = load_and_preprocess_data()
    
    # We need wide format for some plots
    # Currently df is in long format: Date, Ticker, Close
    df_wide = df.pivot(index='Date', columns='Ticker', values='Close')
    
    # Calculate simple returns
    returns = df_wide.pct_change().dropna()
    
    os.makedirs('outputs/eda', exist_ok=True)
    
    # 1. Historical Price Data of Cryptocurrencies (Log Scale for readability)
    plt.figure(figsize=(14, 7))
    top_coins = ['BTC', 'ETH', 'ADA', 'XRP'] # Select a few representative ones
    for coin in top_coins:
        if coin in df_wide.columns:
            plt.plot(df_wide.index, df_wide[coin], label=coin)
    
    plt.yscale('log')
    plt.title('Historical Price Data of Cryptocurrencies (Log Scale)')
    plt.xlabel('Date')
    plt.ylabel('Closing Price (USD)')
    plt.legend()
    plt.grid(True, which="both", ls="--", alpha=0.5)
    plt.savefig('outputs/eda/historical_prices.png')
    plt.close()
    
    # 2. Simple Return Frequency Distributions
    plt.figure(figsize=(14, 7))
    for i, coin in enumerate(top_coins):
        if coin in returns.columns:
            plt.subplot(2, 2, i+1)
            sns.histplot(returns[coin], bins=50, kde=True)
            plt.title(f'{coin} Daily Simple Return Distribution')
            plt.xlabel('Daily Return')
            plt.ylabel('Frequency')
    plt.tight_layout()
    plt.savefig('outputs/eda/return_distributions.png')
    plt.close()
    
    # 3. Scatter Plots (Correlation between BTC and ETH)
    if 'BTC' in returns.columns and 'ETH' in returns.columns:
        plt.figure(figsize=(8, 8))
        sns.scatterplot(x=returns['BTC'], y=returns['ETH'], alpha=0.5)
        
        # Add regression line
        m, b = np.polyfit(returns['BTC'], returns['ETH'], 1)
        plt.plot(returns['BTC'], m*returns['BTC'] + b, color='red', linestyle='--')
        
        plt.title('Scatter Plot: BTC vs ETH Daily Returns')
        plt.xlabel('BTC Daily Return')
        plt.ylabel('ETH Daily Return')
        plt.grid(True, alpha=0.3)
        plt.savefig('outputs/eda/scatter_btc_eth.png')
        plt.close()
        
    print("EDA plots generated successfully in outputs/eda/")

if __name__ == "__main__":
    generate_eda_plots()
