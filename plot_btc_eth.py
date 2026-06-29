import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
from data_utils import load_and_preprocess_data

def generate_btc_eth_plot():
    print("Loading data...")
    df = load_and_preprocess_data()
    df_wide = df.pivot(index='Date', columns='Ticker', values='Close')
    
    os.makedirs('outputs/eda', exist_ok=True)
    
    plt.figure(figsize=(14, 7))
    if 'BTC' in df_wide.columns:
        plt.plot(df_wide.index, df_wide['BTC'], label='BTC (Bitcoin)', color='#f7931a', linewidth=2)
    if 'ETH' in df_wide.columns:
        plt.plot(df_wide.index, df_wide['ETH'], label='ETH (Ethereum)', color='#627eea', linewidth=2)
    
    plt.yscale('log')
    plt.title('Historical Price of BTC and ETH (Log Scale)', fontsize=16)
    plt.xlabel('Date', fontsize=12)
    plt.ylabel('Closing Price (USD)', fontsize=12)
    plt.legend(fontsize=12)
    plt.grid(True, which="both", ls="--", alpha=0.5)
    
    output_path = 'outputs/eda/btc_eth_historical.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Plot saved to {output_path}")

if __name__ == "__main__":
    generate_btc_eth_plot()
