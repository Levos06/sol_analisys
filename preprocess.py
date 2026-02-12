import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def preprocess_and_add_gaps(filename='sol_data.csv'):
    df = pd.read_csv(filename, index_col='timestamp', parse_dates=True)
    ts_full = df['close'].copy()
    
    # Normalize or just handle as is
    # We want a gappy version
    ts_gappy = ts_full.copy()
    
    # 1. Random Gaps: Remove 15% of points randomly
    np.random.seed(42)
    mask_random = np.random.choice([True, False], size=len(ts_gappy), p=[0.15, 0.85])
    ts_gappy[mask_random] = np.nan
    
    # 2. Block Gaps: Remove a contiguous block (e.g., 200 points in the middle)
    block_start = len(ts_gappy) // 3
    block_end = block_start + 150
    ts_gappy.iloc[block_start:block_end] = np.nan
    
    # Save both for comparison
    processed_df = pd.DataFrame({
        'full': ts_full,
        'gappy': ts_gappy
    })
    processed_df.to_csv('sol_processed.csv')
    print("Preprocessed data (full and gappy) saved to sol_processed.csv")
    
    # Quick plot to verify
    plt.figure(figsize=(15, 6))
    plt.plot(ts_full.index, ts_full.values, label='Full Series', alpha=0.5, color='gray')
    plt.plot(ts_gappy.index, ts_gappy.values, label='Gappy Series', color='blue')
    plt.title('Solana Price: Full vs Gappy Series')
    plt.legend()
    plt.savefig('ts_plot.png')
    print("Verification plot saved to ts_plot.png")

if __name__ == "__main__":
    preprocess_and_add_gaps()
