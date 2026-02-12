import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.stattools import acf
from scipy.signal import welch, lombscargle

def analyze_series(filename='sol_processed.csv'):
    df = pd.read_csv(filename, index_col='timestamp', parse_dates=True)
    full = df['full'].values
    gappy = df['gappy'].values
    times = np.arange(len(full))
    
    # --- ACF Estimation ---
    # For gappy series, we calculate covariance manually for available pairs
    def gappy_acf(x, nlags=100):
        # Subtract mean (ignoring NaNs)
        x_centered = x - np.nanmean(x)
        acf_vals = []
        for lag in range(nlags + 1):
            if lag == 0:
                acf_vals.append(1.0)
                continue
            # x[t] and x[t+lag]
            x_t = x_centered[:-lag]
            x_lag = x_centered[lag:]
            mask = ~np.isnan(x_t) & ~np.isnan(x_lag)
            if np.sum(mask) == 0:
                acf_vals.append(0.0)
            else:
                cov = np.sum(x_t[mask] * x_lag[mask]) / np.sum(mask)
                var = np.nanvar(x)
                acf_vals.append(cov / var)
        return np.array(acf_vals)

    nlags = 200
    acf_full = acf(full, nlags=nlags, fft=True)
    acf_gappy = gappy_acf(gappy, nlags=nlags)

    # --- PSD Estimation ---
    # Full series: Welch
    f_full, psd_full = welch(full - np.mean(full), fs=1.0, nperseg=512)
    
    # Gappy series: Lomb-Scargle
    # Filter out NaNs for LS
    mask_valid = ~np.isnan(gappy)
    t_valid = times[mask_valid]
    y_valid = gappy[mask_valid] - np.nanmean(gappy)
    
    # Define frequencies (same as Welch for easy comparison)
    freqs = f_full[1:] * 2 * np.pi # angular frequencies for lombscargle
    psd_gappy_ls = lombscargle(t_valid, y_valid, freqs, precenter=True)
    # Normalize psd_gappy_ls to be comparable to Welch
    # Lomb-Scargle output is sometimes scaled differently. 
    # Welch is power/Hz. LS is usually power. 
    # We will normalize by the total variance/sum to compare shapes.
    psd_full_norm = psd_full[1:] / np.sum(psd_full[1:])
    psd_gappy_norm = psd_gappy_ls / np.sum(psd_gappy_ls)

    # --- Plotting ---
    fig, axes = plt.subplots(2, 1, figsize=(15, 12))
    
    # ACF Plot
    axes[0].plot(range(nlags+1), acf_full, label='Full ACF', alpha=0.7)
    axes[0].plot(range(nlags+1), acf_gappy, label='Gappy ACF (Manual)', linestyle='--')
    axes[0].set_title('Autocovariance Function (ACF) Comparison')
    axes[0].legend()
    axes[0].set_xlabel('Lag')
    
    # PSD Plot
    axes[1].semilogy(f_full[1:], psd_full_norm, label='Full PSD (Welch)', alpha=0.7)
    axes[1].semilogy(f_full[1:], psd_gappy_norm, label='Gappy PSD (Lomb-Scargle)', linestyle='--')
    axes[1].set_title('Power Spectral Density (PSD) Comparison (Normalized)')
    axes[1].legend()
    axes[1].set_xlabel('Frequency')
    
    plt.tight_layout()
    plt.savefig('analysis_plot.png')
    print("Analysis plots saved to analysis_plot.png")
    
    # Save statistics for the report
    with open('stats.txt', 'w') as f:
        f.write(f"Series length: {len(full)}\n")
        f.write(f"Gaps total: {np.isnan(gappy).sum()}\n")
        f.write(f"Percentage missing: {np.isnan(gappy).sum() / len(full) * 100:.2f}%\n")
        mse_acf = np.mean((acf_full - acf_gappy)**2)
        f.write(f"ACF MSE: {mse_acf:.6f}\n")

if __name__ == "__main__":
    analyze_series()
