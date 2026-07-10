# --------------------------------
#   Importing
# --------------------------------

import numpy as np
import xarray as xr
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import periodogram
from scipy.ndimage import gaussian_filter1d
from ssqueezepy import ssq_cwt
from scipy.stats import chi2
from statsmodels.tsa.ar_model import AutoReg

# --------------------------------
#   Significance test
# --------------------------------

def wavelet_significance_focused(ds_vessel, fs, sig_level=0.99): 
    # Signal
    dt = ds_vessel.coords['time'].diff('time').mean().values
    x = ds_vessel.values
    x = (x - np.mean(x)) / np.std(x) 

    # CWT
    Tx, Wx, freqs, scales = ssq_cwt(x, fs=fs, wavelet='morlet')
    power = np.abs(Wx)**2

    # Red Noise (AR1)
    res_ar = AutoReg(x, lags=1).fit()
    alpha = res_ar.params[1]
    
    # Theoric Spectrum
    pk = (1 - alpha**2) / (1 + alpha**2 - 2 * alpha * np.cos(2 * np.pi * freqs * dt)) 

    # Scale
    adj_factor = np.median(power) / np.median(pk) # Bring theoretical values to experimental distribution
    
    dist_val = chi2.ppf(sig_level, df=2) # Statistical Threshold
    signif = pk[:, None] * (dist_val / 2.0) * adj_factor # Adjusted

    # Frequency restriction to TGF band
    mask_freq = (freqs >= 0.01) & (freqs <= 0.05)
    
    ds_results = xr.Dataset({
        "power": (["freq", "time"], power[mask_freq, :]),
        "significant": (["freq", "time"], (power > signif)[mask_freq, :]), #Binary
        "scale": (["freq"], scales[mask_freq]),
    }, coords={
        "freq": freqs[mask_freq],
        "time": ds_vessel.time.values
    })

    return ds_results, res_ar, x

# =========================================================
# COI
# =========================================================

def compute_coi(scales, dt):

    coi = np.sqrt(2) * scales * dt

    return coi

# =========================================================
#   Extracting Dominant Frequency
# =========================================================

def dominant_frequency_significant(res):

    power = res.power.values
    sig = res.significant.values
    freqs = res.freq.values

    # mask nonsignificant regions
    sig_power = np.where(sig, power, np.nan)

    # mean power across time
    mean_sig_power = np.full(
    len(freqs),
    np.nan)

    for i in range(len(freqs)):

        row = sig_power[i]

        if np.any(~np.isnan(row)):

            mean_sig_power[i] = np.nanmean(row)
    
    # ------------------------------------------
    # HANDLE NO SIGNIFICANT REGIONS
    # ------------------------------------------

    if np.all(np.isnan(mean_sig_power)):
        return np.nan

    # Dominant frequency
    idx = np.nanargmax(mean_sig_power)

    return freqs[idx]

def estimate_snr(
    signal,
    fs,
    f_dom,
    signal_width=0.005,
    noise_band=(0.05, 0.18)
):

    # -----------------------------------------
    # PSD
    # -----------------------------------------

    freqs, psd = periodogram(
        signal,
        fs=fs,
        scaling='density'
    )

    # -----------------------------------------
    # SIGNAL BAND
    # -----------------------------------------

    signal_mask = (
        (freqs >= (f_dom - signal_width))
        &
        (freqs <= (f_dom + signal_width))
    )

    # -----------------------------------------
    # NOISE BAND
    # -----------------------------------------

    noise_mask = (
        (freqs >= noise_band[0])
        &
        (freqs <= noise_band[1])
    )

    # -----------------------------------------
    # POWER
    # -----------------------------------------

    signal_power = np.trapezoid(
        psd[signal_mask],
        freqs[signal_mask]
    )

    noise_power = np.trapezoid(
        psd[noise_mask],
        freqs[noise_mask]
    )

    # -----------------------------------------
    # SAFETY
    # -----------------------------------------

    if noise_power <= 0:
        return np.nan

    # -----------------------------------------
    # SNR
    # -----------------------------------------

    snr_db = 10 * np.log10(
        signal_power / noise_power
    )

    return snr_db
