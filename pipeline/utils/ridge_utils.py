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
from utils.wavelet_utils import compute_coi
import os
from scipy.signal import (
    find_peaks,
    peak_prominences
)

# =========================================================
# ACTIVE VESSEL DETECTION
# =========================================================

def detect_wavelet_peak_activity(
    res,
    window_s=500,
    min_peak_ratio=3.0
):
    """
    Detect oscillatory activity using the global wavelet spectrum.

    Procedure
    ---------
    1. Split recording into windows of length window_s.
    2. Compute the global spectrum for each window.
    3. Compute:

           peak_ratio = max(global_spectrum)
                        / median(global_spectrum)

    4. If ANY window has peak_ratio >= min_peak_ratio:
           active = True

    Returns
    -------
    active : bool

    peak_ratios : ndarray
        Peak ratios for all windows.
    """

    power = res.power.values
    time = res.time.values

    peak_ratios = []
    peak_powers = []

    t0 = time.min()

    while t0 < time.max():

        mask = (
            (time >= t0)
            &
            (time < t0 + window_s)
        )

        if np.sum(mask) < 10:

            t0 += window_s
            continue

        # -------------------------------------
        # Global spectrum for this window
        # -------------------------------------

        global_spec = np.nanmean(
            power[:, mask],
            axis=1
        )

        peak_power = np.nanmax(
            global_spec
        )

        median_power = np.nanmedian(
            global_spec
        )

        peak_powers.append(
            peak_power
        )

        if median_power <= 0:

            peak_ratio = 0

        else:

            peak_ratio = (
                peak_power
                /
                median_power
            )

        peak_ratios.append(
            peak_ratio
        )

        t0 += window_s

    peak_ratios = np.asarray(
    peak_ratios
)

    peak_powers = np.asarray(
        peak_powers
    )

    active = np.any(

        (peak_ratios >= min_peak_ratio)

        &

        (peak_powers >= 0.025)

    )

    return (
        active,
        peak_ratios,
        peak_powers
    )

# --------------------------------
#   Extracting ridge
# --------------------------------

def extract_constrained_ridge(res, f_dom, tolerance=0.002):
    
    power = res.power.values
    sig = res.significant.values
    freqs = res.freq.values
    
    n_f, n_t = power.shape
    ridge = np.full(n_t, np.nan)
    
    # band mask around dom_freq
    band_mask = (freqs >= (f_dom - tolerance)) & (freqs <= (f_dom + tolerance))
    
    for t in range(n_t):
        
        # significant and in band
        valid = sig[:, t] & band_mask
        
        if np.any(valid):
            idx = np.argmax(power[:, t] * valid)

            # Save ridge
            ridge[t] = freqs[idx]
            
                
    return ridge

def postprocess_ridge(
    ridge,
    fs,
    f_dom,
    
    # maximum allowed frequency jump
    max_jump_hz=0.005,
    
    # minimum duration in number of periods
    min_periods=1
):
    """
    Post-process ridge:
    
    1. Remove absurd frequency jumps
    2. Remove segments shorter than N periods
    
    Parameters
    ----------
    ridge : array
        Ridge frequencies over time
        
    fs : float
        Sampling frequency
        
    f_dom : float
        Dominant TGF frequency
        
    max_jump_hz : float
        Maximum allowed frequency jump
        between consecutive samples
        
    min_periods : float
        Minimum segment duration expressed
        in number of oscillatory periods
    
    Returns
    -------
    ridge_filtered : array
    """
    
    ridge_filtered = ridge.copy()
    
    # ==================================================
    # 1. REMOVE ABSURD FREQUENCY JUMPS
    # ==================================================
    
    for i in range(1, len(ridge_filtered)):
        
        if (
            not np.isnan(ridge_filtered[i])
            and
            not np.isnan(ridge_filtered[i-1])
        ):
            
            jump = abs(
                ridge_filtered[i]
                - ridge_filtered[i-1]
            )
            
            if jump > max_jump_hz:
                ridge_filtered[i] = np.nan
    
    # ==================================================
    # 2. REMOVE SHORT SEGMENTS
    # ==================================================
    
    # period corresponding to dominant frequency
    period_s = 1 / f_dom
    
    # minimum duration in seconds
    min_duration_s = max(
        60,
        min_periods * period_s
    )
    
    # convert to samples
    min_samples = int(np.ceil(min_duration_s * fs))
    
    valid = ~np.isnan(ridge_filtered)
    
    in_segment = False
    
    start = None
    
    for i in range(len(valid)):
        
        # segment start
        if valid[i] and not in_segment:
            
            start = i
            in_segment = True
        
        # segment end
        elif not valid[i] and in_segment:
            
            end = i - 1
            
            seg_len = end - start + 1
            
            # remove short segment
            if seg_len < min_samples:
                ridge_filtered[start:end+1] = np.nan
            
            in_segment = False
    
    # handle last segment
    if in_segment:
        
        end = len(valid) - 1
        
        seg_len = end - start + 1
        
        if seg_len < min_samples:
            ridge_filtered[start:end+1] = np.nan
    
    return ridge_filtered

# =========================================================
# REMOVE COI RIDGES
# =========================================================

def remove_coi_ridge(
    ridge,
    time,
    freqs,
    scales
):

    dt = np.median(np.diff(time))

    coi = compute_coi(scales, dt)

    ridge_clean = ridge.copy()

    for i, f in enumerate(ridge_clean):

        if not np.isnan(f):

            f_idx = np.argmin(np.abs(freqs - f))

            coi_t = coi[f_idx]

            t_now = time[i]

            if (
                t_now < coi_t
                or
                t_now > (time.max() - coi_t)
            ):

                ridge_clean[i] = np.nan

    return ridge_clean

def empty_ridge_like(time):

    return np.full(len(time), np.nan)

def compute_ridge_amplitude(power, freqs, ridge):

    ridge_amp = np.full_like(ridge, np.nan)

    for i, f in enumerate(ridge):

        if np.isnan(f):
            continue

        f_idx = np.argmin(
            np.abs(freqs - f)
        )

        ridge_amp[i] = power[f_idx, i]

    return ridge_amp

# =========================================================
# RIDGE TRACE
# =========================================================

import numpy as np
import pandas as pd


def assign_segment_ids(ridge_freq):

    """
    Assign segment IDs to ridge trace.

    Returns
    -------
    segment_ids : array
        Same length as ridge.
        NaN where no ridge.
    """

    segment_ids = np.full(
        len(ridge_freq),
        np.nan
    )

    valid = ~np.isnan(ridge_freq)

    in_segment = False
    segment_id = -1

    for i in range(len(valid)):

        # segment start
        if valid[i] and not in_segment:

            segment_id += 1
            in_segment = True

        # assign id
        if valid[i]:

            segment_ids[i] = segment_id

        # segment end
        elif not valid[i] and in_segment:

            in_segment = False

    return segment_ids


# =========================================================
# SUMMARY DATASET
# =========================================================

import numpy as np
import xarray as xr


def build_summary_dataset(
    time,
    ridge_freq,
    ridge_power,

    vessel_id,
    animal_id,
    condition,
    age_group,

    snr_db,
    analyzable_duration_s
):

    dt = np.median(np.diff(time))

    # =====================================================
    # ACTIVE
    # =====================================================

    valid = ~np.isnan(ridge_freq)

    active = int(np.any(valid))

    # =====================================================
    # RIDGE DURATION
    # =====================================================

    ridge_duration_s = (
        np.sum(valid) * dt
    )

    if analyzable_duration_s > 0:

        ridge_fraction = (
            ridge_duration_s
            / analyzable_duration_s
        )

    else:

        ridge_fraction = 0.0

    # =====================================================
    # SEGMENTS
    # =====================================================

    segments = []
    
    in_segment = False

    for i in range(len(valid)):

        # segment start
        if valid[i] and not in_segment:

            start = i
            in_segment = True

        # segment end
        elif not valid[i] and in_segment:

            end = i - 1

            segments.append(
                (start, end)
            )

            in_segment = False

    # handle last segment
    if in_segment:

        segments.append(
            (start, len(valid) - 1)
        )

    # =====================================================
    # SEGMENT METRICS
    # =====================================================

    seg_start = []
    seg_end = []

    seg_duration = []

    seg_mean_freq = []
    seg_freq_std = []

    seg_mean_power = []
    seg_max_power = []

    for s, e in segments:

        seg_freq = ridge_freq[s:e+1]

        seg_pow = ridge_power[s:e+1]

        seg_start.append(time[s])

        seg_end.append(time[e])

        seg_duration.append(
            (e - s + 1) * dt
        )

        seg_mean_freq.append(
            np.nanmean(seg_freq)
        )

        seg_freq_std.append(
            np.nanstd(seg_freq)
        )

        seg_mean_power.append(
            np.nanmean(seg_pow)
        )

        seg_max_power.append(
            np.nanmax(seg_pow)
        )

    # =====================================================
    # SUMMARY OF SEGMENT DURATIONS
    # =====================================================

    if len(seg_duration) > 0:

        mean_segment_duration_s = np.mean(
            seg_duration
        )

        max_segment_duration_s = np.max(
            seg_duration
        )

    else:

        mean_segment_duration_s = np.nan

        max_segment_duration_s = np.nan

    # =====================================================
    # DATASET
    # =====================================================

    ds = xr.Dataset(

        coords={

            "segment":
                np.arange(len(segments))
        },

        data_vars={

            # ---------------------------------------------
            # VESSEL-LEVEL
            # ---------------------------------------------

            "active":
                active,

            "n_segments":
                len(segments),

            "ridge_duration_s":
                ridge_duration_s,

            "ridge_fraction":
                ridge_fraction,

            "snr_db":
                snr_db,

            "mean_freq_hz":
                np.nanmean(ridge_freq),

            "freq_std_hz":
                np.nanstd(ridge_freq),

            "mean_power":
                np.nanmean(ridge_power),

            "mean_segment_duration_s":
                mean_segment_duration_s,

            "max_segment_duration_s":
                max_segment_duration_s,

            # ---------------------------------------------
            # SEGMENT-LEVEL
            # ---------------------------------------------

            "segment_start_s": (
                ["segment"],
                seg_start
            ),

            "segment_end_s": (
                ["segment"],
                seg_end
            ),

            "segment_duration_s": (
                ["segment"],
                seg_duration
            ),

            "segment_mean_freq_hz": (
                ["segment"],
                seg_mean_freq
            ),

            "segment_freq_std_hz": (
                ["segment"],
                seg_freq_std
            ),

            "segment_mean_power": (
                ["segment"],
                seg_mean_power
            ),

            "segment_max_power": (
                ["segment"],
                seg_max_power
            )
        },

        attrs={

            "vessel_id":
                vessel_id,

            "animal_id":
                animal_id,

            "condition":
                condition,
            
            "age_group":
                age_group
        }
    )

    return ds