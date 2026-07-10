# --------------------------------
#   Importing
# --------------------------------
import os
import re
import numpy as np
import xarray as xr
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import periodogram
from scipy.ndimage import gaussian_filter1d
from ssqueezepy import ssq_cwt
from scipy.stats import chi2
from statsmodels.tsa.ar_model import AutoReg
from statsmodels.tsa.ar_model import AutoReg
from utils.ridge_utils import assign_segment_ids

def find_nc_files(folder):

    nc_files = []

    for root, _, files in os.walk(folder):

        for file in files:

            if file.endswith(".nc"):

                nc_files.append(
                    os.path.join(root, file)
                )

    return nc_files

def extract_metadata(path):

    filename = os.path.basename(path)

    parent_folder = os.path.basename(
        os.path.dirname(path)
    )

    # -----------------------------------------
    # CONDITION
    # -----------------------------------------

    folder_lower = parent_folder.lower()

    if "control" in folder_lower:
        condition = "control"

    elif "diabet" in folder_lower:
        condition = "diabet"

    else:
        condition = "unknown"

    # -----------------------------------------
    # VESSEL ID
    # -----------------------------------------

    match = re.search(r'vessel(\d+)', filename)

    vessel_number = (
        int(match.group(1))
        if match else -1
    )

    animal_id = parent_folder

    vessel_id = (
        f"{animal_id}_vessel{vessel_number}"
    )

    # -----------------------------------------
    # AGE GROUP
    # -----------------------------------------

    prefix = parent_folder[:2]

    if prefix == "08":
        age_group = "young"

    elif prefix == "10":
        age_group = "old"

    else:
        age_group = "unknown"

    return {
    "filename": filename,
    "animal_id": animal_id,
    "condition": condition,
    "age_group": age_group,
    "vessel_number": vessel_number,
    "vessel_id": vessel_id
}

def load_signal_and_time(ds):

    signal = ds['tlsc_xymean'].values

    t = ds['t'].values

    if np.issubdtype(t.dtype, np.timedelta64):

        t = t / np.timedelta64(1, 's')

    t = t.astype(float)

    t -= t[0]

    dt = np.median(np.diff(t))

    fs = 1.0 / dt

    return signal, t, fs

def save_dataset(ds_ridge, vessel_id, datasets_folder):

    path = os.path.join(
        datasets_folder,
        f"{vessel_id}_ridge.nc"
    )

    ds_ridge.to_netcdf(path)


def save_ridge_csv(
    time,
    ridge,
    ridge_amp,
    vessel_id,
    datasets_folder
):

    ridge_df = pd.DataFrame({

        "time_s": time,
        "ridge_freq_hz": ridge,
        "ridge_power": ridge_amp
    })

    path = os.path.join(
        datasets_folder,
        f"{vessel_id}_ridge_trace.csv"
    )

    ridge_df.to_csv(path, index=False)

# =========================================================
# SAVE SUMMARY DATASET
# =========================================================

def save_summary_dataset(
    ds,
    vessel_id,
    output_folder
):

    output_path = os.path.join(

        output_folder,

        f"{vessel_id}_summary.nc"
    )

    ds.to_netcdf(output_path)

# =========================================================
# SAVE RIDGE TRACE
# =========================================================

def save_ridge_trace(
    time,
    ridge_freq,
    ridge_power,
    vessel_id,
    snr_db,
    analyzable_duration_s,
    output_folder
):

    segment_ids = assign_segment_ids(
        ridge_freq
    )

    df = pd.DataFrame({

        "time_s":
            time,

        "ridge_freq_hz":
            ridge_freq,

        "ridge_power":
            ridge_power,
        
        "analyzable_duration_s":
            analyzable_duration_s,

        "segment_id":
            segment_ids,
        
        "snr_db":
            snr_db
    })

    output_path = os.path.join(

        output_folder,

        f"{vessel_id}_ridge_trace.csv"
    )

    df.to_csv(
        output_path,
        index=False
    )

def save_wavelet_dataset(

    time,
    signal,

    ridge,
    ridge_power,

    res,

    f_dom,

    vessel_id,

    output_folder
):

    import os
    import xarray as xr

    ds = xr.Dataset(

        data_vars={

            "signal":
                (
                    ["time"],
                    signal
                ),

            "ridge_freq_hz":
                (
                    ["time"],
                    ridge
                ),

            "ridge_power":
                (
                    ["time"],
                    ridge_power
                ),

            "wavelet_power":
                (
                    ["freq", "time"],
                    res.power.values
                ),
            "significant":
                (
                    ["freq", "time"],
                    res.significant.values
                ),
        },

        coords={

            "time":
                time,

            "freq":
                res.freq.values,
            "scale":
                (
                    ["freq"],
                    res.scale.values
                )
        },

        attrs={

            "vessel_id":
                vessel_id,

            "f_dom_hz":
                float(f_dom)
        }
    )

    outpath = os.path.join(

        output_folder,

        f"{vessel_id}_ridge.nc"
    )

    ds.to_netcdf(outpath)