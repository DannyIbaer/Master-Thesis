import os
import argparse
import numpy as np
import pandas as pd
import xarray as xr

from utils.io_utils import (
    find_nc_files,
    extract_metadata,
    load_signal_and_time,
    save_ridge_trace,
    save_wavelet_dataset
)

from utils.wavelet_utils import (
    wavelet_significance_focused,
    dominant_frequency_significant,
    estimate_snr,
    compute_coi,
)

from utils.ridge_utils import (
    extract_constrained_ridge,
    postprocess_ridge,
    remove_coi_ridge,
    compute_ridge_amplitude,
    empty_ridge_like,
    detect_wavelet_peak_activity
)

# =========================================================
# SINGLE VESSEL
# =========================================================

def extract_ridge(path):

    # =====================================================
    # METADATA
    # =====================================================

    meta = extract_metadata(path)

    # =====================================================
    # LOAD
    # =====================================================

    ds = xr.open_dataset(
        path,
        decode_timedelta=True
    )

    signal, time, fs = load_signal_and_time(ds)

    da_signal = xr.DataArray(

        signal,

        coords={
            "time": time
        },

        dims=["time"]
    )

    # =====================================================
    # WAVELET
    # =====================================================

    result = wavelet_significance_focused(
        da_signal,
        fs
    )

    if result is None:

        raise ValueError(
            "Wavelet failed."
        )

    res, alpha, x = result

    # =====================================================
    # ACTIVE VESSEL DETECTION
    # =====================================================

    has_oscillation, peak_ratios, peak_powers = (
        detect_wavelet_peak_activity(
            res,
            window_s=800,
            min_peak_ratio=5.0
        )
    )

    print(
        "Peak ratios:",
        np.round(
            peak_ratios,
            2
        )
    )

    print(
        "Peak powers:",
        np.round(
            peak_powers,
            4
        )
    )

    print(
        "Active:",
        has_oscillation
    )

    # =====================================================
    # DOMINANT FREQUENCY
    # =====================================================

    if has_oscillation:

        f_dom = dominant_frequency_significant(
            res
        )

    else:

        f_dom = np.nan

    # =====================================================
    # RIDGE
    # =====================================================

    if has_oscillation:

        ridge = extract_constrained_ridge(

            res,
            f_dom,
            tolerance=0.002
        )

        ridge = remove_coi_ridge(

            ridge,
            time,
            res.freq.values,
            res.scale.values
        )

        dt = np.median(np.diff(time))

        coi = compute_coi(
            res.scale.values,
            dt
        )

        f_idx = np.argmin(
            np.abs(res.freq.values - f_dom)
        )

        coi_dom = coi[f_idx]

        analyzable_duration_s = (
            time.max()
            - 2 * coi_dom
        )

        ridge = postprocess_ridge(

            ridge,
            fs,
            f_dom,

            max_jump_hz=0.005,

            min_periods=3
        )

        print(
            "Valid ridge points:",
            np.sum(~np.isnan(ridge))
        )

        ridge_power = compute_ridge_amplitude(

            res.power.values,
            res.freq.values,
            ridge
        )

        snr_db = estimate_snr(

            signal,
            fs,
            f_dom
        )

    else:

        ridge = empty_ridge_like(time)

        ridge_power = empty_ridge_like(time)

        analyzable_duration_s = 0

        snr_db = np.nan

    return {

        "meta":
            meta,

        "time":
            time,

        "signal":
            signal,

        "wavelet":
            res,

        "ridge":
            ridge,

        "ridge_power":
            ridge_power,

        "analyzable_duration_s":
            analyzable_duration_s,

        "f_dom":
            f_dom,

        "snr_db":
            snr_db
    }


# =========================================================
# MAIN
# =========================================================

def extract_folder(

    input_folder,

    output_folder="ridge_traces"
):

    os.makedirs(
        output_folder,
        exist_ok=True
    )

    all_files = find_nc_files(
        input_folder
    )

    print(
        f"Found {len(all_files)} files."
    )

    failed = []

    for path in all_files:

        try:

            print(
                f"\nProcessing:"
                f" {os.path.basename(path)}"
            )

            result = extract_ridge(path)

            meta = result["meta"]

            vessel_id = meta["vessel_id"]

            save_ridge_trace(

                time=result["time"],

                ridge_freq=result["ridge"],

                ridge_power=result[
                    "ridge_power"
                ],

                analyzable_duration_s=result[
                    "analyzable_duration_s"
                ],

                snr_db=result[
                    "snr_db"
                ],

                vessel_id=vessel_id,

                output_folder=output_folder
            )

            save_wavelet_dataset(

                time=result["time"],

                signal=result["signal"],

                ridge=result["ridge"],

                ridge_power=result["ridge_power"],

                res=result["wavelet"],

                f_dom=result["f_dom"],

                vessel_id=vessel_id,

                output_folder=output_folder
            )
            
            print("  -> done")

        except Exception as e:

            print(
                f"  -> ERROR: {e}"
            )

            failed.append(path)

    print("\nFinished.")

    return failed


# =========================================================
# CLI
# =========================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(

        description="Extract ridges"
    )

    parser.add_argument(

        "input_folder",

        type=str
    )

    parser.add_argument(

        "--output",

        type=str,

        default="ridge_traces"
    )

    args = parser.parse_args()

    extract_folder(

        input_folder=args.input_folder,

        output_folder=args.output
    )