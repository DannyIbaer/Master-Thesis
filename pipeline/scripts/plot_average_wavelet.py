import os
import glob
import argparse

import numpy as np
import xarray as xr
import matplotlib.pyplot as plt


# =========================================================
# SETTINGS
# =========================================================

TIME_MAX = 1800.0
DT_COMMON = 1.0

FREQ_MIN = 0.01
FREQ_MAX = 0.05


# =========================================================
# INTERPOLATION
# =========================================================

def interpolate_wavelet_to_common_time(
    power,
    old_time,
    common_time
):
    """
    Interpolate each frequency row
    onto a common time grid.
    """

    n_freq = power.shape[0]

    out = np.full(
        (n_freq, len(common_time)),
        np.nan
    )

    for i in range(n_freq):

        row = power[i]

        valid = np.isfinite(row)

        if np.sum(valid) < 2:
            continue

        t_valid = old_time[valid]
        p_valid = row[valid]

        inside = (
            (common_time >= t_valid.min())
            &
            (common_time <= t_valid.max())
        )

        out[i, inside] = np.interp(
            common_time[inside],
            t_valid,
            p_valid
        )

    return out


# =========================================================
# MAIN
# =========================================================

def build_average_wavelet(
    input_folder,
    output_folder
):

    os.makedirs(
        output_folder,
        exist_ok=True
    )

    files = glob.glob(

        os.path.join(
            input_folder,
            "*_ridge.nc"
        )
    )

    print(
        f"Found {len(files)} wavelet datasets"
    )

    if len(files) == 0:

        raise RuntimeError(
            "No *_ridge.nc files found"
        )

    common_time = np.arange(
        0,
        TIME_MAX + DT_COMMON,
        DT_COMMON
    )

    all_power = []

    ref_freq = None

    # =====================================================
    # LOAD ALL
    # =====================================================

    for path in files:

        try:

            ds = xr.open_dataset(path)

            freq = ds["freq"].values

            time = ds["time"].values

            power = ds[
                "wavelet_power"
            ].values

            freq_mask = (
                (freq >= FREQ_MIN)
                &
                (freq <= FREQ_MAX)
            )

            freq = freq[freq_mask]

            power = power[
                freq_mask,
                :
            ]

            if ref_freq is None:

                ref_freq = freq

            else:

                if len(freq) != len(ref_freq):

                    print(
                        f"Skipping "
                        f"{os.path.basename(path)} "
                        f"(freq mismatch)"
                    )

                    continue

            power_interp = (
                interpolate_wavelet_to_common_time(
                    power,
                    time,
                    common_time
                )
            )

            all_power.append(
                power_interp
            )

            print(
                f"Loaded "
                f"{os.path.basename(path)}"
            )

        except Exception as e:

            print(
                f"ERROR {path}: {e}"
            )

    if len(all_power) == 0:

        raise RuntimeError(
            "No valid datasets"
        )

    # =====================================================
    # MEAN SCALOGRAM
    # =====================================================

    stack = np.stack(
        all_power,
        axis=0
    )

    mean_power = np.nanmean(
        stack,
        axis=0
    )

    # =====================================================
    # PLOT SCALOGRAM
    # =====================================================

    plt.figure(
        figsize=(10, 6)
    )

    im = plt.pcolormesh(

        common_time,

        ref_freq,

        mean_power,

        shading="auto",

        cmap="viridis"
    )

    plt.colorbar(
        im,
        label="Mean wavelet power"
    )

    plt.xlabel(
        "Time (s)"
    )

    plt.ylabel(
        "Frequency (Hz)"
    )

    plt.title(
        "Average Wavelet Scalogram"
    )

    plt.ylim(
        FREQ_MIN,
        FREQ_MAX
    )

    plt.tight_layout()

    plt.savefig(

        os.path.join(
            output_folder,
            "average_scalogram.png"
        ),

        dpi=300
    )

    plt.close()

    # =====================================================
    # GLOBAL SPECTRA
    # =====================================================

    global_spectra = []

    for power in all_power:

        spectrum = np.nanmean(
            power,
            axis=1
        )

        global_spectra.append(
            spectrum
        )

    global_spectra = np.array(
        global_spectra
    )

    mean_global = np.nanmean(
        global_spectra,
        axis=0
    )

    sem_global = (

        np.nanstd(
            global_spectra,
            axis=0,
            ddof=1
        )

        /

        np.sqrt(
            global_spectra.shape[0]
        )
    )

    # =====================================================
    # PLOT GLOBAL SPECTRUM
    # =====================================================

    plt.figure(
        figsize=(6, 6)
    )

    plt.plot(
        mean_global,
        ref_freq,
        linewidth=2
    )

    plt.fill_betweenx(

        ref_freq,

        mean_global - sem_global,

        mean_global + sem_global,

        alpha=0.3
    )

    plt.xlabel(
        "Mean wavelet power"
    )

    plt.ylabel(
        "Frequency (Hz)"
    )

    plt.title(
        "Average Global Spectrum"
    )

    plt.ylim(
        FREQ_MIN,
        FREQ_MAX
    )

    plt.tight_layout()

    plt.savefig(

        os.path.join(
            output_folder,
            "average_global_spectrum.png"
        ),

        dpi=300
    )

    plt.close()

    print(
        "\nFinished."
    )


# =========================================================
# CLI
# =========================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        required=True
    )

    parser.add_argument(
        "--output",
        required=True
    )

    args = parser.parse_args()

    build_average_wavelet(

        input_folder=args.input,

        output_folder=args.output
    )