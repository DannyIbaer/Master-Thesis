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
import os

def plot_wavelet_summary(output_path,
    signal,
    time,
    res,
    ridge=None,
    f_dom=None,
    band=(0.01, 0.05),
    title="Wavelet Analysis"
):

    power = res["wavelet_power"].values
    freqs = res.freq.values
    sig = res["significant"]
    scales = res.scale.values

    dt = np.median(np.diff(time))

    # -----------------------------------------
    # COI
    # -----------------------------------------

    coi = np.sqrt(2) * scales * dt

    # -----------------------------------------
    # Global spectrum
    # -----------------------------------------

    global_power = np.mean(power, axis=1)

    # -----------------------------------------
    # Scale-averaged power
    # -----------------------------------------
    band_mask = (
        (freqs >= 0.012)
        &
        (freqs <= 0.020)
    )

    scale_avg = np.mean(
        power[band_mask, :],
        axis=0
    )

    # -----------------------------------------
    # Figure layout
    # -----------------------------------------

    fig = plt.figure(figsize=(14, 10))

    gs = fig.add_gridspec(
        3,
        3,
        width_ratios=[0.08, 4, 0.7],
        height_ratios=[1, 2, 1],
        hspace=0.35,
        wspace=0.55
    )

    # =====================================================
    # (a) SIGNAL
    # =====================================================

    ax1 = fig.add_subplot(gs[0, 1])

    smooth = gaussian_filter1d(
        signal,
        sigma=15
    )

    # raw
    ax1.plot(
        time,
        signal,
        color='gray',
        alpha=0.4,
        linewidth=1
    )

    # smooth
    ax1.plot(
        time,
        smooth,
        color='black',
        linewidth=2
    )

    ax1.set_title("(a) Signal")
    ax1.set_ylabel("Amplitude")

    # =====================================================
    # (b) SCALOGRAM
    # =====================================================

    ax2 = fig.add_subplot(gs[1, 1])

    im = ax2.pcolormesh(
        time,
        freqs,
        power,
        shading='auto',
        cmap='viridis'
    )

    # significance contour
    ax2.contour(
        time,
        freqs,
        sig,
        levels=[0.5],
        colors='black',
        linewidths=1.5
    )

    # ridge
    if ridge is not None:
        ax2.plot(
            time,
            ridge,
            color='red',
            linewidth=2,
            label='Ridge'
        )

    # dominant frequency
    if f_dom is not None:
        ax2.axhline(
            f_dom,
            color='cyan',
            linestyle='--',
            linewidth=2
        )

    # COI
    ax2.plot(coi, freqs, 'w--', linewidth=2)
    ax2.plot(time.max() - coi, freqs, 'w--', linewidth=2)

    ax2.fill_betweenx(
        freqs,
        0,
        coi,
        color='white',
        alpha=0.2,
        hatch='x'
    )

    ax2.fill_betweenx(
        freqs,
        time.max() - coi,
        time.max(),
        color='white',
        alpha=0.2,
        hatch='x'
    )

    ax2.set_ylim(band)

    ax2.set_title("(b) Wavelet Scalogram (Morlet)")

    ax2.set_ylabel("Frequency (Hz)")

    cax = fig.add_subplot(gs[1, 0])

    cbar = fig.colorbar(
        im,
        cax=cax
    )

    cbar.set_label("Power")
    # =====================================================
    # (c) GLOBAL SPECTRUM
    # =====================================================

    ax3 = fig.add_subplot(gs[1, 2])

    ax3.set_ylim(ax2.get_ylim())

    pos = ax3.get_position()

    ax3.set_position([
        pos.x0 - 0.08,   # move left
        pos.y0,
        pos.width,
        pos.height
    ])

    ax3.plot(
        global_power,
        freqs,
        color='black',
        linewidth=2
    )

    if f_dom is not None:
        ax3.axhline(
            f_dom,
            color='cyan',
            linestyle='--'
        )

    ax3.set_title("(c) Global\nSpectrum")

    ax3.set_xlabel("Power")

    ax3.set_xticks([0.025, 0.075])

    plt.setp(ax3.get_yticklabels(), visible=False)

    # =====================================================
    # (d) SCALE-AVERAGED POWER
    # =====================================================

    ax4 = fig.add_subplot(gs[2, 1])

    ax4.plot(
        time,
        scale_avg,
        color='black',
        linewidth=2
    )

    ax4.set_title("(d) Scale-Averaged Power")

    ax4.set_xlabel("Time")
    ax4.set_ylabel("Mean Power")

    fig.suptitle(
        title,
        fontsize=16
    )

    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()

def save_wavelet_plot(
    result,
    plots_folder
):

    vessel_id = result["meta"]["vessel_id"]

    plot_path = os.path.join(
        plots_folder,
        f"{vessel_id}_wavelet.png"
    )

    plot_wavelet_summary(
        signal=result["signal"],
        time=result["time"],
        res=result["wavelet"],
        ridge=result["ridge"],
        f_dom=result["f_dom"],
        output_path=plot_path,
        title=vessel_id
    )

def make_violin_plot(
    dataframe,
    metric,
    ylabel,
    output_path
):

    control = (

        dataframe[
            dataframe["condition"] == "control"
        ][metric]

        .dropna()
    )

    diabetic = (

        dataframe[
            dataframe["condition"] == "diabetic"
        ][metric]

        .dropna()
    )

    fig, ax = plt.subplots(
        figsize=(6, 6)
    )

    ax.violinplot(
        [control, diabetic],
        positions=[1, 2],
        showmeans=True,
        showextrema=True
    )

    # =====================================================
    # OVERLAY POINTS
    # =====================================================

    ax.scatter(
        np.random.normal(
            1,
            0.04,
            len(control)
        ),
        control,
        alpha=0.7
    )

    ax.scatter(
        np.random.normal(
            2,
            0.04,
            len(diabetic)
        ),
        diabetic,
        alpha=0.7
    )

    # =====================================================
    # LABELS
    # =====================================================

    ax.set_xticks([1, 2])

    ax.set_xticklabels([
        "Control",
        "Diabetic"
    ])

    ax.set_ylabel(ylabel)

    ax.set_title(metric)

    plt.tight_layout()

    plt.savefig(
        output_path,
        dpi=300
    )

    plt.close()
