import os
import glob
import argparse

import numpy as np
import pandas as pd
import xarray as xr

import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.patches import Patch
from matplotlib.lines import Line2D


# =========================================================
# SETTINGS
# =========================================================

CONTINUOUS_VARIABLES = [

    "ridge_fraction",

    "mean_freq_hz",

    "freq_std_hz",

    "mean_power",

    "snr_db",

    "n_segments", 
    
    "mean_segment_duration_s",

    "max_segment_duration_s"
]

ACTIVE_ONLY = [
    "ridge_fraction",
    "mean_freq_hz",
    "freq_std_hz",
    "mean_power",
    "n_segments",
    "snr_db",
    "mean_segment_duration_s",
    "max_segment_duration_s"
]


# =========================================================
# LOAD DATASETS
# =========================================================

def load_summary_dataframe(summary_folder):

    rows = []

    all_files = glob.glob(

        os.path.join(
            summary_folder,
            "*_summary.nc"
        )
    )

    print(
        f"Found {len(all_files)} summary datasets"
    )

    for path in all_files:

        ds = xr.open_dataset(path)

        row = {

            "vessel_id":
                ds.attrs["vessel_id"],

            "animal_id":
                ds.attrs["animal_id"],

            "condition":
                ds.attrs["condition"],
                
            "age_group":
                ds.attrs["age_group"],

            "active":
                bool(ds["active"].values)
        }

        all_vars = (
            CONTINUOUS_VARIABLES           
        )

        for var in all_vars:

            row[var] = float(
                ds[var].values
            )

        rows.append(row)

    df = pd.DataFrame(rows)

    df["condition"] = (
        df["condition"]
        .str.lower()
    )

    return df


# =========================================================
# CONTINUOUS PLOTS
# =========================================================

def plot_continuous_variable(

    df,
    variable,
    output_folder
):

    palette = {

        "control": "#4C72B0",
        "diabetic": "#DD8452"
    }

    fig, ax = plt.subplots(
        figsize=(6, 6)
    )

    if variable == "n_segments":

        sns.violinplot(
            data=df,
            x="age_group",
            y=variable,
            hue="condition",
            palette=palette,
            saturation=0.4,
            dodge=True,
            inner=None,
            cut=0,
            linewidth=1,
            alpha = 0.6,
            ax=ax
        )

        if ax.get_legend() is not None:
            ax.get_legend().remove()

    # =====================================================
    # SCATTER
    # =====================================================

    sns.stripplot(

        data=df,

        x="age_group",

        y=variable,

        hue="condition",

        palette=palette,

        dodge = True,

        alpha=0.7,

        jitter=0.18,

        size=4,

        ax=ax  
    )

    # =====================================================
    # MEAN LINES
    # =====================================================

    # Mean of each cloud
    means = (
        df
        .groupby(["age_group", "condition"])[variable]
        .mean()
    )

    # x positions of the four clouds
    offset = 0.20

    positions = {
        ("young", "control"):    0 + offset,
        ("young", "diabetic"):   0 - offset,
        ("old", "control"):      1 + offset,
        ("old", "diabetic"):     1 - offset,
    }

    halfwidth = 0.10

    for key, xpos in positions.items():

        y = means.loc[key]

        ax.hlines(
            y=y,
            xmin=xpos-halfwidth,
            xmax=xpos+halfwidth,
            color="black",
            linewidth=2.5,
            zorder=10
        )

    # =====================================================
    # LEGEND
    # =====================================================

    if ax.get_legend() is not None:
        ax.get_legend().remove()

    legend_elements = [
        Patch(facecolor="#4C72B0", label="Control"),
        Patch(facecolor="#DD8452", label="Diabetic")
    ]

    ax.legend(
        handles=legend_elements,
        title="Condition",
        loc="center left",
        bbox_to_anchor=(1.02, 0.5),   # outside on the right
        frameon=False
    )

    plt.tight_layout(rect=[0, 0, 0.82, 1])   # leave ~18% of the figure for the legend

    plt.title(variable)
    plt.xlabel("")
    plt.ylabel(variable)

    plt.tight_layout()

    outpath = os.path.join(
        output_folder,
        f"{variable}.png"
    )

    plt.savefig(
        outpath,
        dpi=300
    )

    plt.close()

    print(f"Saved {outpath}")


# =========================================================
# ACTIVE VESSELS BARPLOT
# =========================================================

def plot_active_vessels(

    df,
    output_folder
):

    # =====================================================
    # CALCULATE %
    # =====================================================

    summary = (

        df

        .groupby([
            "age_group",
            "condition"
        ])

        ["active"]

        .mean()

        .reset_index()
    )

    summary["active_pct"] = (
        summary["active"] * 100
    )

    summary["inactive_pct"] = (
        100 - summary["active_pct"]
    )

    # =====================================================
    # ORDER
    # =====================================================

    summary["group"] = [

        f"{age}\n{cond}"

        for age, cond in zip(
            summary["age_group"],
            summary["condition"]
        )
    ]

    # =====================================================
    # COLORS
    # =====================================================

    palette = {

        "active": "#4C72B0",

        "inactive": "#C44E52"
    }

    plt.figure(figsize=(8, 5))

    x = np.arange(len(summary))

    # =====================================================
    # STACKED BAR
    # =====================================================

    plt.bar(

        x,

        summary["active_pct"],

        color=palette["active"],

        label="Active"
    )

    plt.bar(

        x,

        summary["inactive_pct"],

        bottom=summary["active_pct"],

        color=palette["inactive"],

        label="Inactive"
    )

    # =====================================================
    # LABELS
    # =====================================================

    for i, pct in enumerate(
        summary["active_pct"]
    ):

        plt.text(

            i,

            pct / 2,

            f"{pct:.1f}%",

            ha="center",

            va="center",

            color="white",

            fontsize=11,

            fontweight="bold"
        )

    plt.xticks(

        x,

        summary["group"]
    )

    plt.ylabel("% vessels")

    plt.ylim(0, 100)

    plt.title("Active vessels")

    plt.legend()

    plt.tight_layout()

    outpath = os.path.join(

        output_folder,

        "active_vessels.png"
    )

    plt.savefig(
        outpath,
        dpi=300
    )

    plt.close()

    print(
        f"Saved {outpath}"
    )

# =========================================================
# MAIN
# =========================================================

def generate_all_plots(

    summary_folder,

    output_folder
):

    os.makedirs(
        output_folder,
        exist_ok=True
    )

    df = load_summary_dataframe(
        summary_folder
    )

    # ---------------------------------------------
    # continuous
    # ---------------------------------------------

    total_folder = os.path.join(
        output_folder,
        "total"
    )

    active_folder = os.path.join(
        output_folder,
        "active_only"
    )

    os.makedirs(
        total_folder,
        exist_ok=True
    )

    os.makedirs(
        active_folder,
        exist_ok=True
    )

    for variable in CONTINUOUS_VARIABLES:

        plot_continuous_variable(
            df=df,
            variable=variable,
            output_folder=total_folder
        )

    for variable in ACTIVE_ONLY:

        plot_continuous_variable(
            df=df[df["active"] == True],
            variable=variable,
            output_folder=active_folder
        )


    # ---------------------------------------------
    # active vessels
    # ---------------------------------------------

    plot_active_vessels(

        df=df,

        output_folder=output_folder
    )


# =========================================================
# CLI
# =========================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(

        "--input",

        type=str,

        required=True
    )

    parser.add_argument(

        "--output",

        type=str,

        required=True
    )

    args = parser.parse_args()

    generate_all_plots(

        summary_folder=args.input,

        output_folder=args.output
    )