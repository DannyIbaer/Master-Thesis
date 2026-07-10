import os
import glob
import argparse

import numpy as np
import pandas as pd
import xarray as xr

from utils.io_utils import (
    save_summary_dataset
)

from utils.ridge_utils import (
    build_summary_dataset
)

# =========================================================
# HELPERS
# =========================================================

def load_ridge_trace(path):

    df = pd.read_csv(path)

    return df


def extract_metadata_from_filename(filename):

    basename = os.path.basename(
        filename
    )

    vessel_id = basename.replace(
        "_ridge_trace.csv",
        ""
    )

    if "control" in vessel_id.lower():

        condition = "control"

    elif "diabet" in vessel_id.lower():

        condition = "diabetic"

    else:

        condition = "unknown"

    animal_id = vessel_id.split(
        "_vessel"
    )[0]

    prefix = animal_id[:2]
    
    if prefix == "08":
        age_group = "young"

    elif prefix == "10":
        age_group = "old"

    else:
        age_group = "unknown"

    return {

        "vessel_id":
            vessel_id,

        "animal_id":
            animal_id,

        "condition":
            condition,

        "age_group":
            age_group
    }


# =========================================================
# BUILD SINGLE DATASET
# =========================================================

def build_single_dataset(path):

    meta = extract_metadata_from_filename(
        path
    )

    df = load_ridge_trace(path)

    time = df[
        "time_s"
    ].values

    ridge_freq = df[
        "ridge_freq_hz"
    ].values

    ridge_power = df[
        "ridge_power"
    ].values

    # =====================================================
    # ANALYZABLE TIME
    # =====================================================

    analyzable_duration_s = (
        df["analyzable_duration_s"]
        .iloc[0]
    )

    # =====================================================
    # SNR
    # =====================================================

    snr_db = (
        df["snr_db"]
        .iloc[0]
    )

    # =====================================================
    # BUILD DATASET
    # =====================================================

    ds = build_summary_dataset(

        time=time,

        ridge_freq=ridge_freq,

        ridge_power=ridge_power,

        vessel_id=meta["vessel_id"],

        animal_id=meta["animal_id"],

        condition=meta["condition"],

        age_group=meta["age_group"],

        snr_db=snr_db,

        analyzable_duration_s=(
            analyzable_duration_s
        )
    )

    return ds, meta


# =========================================================
# MAIN
# =========================================================

def build_all_datasets(

    ridge_folder,

    output_folder="summaries"
):

    os.makedirs(
        output_folder,
        exist_ok=True
    )

    all_files = glob.glob(

        os.path.join(
            ridge_folder,
            "*_ridge_trace.csv"
        )
    )

    print(
        f"Found {len(all_files)} ridge traces."
    )

    failed = []

    for path in all_files:

        try:

            print(
                f"\nBuilding:"
                f" {os.path.basename(path)}"
            )

            ds, meta = build_single_dataset(
                path
            )

            save_summary_dataset(

                ds=ds,

                vessel_id=meta[
                    "vessel_id"
                ],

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

        description="Build datasets"
    )

    parser.add_argument(

        "ridge_folder",

        type=str
    )

    parser.add_argument(

        "--output",

        type=str,

        default="summaries"
    )

    args = parser.parse_args()

    build_all_datasets(

        ridge_folder=args.ridge_folder,

        output_folder=args.output
    )