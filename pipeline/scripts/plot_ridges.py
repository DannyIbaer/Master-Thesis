
import os
import glob
import argparse

import xarray as xr

from utils.plotting_utils import (
    plot_wavelet_summary
)


# =========================================================
# MAIN
# =========================================================

def generate_wavelet_plots(

    ridge_folder,

    output_folder
):

    os.makedirs(
        output_folder,
        exist_ok=True
    )

    all_files = glob.glob(

        os.path.join(
            ridge_folder,
            "*_ridge.nc"
        )
    )

    print(
        f"Found {len(all_files)} ridge datasets"
    )

    for path in all_files:

        try:

            ds = xr.open_dataset(path)

            vessel_id = ds.attrs[
                "vessel_id"
            ]

            print(
                f"\nPlotting {vessel_id}"
            )

            outpath = os.path.join(

                output_folder,

                f"{vessel_id}.png"
            )

            plot_wavelet_summary(

                signal=ds[
                    "signal"
                ].values,

                time=ds[
                    "time"
                ].values,

                res=ds,

                ridge=ds[
                    "ridge_freq_hz"
                ].values,

                f_dom=float(
                    ds.attrs["f_dom_hz"]
                ),

                output_path=outpath,

                title=vessel_id
            )

            print(
                f"  -> saved"
            )

        except Exception as e:

            print(
                f"  -> ERROR: {e}"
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

    generate_wavelet_plots(

        ridge_folder=args.input,

        output_folder=args.output
    )