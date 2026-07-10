
#!/usr/bin/env python3
"""
stats_supl.py

Generate supplementary plots from results_main.csv produced by run_statistics.py.

Usage
-----
python stats_supl.py --input path/to/results_main.csv

Outputs
-------
plots_stat_supl/
    ICC_plot.png
    Delta_AIC_plot.png
"""

import os
import argparse
import pandas as pd
import matplotlib.pyplot as plt


def plot_icc(df, outdir):
    d = df.sort_values("ICC", ascending=True)

    plt.figure(figsize=(8, 5))
    plt.barh(d["variable"], d["ICC"])
    plt.xlabel("Intraclass Correlation Coefficient (ICC)")
    plt.ylabel("Variable")
    plt.title("Intraclass Correlation by Variable")
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "ICC_plot.png"), dpi=300)
    plt.close()


def plot_delta_aic(df, outdir):
    d = df.copy()
    d["Delta_AIC"] = d["AIC_int"] - d["AIC_no_int"]
    d = d.sort_values("Delta_AIC", ascending=True)

    plt.figure(figsize=(8, 5))
    plt.barh(d["variable"], d["Delta_AIC"])
    plt.axvline(0, linestyle="--", linewidth=1)

    plt.xlabel("ΔAIC (Interaction − Additive)")
    plt.ylabel("Variable")
    plt.title("Difference in AIC Between Models")

    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "Delta_AIC_plot.png"), dpi=300)
    plt.close()

def save_model_comparison_table(df, outdir):

    table = df.copy()

    table["Delta_AIC"] = (
        table["AIC_int"] -
        table["AIC_no_int"]
    )

    table = table[
        [
            "variable",
            "LL_no_int",
            "LL_int",
            "LR_stat",
            "LRT_p",
            "AIC_no_int",
            "AIC_int",
            "Delta_AIC"
        ]
    ]

    table = table.rename(columns={
        "variable": "Variable",
        "LL_no_int": "LogLik (Additive)",
        "LL_int": "LogLik (Interaction)",
        "LR_stat": "Likelihood ratio",
        "LRT_p": "p-value",
        "AIC_no_int": "AIC (Additive)",
        "AIC_int": "AIC (Interaction)",
        "Delta_AIC": "ΔAIC"
    })

    table.to_csv(
        os.path.join(
            outdir,
            "Model_comparison_table.csv"
        ),
        index=False
    )

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        required=True,
        help="Path to results_main.csv"
    )

    args = parser.parse_args()

    df = pd.read_csv(args.input)

    required = ["variable", "ICC", "AIC_no_int", "AIC_int"]
    missing = [c for c in required if c not in df.columns]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    outdir = os.path.join(
        os.path.dirname(args.input),
        "plots_stat_supl"
    )
    os.makedirs(outdir, exist_ok=True)

    plot_icc(df, outdir)
    plot_delta_aic(df, outdir)

    print(f"Plots saved to: {outdir}")

    save_model_comparison_table(df, outdir)


if __name__ == "__main__":
    main()
