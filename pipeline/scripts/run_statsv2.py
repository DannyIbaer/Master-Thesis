
# run_stats_v3.py
# Generated from v2 with:
# - logging
# - mixed model with and without interaction
# - LRT
# - betas
# - confidence intervals
# - ICC
# - AICs
# - FDR

import os
import glob
import logging
import numpy as np
import pandas as pd
import xarray as xr

from scipy.stats import chi2
import statsmodels.api as sm
import statsmodels.formula.api as smf

from statsmodels.stats.anova import anova_lm
from statsmodels.stats.multitest import multipletests

TOTAL_VARIABLES = [
    "ridge_fraction",
    "ridge_duration_s",
    "mean_freq_hz",
    "freq_std_hz",
    "mean_power",
    "n_segments",
    "snr_db",
    "mean_segment_duration_s",
    "max_segment_duration_s"
]

ACTIVE_VARIABLES = [
    "ridge_fraction",
    "mean_freq_hz",
    "freq_std_hz",
    "mean_power",
    "n_segments",
    "snr_db",
    "mean_segment_duration_s",
    "max_segment_duration_s"
]


def get_term(stats_obj, keyword, interaction=False):

    for name in stats_obj.pvalues.index:

        if interaction:
            if ":" in name:
                return name

        else:

            if keyword in name and ":" not in name:
                return name

    return None

def run_model_set(
    df,
    variables,
    output_csv,
    logging
):

    main_results = []
    supplementary_results = []

    for variable in variables:

        print(f"Analyzing {variable}")

        df_var = df.copy()

        df_var = df_var.dropna(
            subset=[variable]
        )

        if len(df_var) < 4:
            continue

        mean_val = df_var[variable].mean()
        std_val = df_var[variable].std()

        df_var["scaled_var"] = (
            (df_var[variable] - mean_val)
            / std_val
        )

        # --------------------------------
        # VESSEL ANOVA
        # --------------------------------

        try:

            vessel_fit = smf.ols(
                "scaled_var ~ age_group * condition",
                data=df_var
            ).fit()

            vessel_anova = anova_lm(
                vessel_fit,
                typ=2
            )

            logging.info(
                f"\n\n{variable} VESSEL ANOVA\n"
            )

            logging.info(
                vessel_anova.to_string()
            )

            vessel_age_p = vessel_anova.loc[
                "age_group",
                "PR(>F)"
            ]

            vessel_condition_p = vessel_anova.loc[
                "condition",
                "PR(>F)"
            ]

            vessel_interaction_p = vessel_anova.loc[
                "age_group:condition",
                "PR(>F)"
            ]

        except Exception:

            vessel_age_p = np.nan
            vessel_condition_p = np.nan
            vessel_interaction_p = np.nan

        # --------------------------------
        # ANIMAL ANOVA
        # --------------------------------

        animal_df = (
            df_var
            .groupby(
                [
                    "animal_id",
                    "age_group",
                    "condition"
                ]
            )[variable]
            .mean()
            .reset_index()
        )

        try:

            animal_fit = smf.ols(
                f"{variable} ~ age_group * condition",
                data=animal_df
            ).fit()

            animal_anova = anova_lm(
                animal_fit,
                typ=2
            )

            logging.info(
                f"\n\n{variable} ANIMAL ANOVA\n"
            )

            logging.info(
                animal_anova.to_string()
            )

            animal_age_p = animal_anova.loc[
                "age_group",
                "PR(>F)"
            ]

            animal_condition_p = animal_anova.loc[
                "condition",
                "PR(>F)"
            ]

            animal_interaction_p = animal_anova.loc[
                "age_group:condition",
                "PR(>F)"
            ]

        except Exception:

            animal_age_p = np.nan
            animal_condition_p = np.nan
            animal_interaction_p = np.nan

        supplementary_results.append({

            "variable": variable,

            "vessel_age_p": vessel_age_p,
            "vessel_condition_p": vessel_condition_p,
            "vessel_interaction_p": vessel_interaction_p,

            "animal_age_p": animal_age_p,
            "animal_condition_p": animal_condition_p,
            "animal_interaction_p": animal_interaction_p
        })

        # --------------------------------
        # MIXED MODELS
        # --------------------------------

        try:

            mixed_no_int = smf.mixedlm(
                "scaled_var ~ age_group + condition",
                data=df_var,
                groups=df_var["animal_id"]
            ).fit(reml=False)

            mixed_int = smf.mixedlm(
                "scaled_var ~ age_group * condition",
                data=df_var,
                groups=df_var["animal_id"]
            ).fit(reml=False)

            logging.info(
                f"\n\n{variable} MIXED NO INT\n"
            )

            logging.info(
                mixed_no_int.summary().as_text()
            )

            logging.info(
                f"\n\n{variable} MIXED INT\n"
            )

            logging.info(
                mixed_int.summary().as_text()
            )

            age_name = get_term(
                mixed_int,
                "age_group"
            )

            condition_name = get_term(
                mixed_int,
                "condition"
            )

            interaction_name = get_term(
                mixed_int,
                "",
                interaction=True
            )

            beta_age = mixed_int.params.get(age_name, np.nan)
            beta_condition = mixed_int.params.get(condition_name, np.nan)
            beta_interaction = mixed_int.params.get(interaction_name, np.nan)

            p_age = mixed_int.pvalues.get(age_name, np.nan)
            p_condition = mixed_int.pvalues.get(condition_name, np.nan)
            p_interaction = mixed_int.pvalues.get(interaction_name, np.nan)

            ci = mixed_int.conf_int()

            age_ci_low = ci.loc[age_name, 0]
            age_ci_high = ci.loc[age_name, 1]

            condition_ci_low = ci.loc[condition_name, 0]
            condition_ci_high = ci.loc[condition_name, 1]

            interaction_ci_low = ci.loc[interaction_name, 0]
            interaction_ci_high = ci.loc[interaction_name, 1]

            var_between = float(
                mixed_int.cov_re.iloc[0, 0]
            )

            var_within = float(
                mixed_int.scale
            )

            ICC = (
                var_between /
                (var_between + var_within)
            )

            lr_stat = 2 * (
                mixed_int.llf -
                mixed_no_int.llf
            )

            df_diff = (
                len(mixed_int.params)
                - len(mixed_no_int.params)
            )

            lrt_p = chi2.sf(
                lr_stat,
                df_diff
            )

            AIC_no_int = mixed_no_int.aic
            AIC_int = mixed_int.aic

            LL_no_int = mixed_no_int.llf
            LL_int = mixed_int.llf

            LR_stat = lr_stat

        except Exception:

            beta_age = np.nan
            beta_condition = np.nan
            beta_interaction = np.nan

            p_age = np.nan
            p_condition = np.nan
            p_interaction = np.nan

            age_ci_low = np.nan
            age_ci_high = np.nan

            condition_ci_low = np.nan
            condition_ci_high = np.nan

            interaction_ci_low = np.nan
            interaction_ci_high = np.nan

            ICC = np.nan
            AIC_no_int = np.nan
            AIC_int = np.nan
            lrt_p = np.nan

            LL_no_int = np.nan
            LL_int = np.nan
            LR_stat = np.nan

        main_results.append({

            "variable": variable,

            "beta_age": beta_age,
            "p_age": p_age,
            "age_ci_low": age_ci_low,
            "age_ci_high": age_ci_high,

            "beta_condition": beta_condition,
            "p_condition": p_condition,
            "condition_ci_low": condition_ci_low,
            "condition_ci_high": condition_ci_high,

            "beta_interaction": beta_interaction,
            "p_interaction": p_interaction,
            "interaction_ci_low": interaction_ci_low,
            "interaction_ci_high": interaction_ci_high,

            "ICC": ICC,

            "LL_no_int": LL_no_int,
            "LL_int": LL_int,

            "LR_stat": LR_stat,
            "LRT_p": lrt_p,

            "AIC_no_int": AIC_no_int,
            "AIC_int": AIC_int,

            "LRT_p": lrt_p
        })

    main_df = pd.DataFrame(main_results)

    for col in [
        "p_age",
        "p_condition",
        "p_interaction"
    ]:

        mask = main_df[col].notna()

        qvals = np.full(
            len(main_df),
            np.nan
        )

        qvals[mask] = multipletests(
            main_df.loc[mask, col],
            method="fdr_bh"
        )[1]

        main_df[
            col.replace(
                "p_",
                "q_"
            )
        ] = qvals

    supp_df = pd.DataFrame(
        supplementary_results
    )

    main_df.to_csv(
        output_csv + "_main.csv",
        index=False
    )

    supp_df.to_csv(
        output_csv + "_supplementary.csv",
        index=False
    )

def run_statistics(summary_folder, output_csv):

    log_file = output_csv.replace(
        ".csv",
        "_debug.log"
    )

    logging.basicConfig(
        filename=log_file,
        level=logging.INFO,
        filemode="w",
        force=True
    )

    rows = []

    all_files = glob.glob(
        os.path.join(
            summary_folder,
            "*_summary.nc"
        )
    )

    print(f"Found {len(all_files)} summary datasets")

    for path in all_files:

        ds = xr.open_dataset(path)

        row = {
            "vessel_id": ds.attrs["vessel_id"],
            "animal_id": ds.attrs["animal_id"],
            "condition": ds.attrs["condition"],
            "age_group": ds.attrs["age_group"],
            "active": bool(ds["active"].values)
        }

        for var in TOTAL_VARIABLES:

            row[var] = float(
                ds[var].values
            )

        rows.append(row)

    df = pd.DataFrame(rows)

    df["condition"] = (
        df["condition"]
        .str.lower()
    )

    df["age_group"] = (
        df["age_group"]
        .str.lower()
    )

    # =====================================================
    # DATASET DESCRIPTION
    # =====================================================

    print("\n==============================")
    print("DATASET DESCRIPTION")
    print("==============================")

    print(f"Total vessels: {len(df)}")
    print(f"Total animals: {df['animal_id'].nunique()}")

    print("\nAnimals per condition")
    print(
        df.groupby("condition")["animal_id"]
        .nunique()
    )

    print("\nAnimals per age group")
    print(
        df.groupby("age_group")["animal_id"]
        .nunique()
    )

    print("\nVessels per condition")
    print(
        df.groupby("condition")
        .size()
    )

    print("\nVessels per age group")
    print(
        df.groupby("age_group")
        .size()
    )

    print("\nVessels per group")
    print(
        df.groupby(
            ["age_group", "condition"]
        ).size()
    )

    print("\nActive vessels")
    print(
        df.groupby("condition")["active"]
        .sum()
    )

    print("\nPercentage of active vessels")
    print(
        (
            df.groupby("condition")["active"]
            .mean() * 100
        ).round(1)
    )

    # =====================================================
    # FRACTION OF ACTIVE VESSELS PER ANIMAL
    # =====================================================

    try:

        animal_active = (

            df

            .groupby(

                [
                    "animal_id",
                    "age_group",
                    "condition"
                ]

            )["active"]

            .mean()

            .reset_index()

            .rename(

                columns={
                    "active":
                    "fraction_active"
                }

            )

        )

        active_fit = smf.ols(

            "fraction_active ~ age_group + condition",

            data=animal_active

        ).fit()

        active_anova = anova_lm(

            active_fit,

            typ=2

        )

        logging.info(
            "\n\nACTIVE FRACTION ANOVA\n"
        )

        logging.info(
            active_anova.to_string()
        )

        print(
            "\nACTIVE FRACTION ANOVA"
        )

        print(
            active_anova
        )

        age_p_active = active_anova.loc[
            "age_group",
            "PR(>F)"
        ]

        condition_p_active = active_anova.loc[
            "condition",
            "PR(>F)"
        ]

        print(
            f"\nActive fraction:"
        )

        print(
            f"Age p = "
            f"{age_p_active:.4g}"
        )

        print(
            f"Condition p = "
            f"{condition_p_active:.4g}"
        )

        logging.info(
            f"\nAge p = "
            f"{age_p_active:.4g}"
        )

        logging.info(
            f"\nCondition p = "
            f"{condition_p_active:.4g}"
        )


    except Exception as e:

        logging.exception(e)

    os.makedirs(
        os.path.dirname(output_csv),
        exist_ok=True
    )

    total_dir = os.path.join(
        os.path.dirname(output_csv),
        "total"
    )

    active_dir = os.path.join(
        os.path.dirname(output_csv),
        "active_only"
    )

    os.makedirs(total_dir, exist_ok=True)
    os.makedirs(active_dir, exist_ok=True)

    run_model_set(
        df=df,
        variables=TOTAL_VARIABLES,
        output_csv=os.path.join(
            total_dir,
            "results"
        ),
        logging=logging
    )

    df_active = (
        df[df["active"] == True]
        .copy()
    )

    run_model_set(
        df=df_active,
        variables=ACTIVE_VARIABLES,
        output_csv=os.path.join(
            active_dir,
            "results"
        ),
        logging=logging
    )

    print("Done")

if __name__ == "__main__":

    import argparse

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

    run_statistics(
        args.input,
        args.output
    )