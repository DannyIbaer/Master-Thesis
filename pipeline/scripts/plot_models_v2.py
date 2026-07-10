
import os
import glob
import argparse
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.formula.api as smf
from scipy.stats import probplot

ALL_VARIABLES = [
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

FOREST_VARIABLES = [
    "ridge_fraction",
    "mean_power"
]

MODELS = {
    "condition": "value ~ condition",
    "age": "value ~ age_group",
    "additive": "value ~ age_group + condition",
    "interaction": "value ~ age_group * condition"
}

def load_data(summary_folder):
    rows = []
    for path in glob.glob(os.path.join(summary_folder, "*_summary.nc")):
        ds = xr.open_dataset(path)
        row = {
            "animal_id": ds.attrs["animal_id"],
            "condition": ds.attrs["condition"].lower(),
            "age_group": ds.attrs["age_group"].lower(),
            "active": bool(ds["active"].values)
        }
        for var in ALL_VARIABLES:
            row[var] = float(ds[var].values)
        rows.append(row)
    return pd.DataFrame(rows)

def animal_means(df, variable):
    d = (df[df["active"]]
         .groupby(["animal_id","age_group","condition"])[variable]
         .mean()
         .reset_index())
    return d.rename(columns={variable:"value"})

def fit_model(df, model_name):
    return smf.mixedlm(
        MODELS[model_name],
        data=df,
        groups=df["animal_id"]
    ).fit(reml=False)

def prediction_grid():
    return pd.DataFrame({
        "age_group":["young","young","old","old"],
        "condition":["control","diabetic","control","diabetic"]
    })

def plot_observed(df, variable, model_name, outdir):
    plt.figure(figsize=(7,5))
    sns.stripplot(data=df,x="age_group",y="value",hue="condition",dodge=True)
    sns.pointplot(data=df,x="age_group",y="value",hue="condition",
                  dodge=.4,errorbar=("ci",95),legend=False)
    plt.title(f"{variable} | observed | {model_name}")
    plt.tight_layout()
    plt.savefig(os.path.join(outdir,f"{variable}_{model_name}_observed.png"),dpi=300)
    plt.close()

def plot_emm(df, variable, model_name, outdir):
    df = df.copy()
    df = df[
        df["active"]
    ].copy()
    df["value"] = df[variable]
    fit = fit_model(df, model_name)
    pred = prediction_grid()
    pred["predicted"] = fit.predict(pred)
    plt.figure(figsize=(6,5))
    sns.pointplot(data=pred,x="age_group",y="predicted",hue="condition")
    plt.title(f"{variable} | EMM | {model_name}")
    plt.tight_layout()
    plt.savefig(os.path.join(outdir,f"{variable}_{model_name}_emm.png"),dpi=300)
    plt.close()
    return fit

def plot_diagnostics(
    df,
    variable,
    outdir
):

    # ----------------------------------
    # active vessels only
    # ----------------------------------

    tmp = df[
        df["active"]
    ].copy()

    tmp["value"] = tmp[
        variable
    ]

    # ----------------------------------
    # fit model
    # ----------------------------------

    fit = fit_model(
        tmp,
        "interaction"
    )

    # ----------------------------------
    # animal averages
    # ----------------------------------

    animal_avg = (

        tmp

        .groupby(
            "animal_id"
        )["value"]

        .mean()

        .reset_index()
    )

    # ----------------------------------
    # figure
    # ----------------------------------

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(16,5)
    )

    # ==================================================
    # PANEL A
    # vessels per animal
    # ==================================================

    sns.stripplot(

        data=tmp,

        x="animal_id",

        y="value",

        ax=axes[0],

        jitter=0.15,

        alpha=0.7
    )

    sns.pointplot(

        data=animal_avg,

        x="animal_id",

        y="value",

        ax=axes[0],

        color="red",

        errorbar=None
    )

    axes[0].set_title(
        "Vessels by animal"
    )

    axes[0].set_xlabel(
        "Animal"
    )

    axes[0].set_ylabel(
        variable
    )

    axes[0].tick_params(
        axis="x",
        rotation=90
    )

    # ==================================================
    # PANEL B
    # animal averages histogram
    # ==================================================

    axes[1].hist(
        random_effects,
        bins=max(
            5,
            len(random_effects)//2
        )
    )

    axes[1].set_title(
        "Random effects"
    )

    axes[1].set_xlabel(
        "Estimated random intercept"
    )

    # ==================================================
    # PANEL C
    # QQ plot residuals
    # ==================================================

    random_effects = np.array([
    float(v.iloc[0])
    for v in fit.random_effects.values()
    ])

    probplot(
        random_effects,
        dist="norm",
        plot=axes[2]
    )

    axes[2].set_title(
        "Random effects QQ plot"
    )

    axes[2].set_title(
        "Residual QQ plot"
    )

    plt.suptitle(
        variable
    )

    plt.tight_layout()

    plt.savefig(

        os.path.join(

            outdir,

            f"{variable}_diagnostics.png"
        ),

        dpi=300
    )

    plt.close()

def build_forest(df, outdir):
    rows=[]
    for variable in FOREST_VARIABLES:
        tmp = df[df["active"]].copy()
        tmp["value"] = tmp[variable]
        for model_name in MODELS:
            try:
                fit=fit_model(tmp,model_name)
                ci=fit.conf_int()
                for term in fit.params.index:

                    if term == "Intercept":
                        continue

                    if term == "Group Var":
                        continue
                    rows.append({
                        "variable":variable,
                        "model":model_name,
                        "term":term,
                        "beta":fit.params[term],
                        "low":ci.loc[term,0],
                        "high":ci.loc[term,1]
                    })
            except Exception:
                pass
    forest=pd.DataFrame(rows)
    forest.to_csv(os.path.join(outdir,"forest_data.csv"),index=False)

    plt.figure(figsize=(12,10))
    y=np.arange(len(forest))
    plt.hlines(y, forest["low"], forest["high"])
    plt.scatter(forest["beta"], y)
    plt.axvline(0, ls="--")
    plt.yticks(y, forest["variable"]+" | "+forest["model"]+" | "+forest["term"])
    plt.tight_layout()
    plt.savefig(os.path.join(outdir,"forest_all_models.png"), dpi=300)
    plt.close()

def main(summary_folder, output_folder):
    os.makedirs(output_folder, exist_ok=True)
    df=load_data(summary_folder)

    for variable in ALL_VARIABLES:
        animal_df = animal_means(df, variable)
        for model_name in MODELS:
            print(variable, model_name)
            try:
                plot_observed(animal_df, variable, model_name, output_folder)
                plot_emm(df, variable, model_name, output_folder)
            except Exception as e:
                print("ERROR:", variable, model_name, e)

    for variable in FOREST_VARIABLES:

        try:

            plot_diagnostics(

                df,

                variable,

                output_folder
            )

        except Exception as e:

            print(
                "DIAGNOSTIC ERROR:",
                variable,
                e
            )

    build_forest(df, output_folder)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--summaries", required=True)
    parser.add_argument("--output", required=True)
    args=parser.parse_args()
    main(args.summaries, args.output)
