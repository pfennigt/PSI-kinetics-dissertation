from datetime import datetime
from typing import Any

import matplotlib as mpl
from matplotlib.axes import Axes
from matplotlib.figure import Figure
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pandas.core.indexing import _IndexSlice
from scipy.optimize import minimize

fig: Figure
ax: Axes

idx: _IndexSlice = pd.IndexSlice

# Generate an index with default values for unstated-fields
def didx(
    experiment: str | list[str | int] | slice = slice(None),
    genotype: str | list[str | int] | slice = slice(None),
    condition: str | list[str | int] | slice = slice(None),
    light_intensity: str | list[str | int] | slice = slice(None),
    replicate: str | list[str | int] | slice = slice(None),
    compound: str | list[str | int] | slice = slice(None),
) -> _IndexSlice:
    res: list[str | list[str | int] | slice] = [
        x
        for x in [experiment, genotype, condition, light_intensity, replicate, compound]
        if x is not None
    ]
    return idx[*res]


# Save figures with a timestamp
def savefig_dated(
    fig: Figure,
    name: str,
    type: str | None = None,
    path: str = "out",
    format: str = "%Y%m%d%H%M",
    **kwargs,
) -> None:
    """Save a figure with the current date as prefix

    Args:
        fig (Figure): The figure to be saved
        path (str): The folder path the fig should be saved to including
        name (str): The name the figure should be saved to excluding the prefix
    """
    # Create the path
    now: str = datetime.now().strftime(format)

    if type is None:
        # Save the figure
        fullpath: str = f"{path}/{now}_{name}"
        fig.savefig(fullpath, **kwargs)
    elif isinstance(type, list):
        for _type in type:
            fullpath = f"{path}/{now}_{name}.{_type}"

            # Save the figure
            fig.savefig(fullpath, **kwargs)
    else:
        raise ValueError("type should be a list of image types as strings")


# Plot a subset of the data
def plot_sub(
    df: pd.DataFrame, sub: list | None = None, index: _IndexSlice = didx()
) -> tuple[Figure, Any]:
    if sub is not None:
        df_sub: pd.DataFrame = df.loc[sub[0] : sub[1]]
    else:
        df_sub = df

    df_sub = df_sub.loc[:, index]

    measurement_conditions:pd.Index = (
        df_sub.columns.droplevel([4, 5]).drop_duplicates().sort_values()
    )
    fig, axes = plt.subplots(
        len(measurement_conditions),
        3,
        sharex="col",
        figsize=(10, len(measurement_conditions) // 2),
    )

    for i, meas in enumerate(measurement_conditions):
        for j, comp in enumerate(["P700", "PC", "Fd"]):
            try:
                axes[i, j].plot(
                    df_sub.index,
                    df_sub.loc[
                        :,
                        didx(
                            experiment=meas[0],
                            genotype=meas[1],
                            condition=meas[2],
                            light_intensity=meas[3],
                            compound=comp,
                        ),
                    ].to_numpy(),
                )

                axes[i, j].axhline(0, linestyle="--", c="k")

                # Annotation
                axes[i, 2].text(x=1.1, y=0.5, s=meas, transform=axes[i, 2].transAxes)

                if i == 0:
                    axes[i, j].set_title(comp)
            except KeyError:
                pass
    return fig, axes


### Fitting single datasets


def residuals(s, df, opt_weights):
    t, y = s.simulate(time_points=df.index)
    if t is None:
        return np.nan
    else:
        try:
            y = s.get_results_df().loc[:, df.columns]
            diff = (df - y) * opt_weights
        except:
            print("df", df)
            print("y", y)
            print("s", s.get_results_df().head())
            raise ValueError("Error in df or y")
        return np.mean((diff**2).to_numpy().flatten(), axis=None)


def parametrise_and_residuals(p, m, df, resid_kwargs, cur_model, parafun):
    s = parafun(p, m, cur_model)

    resid = residuals(s, df, **resid_kwargs)
    if resid is np.nan:
        print("MODEL FAILURE, parameters:\n", p)
    return resid


def minimise_modelresid(
    m, df, x0, resid_kwargs, cur_model, parafun, opt_kwargs={}, minfun=minimize
):
    return minfun(
        fun=parametrise_and_residuals,
        x0=x0,
        args=(m, df, resid_kwargs, cur_model, parafun),
        **opt_kwargs,
    )


def parametrise_and_residuals_scaled(p, m, df, resid_kwargs, cur_model, x0, parafun):
    p_scaled = p * x0
    s = parafun(p_scaled, m, cur_model)
    resid = residuals(s, df, **resid_kwargs)
    if resid is np.nan:
        print("MODEL FAILURE, parameters:\n", p)
    return resid


def scale_bounds(bounds, x0, scale):
    # Scale the vector of bounds according to the scaling of the parameters
    return [
        tuple([b * (scale / _x0) if b not in [0, None] else b for b in bound])
        for bound, _x0 in zip(bounds, x0)
    ]


def minimise_modelresid_scaled(
    m, df, x0, resid_kwargs, cur_model, parafun, opt_kwargs={}, minfun=minimize
):
    scale = 0.01

    if "bounds" in opt_kwargs:
        opt_kwargs = opt_kwargs.copy()
        opt_kwargs["bounds"] = scale_bounds(opt_kwargs["bounds"], x0, scale)

    if minfun is minimize:
        fit = minfun(
            fun=parametrise_and_residuals_scaled,
            x0=np.full(len(x0), scale),
            args=(m, df, resid_kwargs, cur_model, np.array(x0) / scale, parafun),
            **opt_kwargs,
        )
    else:
        if "bounds" not in opt_kwargs:
            raise ValueError("if minfun is not 'minimize', 'bounds' must be provided")
        scale = 0.01

        fit = minfun(
            func=parametrise_and_residuals_scaled,
            args=(m, df, resid_kwargs, cur_model, np.array(x0) / scale, parafun),
            **opt_kwargs,
        )
    fit.x = fit.x * np.array(x0) / scale
    return fit


def fit_model(
    df,
    m,
    start_vals,
    resid_kwargs,
    cur_model,
    opt_kwargs,
    parafun,
    fit_range=[None, None],
    fitfun=minimise_modelresid,
    minfun=minimize,
):
    # Either select a replicate or the mean of all
    if cur_model[-1] == "mean":
        df_data = (
            df.loc[
                fit_range[0] : fit_range[1],
                didx(*cur_model[:-1], replicate=slice(None), compound=["PC", "P700"]),
            ]
            .T.groupby("compound")
            .mean()
            .T
        )
    else:
        df_data = df.loc[
            fit_range[0] : fit_range[1], didx(*cur_model, compound=["PC", "P700"])
        ]
        df_data.columns = df_data.columns.get_level_values(-1)

    # Set the initial time to zero
    df_data = df_data.rename(lambda x: x - df_data.index[0])

    # Rename the data columns
    rename_map = {f"P700": "P700+", f"PC": "PC_ox"}

    df_data = df_data.rename(rename_map, axis=1)
    fit = fitfun(
        m=m,
        df=df_data,
        x0=list(start_vals.values()),
        resid_kwargs=resid_kwargs,
        cur_model=cur_model,
        parafun=parafun,
        opt_kwargs=opt_kwargs,
        minfun=minfun,
    )
    opt_param = {k: v for k, v in zip(start_vals.keys(), fit.x)}

    # Separately evaluate the fit (independently from resid_kwargs)
    opt_res = {}
    opt_res["success"] = fit.success
    opt_res["iterations"] = fit.nit
    opt_res["residuals"] = parametrise_and_residuals(
        p=list(opt_param.values()),
        m=m,
        df=df_data,
        resid_kwargs={"opt_weights": pd.Series({"PC_ox": 1, "P700+": 2})},
        cur_model=cur_model,
        parafun=parafun,
    )

    return fit, opt_param, opt_res


# Plot together with the data
def plot_model_and_data(
    m,
    fit,
    opt_param,
    opt_res,
    df,
    cur_model,
    plot_range,
    parafun,
    ax=None,
    legend=True,
    fittext=True,
    axlabels=True,
):
    # Simulate
    s = parafun(list(opt_param.values()), m, cur_model)
    t, y = s.simulate(np.diff(plot_range))

    if ax is None:
        fig, ax = plt.subplots()
    else:
        fig = ax.figure

    if cur_model[-1] == "mean":
        df_data = (
            df.loc[
                plot_range[0] : plot_range[1],
                didx(*cur_model[:-1], replicate=slice(None), compound=["PC", "P700"]),
            ]
            .T.groupby("compound")
            .mean()
            .T
        )
    else:
        df_data = df.loc[
            plot_range[0] : plot_range[1], didx(*cur_model, compound=["PC", "P700"])
        ]
        df_data.columns = df_data.columns.get_level_values(-1)

    ax.plot(df_data, label=["P700$^{+}$", "PC$_{ox}$"])
    ax.plot(
        t + plot_range[0],
        s.get_results_df(),
        label=["sim: PQH$_2$", "sim: PC$_{ox}$", "sim: P700$^{+}$"],
    )
    if legend:
        ax.legend()

    if fittext:
        # Put opt parameters in plot
        props = dict(boxstyle="round", facecolor="white", alpha=0.5)
        restext_fmt = f"%{np.max([len(x) for x in opt_param.keys()] + [9])}s: "
        restext = [(restext_fmt + "%.3f") % (k, v) for k, v in opt_param.items()]
        restext = "\n".join(restext)
        restext += "\n\n"
        restext += "\n".join(
            [
                (restext_fmt + "%s") % (k, v if k != "residuals" else "%.2e" % v)
                for k, v in opt_res.items()
            ]
        )

        ax.text(
            1.02,
            0.97,
            restext,
            transform=ax.transAxes,
            fontsize=10,
            verticalalignment="top",
            bbox=props,
            fontfamily="monospace",
        )

    if axlabels:
        ax.set_xlabel("Time [s]")
        ax.set_ylabel("Concentration [µM]")

    # msg = "SUCCESS" if fit.success else "FAILED"
    # msg += f" {fit.message}"
    # print(msg)

    return fig, ax


### Fitting multiple datasets with a single parameter set
def parametrise_and_residuals_allscaled(
    p, df, resid_kwargs, x0, models, p_keys, parafun
):
    resids = pd.Series({k: np.nan for k in list(models.keys())}, dtype="float64")
    p_scaled = p * x0

    for cur_model in models:
        cur_p = [
            v
            for k, v in zip(p_keys, p_scaled)
            if (not isinstance(k, tuple) or k[:-1] == cur_model)
        ]

        # Select the data
        if cur_model[-1] == "mean":
            cur_df = (
                df.loc[
                    :,
                    didx(
                        *cur_model[:-1], replicate=slice(None), compound=["PC", "P700"]
                    ),
                ]
                .T.groupby("compound")
                .mean()
                .T
            )
        else:
            cur_df = df.loc[:, didx(*cur_model, compound=["PC", "P700"])]
            cur_df.columns = cur_df.columns.get_level_values(-1)

        rename_map = {f"P700": "P700+", f"PC": "PC_ox"}
        cur_df = cur_df.rename(rename_map, axis=1)
        resids.loc[idx[cur_model]] = parametrise_and_residuals(
            p=cur_p,
            m=models[cur_model],
            df=cur_df,
            resid_kwargs=resid_kwargs,
            cur_model=cur_model,
            parafun=parafun,
        )

    return resids.mean()


def minimise_modelresid_allscaled(
    df, x0, models, resid_kwargs, parafun, opt_kwargs={}, minfun=minimize
):
    scale = 0.01

    if "bounds" in opt_kwargs:
        opt_kwargs = opt_kwargs.copy()
        opt_kwargs["bounds"] = scale_bounds(
            opt_kwargs["bounds"], list(x0.values()), scale
        )

    if minfun is minimize:
        fit = minfun(
            fun=parametrise_and_residuals_allscaled,
            x0=np.full(len(x0), scale),
            args=(
                df,
                resid_kwargs,
                np.array(list(x0.values())) / scale,
                models,
                list(x0.keys()),
                parafun,
            ),
            **opt_kwargs,
        )
    else:
        if "bounds" not in opt_kwargs:
            raise ValueError("if minfun is not 'minimize', 'bounds' must be provided")
        fit = minfun(
            func=parametrise_and_residuals_allscaled,
            args=(
                df,
                resid_kwargs,
                np.array(list(x0.values())) / scale,
                models,
                list(x0.keys()),
                parafun,
            ),
            **opt_kwargs,
        )

    fit.x = fit.x * np.array(list(x0.values())) / scale
    return fit


def fit_modelall(
    df,
    start_vals,
    models,
    resid_kwargs,
    opt_kwargs,
    parafun,
    fit_range=[None, None],
    fitfun=minimise_modelresid_allscaled,
    minfun=minimize,
):
    # Prepare the data
    # df_data = df.loc[plot_range[0]:plot_range[1],[f"{cur_model}_P700+/rel.", f"{cur_model}_PC_ox/rel."]]
    df_data = df.loc[fit_range[0] : fit_range[1], :]
    df_data = df_data.rename(lambda x: x - df_data.index[0])

    fit = fitfun(
        df=df_data,
        x0=start_vals,
        models=models,
        resid_kwargs=resid_kwargs,
        parafun=parafun,
        opt_kwargs=opt_kwargs,
        minfun=minfun,
    )
    opt_param = {k: v for k, v in zip(start_vals.keys(), fit.x)}

    # Separately evaluate the fit (independently from resid_kwargs)
    opt_res = {}
    opt_res["success"] = fit.success
    opt_res["iterations"] = fit.nit
    opt_res["residuals"] = parametrise_and_residuals_allscaled(
        p=list(opt_param.values()),
        df=df_data,
        resid_kwargs={"opt_weights": pd.Series({"PC_ox": 1, "P700+": 2})},
        x0=1,
        models=models,
        p_keys=list(start_vals.keys()),
        parafun=parafun,
    )

    return fit, opt_param, opt_res


# Plot together with the data
def plot_model_and_data(
    m,
    fit,
    opt_param,
    opt_res,
    df,
    cur_model,
    plot_range,
    parafun,
    ax=None,
    legend=True,
    fittext=True,
    axlabels=True,
):  # , colors=plot_colors["compounds"]):
    # Simulate
    s = parafun(list(opt_param.values()), m, cur_model)
    t, y = s.simulate(np.diff(plot_range))

    if ax is None:
        fig, ax = plt.subplots()
    else:
        fig = ax.figure

    if cur_model[-1] == "mean":
        df_data = (
            df.loc[
                plot_range[0] : plot_range[1],
                didx(*cur_model[:-1], replicate=slice(None), compound=["PC", "P700"]),
            ]
            .T.groupby("compound")
            .mean()
            .T
        )
    else:
        df_data = df.loc[
            plot_range[0] : plot_range[1], didx(*cur_model, compound=["PC", "P700"])
        ]
        df_data.columns = df_data.columns.get_level_values(-1)

    # Plot the data first
    ax.plot(df_data, label=["P700$^{+}$", "PC$_{ox}$"])
    ax.plot(
        t + plot_range[0],
        s.get_results_df(),
        label=["sim: PQH$_2$", "sim: PC$_{ox}$", "sim: P700$^{+}$"],
    )
    if legend:
        ax.legend()

    if fittext:
        # Put opt parameters in plot
        props = dict(boxstyle="round", facecolor="white", alpha=0.5)
        restext_fmt = f"%{np.max([len(x) for x in opt_param.keys()] + [9])}s: "
        restext = [(restext_fmt + "%.3f") % (k, v) for k, v in opt_param.items()]
        restext = "\n".join(restext)
        restext += "\n\n"
        restext += "\n".join(
            [
                (restext_fmt + "%s") % (k, v if k != "residuals" else "%.2e" % v)
                for k, v in opt_res.items()
            ]
        )

        ax.text(
            1.02,
            0.97,
            restext,
            transform=ax.transAxes,
            fontsize=10,
            verticalalignment="top",
            bbox=props,
            fontfamily="monospace",
        )

    if axlabels:
        ax.set_xlabel("Time [s]")
        ax.set_ylabel("Concentration [µM]")

    return fig, ax


def plot_model_and_dataall(
    fit,
    opt_param,
    opt_res,
    df,
    models,
    plot_range,
    parafun,
    fit_range=[None, None],
    insert=True,
    plot_range2=None,
):
    fig, axes = plt.subplots(len(models), figsize=(10, 25))

    for i, cur_model in enumerate(models):

        cur_p = {
            (k[-1] if isinstance(k, tuple) else k): v
            for k, v in opt_param.items()
            if (not isinstance(k, tuple) or k[:-1] == cur_model)
        }

        # Select the data for the current plot to calculate the individual residuals
        if cur_model[-1] == "mean":
            cur_df = (
                df.loc[
                    fit_range[0] : fit_range[1],
                    didx(
                        *cur_model[:-1], replicate=slice(None), compound=["PC", "P700"]
                    ),
                ]
                .T.groupby("compound")
                .mean()
                .T
            )
        else:
            cur_df = df.loc[
                fit_range[0] : fit_range[1], didx(*cur_model, compound=["PC", "P700"])
            ]
            cur_df.columns = cur_df.columns.get_level_values(-1)

        rename_map = {f"P700": "P700+", f"PC": "PC_ox"}
        cur_df = cur_df.rename(rename_map, axis=1)

        # Calculate the residuals
        cur_opt_res = opt_res.copy()
        cur_opt_res["residuals"] = parametrise_and_residuals(
            p=list(cur_p.values()),
            m=models[cur_model],
            df=cur_df,
            resid_kwargs={"opt_weights": pd.Series({"PC_ox": 1, "P700+": 2})},
            cur_model=cur_model,
            parafun=parafun,
        )

        # Plot together with the data
        fig, ax = plot_model_and_data(
            m=models[cur_model],
            fit=fit,
            opt_param=cur_p,
            opt_res=cur_opt_res,
            df=df,
            cur_model=cur_model,
            plot_range=plot_range,
            parafun=parafun,
            ax=axes[i],
        )
        if insert and (plot_range2 is not None):
            ax2 = ax.inset_axes([0.3, 0.5, 0.45, 0.45], transform=ax.transAxes)
            fig, ax2 = plot_model_and_data(
                m=models[cur_model],
                fit=fit,
                opt_param=cur_p,
                opt_res=cur_opt_res,
                df=df,
                cur_model=cur_model,
                plot_range=plot_range2,
                parafun=parafun,
                ax=ax2,
                legend=False,
                fittext=False,
                axlabels=False,
            )
    return fig, axes


def add_numbers(a: int, b: Any) -> int:
    return a + b


a: Any
