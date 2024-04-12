from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

idx = pd.IndexSlice

# Generate an index with default values for unstated-fields
def didx(
    experiment=slice(None),
    genotype=slice(None),
    condition=slice(None),
    light_intensity=slice(None),
    replicate=slice(None),
    compound=slice(None),
):
    res = [
        x
        for x in [experiment, genotype, condition, light_intensity, replicate, compound]
        if x is not None
    ]
    return idx[*res]


# Save figures with a timestamp
def savefig_dated(fig, name, type=None, path="out", format="%Y%m%d%H%M", **kwargs):
    """Save a figure with the current date as prefix

    Args:
        fig (matplotlib.figure.Figure): The figure to be saved
        path (str): The folder path the fig should be saved to including
        name (str): The name the figure should be saved to excluding the prefix
    """
    # Create the path
    now = datetime.now().strftime(format)

    if type is None:
        # Save the figure
        fullpath = f"{path}/{now}_{name}"
        fig.savefig(fullpath, **kwargs)
    elif isinstance(type, list):
        for _type in type:
            fullpath = f"{path}/{now}_{name}.{_type}"

            # Save the figure
            fig.savefig(fullpath, **kwargs)
    else:
        raise ValueError("type should be a list of image types as strings")


# Plot a subset of the data
def plot_sub(df, sub=None, index=didx()):
    if sub is not None:
        df_sub = df.loc[sub[0] : sub[1]]
    else:
        df_sub = df

    df_sub = df_sub.loc[:, index]

    measurement_conditions = (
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
