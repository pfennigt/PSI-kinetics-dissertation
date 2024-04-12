from datetime import datetime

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
