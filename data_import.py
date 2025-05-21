# %%
import re
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from warnings import warn
from collections import defaultdict

idx = pd.IndexSlice

from common_functions import didx

# Common functions


def select_Multiindex_from_string(select):
    select = select.split(";")
    return idx[*[x if len(x) > 0 else slice(None) for x in select]]


## Settings
# Path to data
DATA_PATH = Path("./data/")

experiment_index = pd.read_csv(DATA_PATH / "experiments.csv")

# Setting for nulling the maximal values
null_maximal_values = False

# Set plot colors
plot_colors = {
    "genotypes": {"WT": "black", "cpc": "green", "ox": "blue", "D1D2": "red"},
    "light conditions": {"AL": "black", "BL": "blue", "FR": "firebrick"},
    "compounds": {
        "P700": {
            "data": "blue",
            "simulation": "purple",
        },
        "PC": {
            "data": "orange",
            "simulation": "red",
        },
        "PQ": {"simulation": "green"},
    },
}

plot_colors["compounds"]["P700+"] = plot_colors["compounds"]["P700"]
plot_colors["compounds"]["PC_ox"] = plot_colors["compounds"]["P700"]

# plot_labels = {
#     "compounds": {
#         "P700": "",
#         "PC": "",
#         "PQ": "",
#         "b6f": "",
#     }
# }

plot_colors["compounds"]["P700+"] = plot_colors["compounds"]["P700"]
plot_colors["compounds"]["PC_ox"] = plot_colors["compounds"]["P700"]

# Data loading

#####################################
###### Original data
#####################################

# Get the light intensities
intens = pd.read_excel(
    DATA_PATH / "20220830_original/Lightintensities.xlsx",
    header=None,
    names=["AL", "light_intensity"],
)
intens.loc[:, "AL"] = ["AL" + "{:02d}".format(int(x)) for x in intens.loc[:, "AL"]]
intens = intens.set_index("AL").loc[:, "light_intensity"]

## Import the original data
orig_data = pd.read_excel(
    DATA_PATH / "20220830_original/WT 50x 190613.xlsx", header=None
)

# Make a new multiindex for the original data
light = orig_data.iloc[0, 1:].replace("^[^0-9]*([0-9]+)$", "\\1", regex=True)
compound = orig_data.iloc[1, 1:].str.removesuffix("-MT-Neu rel.")

ind = pd.MultiIndex.from_arrays(
    [
        ["original"] * len(light),
        ["WT"] * len(light),
        ["AL"] * len(light),
        light,
        ["rep1"] * len(light),
        compound,
    ]
)

# Remove the original column headers and set time as the index
orig_data = orig_data.iloc[2:,]
orig_data = orig_data.dropna(how="any", axis=0)
orig_data = orig_data.set_index(0)
orig_data.index.name = "time"

# Set the time of light off as t=0
orig_data.index = (orig_data.index - 9).astype(float).round(3)

# Set the new column multiindex
orig_data.columns = ind


## Substract the drift of the old data
def subtract_drift_new(df):
    """Subtract the drift in zero-level that can be observed between beginning and end of the experiment.

    Args:
        df (_type_): _description_
    """

    def fit_drift(df, fulltime):
        res = pd.DataFrame(0, index=fulltime, columns=df.columns)

        for col in df:
            dat = df.loc[:, col]

            lm = LinearRegression(fit_intercept=True)
            time = drift_data.index

            lm.fit(time.to_numpy().reshape(-1, 1), dat.to_numpy().reshape(-1, 1))
            res.loc[:, col] = lm.predict(fulltime.reshape(-1, 1))

        return res

    # Drift subtraction according to Jens
    drift_data = pd.concat((df.loc[:0.8, :], df.loc[11:, :]))
    drift_fit = fit_drift(drift_data, df.index.to_numpy())

    df = df - drift_fit
    return df


# Correct the drift of the old data
orig_data = subtract_drift_new(orig_data)

#####################################
###### 2023 Data
#####################################


def get_sample_info_from_name(name):
    # Split the string of sample information into toe separate fields
    if re.search("-", name):
        geno, rep, cond = re.sub(
            "([a-zA-Z0-9]+)-([0-9]+)([a-zA-Z]+)", r"\1_\2_\3", name
        ).split("_")
    else:
        geno, rep, cond = re.sub(
            "([a-zA-Z]+)([0-9]+)([a-zA-Z]+)", r"\1_\2_\3", name
        ).split("_")

    return geno, cond, rep


# Get the sample and protocol metadata
meta_s = pd.read_csv(DATA_PATH / "sample_metadata.csv", skiprows=2)
meta_p = pd.read_csv(DATA_PATH / "protocol_metadata.csv")

# Time T=0 is shifted to light off
meta_p.loc[:, ["start", "end"]] = meta_p.loc[:, ["start", "end"]] - 1

# Read the experimentally measured maximal values
_max_values = pd.read_csv(DATA_PATH / "maximal_values.csv")

max_values = []

# Iterate through the rows and save the maximal values with the correct index
for i, row in _max_values.iterrows():
    geno, cond, rep = get_sample_info_from_name(row["Sample"])
    ind = pd.MultiIndex.from_arrays(
        [[row["Experiment"]], [geno], [cond], ["all"], ["rep" + rep], [row["Compound"]]]
    )
    _df = pd.Series(row["Average_max_value"], index=ind)

    max_values.append(_df)
max_values = pd.concat(max_values)

# Read the data file names
data_folders = experiment_index.loc[experiment_index["Measurement_type"] == 2, "Folder"]

_data = []

# Read the new data files
# Iterate through the folders containing the data to determine the light conditions (assuming all increase)
for i, data_folder in enumerate(data_folders):
    file_paths = sorted(list((DATA_PATH / data_folder).glob("*/*.CSV")))
    
    # Counter to facilitate counting the files per folder and assigning a light intensity
    file_counter = defaultdict(lambda:0)

    for j, file_path in enumerate(file_paths):
        # Read file and select correct columns
        _df = pd.read_csv(file_path, sep=";", skiprows=1)
        _df = _df.loc[
            :,
            _df.columns[
                _df.columns.str.startswith(("time", "PC", "P700", "Fd"))
            ].sort_values(),
        ]
        _df.columns = ["Fd", "P700", "PC", "time"]
        _df = _df.set_index("time")

        # Set the time of light off as t=0
        _df.index = (_df.index - 1).astype(float).round(3)

        # Make a new index
        exp = file_path.parents[1].name

        geno, cond, rep = get_sample_info_from_name(file_path.parents[0].name)

        # The light intensity information is not given, take the file number for now
        light = str(file_counter[file_path.parent])
        file_counter[file_path.parent]+=1

        ind = pd.MultiIndex.from_product(
            [[exp], [geno], [cond], [light], ["rep" + rep], ["Fd", "P700", "PC"]],
            names=[
                "experiment",
                "genotype",
                "light",
                "intensity",
                "replicate",
                "compound",
            ],
        )
        _df.columns = ind
        _data.append(_df)

df = pd.concat(_data, axis=1)

# Null the data to the end of the dark phase (Method by Jens)
for light_condition in ["AL", "FR", "BL"]:
    # Get the time in the protocol where the dark phase ends and determine the mean values there
    dark_end = meta_p.loc[
        np.logical_and(
            meta_p["light_condition"] == light_condition, meta_p["light_on"] == False
        ),
        "end",
    ].iloc[0]
    mean_dark_end = df.loc[
        (dark_end - 0.5) : (dark_end - 0.05), didx(condition=light_condition)
    ].mean()

    # Subtract these values to null
    df.loc[:, didx(condition=light_condition)] = (
        df.loc[:, didx(condition=light_condition)] - mean_dark_end
    )

    # Also null the max values
    if null_maximal_values:
        # Determine the mean nulling values to be used with the max
        max_values_null = (
            mean_dark_end.loc[didx(compound=["PC", "P700"])]
            .groupby(["experiment", "genotype", "light", "replicate", "compound"])
            .mean()
        )

        max_values_null.index = pd.concat(
            [max_values_null], keys=["all"]
        ).index.reorder_levels([1, 2, 3, 0, 4, 5])
        max_values_null.index.names = max_values.index.names

        # Subtract the nulling value from the max value
        max_values.loc[didx(condition=[light_condition], light_intensity="all")] = (
            max_values.loc[didx(condition=[light_condition], light_intensity="all")]
            - max_values_null
        )

# Warn if maximal valeus were nulled
if null_maximal_values:
    print(f"Maximal values were nulled (average: {mean_dark_end.mean()})")


# Test that the max values are indeed maximal anywhere
df_max = (
    df.loc[:, didx(compound=["P700", "PC"])]
    .T.groupby(["experiment", "genotype", "light", "replicate", "compound"])
    .max()
    .max(axis=1)
    .sort_index()
)

_max_values = max_values.copy()
_max_values.index = max_values.index.droplevel(3)
_max_values.index.names = df_max.index.names
_max_values = _max_values.sort_index()

if (_max_values < df_max).any():
    warn(f"{(_max_values < df_max).sum()} samples exceed their measured maximal value")


# Exclude measurements that are tagged in the sample metadata
for exclusion in meta_s.loc[meta_s.loc[:, "type"] == "exclusion", :].iterrows():
    df = df.drop(
        df.loc[:, select_Multiindex_from_string(exclusion[1]["index"])].columns, axis=1
    )

# Sort the column index
df = df.T.sort_index().T


#####################################
###### Oxygen data
#####################################

oxy = pd.read_csv("data/oxygen_production.csv", header=[0, 1, 2], index_col=[0, 1])

#####################################
###### FR experiment
#####################################

FRfile = "data/20241119_FRexperiment/20241119_FRexperiment.xlsx"

_counter = defaultdict(lambda: 0)
_data = []
for i in range(len(pd.ExcelFile(FRfile).sheet_names)):
    file_path = Path(FRfile)
    _light = str(pd.read_excel(file_path, header=None, sheet_name=i).iloc[0, 2])

    _df = pd.read_excel(file_path, skiprows=1, sheet_name=i)

    _df = _df.loc[
        :,
        _df.columns[
            _df.columns.str.startswith(("time", "PC", "P700", "Fd"))
        ].sort_values(),
    ]
    _df.columns = ["Fd", "P700", "PC", "time"]
    _df = _df.set_index("time")

    # Set the time of light off as t=0
    _df.index = (_df.index - 1).astype(float).round(3)

    # Make a new index
    exp = file_path.parents[0].name

    ind = pd.MultiIndex.from_product(
        [
            [exp],
            ["cpc"],
            [_light[:2]],
            [_light[2:]],
            ["rep" + str(_counter[_light])],
            ["Fd", "P700", "PC"],
        ],
        names=[
            "experiment",
            "genotype",
            "light",
            "intensity",
            "replicate",
            "compound",
        ],
    )
    _counter[_light] += 1

    _df.columns = ind

    _data.append(_df)

# Add to data object
df = pd.concat([df] + _data, axis=1)


# Zero the data to the last 100 ms of the dark phase
df.loc[:, didx("20241119_FRexperiment")] = df.loc[:, didx("20241119_FRexperiment")] - df.loc[:, didx("20241119_FRexperiment")] .loc[6.9:7,:].mean(axis=0)

# Convert the data into concentrations
# According to J. Appel the rescale factors to µM are 0.064 (P700) and 0.254 (PC)
rescale_columns = {
    "PC": {"which": didx(compound=["PC"]), "value": 0.254},  # [µM AU^-1]
    "P700": {"which": didx(compound=["P700"]), "value": 0.064},  # [µM AU^-1]
}

for i in rescale_columns:
    df.loc[:, rescale_columns[i]["which"]] = (
        df.loc[:, rescale_columns[i]["which"]] * rescale_columns[i]["value"]
    )
    max_values.loc[rescale_columns[i]["which"]] = (
        max_values.loc[rescale_columns[i]["which"]] * rescale_columns[i]["value"]
    )

# Convert the intracellular concentrations to intra-thlakoidal
# Conversion factor: 4890 µM (Thylakoid) / µM (Cell)
# df.loc[:, didx(compound=["PC", "P700"])] = df.loc[:, didx(compound=["PC", "P700"])] * 4890 # [µM / µM]

# max_values.loc[didx(compound=["PC", "P700"])] = max_values.loc[didx(compound=["PC", "P700"])] * 4890 # [µM / µM]


# Sort the index
df = df.T.sort_index().T