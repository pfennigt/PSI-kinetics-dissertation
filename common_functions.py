from datetime import datetime
from typing import Any, Protocol

import matplotlib as mpl
from matplotlib.axes import Axes
from matplotlib.figure import Figure
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pandas.core.indexing import _IndexSlice
from scipy.optimize import minimize

from pathlib import Path

from sympy import Symbol, Expr

from mxlpy import Model, Simulator

from functools import lru_cache
from static_frame import FrameHE, SeriesHE

import pebble
# from tqdm.auto import tqdm
from functools import partial
from concurrent.futures import TimeoutError
from os import cpu_count

fig: Figure
ax: Axes

idx: _IndexSlice = pd.IndexSlice

# Import the data params
# Parameters estimated for each data set
data_params = pd.read_csv(Path("results/data_params.csv"), index_col=0, header=list(range(5)))

# Parameters estimated across parameters
common_params = pd.read_csv(Path("results/common_params.csv"), index_col=0, header=0).iloc[:,0]

# Define the get_data_params function
def _as_float(x):
    if isinstance(x, (float, int, np.int64, np.int32)):
        return float(x)
    elif isinstance(x, pd.Series):
        if len(x)==1:
            return float(x.iloc[0])
        else:
            raise ValueError(f"x is a pd.Series with length {len(x)}")
    else:
        raise ValueError(f"x has an unexpected type {type(x)}")

def get_data_params(key, index, data_params=data_params):
    # Function for getting the data params and defaulting to using mean values if none is found
    if not isinstance(index, tuple):
        raise ValueError(f"index must be a tube generated from idx, not {type(index)}")

    # Try getting the requested value
    try:
        res = _as_float(data_params.loc[key, index])

        if not isinstance(res, float):
            raise ValueError(f"lookup value has the wrong type {type(res)}: {res}")

        if np.isnan(res):
            # If the values couldn't be calculated, try getting the mean across all replicates
            index = idx[*index[:-1], "mean"]

            res = data_params.loc[key, index]
            if np.isnan(res):
                # If the mean across the replicates isn't available, use the mean across all light intensities
                index = idx[*index[:-2], "mean", "mean"]
                res = data_params.loc[key, index]
                if not np.isnan(res):
                    return res
                else:
                    raise ValueError("no data_params with the requested key could be found")
            else:
                return res
        else:
            return res
    except KeyError as e:
        print(f"requested key {e} not found at the required index position")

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

# Defining a model
_empty_index = pd.MultiIndex(
    levels=[[],[],[],[],[],[]],
    codes=[[],[],[],[],[],[]],
    names=['experiment', 'genotype', 'light', 'intensity', 'replicate', 'parameter'], 
    )

class KLASmodel():
    def __init__(self, model_indices):
        self.model = Model()
        self.elements = {
            "common": {
                "fixed_parameters": pd.Series(),
                "fixed_initial_concentrations": pd.Series(),
                "varied_parameters": pd.Series(),
                "varied_initial_concentrations": pd.Series(),
                "derived_initial_concentrations": pd.Series(),
            },
            "data-dependent": {
                "fixed_parameters": pd.Series(index=_empty_index),
                "fixed_initial_concentrations": pd.Series(index=_empty_index),
                "varied_parameters": pd.Series(index=_empty_index),
                "varied_initial_concentrations": pd.Series(index=_empty_index),
                "derived_initial_concentrations": pd.Series(index=_empty_index),
            }
        }
        self.parameterisation_elements: dict | None = None
        self.parsed_elements: pd.DataFrame | None = None

        if isinstance(model_indices, tuple):
            model_indices = [model_indices]
        self.model_indices = model_indices

# Order in which the element types should be parsed by the optimisation function
_parse_order={
    "element_type": ["common", "data-dependent"],
    "varied": ["varied_parameters", "varied_initial_concentrations"],
    "fixed": ["fixed_parameters", "fixed_initial_concentrations"],
    "derived": ["derived_initial_concentrations"],
}

def set_element_names(klas_model:KLASmodel):
    # Set parsed_elements as a dict
    klas_model.parameterisation_elements = {}

    # Get the types of elements that the model needs for parameterisation
    for elem_variation in ["varied", "fixed", "derived"]:
        # Set the order in which the elements of a model should be parsed and are expected to be parsed

        _element_names = []
        _element_categories = []

        for elem_type in _parse_order["element_type"]:
            for elem in _parse_order[elem_variation]:
                if elem_type == "common":
                    _names = list(klas_model.elements["common"][elem].index)
                elif elem_type == "data-dependent":
                    _names = list(set(klas_model.elements["data-dependent"][elem].index.get_level_values(-1)))
                if len(_names) > 0:
                    _element_names.extend(pd.MultiIndex.from_product([[elem_type], [elem], _names]))
                    _element_categories.extend(np.repeat("_".join(elem.split("_")[1:]), len(_names)))

        # If elemets from the respective category were found, add them to parameterisation_elements
        if len(_element_names)>0:
            klas_model.parameterisation_elements[elem_variation] = pd.Series(
                _element_categories,
                pd.MultiIndex.from_tuples(_element_names)
            )
        # Otherwise add an empty list
        else:
            klas_model.parameterisation_elements[elem_variation] = pd.Series([])
    
    # Set the expected identity of parameters being parsed
    _parsed_element_data_index = []
    _parsed_element_types = []
    _parsed_element_names = []

    for (elem_type, elem, param), total_type in klas_model.parameterisation_elements["varied"].items():
        if elem_type == "common":
            _parsed_element_data_index.append(None)
            _parsed_element_types.append(elem)
            _parsed_element_names.append(param)
        else:
            _data_index = klas_model.elements[elem_type][elem].loc[idx[:,:,:,:,:,param]].index
            _parsed_element_data_index.extend(list(_data_index))
            _parsed_element_types.extend(np.repeat(elem, len(_data_index)))
            _parsed_element_names.extend(np.repeat(param, len(_data_index)))

    # Set the identity of the parsed elements
    klas_model.parsed_elements = pd.DataFrame({
        "data_index": _parsed_element_data_index,
        "element_type": _parsed_element_types,
        "element_name": _parsed_element_names
        })
    
def get_elements(klas_model:KLASmodel, current_model_index, elem_variation=None, as_series=False):
    if elem_variation is None:
        raise ValueError("Please provide the elem_variation as either 'fixed' or 'varied'")

    if klas_model.parameterisation_elements is None:
        raise RuntimeError("please use set_element_names on this model first")
    # Get the elements of a klas model in the expected order
    elements = []

    for (elem_type, elem, param), total_type in klas_model.parameterisation_elements[elem_variation].items():
        if elem_type == "common":
            elements.append(klas_model.elements["common"][elem][param])
        elif elem_type == "data-dependent":
            elements.append(klas_model.elements["data-dependent"][elem][idx[*current_model_index,param]])

    if as_series:
        return pd.Series(elements, klas_model.parameterisation_elements[elem_variation].index.get_level_values(-1))
    else:
        return elements

def _make_startvalue_index(klas_model):
    data_index = klas_model.parsed_elements["data_index"].copy()
    data_index.loc[data_index.isnull()] = [tuple(np.repeat(None, 5)) for i in range(sum(data_index.isnull()))]

    _index = pd.DataFrame(klas_model.parsed_elements["element_name"].to_numpy(), index=pd.MultiIndex.from_tuples(data_index))
    return _index.set_index(0, append=True).index

def get_start_values(klas_model:KLASmodel):
    elements = []

    for i, (data_index, element_type, element_name) in klas_model.parsed_elements.iterrows():
        # If the data_index entry is None, the element is common
        if data_index is None:
            elements.append(klas_model.elements['common'][element_type][element_name])
        else:
            elements.append(klas_model.elements['data-dependent'][element_type].loc[*data_index,element_name])

    return pd.Series(elements, index=_make_startvalue_index(klas_model))

def subset_parsed_values():
    pass

def evaluate_varied_parameter(value, element_type, current_model_index=None):
    # Evaluate the value of a variad parameter that might include symbols

    # If the value doesn't include symbols, return it
    if isinstance(value, (int,float,np.integer, np.floating)):
        return "common", value
    # If the value includes symbols, find them in hte data_params and evaluate the value
    elif isinstance(value, (Symbol, Expr)):
        # Check that all symbols are taken from data_params if no derived initial concentration is used
        if element_type not in ["derived_initial_concentrations"]:
            if not np.all([x.name.startswith("data_params:") for x in list(value.free_symbols)]):
                raise ValueError(f"Error evaluating {value}: All symbols used for element definition must reference data_params if not defining 'derived_initial_concentrations'.")
            else:
                _symbols = {symb: get_data_params(symb.name.removeprefix("data_params:"), current_model_index) for symb in list(value.free_symbols)}
        else:
            _symbols = {symb: get_data_params(symb.name.removeprefix("data_params:"), current_model_index) for symb in list(value.free_symbols) if symb.name.startswith("data_params:")}

            data_dependent_bool = np.any([x.name.startswith("data_params:") for x in list(value.free_symbols)])
            data_dependent = "data-dependent" if data_dependent_bool else "common"
            return data_dependent, value.subs(_symbols)
        return "data-dependent", float(value.evalf(subs=_symbols))
    else:
        raise ValueError(f"unknown value type: {type(value)}")
        

def _add_possibly_varied_element(klas_model:KLASmodel, name, value, element_type, force_data_dependent=False):
    # Add a parameter or initial concentration that may include symbols
    if len(klas_model.model_indices) == 1:
        current_model_index = klas_model.model_indices[0]
    if len(klas_model.model_indices) > 1:
        current_model_index = None
        all_model_indexes = klas_model.model_indices

    # If the value doesn't include symbols, add it to the appropriate parameters dict
    if isinstance(value, (int,float,np.integer, np.floating)) and not force_data_dependent:
        # If the element is a parameter, add it to the model
        if element_type in ["varied_parameters",  "fixed_parameters"]:
            klas_model.model.add_parameter(name, value)
        klas_model.elements["common"][element_type][name] = value
        return klas_model
    
    # If the value includes symbols, find them in the data_params and evaluate the value
    elif isinstance(value, (Symbol, Expr)) or force_data_dependent:
        if current_model_index is not None:
            data_dependency, val = evaluate_varied_parameter(value, element_type, current_model_index)
            if element_type in ["varied_parameters",  "fixed_parameters"]:
                klas_model.model.add_parameter(name, val)
            
            if data_dependency == "data-dependent" or force_data_dependent:
                klas_model.elements["data-dependent"][element_type][idx[*current_model_index, name]] = val
            else:
                klas_model.elements["common"][element_type][name] = val
            return klas_model
        # If the value should be evaluated for multiple models, add each one to the parameters
        elif all_model_indexes is not None:
            for i, current_model_index in enumerate(all_model_indexes):
                data_dependency, val = evaluate_varied_parameter(value, element_type, current_model_index)
                if data_dependency == "data-dependent" or force_data_dependent:
                    klas_model.elements["data-dependent"][element_type][idx[*current_model_index, name]] = val
                else:
                    klas_model.elements["common"][element_type][name] = val
                # If the element is a parameter, add it to the model, exemplary with the first value
                if i==0 and element_type in ["varied_parameters",  "fixed_parameters"]:
                    klas_model.model.add_parameter(name, val)
            return klas_model
        else:
            raise ValueError("either the index for the current model or all models must be provided")
    else:
        raise ValueError(f"unknown value type: {type(value)}")

# Functions to add parameters and initial values
def add_varied_parameter(klas_model, name, value, current_model_index=None, all_model_indexes=None, force_data_dependent=False):
    return _add_possibly_varied_element(klas_model, name, value, "varied_parameters", force_data_dependent=force_data_dependent)

def add_varied_initial_concentration(klas_model, name, value, current_model_index=None, all_model_indexes=None, force_data_dependent=False):
    return _add_possibly_varied_element(klas_model, name, value, "varied_initial_concentrations", force_data_dependent=force_data_dependent)

def add_fixed_parameter(klas_model, name, value, current_model_index=None, all_model_indexes=None, force_data_dependent=False):
    return _add_possibly_varied_element(klas_model, name, value, "fixed_parameters", force_data_dependent=force_data_dependent)

def add_fixed_initial_concentration(klas_model, name, value, current_model_index=None, all_model_indexes=None, force_data_dependent=False):
    return _add_possibly_varied_element(klas_model, name, value, "fixed_initial_concentrations", force_data_dependent=force_data_dependent)

def add_derived_initial_concentration(klas_model, name, value, current_model_index=None, all_model_indexes=None, force_data_dependent=False):
    return _add_possibly_varied_element(klas_model, name, value, "derived_initial_concentrations", force_data_dependent=force_data_dependent)

# Parameterise and initialise a model given a list of new elements
def parameterise_model(p, klas_model:KLASmodel, current_model_index, data_params=data_params, return_model=False):
    # Copy the model to modify
    m = klas_model.model #.copy()

    # Make sure that set_elements was run previously
    if klas_model.parameterisation_elements is None:
        raise ValueError("please set the element names first")

    # Get the parsed elements and annotate them
    if len(klas_model.parameterisation_elements["varied"]) == 0:
        raise ValueError("no elements were designated to be varied during model creation")

    parsed_elements = pd.Series(p, index=klas_model.parameterisation_elements["varied"].index.get_level_values(-1))

    # Split the parsed elements into parameters and initial concentrations
    parsed_parameters = parsed_elements[klas_model.parameterisation_elements["varied"].values == "parameters"]
    parsed_initial_concentrations = parsed_elements[klas_model.parameterisation_elements["varied"].values == "initial_concentrations"]

    # Get the fixed initial concentrations
    _fixed_elements = get_elements(klas_model, current_model_index, "fixed")
    if len(_fixed_elements) >0:
        fixed_elements = pd.Series(
            _fixed_elements,
            index=klas_model.parameterisation_elements["fixed"].index.get_level_values(-1)
        )
        fixed_parameters = fixed_elements[klas_model.parameterisation_elements["fixed"].values == "parameters"]
        fixed_initial_concentrations = fixed_elements[klas_model.parameterisation_elements["fixed"].values == "initial_concentrations"]
    else:
        fixed_parameters = fixed_initial_concentrations = None

    # Set all parameters to update
    parameters = pd.concat([fixed_parameters, parsed_parameters])

    _derived_elements = get_elements(klas_model, current_model_index, "derived")
    if len(_derived_elements)>0:
        # Get the derived initial concentrations and evaluate them
        derived_elements = pd.Series(
            _derived_elements,
            index=klas_model.parameterisation_elements["derived"].index.get_level_values(-1)
        )
        derived_initial_concentrations = derived_elements[klas_model.parameterisation_elements["derived"].values == "initial_concentrations"]

        # Evaluate each derived initial concentration
        for nam in derived_initial_concentrations.index:
            try:
                _symbols = {symb: parameters[symb.name] for symb in list(derived_initial_concentrations[nam].free_symbols)}
                derived_initial_concentrations[nam] = derived_initial_concentrations[nam].evalf(subs=_symbols)
            except KeyError as e:
                raise KeyError(f"The derived initial concentration {nam} requires a parameter that is not defined:\n{e}")
    else:
        derived_initial_concentrations = None

    # Set all initial concentrations
    initial_concentrations = pd.concat([fixed_initial_concentrations, parsed_initial_concentrations, derived_initial_concentrations])

    # Update the model with the parsed parameters
    m.update_parameters(parameters.to_dict())

    # Add the new initial conditions
    m.update_variables(initial_concentrations.to_dict())

    if return_model:
        return m

    # Initialise the simulator
    s=Simulator(m)

    return s

### Fitting single datasets

# Simulate protocols of parameters
def simulate_protocol_with_timepoints(s, df, protocol):
    all_t_ends = [0] + list(protocol.index)
    for i, (t_end, params) in enumerate(protocol.iterrows()):
        cur_timepoints = pd.Series(df.index, index=df.index).loc[all_t_ends[i]:all_t_ends[i+1]]

        # If the final time point of the simulation is not in the data's time points, add it for the simulation
        # Later, the results will be indexed with the data indexes so these time points will be excluded

        if cur_timepoints.iloc[-1] != all_t_ends[i+1]:
            cur_timepoints  = pd.concat([cur_timepoints, pd.Series(all_t_ends[i+1],index=[all_t_ends[i+1]])])# TODO

        s.update_parameters(params.to_dict())

        s.integrator.atol=1e-4
        s.integrator.rtol=1e-4

        res = s.simulate_time_course(time_points=cur_timepoints.to_numpy()).get_result()
        if res is None:
            return s, None
    return s, res

def residuals(s, df, opt_weights, time_weights=None, protocol:pd.DataFrame|None=None):
    if protocol is None:
        res = s.simulate_time_course(time_points=df.index).get_result()
    else:
        s, res = simulate_protocol_with_timepoints(s, df, protocol)

    if res is None:
        return np.nan
    else:
        try:
            variables, _ = res
            y = variables.loc[df.index, df.columns]
            diff = (df - y) * opt_weights
        except:
            print("df", df, df.dtypes)
            print("y", y, y.dtypes)
            print("s", s.get_result().head())
            raise ValueError("Error in df or y")
        
        # Modify the residuals
        res = diff**2

        if time_weights is not None:
            for start, end, weight in time_weights:
                res.loc[start: end, :] *= weight

        return np.mean(res.to_numpy().flatten(), axis=None)

def parametrise_and_residuals(p, klas_model, df, resid_kwargs, current_model_index):
    _p = tuple(p)
    _df = FrameHE.from_pandas(df)
    _opt_weights=SeriesHE.from_pandas(resid_kwargs["opt_weights"])
    time_weights = resid_kwargs.get("time_weights")

    _protocol = resid_kwargs.get("protocol")
    if _protocol is not None:
        _protocol = FrameHE.from_pandas(_protocol)

    return _parametrise_and_residuals(_p, klas_model, _df, current_model_index, opt_weights=_opt_weights, time_weights=time_weights, protocol=_protocol)

@lru_cache(maxsize=128) # Added LRU cache to potentially optimize performance in multiple-sample optimisation, doesn't improve Nelder Mead
def _parametrise_and_residuals(p, klas_model, df, current_model_index, opt_weights, time_weights, protocol):
    s = parameterise_model(p, klas_model, current_model_index)

    # Recreate the pandas objects from the hashable objects
    _df = df.to_pandas()
    _opt_weights = opt_weights.to_pandas()

    if protocol is not None:
        _protocol = protocol.to_pandas()
    else:
        _protocol = protocol

    resid = residuals(s, _df, opt_weights=_opt_weights, time_weights=time_weights, protocol=_protocol)
    if np.isnan(resid):
        print("MODEL FAILURE, parameters:\n", p)
    return resid

def minimise_modelresid(
    m, df, x0, resid_kwargs, cur_model, opt_kwargs={}, minfun=minimize
):
    return minfun(
        fun=parametrise_and_residuals,
        x0=x0,
        args=(m, df, resid_kwargs, cur_model),
        **opt_kwargs,
    )

@lru_cache(maxsize=128) # Added LRU cache to potentially optimize performance in multiple-sample optimisation, doesn't improve Nelder Mead
def _parametrise_and_residuals_scaled(p, klas_model, df, current_model_index, opt_weights, time_weights, x0):
    _x0 = np.array(x0)
    p_scaled = p * _x0
    s = parameterise_model(p_scaled, klas_model, current_model_index)

    _df = df.to_pandas()
    _opt_weights = opt_weights.to_pandas()

    resid = residuals(s, _df, opt_weights=_opt_weights, time_weights=time_weights)
    if np.isnan(resid):
        print("MODEL FAILURE, parameters:\n", p)
    return resid

def parametrise_and_residuals_scaled(p, klas_model, df, resid_kwargs, current_model_index, x0):
    _p = tuple(p)
    _df = FrameHE.from_pandas(df)
    _opt_weights=SeriesHE.from_pandas(resid_kwargs["opt_weights"])
    time_weights = resid_kwargs.get("time_weights")
    _x0=tuple(x0)

    return _parametrise_and_residuals_scaled(_p, klas_model, _df, current_model_index, opt_weights=_opt_weights, time_weights=time_weights, x0=_x0)

# def parametrise_and_residuals_scaled(p, klas_model, df, resid_kwargs, current_model_index, x0):
#     p_scaled = p * x0
#     s = parameterise_model(p_scaled, klas_model, current_model_index)
#     resid = residuals(s, df, **resid_kwargs)
#     if np.isnan(resid):
#         print("MODEL FAILURE, parameters:\n", p)
#     return resid


def scale_bounds(bounds, x0, scale):
    # Scale the vector of bounds according to the scaling of the parameters
    return [
        tuple([b * (scale / _x0) if b not in [0, None] else b for b in bound])
        for bound, _x0 in zip(bounds, x0)
    ]


def minimise_modelresid_scaled(
    klas_model, df, x0, resid_kwargs, current_model_index, opt_kwargs={}, minfun=minimize
):
    scale = 0.01

    if "bounds" in opt_kwargs:
        opt_kwargs = opt_kwargs.copy()
        opt_kwargs["bounds"] = scale_bounds(opt_kwargs["bounds"], x0, scale)

    if minfun is minimize:
        fit = minfun(
            fun=parametrise_and_residuals_scaled,
            x0=np.full(len(x0), scale),
            args=(klas_model, df, resid_kwargs, current_model_index, np.array(x0) / scale),
            **opt_kwargs,
        )
    else:
        if "bounds" not in opt_kwargs:
            raise ValueError("if minfun is not 'minimize', 'bounds' must be provided")
        scale = 0.01

        fit = minfun(
            func=parametrise_and_residuals_scaled,
            args=(klas_model, df, resid_kwargs, current_model_index, np.array(x0) / scale),
            **opt_kwargs,
        )
    fit.x = fit.x * np.array(x0) / scale
    return fit


def fit_model(
    df,
    klas_model,
    start_vals,
    resid_kwargs,
    current_model_index,
    opt_kwargs,
    fit_range=[None, None],
    fitfun=minimise_modelresid,
    minfun=minimize,
):
    # Either select a replicate or the mean of all
    if current_model_index[-1] == "mean":
        df_data = (
            df.loc[
                fit_range[0] : fit_range[1],
                didx(*current_model_index[:-1], replicate=slice(None), compound=["PC", "P700"]),
            ]
            .T.groupby("compound")
            .mean()
            .T
        )
    else:
        df_data = df.loc[
            fit_range[0] : fit_range[1], didx(*current_model_index, compound=["PC", "P700"])
        ]
        df_data.columns = df_data.columns.get_level_values(-1)

    # Set the initial time to zero
    df_data = df_data.rename(lambda x: x - df_data.index[0])

    # Rename the data columns
    rename_map = {f"P700": "P700+", f"PC": "PC_ox"}

    df_data = df_data.rename(rename_map, axis=1)
    fit = fitfun(
        klas_model=klas_model,
        df=df_data,
        x0=list(start_vals.values),
        resid_kwargs=resid_kwargs,
        current_model_index=current_model_index,
        opt_kwargs=opt_kwargs,
        minfun=minfun,
    )
    opt_param = pd.Series(fit.x, index = start_vals.index)

    # Separately evaluate the fit (independently from resid_kwargs)
    opt_res = {}
    opt_res["success"] = fit.success
    opt_res["iterations"] = fit.nit
    opt_res["residuals"] = parametrise_and_residuals(
        p=list(opt_param.values),
        klas_model=klas_model,
        df=df_data,
        resid_kwargs={"opt_weights": pd.Series({"PC_ox": 1, "P700+": 2})},
        current_model_index=current_model_index,
    )

    return fit, opt_param, opt_res

def _parametrise_and_residuals_allscaled(cur_model, p_scaled, p_keys, df, klas_model, resid_kwargs):
    # print(cur_model)
    cur_p = [
        v
        for k, v in zip(p_keys, p_scaled)
        if (not isinstance(k[0], str) or k[:-1] == cur_model)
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
    return (
        cur_model,
        parametrise_and_residuals(
            p=cur_p,
            klas_model=klas_model,
            df=cur_df,
            resid_kwargs=resid_kwargs,
            current_model_index=cur_model,
        )
    )

# import logging
# formatter = logging.Formatter('%(asctime)s %(levelname)s %(message)s')
# def setup_logger(name, log_file, level=logging.INFO):
#     """To setup as many loggers as you want"""

#     logger = logging.getLogger(name)
#     logger.setLevel(level)

#     if len(logger.handlers) == 0:
#         handler = logging.FileHandler(log_file)        
#         handler.setFormatter(formatter)
#         logger.addHandler(handler)

#     return logger

# infoLogger = setup_logger("info", "log.log")

### Fitting multiple datasets with a single parameter set
def _parametrise_and_residuals_allscaled_looped(resid_index, p_keys, p_scaled, df, klas_model, resid_kwargs):
    resids = pd.Series(np.nan, index=pd.MultiIndex.from_tuples(resid_index), dtype="float64")
    for cur_model in resid_index:
        cur_p = [
            v
            for k, v in zip(p_keys, p_scaled)
            if (not isinstance(k[0], str) or k[:-1] == cur_model)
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
            klas_model=klas_model,
            df=cur_df,
            resid_kwargs=resid_kwargs,
            current_model_index=cur_model,
        )
    return resids

def parametrise_and_residuals_allscaled(
    p, df, klas_model:KLASmodel, resid_kwargs, x0, p_keys, n_workers=1, timeout=300
):
    p_scaled = p * x0

    resid_index=pd.MultiIndex.from_tuples(klas_model.model_indices)

    if n_workers is None or n_workers>1:
        resids = pd.Series(np.nan, index=resid_index, dtype="float64")
        with pebble.ProcessPool(max_workers=n_workers if n_workers is not None else cpu_count()) as pool:
            future = pool.map(
                partial(
                    _parametrise_and_residuals_allscaled,
                        p_scaled=p_scaled,
                        p_keys=p_keys,
                        df=df,
                        klas_model=klas_model,
                        resid_kwargs=resid_kwargs
                ),
                resid_index,
                timeout=timeout,
            )
            it = future.result()

            while True:
                try:
                    index, res = next(it)
                    resids.loc[idx[index]] = res
                except TimeoutError:
                    pass
                except StopIteration:
                    break

    if n_workers==1:
        resids = _parametrise_and_residuals_allscaled_looped( 
            resid_index, 
            p_keys, 
            p_scaled, 
            df, 
            klas_model, 
            resid_kwargs
        )
    # infoLogger.info(resids.mean())
    return resids.mean()

# Multithreaded version of the optimisation that breaks the load into multile larger chunks
def parametrise_and_residuals_allscaled_multithread(p, df, klas_model:KLASmodel, resid_kwargs, x0, p_keys, n_workers=1, timeout=300):
    n_workers = n_workers if n_workers is not None else cpu_count()
    p_scaled = p * x0

    resid_index=pd.MultiIndex.from_tuples(klas_model.model_indices)
    resids = []

    resid_index_groups = np.array_split(resid_index, n_workers)


    if n_workers is None or n_workers>1:
        with pebble.ProcessPool(max_workers=n_workers) as pool:
            future = pool.map(
                partial(
                    _parametrise_and_residuals_allscaled_looped,
                    p_keys=p_keys,
                    p_scaled=p_scaled,
                    df=df,
                    klas_model=klas_model,
                    resid_kwargs=resid_kwargs
                ),
                resid_index_groups,
                timeout=timeout,
            )
            it = future.result()

            while True:
                try:
                    res = next(it)
                    resids.append(res)
                except TimeoutError:
                    pass
                except StopIteration:
                    break

    resids = pd.concat(resids)
    # infoLogger.info(resids.mean())
    return resids.mean()


def minimise_modelresid_allscaled(
    df, klas_model, x0, resid_kwargs, opt_kwargs={}, minfun=minimize, n_workers=1, timeout=300, residfun=parametrise_and_residuals_allscaled
):
    scale = 0.01

    if isinstance(x0, dict):
        raise ValueError("minimise_modelresid_allscaled: x0 is a dict")

    x0_keys = x0.keys()
    x0_values = [x0[x] for x in x0_keys]

    if "bounds" in opt_kwargs:
        opt_kwargs = opt_kwargs.copy()
        opt_kwargs["bounds"] = scale_bounds(
            opt_kwargs["bounds"], list(x0_values), scale
        )

    if minfun is minimize:
        fit = minfun(
            fun=residfun,
            x0=np.full(len(x0), scale),
            args=(
                df,
                klas_model,
                resid_kwargs,
                np.array(list(x0_values)) / scale,
                list(x0_keys),
                n_workers,
                timeout,
            ),
            **opt_kwargs,
        )
    else:
        if "bounds" not in opt_kwargs:
            raise ValueError("if minfun is not 'minimize', 'bounds' must be provided")
        fit = minfun(
            func=residfun,
            args=(
                df,
                klas_model,
                resid_kwargs,
                np.array(list(x0_values)) / scale,
                list(x0_keys),
                n_workers,
                timeout,
            ),
            **opt_kwargs,
        )

    fit.x = fit.x * np.array(list(x0.values)) / scale
    return fit


def fit_modelall(
    df,
    klas_model,
    start_vals: pd.Series,
    resid_kwargs,
    opt_kwargs,
    fit_range=[None, None],
    fitfun=minimise_modelresid_allscaled,
    minfun=minimize,
    residfun=parametrise_and_residuals_allscaled,
    n_workers=1,
    timeout=300
):
    # Prepare the data
    # df_data = df.loc[plot_range[0]:plot_range[1],[f"{cur_model}_P700+/rel.", f"{cur_model}_PC_ox/rel."]]
    df_data = df.loc[fit_range[0] : fit_range[1], :]
    df_data = df_data.rename(lambda x: x - df_data.index[0])

    fit = fitfun(
        df=df_data,
        klas_model=klas_model,
        x0=start_vals,

        resid_kwargs=resid_kwargs,
        opt_kwargs=opt_kwargs,
        minfun=minfun,
        n_workers=n_workers,
        timeout=timeout,
        residfun=residfun
    )
    opt_param = {k: v for k, v in zip(start_vals.index, fit.x)}

    # Separately evaluate the fit (independently from resid_kwargs)
    opt_res = {}
    opt_res["success"] = fit.success
    opt_res["iterations"] = fit.nit
    opt_res["residuals"] = parametrise_and_residuals_allscaled(
        p=list(opt_param.values()),
        df=df_data,
        klas_model=klas_model,
        resid_kwargs={"opt_weights": pd.Series({"PC_ox": 1, "P700+": 2})},
        x0=1,
        p_keys=list(start_vals.index),
    )

    return fit, opt_param, opt_res


# Define the labels to use in the plots
plot_lines = {
    "experiment":{
        "PC": {
            "label": "PC$_{ox}$",
            "color": "orange",
            "ls": "solid"
        },
        "P700": {
            "label": "P700$^{+}$",
            "color": "blue",
            "ls": "solid"
        },
        "Fd": {
            "label": "Fd$_{ox}$",
            "color": "brown",
            "ls": "solid"
        },
    },
    "simulation":{
        "PC_ox": {
            "label": "sim: PC$_{ox}$",
            "color": "red",
            "ls": "dashed"
        },
        "P700+": {
            "label": "sim: P700$^{+}$",
            "color": "purple",
            "ls": "dashed"
        },
        "Fd": {
            "label": "sim: Fd$_{ox}$",
            "color": "brown",
            "ls": "dashed"
        },
        "PQH2": {
            "label": "sim: PQH$_{2}$",
            "color": "green",
            "ls": "dotted"
        },
        "PCpb_ox": {
            "label": "sim: pre-bound PC$_{ox}",
            "color": "black",
            "ls": "dotted"
        },
        "PCfree_ox": {
            "label": "sim: free PC$_{ox}$",
            "color": "gray",
            "ls": "dotted"
        },
        "PC_red-P700+": {
            "label": "sim: PC$_{red}$-P700 complex",
            "color": "black",
            "ls": "dotted"
        },
    },
}

def simplify_key(key, simplify=True):
    if isinstance(key, str) or not simplify:
        return key
    elif isinstance(key, tuple):
        return key[-1]
    else:
        raise ValueError(f"key must be str or tuple, was {type(key)}")

# Plot together with the data
def plot_model_and_data(
    klas_model:KLASmodel,
    fit,
    opt_param,
    opt_res,
    df,
    current_model_index,
    plot_range,
    ax=None,
    legend=True,
    fittext=True,
    axlabels=True,
    data_compounds=["PC", "P700"],
    sim_compounds=['PC_ox', 'P700+', 'Fd', 'PQH2'],
    protocol = None,
):  # , colors=plot_colors["compounds"]):
    # Simulate
    s = parameterise_model(list(opt_param.values), klas_model, current_model_index, data_params=data_params)

    # Simulate
    if protocol is None:
        res = s.simulate(np.diff(plot_range)).get_result()
    else:
        s, res = simulate_protocol_with_timepoints(s, df, protocol)
    
    if res is None:
        raise RuntimeError("Simulation failed")
    sim, _ = res

    if ax is None:
        fig, ax = plt.subplots()
    else:
        fig = ax.figure

    if current_model_index[-1] == "mean":
        df_data = (
            df.loc[
                plot_range[0] : plot_range[1],
                didx(*current_model_index[:-1], replicate=slice(None), compound=["PC", "P700"]),
            ]
            .T.groupby("compound")
            .mean()
            .T
        )
    else:
        df_data = df.loc[
            plot_range[0] : plot_range[1], didx(*current_model_index, compound=["PC", "P700"])
        ]
        df_data.columns = df_data.columns.get_level_values(-1)

    # Plot the data first
    for cmp in data_compounds:
        if cmp in df_data.columns:
            ax.plot(
                df_data[cmp],
                label=plot_lines["experiment"][cmp]["label"],
                color=plot_lines["experiment"][cmp]["color"],
                ls=plot_lines["experiment"][cmp]["ls"],
                )

    for cmp in sim_compounds:
        if cmp in sim.columns:
            ax.plot(
                sim.index.to_numpy() + plot_range[0],
                sim[cmp],
                label=plot_lines["simulation"][cmp]["label"],
                color=plot_lines["simulation"][cmp]["color"],
                ls=plot_lines["simulation"][cmp]["ls"],
            )
    if legend:
        ax.legend()

    if fittext:
        # Put opt parameters in plot
        props = dict(boxstyle="round", facecolor="white", alpha=0.5)
        restext_fmt = f"%{np.max([len(simplify_key(x)) for x in opt_param.keys()] + [9])}s: "
        restext = [(restext_fmt + "%.3f") % (simplify_key(k), v) for k, v in opt_param.items()]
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
    klas_model:KLASmodel,
    fit,
    opt_param,
    opt_res,
    df,
    plot_range1,
    plot_range2,
    fit_range,
    ax=None,
    *,
    legend=True,
    fittext=True,
    axlabels=True,
    insert=True,
    data_compounds=["PC", "P700"],
    sim_compounds=['PC_ox', 'P700+', 'Fd', 'PQH2'],
    insert_data_compounds=["PC", "P700"],
    insert_sim_compounds=['PC_ox', 'P700+'],
    figsize=(10, 25),
    protocol_function=None
):
    fig, axes = plt.subplots(len(klas_model.model_indices), figsize=figsize)

    if protocol_function is not None:
        protocol1 = protocol_function(plot_range1)
        protocol2 = protocol_function(plot_range2)
    else:
        protocol1 = None
        protocol2 = None

    for i, cur_model in enumerate(klas_model.model_indices):

        cur_p = pd.Series({
            k:v
            for k, v in opt_param.items()
            if (not isinstance(k[0], str) or k[:-1] == cur_model)
        })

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
            p=list(cur_p.values),
            klas_model=klas_model,
            df=cur_df,
            resid_kwargs={"opt_weights": pd.Series({"PC_ox": 1, "P700+": 2})},
            current_model_index=cur_model,
        )


        #         resids.loc[idx[cur_model]] = parametrise_and_residuals(
        #     p=cur_p,
        #     klas_model=klas_model,
        #     df=cur_df,
        #     resid_kwargs=resid_kwargs,
        #     current_model_index=cur_model,
        # )

        # Plot together with the data
        fig, ax = plot_model_and_data(
            klas_model=klas_model,
            fit=fit,
            opt_param=cur_p,
            opt_res=cur_opt_res,
            df=df,
            current_model_index=cur_model,
            plot_range=plot_range1,
            ax=axes[i],
            legend=legend,
            fittext=fittext,
            axlabels=axlabels,
            data_compounds=data_compounds,
            sim_compounds=sim_compounds,
            protocol=protocol1,
        )
        if insert and (plot_range2 is not None):
            ax2 = ax.inset_axes([0.3, 0.5, 0.45, 0.45], transform=ax.transAxes)
            fig, ax2 = plot_model_and_data(
                klas_model=klas_model,
                fit=fit,
                opt_param=cur_p,
                opt_res=cur_opt_res,
                df=df,
                current_model_index=cur_model,
                plot_range=plot_range2,
                ax=ax2,
                legend=False,
                fittext=False,
                axlabels=False,
                data_compounds=insert_data_compounds,
                sim_compounds=insert_sim_compounds,
                protocol=protocol2,
            )
    return fig, axes


def add_numbers(a: int, b: Any) -> int:
    return a + b

# Get the optimised parameters for a model
def get_optimised_parameters(p, klm, current_model_index, return_Series=False):
    klm_keys = []

    for _, (ind, elem, nam) in klm.parsed_elements.iterrows():
        _ind = [np.nan]*5 if ind is None else list(current_model_index)
        klm_keys.append(tuple(_ind + [str(nam)]))

    # return klm_keys

    cur_p = [
        pd.Series(p)[k]
        for k in klm_keys
    ]

    if return_Series:
        cur_p = pd.Series(cur_p, index=klm_keys)
    
    return cur_p

# Load an optimised parameter set
def _get_fitting_folderpath(model=None, fitset="*", identifier=None, folder="results"):
    if identifier is None and model is not None:
        dir_path = Path(folder)
        pattern = "[0-9]" * 12 + f"_fit_{model}_{fitset}_common"
        matches = list(dir_path.glob(pattern))

        if len(matches) == 1:
            folder_path = matches[0]
        # If multiple matches are found, take the newest one
        elif len(matches) > 1:
            folder_series = pd.Series({match.name:match for match in matches}).sort_index()
            folder_path = folder_series.iloc[-1]
        else:
            raise RuntimeError(f"No folder found matching '_fit_{model}_{fitset}_common'")
    else:
        raise ValueError("please provide either model or identifier")
    
    return folder_path

def load_optimised_parameters(model=None, fitset="*", identifier=None, folder="results", verbose=True):
    # Get the path to the parameter folder
    folder_path = _get_fitting_folderpath(model, fitset, identifier, folder)
    
    if verbose:
        print(f"Loading parameters from {folder_path}")

    # Load the parameters
    _parameters = pd.read_csv(folder_path / "fitted_values.csv", index_col=list(range(6))).to_dict()["0"]
    
    parameters = {
        (k[0],k[1],k[2], str(int(k[3])) if not np.isnan(k[3]) and k[3]>0 else k[3],k[4],k[5]):v
        for k,v in _parameters.items()
        }
    
    return parameters

def load_optimissation_results(model=None, fitset="*", identifier=None, folder="results", verbose=True):
    # Get the path to the parameter folder
    folder_path = _get_fitting_folderpath(model, fitset, identifier, folder)
    
    if verbose:
        print(f"Loading parameters from {folder_path}")

    # Load the parameters
    results = pd.read_csv(folder_path / "fit_result.csv", index_col=0).to_dict()["0"]
    
    return results

# Create a protocol for a simple dark-light transition
def _create_protocol_lightDarkTransition(range_tuple, t_switch):
    protocol = pd.DataFrame({
        "light_on": [1,0]
    },
    index = pd.Index([t_switch, range_tuple[-1]], name="t_end"))
    return protocol

def create_protocol_lightDarkTransition(t_switch):
    return partial(_create_protocol_lightDarkTransition, t_switch=t_switch)

### TEMPORARY: LIGHT BAR ###

from scipy.integrate import simpson
from matplotlib.patches import Rectangle
from matplotlib import colormaps
from math import gcd
from matplotlib.colors import LinearSegmentedColormap, ListedColormap

def get_phase_times(s, include_first=False):
    times = [s.variables[i].index[-1] for i in range(len(s.variables))]
    if include_first:
        times = np.append(s.variables[0].index[0], times)
    return np.array(times)

def is_pulse(lights, light_max):
    return lights.apply(simpson, axis=1) >= light_max

def create_imdat(times, lights):
    # Get the biggest time step covering all intervals
    timediff = np.diff(times)
    # If the smallest difference is smaller than one, scale the data by the nearest multiple of 10
    if timediff.min() < 1:
        fac = 10 ** np.ceil(np.abs(np.log10(0.004)))
        timediffset = np.unique(np.round(timediff * fac)).astype(int)
        timestep = gcd(*timediffset) / fac
    else:
        timediffset = np.unique(np.round(timediff)).astype(int)
        timestep = gcd(*timediffset)

    # repeat the lights according to the time step to create the image data
    lightrep = np.round(timediff / timestep).astype(int)
    # return lights, lightrep
    return np.repeat(lights, lightrep, axis=0).T


def make_lightmap(color):
    colorlist = list(zip((0,1), ("black", color)))
    return LinearSegmentedColormap.from_list("lightmap", colorlist)

def add_lightbar(
    s,
    res,
    ax,
    max_intens,
    max_intens_spec=None,
    remove_pulses=True,
    annotation=True,
    annotation_twoline=True,
    annotation_light_c="k",
    annotation_size=None,
    color="bw",
    size=0.06,
    scale="linear",
    time_offset=None,
    spectrum_maskalpha=0.6,
    pad_top=0,
    y_pos=None,
    box_linewidth=1,
    ticks_linewidth=1.5,
    light_color="white",
):
    # Get all the different modelled times and lights
    alltimes = res.variables.index.to_numpy()
    times = get_phase_times(s, include_first=True)
    # time_spans = [np.array([np.min(x), np.max(x)]) for x in s.time]

    time_spans = [(np.min(s.variables[i].index), np.max(s.variables[i].index)) for i in range(len(s.variables))]
    lights = pd.concat([pd.Series([x["light_on"]]) for x in s.simulation_parameters], axis=1).T

    # # Adjuste the times with offset if necessary
    # if time_offset is None:
    #     pass
    # elif alltimes[0] != (-time_offset):
    #     offset = s.get_time()[0] + time_offset
    #     alltimes = alltimes - offset
    #     times = times - offset
    #     time_spans = np.array(time_spans) - offset

    # # Get the pulses If no scaling information is given, infer it
    # # if max_intens is None:
    # #     weighted_intens = lights.apply(simpson, axis=1) * np.diff(times)

    # pulses = is_pulse(lights, max_intens)
    # lights_nopulse = lights.loc[np.invert(pulses), :]

    # # If mono coloured light bar is wanted
    # # get overall intensity, and most intense colour
    if color == "mono":
        mono_colors = lights
    #     if remove_pulses:
    #         mono_colors = mono_colors[np.invert(pulses)]

    #     lights = lights.apply(simpson, axis=1)
    #     lights_nopulse = lights.loc[np.invert(pulses)]

    # If no scaling information is given, infer it
    if max_intens_spec is None:
        max_intens_spec = 1
        # if color != "mono":
        #     max_intens_spec = lights_nopulse.max().max()
        # else:
        #     max_intens_spec = lights_nopulse.max()

    # Set the position and height of the lightbar
    if y_pos is None:
        axylim = ax.get_ylim()
    else:
        _axylim = ax.get_ylim()
        axylim = (y_pos, _axylim[1])

    axxlim = ax.get_xlim()
    if size > 0.03:
        lower_left = (
            float(axylim[0] - (size - 0.03) * np.diff(np.array(axylim))) - pad_top
        )
    else:
        lower_left = axylim[0] - pad_top
    full_height = float(size * np.diff(np.array(axylim)))
    width = alltimes[-1] - alltimes[0]

    # tick_bottom = lower_left + full_height
    # tickpos = np.mean(np.array(time_spans)[pulses], axis=1)

    # Remove pulses if requested
    if remove_pulses:
        lights = lights_nopulse
        times = times[np.append(True, np.invert(pulses))]

    if color == "mono":
        mono_imdat = np.atleast_2d(create_imdat(times, mono_colors))

    # return times, lights.to_numpy()
    imdat = np.atleast_2d(create_imdat(times, lights.to_numpy()))

    # Positions of the lightbar
    spec_pos = np.array(
        [alltimes[0] - width * 0.03, alltimes[0], lower_left, lower_left + full_height]
    )
    pos = np.array([alltimes[0], alltimes[-1], lower_left, lower_left + full_height])

    # Plot
    spectralmap = make_lightmap(light_color)

    if color == "bw":
        cmap = colormaps["Greys"].resampled(256).reversed()
        cmap.set_under("black")
        cmap.set_bad("black")
        cmap.set_over("white")
    elif color == "bw_r":
        cmap = colormaps["Greys"].resampled(256)
        cmap.set_under("white")
        cmap.set_bad("white")
        cmap.set_over("black")
    elif color == "spectrum":
        alphas = np.concatenate(
            [
                np.full((256, 3), spectrum_maskalpha),
                np.linspace(1, 0, 256).reshape(-1, 1),
            ],
            axis=1,
        )
        cmap = ListedColormap(alphas)
        cmap.set_under("black")
        cmap.set_bad("black")
        cmap.set_over(alphas[-1, :])

        ax.imshow(
            np.arange(400, 701, 1).reshape(-1, 1),
            cmap=spectralmap,
            extent=pos,
            aspect="auto",
        )
    elif color == "mono":
        alphas = np.concatenate(
            [
                np.full((256, 3), spectrum_maskalpha),
                np.linspace(1, 0, 256).reshape(-1, 1),
            ],
            axis=1,
        )
        cmap = ListedColormap(alphas)
        cmap.set_under("black")
        cmap.set_bad("black")
        cmap.set_over(alphas[-1, :])
        ax.imshow(
            [[1]],
            cmap=spectralmap,
            extent=pos,
            aspect="auto",
            vmin=0,
            vmax=1,
        )
    else:
        raise ValueError(f"unknown color '{color}'")

    if scale == "linear":
        vmin = 0
        vmax = max_intens_spec
    elif scale == "log":
        vmin = 0.01 if not color == "mono" else 1
        vmax = max_intens_spec
    else:
        raise ValueError(f"unknown scale '{scale}'")

    # Plot a spectrum legend then the data
    if not color == "mono":
        ax.imshow(
            np.arange(400, 701, 1).reshape(-1, 1),
            cmap=spectralmap,
            extent=spec_pos,
            aspect="auto",
        )

    ax.imshow(
        imdat,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        extent=pos,
        aspect="auto",
        interpolation="none",
        norm=scale,
    )
    # return imdat

    if color != "mono":
        rect_param = ((spec_pos[0], pos[2]), pos[1] - spec_pos[0], pos[3] - pos[2])

        ax.plot(
            spec_pos[[1, 1]],
            spec_pos[[2, 3]],
            color="black",
            linewidth=box_linewidth,
            scalex=False,
            scaley=False,
        )
    else:
        rect_param = ((pos[0], pos[2]), pos[1] - pos[0], pos[3] - pos[2])
    ax.add_patch(
        Rectangle(
            *rect_param,
            fill=False,
            edgecolor="black",
            alpha=1,
            in_layout=True,
            linewidth=box_linewidth,
        )
    )

    # Add the pulse ticks
    # ax.plot(
    #     [tickpos, tickpos],
    #     [tick_bottom, tick_bottom + float(np.diff(np.array(axylim)) * 0.015)],
    #     color="black",
    #     linewidth=ticks_linewidth,
    #     scalex=False,
    #     scaley=False,
    # )

    ax.set_xlim(axxlim)
    ax.set_ylim(lower_left, axylim[1])

    if annotation:
        if color != "mono":
            if scale == "linear":
                anno = "Light"
            else:
                anno = f"Light\n({scale})"
            ax.text(
                pos[1],
                lower_left + 0.01 * np.diff(np.array(axylim)),
                anno,
                clip_on=False,
                size=size * 100,
                rotation=-90,
            )
        else:
            # Annotate scale
            unique_colors = np.append(True, mono_colors[1:] != mono_colors[:-1])
            unique_ints = np.append(
                True, lights[1:].to_numpy() != lights[:-1].to_numpy()
            )
            unique_lights = np.logical_or(unique_colors, unique_ints)

            text_times = times / times.max()
            text_times = text_times[np.append(unique_lights, True)]
            text_times = text_times[:-1] + 0.5 * np.diff(text_times)

            text_xpos = pos[0] + text_times * (pos[1] - pos[0])
            text_ypos = pos[2] + 0.5 * (pos[3] - pos[2])

            for x, col, i in zip(
                text_xpos, mono_colors[unique_lights], lights[unique_lights]
            ):
                if i > 1:
                    anno_sep = "\n" if annotation_twoline else " "
                    label = f"{col:.0f} nm{anno_sep}({i:.0f})"
                    c = annotation_light_c
                else:
                    label = "dark"
                    c = "white"
                ax.text(
                    x,
                    text_ypos,
                    label,
                    clip_on=False,
                    size=size * 140 if annotation_size is None else annotation_size,
                    ha="center",
                    va="center",
                    c=c,
                )

    return ax


a: Any
