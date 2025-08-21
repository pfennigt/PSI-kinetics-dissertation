# %%
from functools import partial
import numpy as np
import pandas as pd
import sys
import os
import re
import matplotlib as mpl
import matplotlib.pyplot as plt
import itertools
from datetime import datetime
import seaborn as sns
import warnings

from matplotlib.patches import Rectangle

from sympy import Symbol

from mxlpy import Model, Simulator, plot, symbolic, to_symbolic_model, make_protocol
from mxlpy import fns as rf

from sklearn.linear_model import LinearRegression

from scipy import signal
from scipy.optimize import minimize

from pathlib import Path

from sympy import Symbol, Expr

from common_functions import didx, savefig_dated, get_data_params, KLASmodel, set_element_names, get_elements, parameterise_model, add_varied_parameter, add_varied_initial_concentration, add_fixed_parameter, add_fixed_initial_concentration, add_derived_initial_concentration, get_start_values
import common_functions as fnc

idx = pd.IndexSlice

# Parameters estimated for each data set
data_params = pd.read_csv(Path("results/data_params.csv"), index_col=0, header=list(range(5)))

# Parameters estimated across parameters
common_params = pd.read_csv(Path("results/common_params.csv"), index_col=0, header=0).iloc[:,0]

# %%
# Functions for getting the parameters
from types import NoneType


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

def _get_data_params(key: str):
    return Symbol(key)

default_bounds = {
    'KM_PC_ox':     {"loose": (0.001, None), "fixed": (0.001, 10)},
    'KM_PC_red':    {"loose": (0.001, None), "fixed": (0.001, 10)},
    'KM_PQH2':      {"loose": (0.001, None), "fixed": (0.001, 10)},
    'Keq_PCP700':   {"loose": (0.001, None), "fixed": (0.001, 100)},
    'P700_tot':     {"loose": (0, None), "fixed": (0.2 * _get_data_params("P700_max"), 5 * _get_data_params("P700_max"))},
    'P700free_tot': {"loose": (0, None), "fixed": (0.2 * _get_data_params("P700_max"), 5 * _get_data_params("P700_max"))},
    'P700free+':  {"loose": (0, None), "fixed": (0.2 * _get_data_params("P700_max"), 5 * _get_data_params("P700_max"))},
    "P700frac0_P700free+":  {"loose": (0, 1), "fixed": (0, 1)},
    'PC_tot':       {"loose": (0, None), "fixed": (0.2 * _get_data_params("PC_max"), 5 * _get_data_params("PC_max"))},
    'PCfree_tot':   {"loose": (0, None), "fixed": (0, _get_data_params("PC_max"))},
    'PCfree_ox':    {"loose": (0, None), "fixed": (0, _get_data_params("PC_max"))},
    "PCfrac0_PCfree_ox":  {"loose": (0, 1), "fixed": (0, 1)},
    'PCpb_tot':     {"loose": (0, None), "fixed": (0, 0.5 * _get_data_params("PC_max"))},
    "PCpb_ox":      {"loose": (0, None), "fixed": (0, 0.5 * _get_data_params("PC_max"))},
    'PQ_tot':       {"loose": (0, None), "fixed": (0.5 * _get_data_params("PQ_max"), 2 * _get_data_params("PQ_max"))},
    'PQH2':         {"loose": (0, None), "fixed": (0, 2 * _get_data_params("PQ_max"))},
    'PQfrac0_PQH2':         {"loose": (0, 1), "fixed": (0, 1)},
    'k1':           {"loose": (0, None), "fixed": (0, 1000)},
    'k1_rev':       {"loose": (0, None), "fixed": (0, 1000)},
    'k2':           {"loose": (0, None), "fixed": (0, 1000)},
    'k2pb':         {"loose": (0, None), "fixed": (0, 1000)},
    'k4':           {"loose": (0, None), "fixed": (0, 1000)},
    'kpb':          {"loose": (0, None), "fixed": (0, 1000)},
    'v2max':        {"loose": (0, None), "fixed": (0, 1000)},
    'kPC_red-P700+complex_formation': {"loose": (0, None), "fixed": (0, 1000)},
    'kPC_red-P700+complex_reaction': {"loose": (0, None), "fixed": (0, 1000)},
    'kPC_ox-b6fcomplex_formation': {"loose": (0, None), "fixed": (0, 1000)},
    'kPC_ox-b6fcomplex_dissociation': {"loose": (0, None), "fixed": (0, 1000)},
    'kPC_ox-b6fcomplex_reaction': {"loose": (0, None), "fixed": (0, 1000)},
    'PC_red-P700': {"loose": (0, None), "fixed": (0, None)},
    'PC_red-P700+': {"loose": (0, None), "fixed": (0, None)},
    'PC_ox-b6f': {"loose": (0, None), "fixed": (0, None)},
    'kPSI': {"loose": (0, None), "fixed": (0, None)},
}

def _get_bound(key, cur_model, fixed_range):
    bound = default_bounds[key]["fixed" if fixed_range else "loose"]

    if isinstance(bound[0], (float,int,np.integer, np.floating, NoneType)) and isinstance(bound[1], (float,int,np.integer, np.floating, NoneType)):
        return bound
    
    _bound = [None, None]

    for i, bnd in enumerate(bound):
        if isinstance(bnd, (float,int,np.integer, np.floating, NoneType)):
            _bound[i] = bnd
        elif isinstance(bnd, Symbol):
            _bound[i] = get_data_params(bnd.name, cur_model)
        elif isinstance(bnd, Expr):
            _bound[i] = bnd.evalf(subs={list(bnd.free_symbols)[0]: get_data_params(list(bnd.free_symbols)[0].name, cur_model)})
        else:
            raise ValueError(f"wrong type of bounds entry: {type(bnd)}")

    return tuple(_bound)


def get_bounds(start_vals, cur_model=None, fixed_range=False):
    # Function for getting bounds for fitting parameters
    bounds = pd.Series(index=start_vals.index, dtype=object)
    try:
        for k in start_vals.index:
            if isinstance(k, tuple):
                bounds[k] = _get_bound(k[-1], k[:-1], fixed_range)
            elif isinstance(k, str) and k in default_bounds:
                bounds[k] = _get_bound(k, cur_model, fixed_range)
            else:
                raise ValueError(f"unknown bound for {k}")
    except Exception as e:
        raise RuntimeError(f"Error in getting bound {k}: {e}")
    return bounds

# %%
def add_axes_top_annotation(columns, fig, axes, box_height = 0.2):

    fig_width, fig_height = fig.get_size_inches()

    for col in range(len(columns)):
        if len(axes.shape) == 1:
            ax = axes[col]
        else:
            ax = axes[0, col]
        bbox = ax.get_position()  # Get [left, bottom, width, height] in figure coords

        # Rectangle in figure coordinates
        fig.patches.append(Rectangle(
            (bbox.x0, bbox.y1), bbox.width, box_height/fig_height,
            transform=fig.transFigure,
            facecolor='lightgray',
            edgecolor='black',
            clip_on=False,
            zorder=1
        ))

        # Text centered in rectangle
        fig.text(bbox.x0 + bbox.width / 2, bbox.y1 + box_height/fig_height / 2,
                columns[col],
                ha='center', va='center',
                fontsize=12,
                zorder=2)

def add_axes_side_annotation(rows, fig, axes, box_width = 0.2):
    fig_width, fig_height = fig.get_size_inches()

    # Annotate rows (right)   
    for row in range(len(rows)):
        if len(axes.shape) == 1:
            ax = axes[row]
        else:
            ax = axes[row, -1]
        bbox = ax.get_position()

        # Rectangle in figure coordinates
        fig.patches.append(Rectangle(
            (bbox.x1, bbox.y0), box_width/fig_width, bbox.height,
            transform=fig.transFigure,
            facecolor='lightgray',
            edgecolor='black',
            clip_on=False,
            zorder=1
        ))

        # Text rotated and centered in rectangle
        fig.text(bbox.x1 + box_width/fig_width / 2, bbox.y0 + bbox.height / 2,
                rows[row],
                ha='center', va='center',
                rotation=90,
                fontsize=12,
                zorder=2)

# %% [markdown]
# # Modelling
# ## Functions for Model building
# Adding compounds and reactions to models

# %%
def conserved_quantity_1(tot, part1):
    return tot - part1

def conserved_quantity_2(tot, part1, part2):
    return tot - part1 - part2

def conserved_quantity_3(tot, part1, part2, part3):
    return tot - part1 - part2 - part3

concerved_quantity_funs = {
    1: conserved_quantity_1,
    2: conserved_quantity_2,
    3: conserved_quantity_3
}

def total_1(part1):
    return part1

def total_2(part1, part2):
    return part1 + part2

def total_3(part1, part2, part3):
    return part1 + part2 + part3

total_funs = {
    1: total_1,
    2: total_2,
    3: total_3
}

# %%
# Compounds
# def conserved_quantity(tot, *parts):
#     return tot-np.sum(parts, axis=0)

def PCfree_tot(PCpb_frac, PC_tot):
    return (1-PCpb_frac) * PC_tot

# P700 / P700+ and PCox / PCred pools
def add_compounds_PCP700pairs(klas_model, common_params=common_params, PCtype="PC", P700type="P700", PC_moiety_compounds=["PC_ox"], P700_moiety_compounds=["P700+"]):
    m = klas_model.model
    m.add_variables({f"{PCtype}_ox":np.nan, f"{P700type}+":np.nan})
    
    if PCtype == "PC":
        klas_model = add_fixed_parameter(
            klas_model=klas_model,
            name=f"{PCtype}_tot",
            value=Symbol("data_params:PC_max"),
        )
        klas_model = add_fixed_initial_concentration(
            klas_model=klas_model,
            name=f"{PCtype}_ox",
            value=Symbol("data_params:PC_t0"),
        )
    elif PCtype == "PCfree":
        klas_model = add_fixed_parameter(
            klas_model=klas_model,
            name="PCfree_tot",
            value=Symbol("data_params:PC_max"),
        )
        # klas_model = add_varied_initial_concentration(
        #     klas_model=klas_model,
        #     name=f"{PCtype}_ox",
        #     value=Symbol("data_params:PC_t0"),
        # )
        klas_model = add_varied_parameter(
            klas_model=klas_model,
            name="PCfrac0_PCfree_ox",
            value=0.6,
            force_data_dependent=True
        )
        klas_model = add_derived_initial_concentration(
            klas_model=klas_model,
            name=f"{PCtype}_ox",
            value=Symbol("data_params:PC_t0") * Symbol("PCfrac0_PCfree_ox"),
        )


    if P700type == "P700":
        klas_model = add_fixed_parameter(
            klas_model=klas_model,
            name=f"{P700type}_tot",
            value=Symbol("data_params:P700_max"),
        )
        klas_model = add_fixed_initial_concentration(
            klas_model=klas_model,
            name=f"{P700type}+",
            value=Symbol("data_params:P700_t0")
        )
    elif P700type == "P700free":
        klas_model = add_fixed_parameter(
            klas_model=klas_model,
            name=f"{P700type}_tot",
            value=Symbol("data_params:P700_max"),
        )
        # klas_model = add_varied_initial_concentration(
        #     klas_model=klas_model,
        #     name=f"{P700type}+",
        #     value=Symbol("data_params:P700_t0"),
        # )
        klas_model = add_varied_parameter(
            klas_model=klas_model,
            name="P700frac0_P700free+",
            value=0.6,
            force_data_dependent=True,
        )
        klas_model = add_derived_initial_concentration(
            klas_model=klas_model,
            name="P700free+",
            value=Symbol("data_params:P700_t0") * Symbol("P700frac0_P700free+"),
        )

    m.add_derived(
        name=f"{PCtype}_red",
        fn=concerved_quantity_funs[len(PC_moiety_compounds)],
        args=[f"{PCtype}_tot", *PC_moiety_compounds],
    )

    m.add_derived(
        name=P700type,
        fn=concerved_quantity_funs[len(P700_moiety_compounds)],
        args=[f"{P700type}_tot", *P700_moiety_compounds],
    )
    return klas_model



# # A pool of PC pre-bound directly to PSI
# def add_compounds_PCboundpair(klas_model, common_params=common_params):
#     m = klas_model.model
#     m.add_variables({"PCpb_ox":np.nan})

#     klas_model = add_varied_initial_concentration(
#         klas_model=klas_model,
#         name="PCpb_ox",
#         value=Symbol("data_params:PC_t0") * 0.15,
#     )

#     klas_model = add_varied_parameter(
#         klas_model=klas_model,
#         name="PCpb_tot",
#         value=Symbol("data_params:PC_t0") * 0.3,
#     )

#     m.add_derived(
#         name="PCpb_red",
#         fn=conserved_quantity,
#         args=["PCpb_tot", "PCpb_ox"],
#     )
#     return klas_model

# # PQH2 only
def add_compounds_PQH2(klas_model, common_params=common_params):
    m = klas_model.model
    m.add_variables({"PQH2":np.nan})

    klas_model = add_varied_initial_concentration(
        klas_model=klas_model,
        name="PQH2",
        value=Symbol("data_params:PQ_est"),
    )

    return klas_model

# PQ / PQH2 pool
def add_compounds_PQpair(klas_model, common_params):
    m = klas_model.model
    m.add_variables({"PQH2":np.nan})

    # Fraction of total PQ that is reduced
    add_varied_parameter(
        klas_model=klas_model,
        name="PQfrac0_PQH2",
        value=0.5,
        force_data_dependent=True
    )

    klas_model = add_derived_initial_concentration(
        klas_model=klas_model,
        name="PQH2",
        value=Symbol("data_params:PQ_max") * Symbol("PQfrac0_PQH2"),
    )

    add_fixed_parameter(
        klas_model=klas_model,
        name="PQ_tot",
        value=Symbol("data_params:PQ_max") # [µM] total concentration of Cytochrome PQ (Casella2017),
    )

    m.add_derived(
        name="PQ",
        fn=conserved_quantity_1,
        args=["PQ_tot", "PQH2"],
    )
    return klas_model

def add_compounds_PCP700complex(klas_model:KLASmodel, common_params, ):
    m = klas_model.model

    m.add_variables({"PC_red-P700+":np.nan}) # "PC_red-P700"

    # klas_model = add_varied_initial_concentration(
    #     klas_model=klas_model,
    #     name="PC_red-P700",
    #     value=Symbol("data_params:PC_t0") * 0.15,
    # )

    # klas_model = add_varied_initial_concentration(
    #     klas_model=klas_model,
    #     name="PC_red-P700+",
    #     value=Symbol("data_params:PC_t0") * 0.15,
    # )

    ## This would only be necessary for more P700+ varieties
    # klas_model = add_varied_parameter(
    #     klas_model=klas_model,
    #     name="P700frac1_PC_red-P700+",
    #     value=0.6,
    # )

    # klas_model = add_derived_initial_concentration(
    #     klas_model=klas_model,
    #     name="PC_red-P700+",
    #     value=Symbol("data_params:P700_t0") *  (1 - Symbol("P700frac0_P700free+")) * Symbol("P700frac1_PC_red-P700+"),
    # )

    klas_model = add_derived_initial_concentration(
        klas_model=klas_model,
        name="PC_red-P700+",
        value=Symbol("data_params:P700_t0") *  (1 - Symbol("P700frac0_P700free+")),
    )

    return klas_model

def add_compounds_PCb6fcomplex(klas_model:KLASmodel, common_params):
    m = klas_model.model

    m.add_variables({"PC_ox-b6f":np.nan}) # "PC_red-P700"

    # klas_model = add_varied_initial_concentration(
    #     klas_model=klas_model,
    #     name="PC_ox-b6f",
    #     value=Symbol("data_params:P700_max") * (1/4.76),
    # )

    ## This would only be necessary for more PC_ox varieties
    # klas_model = add_varied_parameter(
    #     klas_model=klas_model,
    #     name="PCfrac1_PC_ox-b6f",
    #     value=0.6,
    # )
    # klas_model = add_derived_initial_concentration(
    #     klas_model=klas_model,
    #     name="PC_ox-b6f",
    #     value=Symbol("data_params:PC_t0") * (1 - Symbol(f"PCfrac0_PCfree_ox")) * Symbol("PCfrac1_PC_ox-b6f"),
    # )

    klas_model = add_derived_initial_concentration(
        klas_model=klas_model,
        name="PC_ox-b6f",
        value=Symbol("data_params:PC_t0") * (1 - Symbol(f"PCfrac0_PCfree_ox")),
    )


    return klas_model

def add_compounds_b6f(klas_model:KLASmodel, common_params):
    m = klas_model.model

    m.add_variables({"b6f":np.nan}) # "PC_red-P700"

    klas_model = add_fixed_initial_concentration(
        klas_model=klas_model,
        name="b6f",
        value=Symbol("data_params:PC_t0") * 0.15,
    )

    return klas_model

# Calculate the total PC concentration
# def total(*summands):
#     return np.sum(summands, axis=0)

def add_moiety_totalPC(klas_model, common_params, PC_moiety_compounds=["PCfree_ox", "PCpb_ox"]):
    m=klas_model.model
    m.add_derived(
        name="PC_ox",
        fn=total_funs[len(PC_moiety_compounds)],
        args=PC_moiety_compounds,
    )
    return klas_model

def add_moiety_totalP700(klas_model, common_params, P700_moiety_compounds=["P700free+", "PC_red-P700+"]):
    m=klas_model.model
    m.add_derived(
        name="P700+",
        fn=total_funs[len(P700_moiety_compounds)],
        args=P700_moiety_compounds,
    )
    return klas_model

# Reactions
# P700 reduction as Mass Action
def add_reaction_P700reduction_MA(klas_model, common_params=common_params, PCtype="PC", P700type="P700"):
    m = klas_model.model
    klas_model = add_varied_parameter(
        klas_model=klas_model,
        name="k1",
        value=common_params.loc["k1_secondorder"],
    )

    m.add_reaction(
        name="PS1_reduction",
        fn=rf.mass_action_2s,
        args=[f"{P700type}+", f"{PCtype}_red", "k1"],
        stoichiometry={f"{P700type}+": -1, f"{PCtype}_ox":1}
    )
    return klas_model

# P700 reduction as reversible Mass Action
def calculate_k1rev(k1, Keq):
    return k1/Keq

# def add_reaction_P700reduction_revMA(klas_model, common_params, PCtype="PC", P700type="P700"):
#     m = klas_model.model

#     klas_model = add_varied_parameter(
#         klas_model=klas_model,
#         name="k1",
#         value=common_params.loc["k1_secondorder"]
#     )

#     klas_model = add_varied_parameter(
#         klas_model=klas_model,
#         name="Keq_PCP700",
#         value=common_params.loc["Keq_PCP700"]
#     )

#     m.add_derived(
#         name="k1_rev",
#         fn=calculate_k1rev,
#         parameters=["k1", "Keq_PCP700"]
#     )

#     m.add_reaction(
#         name="PS1_reduction",
#         fn=rf.reversible_mass_action_2s,
#         args=[f"{P700type}+", f"{PCtype}_red", P700type, f"{PCtype}_ox", "k1", "k1_rev"],
#         stoichiometry={f"{P700type}+": -1, f"{PCtype}_ox":1}
#     )
#     return klas_model

# P700 reduction as Michaelis Menten
# def PS1_reduction_MM(P700p, PC_red, k1, KM): 
#     return k1 * P700p * rf.michaelis_menten(PC_red, 1, KM)

# def add_reaction_P700reduction_MM(klas_model, common_params, PCtype="PC", P700type="P700"):
#     m = klas_model.model

#     klas_model = add_varied_parameter(
#         klas_model=klas_model,
#         name="k1",
#         value=common_params.loc["k1_secondorder"]
#     )

#     klas_model = add_varied_parameter(
#         klas_model=klas_model,
#         name="KM_PC_red",
#         value=0.1
#     )

#     m.add_reaction(
#         name="PS1_reduction",
#         fn=PS1_reduction_MM,
#         args=[f"{P700type}+", f"{PCtype}_red", "k1", "KM_PC_red"],
#         stoichiometry={f"{P700type}+": -1, f"{PCtype}_ox":1}
#     )
#     return klas_model

# P700 reduction as reversible Michaelis Menten
# def PS1_reduction_revMM(P700p, PC_red, P700, PC_ox, k1, KM_PC_red, KM_PC_ox, Keq): 
#     return k1 * P700p * rf.michaelis_menten(PC_red, 1, KM_PC_red) - (k1/Keq * P700 * rf.michaelis_menten(PC_ox, 1, KM_PC_ox))

# def add_reaction_P700reduction_revMM(klas_model, common_params, PCtype="PC", P700type="P700"):
#     m = klas_model.model

#     klas_model = add_varied_parameter(
#         klas_model=klas_model,
#         name="k1",
#         value=common_params.loc["k1_secondorder"]
#     )

#     klas_model = add_varied_parameter(
#         klas_model=klas_model,
#         name="Keq_PCP700",
#         value=common_params.loc["Keq_PCP700"]
#     )

#     klas_model = add_varied_parameter(
#         klas_model=klas_model,
#         name="KM_PC_ox",
#         value=0.1
#     )

#     klas_model = add_varied_parameter(
#         klas_model=klas_model,
#         name="KM_PC_red",
#         value=0.1
#     )

#     m.add_reaction(
#         name="PS1_reduction",
#         fn=PS1_reduction_revMM,
#         args=[f"{P700type}+", f"{PCtype}_red", P700type, f"{PCtype}_ox", "k1", "KM_PC_red", "KM_PC_ox", "Keq_PCP700"],
#         stoichiometry={f"{P700type}+": -1, f"{PCtype}_ox":1}
#     )
#     return klas_model

# PC reduction as irreversible Mass Action
def add_reaction_PCreduction_MA(klas_model, common_params=common_params, PCtype="PC", suffix=""):
    m = klas_model.model
    klas_model = add_varied_parameter(
        klas_model=klas_model,
        name=f"k2{suffix}",
        value=common_params.loc["k2_secondorder"],
    )

    m.add_reaction(
        name=f"{PCtype}_reduction",
        fn=rf.mass_action_2s,
        args=[f"{PCtype}_ox", "PQH2", f"k2{suffix}"],
        stoichiometry={f"{PCtype}_ox": -1, "PQH2":-1} # "PQ":1
    )
    return klas_model

# PC reduction as two Michaelis Menten reactions
# def PCreduction_MM(PC_ox, PQH2, vmax2, KM_PQH2, KM_PC_red):
#     return rf.michaelis_menten(PC_ox,vmax2, KM_PC_red) * rf.michaelis_menten(PQH2, 1, KM_PQH2)

# def add_reaction_PCreduction_MM(klas_model, common_params, PCtype="PC"):
#     m = klas_model.model
#     klas_model = add_varied_parameter(
#         klas_model=klas_model,
#         name="v2max",
#         value=common_params.loc["v2max"]
#     )

#     klas_model = add_varied_parameter(
#         klas_model=klas_model,
#         name="KM_PC_red",
#         value=0.01
#     )

#     klas_model = add_varied_parameter(
#         klas_model=klas_model,
#         name="KM_PQH2",
#         value=0.01
#     )

#     m.add_reaction(
#         name=f"{PCtype}_reduction",
#         fn=PCreduction_MM,
#         args=[f"{PCtype}_ox", "PQH2", "v2max", "KM_PQH2", "KM_PC_red"],
#         stoichiometry={f"{PCtype}_ox": -1, "PQH2":-1}
#     )
#     return klas_model

# PQ reduction as irreversible Mass Action
def add_reaction_PQreduction_MA(klas_model, common_params):
    m = klas_model.model

    klas_model = add_varied_parameter(
        klas_model=klas_model,
        name="k4",
        value=1 #common_params.loc["k4"]
    )

    m.add_reaction(
        name="PQ_reduction",
        fn=rf.mass_action_1s,
        args=["PQ", "k4"],
        stoichiometry={"PQH2": 1}
    )
    return klas_model

# PC pool to PC bound transfer
# def add_reaction_PCtoPCbound_MA(klas_model, common_params):
#     m = klas_model.model

#     klas_model = add_varied_parameter(
#         klas_model=klas_model,
#         name="kpb",
#         value=1 #common_params.loc["k4"]
#     )
#     m.add_reaction(
#         name="PCbp_reduction",
#         fn=rf.mass_action_2s,
#         args=["PCfree_red", "PCpb_ox", "kpb"],
#         stoichiometry={"PCfree_ox": 1, "PCpb_ox":-1}
#     )
#     return klas_model

# Formation and dissociation of PC-P700 complex
def add_reaction_PCP700complex_2step(klas_model:KLASmodel, common_params, P700type="P700", PCtype="PC"):
    m=klas_model.model

    klas_model = add_varied_parameter(
        klas_model=klas_model,
        name="kPC_red-P700+complex_formation",
        value=common_params.loc["k1_secondorder"],
    )
    klas_model = add_varied_parameter(
        klas_model=klas_model,
        name="kPC_red-P700+complex_reaction",
        value=common_params.loc["k1_secondorder"],
    )

    m.add_reaction(
        name="PC_red-P700+complex_formation",
        fn=rf.mass_action_2s,
        args=[f"{P700type}+", f"{PCtype}_red", "kPC_red-P700+complex_formation"],
        stoichiometry={f"{P700type}+": -1, "PC_red-P700+":1}
    )

    m.add_reaction(
        name="PC_red-P700+complex_reaction",
        fn=rf.mass_action_1s,
        args=["PC_red-P700+", "kPC_red-P700+complex_reaction"],
        stoichiometry={"PC_red-P700+": -1, f"{PCtype}_ox":1}
    )
    return klas_model

# Formation and dissociation of PC-b6f complex
def add_reaction_PCb6fcomplex_2step(klas_model:KLASmodel, common_params, PCtype="PC"):
    m=klas_model.model

    klas_model = add_varied_parameter(
        klas_model=klas_model,
        name="kPC_ox-b6fcomplex_formation",
        value=common_params.loc["k2_secondorder"],
    )
    klas_model = add_varied_parameter(
        klas_model=klas_model,
        name="kPC_ox-b6fcomplex_reaction",
        value=common_params.loc["k2_secondorder"],
    )

    m.add_reaction(
        name="PC_ox-b6fcomplex_formation",
        fn=rf.mass_action_2s,
        args=[f"b6f", f"{PCtype}_ox", "kPC_ox-b6fcomplex_formation"],
        stoichiometry={f"b6f": -1, "PC_ox-b6f":1, f"{PCtype}_ox":-1}
    )

    m.add_reaction(
        name="PC_ox-b6fcomplex_reaction",
        fn=rf.mass_action_2s,
        args=["PQH2", "PC_ox-b6f", "kPC_ox-b6fcomplex_reaction"],
        stoichiometry={"PC_ox-b6f": -1, f"b6f":1, "PQH2":-0.5}
    )
    return klas_model

def add_formationreverse_PCb6fcomplex_2step(klas_model:KLASmodel, common_params, PCtype="PC"):
    m=klas_model.model

    klas_model = add_varied_parameter(
        klas_model=klas_model,
        name="kPC_ox-b6fcomplex_dissociation",
        value=common_params.loc["k1_secondorder"]*0.1,
    )

    m.add_reaction(
        name="PC_ox-b6fcomplex_dissociation",
        fn=rf.mass_action_1s,
        args=["PC_ox-b6f", "kPC_ox-b6fcomplex_dissociation"],
        stoichiometry={"b6f": 1, "PC_ox-b6f":-1, f"{PCtype}_ox":1}
    )
    return klas_model

def add_PSIIlightreactionConstant(klas_model:KLASmodel, common_params):
    m = klas_model.model

    klas_model = add_fixed_parameter(
        klas_model=klas_model,
        name="vPSII",
        value= Symbol("data_params:vPSII")
    )

    # Add a boolean value to easily switch light on and off
    m.add_parameter("light_on", 1)

    m.add_reaction(
        name="PSII_lightreaction",
        fn=rf.mass_action_1s,
        args=["vPSII", "light_on"],
        stoichiometry={"PQH2": 2}
    )
    return klas_model

def add_PSIIlightreactionMA(klas_model:KLASmodel, common_params):
    m = klas_model.model

    klas_model = add_fixed_parameter(
        klas_model=klas_model,
        name="vPSII",
        value= Symbol("data_params:vPSII")
    )

    # Add a boolean value to easily switch light on and off
    m.add_parameter("light_on", 1)

    m.add_reaction(
        name="PSII_lightreaction",
        fn=rf.mass_action_2s,
        args=["vPSII", "PQ", "light_on"],
        stoichiometry={"PQH2": 2}
    )
    return klas_model

def add_PSIlightreaction(klas_model:KLASmodel, common_params, P700type="P700"):
    m = klas_model.model

    klas_model = add_varied_parameter(
        klas_model=klas_model,
        name="kPSI",
        value= Symbol("data_params:vPSII") / Symbol("data_params:P700_t0") * 4 # estimate rate constant, 4 electrons per PSII action, icrease factor 10
    )

    m.add_reaction(
        name="PSI_lightreaction",
        fn=rf.mass_action_2s,
        args=[P700type, "kPSI", "light_on"],
        stoichiometry={f"{P700type}+": 1}
    )
    return klas_model

# %%
# klas_model = add_moiety_totalP700(klas_model, common_params, P700_moiety_compounds=["P700free+", "PC_red-P700+"])
# klas_model = add_moiety_totalPC(klas_model, common_params, PC_moiety_compounds=["PCfree_ox", "PC_ox-b6f"])

# %% [markdown]
# ## Definition of the models
# The models have the following layout
# ![expected model type](graphics/scheme_expected_dark.png)

# %% [markdown]
# ## Model $m_{aa}$
# Model of J. Appel with b6f replaced by PQ:
# - Variables: $[PQH_2]$, $[PC_{ox}]/[PC_{red}]$, $[P_{700}^+]/[P_{700}]$
# - ODES:
# $$
# \begin{align*}
#     \frac{d[P_{700}^+]}{dt} &= -k_1 [P_{700}^+] [PC_{red}]\\
#     \frac{d[PC_{ox}]}{dt} &= k_1 [P_{700}^+] [PC_{red}] - k_2 [PC_{ox}] [PQH_2]\\
# \end{align*}
# $$
# - unknowns: $k_1, k_2, [PQH_2]$

# %%
def get_model_maa(model_indices=None, data_params=data_params, common_params=common_params):
    klas_model = KLASmodel(model_indices)
    # Compounds
    klas_model = add_compounds_PQH2(klas_model, common_params)
    klas_model = add_compounds_PCP700pairs(klas_model, common_params)
    # Reactions
    klas_model = add_reaction_P700reduction_MA(klas_model, common_params)
    klas_model = add_reaction_PCreduction_MA(klas_model, common_params)
    return klas_model

# %% [markdown]
# ## Model $m_{aaxa}$

# %%
def get_model_maaxa(model_indices=None, data_params=data_params, common_params=common_params):
    klas_model = KLASmodel(model_indices)
    # Compounds
    klas_model = add_compounds_PQpair(klas_model, common_params)
    klas_model = add_compounds_PCP700pairs(klas_model, common_params)
    # Reactions
    klas_model = add_reaction_P700reduction_MA(klas_model, common_params)
    klas_model = add_reaction_PCreduction_MA(klas_model, common_params)
    klas_model = add_reaction_PQreduction_MA(klas_model, common_params)
    return klas_model

# %% [markdown]
# ## Model $m_{Aa}$
# Model with reversible P700 reduction:
# - Variables: $[PQH_2]$, $[PC_{ox}]/[PC_{red}]$, $[P_{700}^+]/[P_{700}]$
# - ODES:
# $$
# \begin{align*}
#     \frac{d[P_{700}^+]}{dt} &= -(k_1 [P_{700}^+] [PC_{red}] - k_1/K_{eqPCP700} [P_{700}] [PC_{ox}])\\
#     \frac{d[PC_{ox}]}{dt} &= (k_1 [P_{700}^+] [PC_{red}] - k_1/K_{eqPCP700} [P_{700}] [PC_{ox}]) - k_2 [PC_{ox}] [PQH_2]\\
# \end{align*}
# $$
# - unknowns: $k_1, k_2, [PQH_2], K_{eqPCP700}$

# %%
# def get_model_mAa(model_indices=None, data_params=data_params, common_params=common_params):
#     klas_model = KLASmodel(model_indices)
#     # Compounds
#     klas_model = add_compounds_PQH2(klas_model, common_params)
#     klas_model = add_compounds_PCP700pairs(klas_model, common_params)
#     # Reactions
#     klas_model = add_reaction_P700reduction_revMA(klas_model, common_params)
#     klas_model = add_reaction_PCreduction_MA(klas_model, common_params)
#     return klas_model

# %% [markdown]
# ## Model $m_{Aaxa}$
# Model with reversible p700 reduction and influx of electrons into PQ:
# - Variables: $[PQ]/[PQH_2]$, $[PC_{ox}]/[PC_{red}]$, $[P_{700}^+]/[P_{700}]$
# - ODES:
# $$
# \begin{align*}
#     \frac{d[P_{700}^+]}{dt} &= -(k_1 [P_{700}^+] [PC_{red}] - k_1/K_{eqPCP700} [P_{700}] [PC_{ox}])\\
#     \frac{d[PC_{ox}]}{dt} &= (k_1 [P_{700}^+] [PC_{red}] - k_1/K_{eqPCP700} [P_{700}] [PC_{ox}]) - k_2 [PC_{ox}] [PQH_2]\\
#     \frac{d[PQH_2]}{dt} &= - k_2 [PC_{ox}] [PQH_2] + k_4 [PQ]
# \end{align*}
# $$
# - unknowns: $k_1, k_2, k_4, [PQH_2], [PQ], K_{eqPCP700}$

# %%
# def get_model_mAaxa(model_indices=None, data_params=data_params, common_params=common_params):
#     klas_model = KLASmodel(model_indices)
#     # Compounds
#     klas_model = add_compounds_PQpair(klas_model, common_params)
#     klas_model = add_compounds_PCP700pairs(klas_model, common_params)
#     # Reactions
#     klas_model = add_reaction_P700reduction_revMA(klas_model, common_params)
#     klas_model = add_reaction_PCreduction_MA(klas_model, common_params)
#     klas_model = add_reaction_PQreduction_MA(klas_model, common_params)
#     return klas_model

# %% [markdown]
# ## Model $m_{amxa}$
# Model with PC reduction based on Michaelis Menten kinetics and influc of electrons into PQ:
# - Variables: $[PQ]/[PQH_2]$, $[PC_{ox}]/[PC_{red}]$, $[P_{700}^+]/[P_{700}]$
# - ODES:
# $$
# \begin{align*}
#     \frac{d[P_{700}^+]}{dt} &= -k_1 [P_{700}^+] [PC_{red}]\\
#     \frac{d[PC_{ox}]}{dt} &= k_1 [P_{700}^+] [PC_{red}] - k_2 \frac{[PC_{ox}] [PQH_2]}{(K_{MPC_{ox}} + [PC_{ox}])  (K_{M,b_6f} + [PQH_2])}\\
#     \frac{d[PQH_2]}{dt} &= - k_2 \frac{[PC_{ox}] [PQH_2]}{(K_{MPC_{ox}} + [PC_{ox}])  (K_{M,b_6f} + [PQH_2])} + k_4 [PQ]
# \end{align*}
# $$
# - unknowns: $k_1, k_2, k_4, [PQH_2], [PQ], K_{M,PC_{ox}}, K_{M,b_6f}$

# %%
# def get_model_mamxa(model_indices=None, data_params=data_params, common_params=common_params):
#     klas_model = KLASmodel(model_indices)
#     # Compounds
#     klas_model = add_compounds_PQpair(klas_model, common_params)
#     klas_model = add_compounds_PCP700pairs(klas_model, common_params)
#     # Reactions
#     klas_model = add_reaction_P700reduction_MA(klas_model, common_params)
#     klas_model = add_reaction_PCreduction_MM(klas_model, common_params)
#     klas_model = add_reaction_PQreduction_MA(klas_model, common_params)
#     return klas_model

# %% [markdown]
# ## Model $m_{ma}$
# Model with P700 reduction based on Michaelis Menten kinetics:
# - Variables: $[PQH_2]$, $[PC_{ox}]/[PC_{red}]$, $[P_{700}^+]/[P_{700}]$
# - ODES:
# $$
# \begin{align*}
#     \frac{d[P_{700}^+]}{dt} &= -k_1 [P_{700}^+] \left( \frac{[PC_{red}]}{K_{M,PC_{red}} + [PC_{red}]}\right), \textrm{assumption}: K_{M,PC_{red}} << [PC_{red}]\\
#     \frac{d[PC_{ox}]}{dt} &= k_1 [P_{700}^+] \left( \frac{[PC_{red}]}{K_{M,PC_{red}} + [PC_{red}]}\right) - k_2 [PC_{ox}] [PQH_2]\\
# \end{align*}
# $$
# with steady state equilibrium
# $$
# \begin{equation*}
#     k_3 [P_{700}] [h\nu] = k_1 [P_{700}^+] = k_2 [PC_{ox}] [PQH_2]
# \end{equation*}
# $$
# - unknowns: $k_1, k_2, [PQH_2], K_{M,PC_{red}}$

# %%
# def get_model_mma(model_indices=None, data_params=data_params, common_params=common_params):
#     klas_model = KLASmodel(model_indices)

#     klas_model = add_compounds_PCP700pairs(klas_model, common_params)
#     klas_model = add_compounds_PQH2(klas_model, common_params)

#     klas_model = add_reaction_P700reduction_MM(klas_model, common_params)
#     klas_model = add_reaction_PCreduction_MA(klas_model, common_params)

#     return klas_model

# %% [markdown]
# ## Model $m_{Maxa}$
# Model with P700 reduction described by reversible Michaelis Menten kientics and influx of electrons into PQ
# 
# Modified model based on J. Appel ($m_{1.1}$):
# - Variables: $[PQ]/[PQH_2]$, $[PC_{ox}]/[PC_{red}]$, $[P_{700}^+]/[P_{700}]$
# - ODES:
# $$
# \begin{align*}
#     \frac{d[P_{700}^+]}{dt} &= -(k_1 [P_{700}^+] \left( \frac{[PC_{red}]}{K_{M,PC_{red}}[PC_{red}]}\right) - \frac{k_1}{K_{eq}} [P_{700}] \left( \frac{[PC_{ox}]}{K_{M,PC_{ox}}[PC_{ox}]}\right)), \textrm{assumption}: K_{M,PC_{red}} << [PC_{red}]\\
#     \frac{d[PC_{ox}]}{dt} &= (k_1 [P_{700}^+] \left( \frac{[PC_{red}]}{K_{M,PC_{red}}[PC_{red}]}\right) - \frac{k_1}{K_{eq}} [P_{700}] \left( \frac{[PC_{ox}]}{K_{M,PC_{ox}}[PC_{ox}]}\right)) - k_2 [PC_{ox}] [PQH_2]\\
#     \frac{d[PQH_2]}{dt} &= - k_2 [PC_{ox}] [PQH_2] + k_4 [PQ]
# \end{align*}
# $$
# with steady state equilibrium
# $$
# \begin{equation*}
#     k_3 [P_{700}] [h\nu] = k_1 [P_{700}^+] = k_2 [PC_{ox}] [PQH_2]
# \end{equation*}
# $$
# - unknowns: $k_1, k_2, k_3, k_4, [PQH_2], [PQ], K_{M,PC_{red}}$
# - possibly $k_1$ and $k_3$ can be calculated form the initial reduction slopes

# %%
# def get_model_mMaxa(model_indices=None, data_params=data_params, common_params=common_params):
#     klas_model = KLASmodel(model_indices)
#     # Compounds
#     klas_model = add_compounds_PQpair(klas_model, common_params)
#     klas_model = add_compounds_PCP700pairs(klas_model, common_params)
#     # Reactions
#     klas_model = add_reaction_P700reduction_revMM(klas_model, common_params)
#     klas_model = add_reaction_PCreduction_MA(klas_model, common_params)
#     klas_model = add_reaction_PQreduction_MA(klas_model, common_params)
#     return klas_model

# %% [markdown]
# ## Model $m_{aa-pb}$
# Model of J. Appel with b6f replaced by PQ.
# Includes a pre-bound PC pool:
# - Variables: $[PQH_2]$, $[PC_{ox}]/[PC_{red}]$, $[PC^{pb}_{ox}]/[PC^{pb}_{red}]$, $[P_{700}^+]/[P_{700}]$
# - ODES:
# $$
# \begin{align*}
#     \frac{d[P_{700}^+]}{dt} &= -k_1 [P_{700}^+] [PC^{pb}_{red}]\\
#     \frac{d[PC^{pb}_{ox}]}{dt} &= k_1 [P_{700}^+] [PC^{pb}_{red}] - k_{pb} [PC^{pb}_{ox}] [PC_{red}]\\
#     \frac{d[PC_{ox}]}{dt} &= k_{pb} [PC^{pb}_{ox}] [PC_{red}] - k_2 [PC_{ox}] [PQH_2]\\
# \end{align*}
# $$
# - unknowns: $k_1, k_2, k_{pb}, [PQH_2]$

# %%
# def get_model_maaPB(model_indices=None, data_params=data_params, common_params=common_params):
#     klas_model = KLASmodel(model_indices)
#     # Compounds
#     klas_model = add_compounds_PCboundpair(klas_model, common_params)
#     klas_model = add_compounds_PCP700pairs(klas_model, common_params, PCtype="PCfree", PC_moiety_compounds=["PCfree_ox"])
#     klas_model = add_compounds_PQH2(klas_model, common_params)
#     klas_model = add_moiety_totalPC(klas_model, common_params)
#     # Reactions
#     klas_model = add_reaction_PCtoPCbound_MA(klas_model, common_params)
#     klas_model = add_reaction_P700reduction_MA(klas_model, common_params, PCtype="PCpb")
#     klas_model = add_reaction_PCreduction_MA(klas_model, common_params, PCtype="PCfree")
#     return klas_model

# %% [markdown]
# ## Model $m_{aa-pb2}$
# Model of J. Appel with b6f replaced by PQ.
# Includes a pre-bound PC pool:
# - Variables: $[PQH_2]$, $[PC_{ox}]/[PC_{red}]$, $[PC^{pb}_{ox}]/[PC^{pb}_{red}]$, $[P_{700}^+]/[P_{700}]$
# - ODES:
# $$
# \begin{align*}
#     \frac{d[P_{700}^+]}{dt} &= -k_1 [P_{700}^+] [PC^{pb}_{red}]\\
#     \frac{d[PC^{pb}_{ox}]}{dt} &= k_1 [P_{700}^+] [PC^{pb}_{red}] - k_{pb} [PC^{pb}_{ox}] [PC_{red}] - k_2 [PC_{ox}] [PQH_2]\\
#     \frac{d[PC_{ox}]}{dt} &= k_{pb} [PC^{pb}_{ox}] [PC_{red}] - k_2 [PC_{ox}] [PQH_2]\\
# \end{align*}
# $$
# - unknowns: $k_1, k_2, k_{pb}, [PQH_2]$

# %%
# def get_model_maaPB2(model_indices=None, data_params=data_params, common_params=common_params):
#     klas_model = KLASmodel(model_indices)
#     # Compounds
#     klas_model = add_compounds_PCboundpair(klas_model, common_params)
#     klas_model = add_compounds_PCP700pairs(klas_model, common_params, PCtype="PCfree", PC_moiety_compounds=["PCfree_ox"])
#     klas_model = add_compounds_PQH2(klas_model, common_params)
#     klas_model = add_moiety_totalPC(klas_model, common_params)
#     # Reactions
#     klas_model = add_reaction_PCtoPCbound_MA(klas_model, common_params)
#     klas_model = add_reaction_P700reduction_MA(klas_model, common_params, PCtype="PCpb")
#     klas_model = add_reaction_PCreduction_MA(klas_model, common_params, PCtype="PCfree")
#     klas_model = add_reaction_PCreduction_MA(klas_model, common_params, PCtype="PCpb", suffix="pb")
#     return klas_model

# %% [markdown]
# ## Model $m_{aaxa-pb}$
# Model of J. Appel with b6f replaced by PQ.
# Includes a pre-bound PC pool:
# - Variables: $[PQH_2]$, $[PC_{ox}]/[PC_{red}]$, $[PC^{pb}_{ox}]/[PC^{pb}_{red}]$, $[P_{700}^+]/[P_{700}]$
# - ODES:
# $$
# \begin{align*}
#     \frac{d[P_{700}^+]}{dt} &= -k_1 [P_{700}^+] [PC^{pb}_{red}]\\
#     \frac{d[PC^{pb}_{ox}]}{dt} &= k_1 [P_{700}^+] [PC^{pb}_{red}] - k_{pb} [PC^{pb}_{ox}] [PC_{red}]\\
#     \frac{d[PC_{ox}]}{dt} &= k_{pb} [PC^{pb}_{ox}] [PC_{red}] - k_2 [PC_{ox}] [PQH_2]\\
#     \frac{d[PQH_2]}{dt} &= - k_2 [PC_{ox}] [PQH_2] + k_4 [PQ]
# \end{align*}
# $$
# - unknowns: $k_1, k_2, k_{pb}, [PQH_2]$

# %%
# def get_model_maaxaPB(model_indices=None, data_params=data_params, common_params=common_params):
#     klas_model = KLASmodel(model_indices)
#     # Compounds
#     klas_model = add_compounds_PCboundpair(klas_model, common_params)
#     klas_model = add_compounds_PCP700pairs(klas_model, common_params, PCtype="PCfree",  PC_moiety_compounds=["PCfree_ox"])
#     klas_model = add_compounds_PQpair(klas_model, common_params)
#     klas_model = add_moiety_totalPC(klas_model, common_params)
#     # Reactions
#     klas_model = add_reaction_PCtoPCbound_MA(klas_model, common_params)
#     klas_model = add_reaction_P700reduction_MA(klas_model, common_params, PCtype="PCpb")
#     klas_model = add_reaction_PCreduction_MA(klas_model, common_params, PCtype="PCfree")
#     klas_model = add_reaction_PQreduction_MA(klas_model, common_params)
#     return klas_model

# %% [markdown]
# ## Model with PC-P700 complex and first order kinetics

# %%
def get_model_P700complex_2step(model_indices=None, data_params=data_params, common_params=common_params):
    klas_model = KLASmodel(model_indices)
    # Compounds
    klas_model = add_compounds_PCP700complex(klas_model, common_params)
    klas_model = add_compounds_PCP700pairs(klas_model, common_params, PCtype="PC", P700type="P700free", PC_moiety_compounds=["PC_ox", "PC_red-P700+"], P700_moiety_compounds=["P700free+", "PC_red-P700+"])
    klas_model = add_compounds_PQpair(klas_model, common_params)
    klas_model = add_moiety_totalP700(klas_model, common_params)

    # Reactions
    # klas_model = add_reaction_P700reduction_MA(klas_model, common_params, PCtype="PC")
    klas_model = add_reaction_PCreduction_MA(klas_model, common_params, PCtype="PC")
    klas_model = add_reaction_PQreduction_MA(klas_model, common_params)
    klas_model = add_reaction_PCP700complex_2step(klas_model, common_params, P700type="P700free")
    return klas_model

# %%
# # Created from b6f-P700 complex model
# def get_model_P700complex_2step(model_indices=None, data_params=data_params, common_params=common_params):
#     klas_model = KLASmodel(model_indices)
#     # Compounds
#     klas_model = add_compounds_PCP700complex(klas_model, common_params)
#     klas_model = add_compounds_PCP700pairs(klas_model, common_params, PCtype="PC", P700type="P700free", PC_moiety_compounds=["PC_ox", "PC_red-P700+"], P700_moiety_compounds=["P700free+", "PC_red-P700+"])
#     klas_model = add_compounds_PQpair(klas_model, common_params)
#     klas_model = add_moiety_totalP700(klas_model, common_params, P700_moiety_compounds=["P700free+", "PC_red-P700+"])

#     # Reactions
#     # klas_model = add_reaction_P700reduction_MA(klas_model, common_params, PCtype="PC")
#     klas_model = add_reaction_PQreduction_MA(klas_model, common_params)
#     klas_model = add_reaction_PCP700complex_2step(klas_model, common_params, P700type="P700free", PCtype="PC")
#     klas_model = add_reaction_PCreduction_MA(klas_model, common_params, PCtype="PC")
#     return klas_model

# %% [markdown]
# ## Model with Cyt-b_6f-PC and PC-P700 complex and first order kinetics

# %%
def get_model_P700B6fcomplexes(model_indices=None, data_params=data_params, common_params=common_params):
    klas_model = KLASmodel(model_indices)
    
    # Compounds
    klas_model = add_compounds_PCP700complex(klas_model, common_params)
    klas_model = add_compounds_PCb6fcomplex(klas_model, common_params)
    klas_model = add_compounds_PCP700pairs(klas_model, common_params, PCtype="PCfree", P700type="P700free", PC_moiety_compounds=["PCfree_ox", "PC_red-P700+", "PC_ox-b6f"], P700_moiety_compounds=["P700free+", "PC_red-P700+"])
    klas_model = add_compounds_PQpair(klas_model, common_params)
    klas_model = add_compounds_b6f(klas_model, common_params)
    klas_model = add_moiety_totalP700(klas_model, common_params, P700_moiety_compounds=["P700free+", "PC_red-P700+"])
    klas_model = add_moiety_totalPC(klas_model, common_params, PC_moiety_compounds=["PCfree_ox", "PC_ox-b6f"])

    # Reactions
    # klas_model = add_reaction_P700reduction_MA(klas_model, common_params, PCtype="PC")
    klas_model = add_reaction_PQreduction_MA(klas_model, common_params)
    klas_model = add_reaction_PCP700complex_2step(klas_model, common_params, P700type="P700free", PCtype="PCfree")
    klas_model = add_reaction_PCb6fcomplex_2step(klas_model, common_params, PCtype="PCfree")
    return klas_model

# %% [markdown]
# ## Model with Cyt-b_6f-PC and PC-P700 complex and first order kinetics with light

# %%
def get_model_P700B6fcomplexes_light(model_indices=None, data_params=data_params, common_params=common_params, PSIIfunction="constant"):
    klas_model = KLASmodel(model_indices)
    
    # Compounds
    klas_model = add_compounds_PCP700complex(klas_model, common_params)
    klas_model = add_compounds_PCb6fcomplex(klas_model, common_params)
    klas_model = add_compounds_PCP700pairs(klas_model, common_params, PCtype="PCfree", P700type="P700free", PC_moiety_compounds=["PCfree_ox", "PC_red-P700+", "PC_ox-b6f"], P700_moiety_compounds=["P700free+", "PC_red-P700+"])
    klas_model = add_compounds_PQpair(klas_model, common_params)
    klas_model = add_compounds_b6f(klas_model, common_params)
    klas_model = add_moiety_totalP700(klas_model, common_params, P700_moiety_compounds=["P700free+", "PC_red-P700+"])
    klas_model = add_moiety_totalPC(klas_model, common_params, PC_moiety_compounds=["PCfree_ox", "PC_ox-b6f"])

    # Reactions
    # klas_model = add_reaction_P700reduction_MA(klas_model, common_params, PCtype="PC")
    klas_model = add_reaction_PQreduction_MA(klas_model, common_params)
    klas_model = add_reaction_PCP700complex_2step(klas_model, common_params, P700type="P700free", PCtype="PCfree")
    klas_model = add_reaction_PCb6fcomplex_2step(klas_model, common_params, PCtype="PCfree")

    # Light reactions
    if PSIIfunction == "constant":
        klas_model = add_PSIIlightreactionConstant  (klas_model, common_params)
    elif PSIIfunction == "MA":
            klas_model = add_PSIIlightreactionMA  (klas_model, common_params)
    klas_model = add_PSIlightreaction(klas_model, common_params, P700type="P700free")
    return klas_model

# %% [markdown]
# ## Model with Cyt-b_6f-PC (reversible) and PC-P700 complex and first order kinetics

# %%
def get_model_P700B6fcomplexes_rev(model_indices=None, data_params=data_params, common_params=common_params):
    klas_model = KLASmodel(model_indices)
    
    # Compounds
    klas_model = add_compounds_PCP700complex(klas_model, common_params)
    klas_model = add_compounds_PCb6fcomplex(klas_model, common_params)
    klas_model = add_compounds_PCP700pairs(klas_model, common_params, PCtype="PCfree", P700type="P700free", PC_moiety_compounds=["PCfree_ox", "PC_red-P700+", "PC_ox-b6f"], P700_moiety_compounds=["P700free+", "PC_red-P700+"])
    klas_model = add_compounds_PQpair(klas_model, common_params)
    klas_model = add_compounds_b6f(klas_model, common_params)
    klas_model = add_moiety_totalP700(klas_model, common_params, P700_moiety_compounds=["P700free+", "PC_red-P700+"])
    klas_model = add_moiety_totalPC(klas_model, common_params, PC_moiety_compounds=["PCfree_ox", "PC_ox-b6f"])

    # Reactions
    # klas_model = add_reaction_P700reduction_MA(klas_model, common_params, PCtype="PC")
    klas_model = add_reaction_PQreduction_MA(klas_model, common_params)
    klas_model = add_reaction_PCP700complex_2step(klas_model, common_params, P700type="P700free", PCtype="PCfree")
    klas_model = add_reaction_PCb6fcomplex_2step(klas_model, common_params, PCtype="PCfree")
    klas_model = add_formationreverse_PCb6fcomplex_2step(klas_model, common_params, PCtype="PCfree")
    return klas_model

# %% [markdown]
# ## Model with Cyt-b_6f-PC (reversible) and PC-P700 complex and first order kinetics in light

# %%
def get_model_P700B6fcomplexes_revLight(model_indices=None, data_params=data_params, common_params=common_params, PSIIfunction="constant"):
    klas_model = KLASmodel(model_indices)
    
    # Compounds
    klas_model = add_compounds_PCP700complex(klas_model, common_params)
    klas_model = add_compounds_PCb6fcomplex(klas_model, common_params)
    klas_model = add_compounds_PCP700pairs(klas_model, common_params, PCtype="PCfree", P700type="P700free", PC_moiety_compounds=["PCfree_ox", "PC_red-P700+", "PC_ox-b6f"], P700_moiety_compounds=["P700free+", "PC_red-P700+"])
    klas_model = add_compounds_PQpair(klas_model, common_params)
    klas_model = add_compounds_b6f(klas_model, common_params)
    klas_model = add_moiety_totalP700(klas_model, common_params, P700_moiety_compounds=["P700free+", "PC_red-P700+"])
    klas_model = add_moiety_totalPC(klas_model, common_params, PC_moiety_compounds=["PCfree_ox", "PC_ox-b6f"])

    # Reactions
    # klas_model = add_reaction_P700reduction_MA(klas_model, common_params, PCtype="PC")
    klas_model = add_reaction_PQreduction_MA(klas_model, common_params)
    klas_model = add_reaction_PCP700complex_2step(klas_model, common_params, P700type="P700free", PCtype="PCfree")
    klas_model = add_reaction_PCb6fcomplex_2step(klas_model, common_params, PCtype="PCfree")
    klas_model = add_formationreverse_PCb6fcomplex_2step(klas_model, common_params, PCtype="PCfree")

    # Light reactions
    if PSIIfunction == "constant":
        klas_model = add_PSIIlightreactionConstant  (klas_model, common_params)
    elif PSIIfunction == "MA":
            klas_model = add_PSIIlightreactionMA  (klas_model, common_params)
    klas_model = add_PSIlightreaction(klas_model, common_params, P700type="P700free")
    return klas_model


# Collect all models
def get_models_dict():
    return {
        "maa":{
            "get_model_function": get_model_maa,
            "protocol_function": None,
            "df_offset": 0,
            "label": "sMA",
        },
        # "mAa":{
        #     "get_model_function": get_model_mAa,
            # "protocol_function": None,
            # "df_offset": 0,
        # },
        "maaxa":{
            "get_model_function": get_model_maaxa,
            "protocol_function": None,
            "df_offset": 0,
            "label": "sMA + e$^-$influx",
        },
        # "mAaxa":{
        #     "get_model_function": get_model_mAaxa,
        #     "protocol_function": None,
        #     "df_offset": 0,
        # },
        # "mamxa":{
        #     "get_model_function": get_model_mamxa,
            # "protocol_function": None,
            # "df_offset": 0,
        # },
        # "mma":{
        #     "get_model_function": get_model_mma,
            # "protocol_function": None,
            # "df_offset": 0,
        # },
        # "mMaxa":{
        #     "get_model_function": get_model_mMaxa,
            # "protocol_function": None,
            # "df_offset": 0,
        # },
        # "maaPB":{
        #     "get_model_function": get_model_maaPB,
        #     "protocol_function": None,
        #     "df_offset": 0,
        # },
        # "maaPB2":{
        #     "get_model_function": get_model_maaPB2,
            # "protocol_function": None,
            # "df_offset": 0,
        # },
        # "maaxaPB":{
        #     "get_model_function": get_model_maaxaPB,
        #     "protocol_function": None,
        #     "df_offset": 0,
        # },
        "mP700complex_2step":{
            "get_model_function": get_model_P700complex_2step,
            "protocol_function": None,
            "df_offset": 0,
            "label": "cP700",
        },
        "P700B6fcomplexes":{
            "get_model_function": get_model_P700B6fcomplexes,
            "protocol_function": None,
            "df_offset": 0,
            "label": "cDual",
        },
        "P700B6fcomplexes_light":{
            "get_model_function": get_model_P700B6fcomplexes_light,
            "protocol_function": fnc.create_protocol_lightDarkTransition(t_switch=0.1),
            "df_offset": 0.1,
            "label": "cDual+Light",
        },
        # "P700B6fcomplexes_rev":{
        #     "get_model_function": get_model_P700B6fcomplexes_rev,
        #     "protocol_function": None,
        #     "df_offset": 0,
        # },
        # "P700B6fcomplexes_revLight":{
        #     "get_model_function": get_model_P700B6fcomplexes_revLight,
        #     "protocol_function": fnc.create_protocol_lightDarkTransition(t_switch=0.1),
        #     "df_offset": 0.1,
        #     "label": "cDual+Light",
        # },
    }
