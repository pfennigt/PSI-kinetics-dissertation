import matplotlib.pyplot as plt
import numpy as np
from cycler import cycler

figsize_default = 7 # inches
element_scaling = 0.5


# Function for setting the default figure size
def figsize(rel_width, rel_height):
    return (rel_width * figsize_default, rel_height * figsize_default)


# Function for labelling figures with letters
def label_figure(fig, pos, label, size=13):
    if isinstance(pos, str):
        if pos == "top left":
            pos = (0, 1.01)
        elif pos == "top right":
            pos = (0.98, 1.01)
    
    if isinstance(pos, tuple):
        fig.text(*pos, label, size=size)


# Get a factor of the original rcParam as value
def rcfac(rckwarg: str, factor: float):
    old = plt.rcParams.get(rckwarg)
    if isinstance(old, int):
        return int(np.round(old * factor))
    elif isinstance(old, float):
        return old * factor
    elif old is None:
        raise ValueError(f"not an rcParam: {rckwarg}")
    else:
        raise ValueError(f"unsupported type of rcParam: {type(old)}")

# Set the default parameters for plots

# Generally halve the size and width of fonts, lines, etc.
# plt.rcParams.update(
#     {k:v*element_scaling for k,v in plt.rcParams.items() if (k.endswith("size") or k.endswith("width") or k.endswith("pad")) and isinstance(v, (int, float))}
# )

plt.rcParams["figure.max_open_warning"] = 30
plt.rcParams['figure.dpi'] = 150  # 600 DPI

# Set the default line colors

cmaps = ['Pastel1', 'Pastel2', 'Paired', 'Accent', 'Dark2', 'Set1', 'Set2', 'Set3', 'tab10', 'tab20', 'tab20b', 'tab20c']

# 4
default_cmap_index=4
default_cmap = plt.get_cmap(cmaps[4])
default_cmap_colors = default_cmap.colors
plt.rcParams['axes.prop_cycle'] = cycler('color', default_cmap_colors)


# Define the figures
thesis_figures = {}

# Create figure 1
thesis_figures["darkLightOverview"] = {"main": plt.figure(figsize=figsize(1, 0.7))}


# Create figure 2
thesis_figures["oxygen"] = {"main": plt.figure(figsize=figsize(1, 0.4))}

