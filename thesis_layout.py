import matplotlib.pyplot as plt
import numpy as np
from cycler import cycler
from matplotlib.colors import ListedColormap

figsize_default = 7 # inches
element_scaling = 0.5


# Function for setting the default figure size
def figsize(rel_width, rel_height):
    return (rel_width * figsize_default, rel_height * figsize_default)

label_bbox=dict(
        boxstyle='round,pad=0.1',  # Rounded corners
        facecolor='white',         # White background
        edgecolor='none',          # No border
        alpha=0.7                  # Semi-transparency
    )

# Function for labelling figures with letters
def label_figure(fig, pos, label, size=13):
    if isinstance(pos, str):
        if pos == "top left":
            pos = (0, 1.01)
        elif pos == "top right":
            pos = (0.98, 1.01)
    
    if isinstance(pos, tuple):
        fig.text(*pos, label, size=size, weight="bold", bbox=label_bbox)

def label_axis(ax, pos, label, size=13, ha=None, va="top"):
    if isinstance(pos, str):
        if pos == "top left":
            pos = (0.05, 0.95)
            ha="left"
        elif pos == "top right":
            pos = (0.95, 0.95)
            ha="right"
    
    if isinstance(pos, tuple):
        ax.text(*pos, label, size=size, transform=ax.transAxes, ha=ha, va=va, weight="bold", bbox=label_bbox)

def label_axes(axes, pos, start_label_int=0, size=13, ha=None):
    for i,ax in enumerate(axes.flatten()):
        label_axis(ax, pos, chr(i+65+start_label_int), size=13, ha=ha)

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

# Set the dpi for exporting
export_dpi = 300
export_formats = ["png", "pdf", "svg"]

# Set the default line colors

cmaps = ['Pastel1', 'Pastel2', 'Paired', 'Accent', 'Dark2', 'Set1', 'Set2', 'Set3', 'tab10', 'tab20', 'tab20b', 'tab20c']

# 4
default_cmap_index=4
_default_cmap = plt.get_cmap(cmaps[4])
default_cmap = ListedColormap([_default_cmap.colors[x] for x in [0,1,2,5,7]])
default_cmap_colors = default_cmap.colors
plt.rcParams['axes.prop_cycle'] = cycler('color', default_cmap_colors)

plt.rcParams["figure.titleweight"] = "bold"
# plt.rcParams["figure.titlesize"] = "x-large"


# Define the figures
thesis_figures = {}

# Create figure 1
thesis_figures["darkLightOverview"] = {"main": plt.figure(figsize=figsize(1, 0.7))}


# Create figure 2
thesis_figures["oxygen"] = {"main": plt.figure(figsize=figsize(1, 0.4))}


# Create figure 3
fig = plt.figure(constrained_layout=True, figsize=figsize(1, 1.2))
gs = fig.add_gridspec(2,1, height_ratios=[1,0.3])

sfig1 = fig.add_subfigure(gs[0])
sfig2 = fig.add_subfigure(gs[1])
# label_figure(sfig2, pos=(0.1, 0.95), label="I")

thesis_figures["LightDark_WT_AL"] = {
    "main": fig,
    "A": sfig1,
    "I": sfig2,
}

# Create figure 4
thesis_figures["LightDark_WT_AL_parameters"] = {"main": plt.figure(figsize=figsize(1, 0.8))}


# Create figure 5
fig = plt.figure(constrained_layout=True, figsize=figsize(1, 1.2))
gs = fig.add_gridspec(2,1, height_ratios=[1,0.3])

sfig1 = fig.add_subfigure(gs[0])
sfig2 = fig.add_subfigure(gs[1])
# label_figure(sfig2, pos=(0.1, 0.95), label="I")

thesis_figures["LightDark_WT_ALBLFR"] = {
    "main": fig,
    "A": sfig1,
    "I": sfig2,
}

# Create figure 6
thesis_figures["LightDark_WT_ALBLFR_parameters"] = {"main": plt.figure(figsize=figsize(1, 0.4))}

# Create figure 7
fig = plt.figure(constrained_layout=True, figsize=figsize(1, 1.2))
gs = fig.add_gridspec(2,1, height_ratios=[1,0.3])

sfig1 = fig.add_subfigure(gs[0])
sfig2 = fig.add_subfigure(gs[1])
# label_figure(sfig2, pos=(0.1, 0.95), label="I")

thesis_figures["LightDark_allGeno_AL"] = {
    "main": fig,
    "A": sfig1,
    "I": sfig2,
}

# Create figure 8
thesis_figures["LightDark_allGeno_AL_parameters"] = {"main": plt.figure(figsize=figsize(1, 0.7))}

# Create figure 9
thesis_figures["lightDarkSimulation"] = {"main": plt.figure(figsize=figsize(1, 1.2))}

# Create figure 10
thesis_figures["DIRKSimulation"] = {"main": plt.figure(figsize=figsize(1, 0.7))}

# Create figure 11
thesis_figures["DIRKAnalysis"] = {"main": plt.figure(figsize=figsize(0.7, 0.7))}

# Create figure 12
fig = plt.figure(constrained_layout=True, figsize=figsize(1, 1))
gs = fig.add_gridspec(2,1)

sfig1 = fig.add_subfigure(gs[0])
# label_figure(sfig1, pos="top left", label="A")
sfig2 = fig.add_subfigure(gs[1])
# label_figure(sfig2, pos="top left", label="B")

thesis_figures["parameter_est"] = {
    "main": fig,
    "A": sfig1,
    "B": sfig2,
}

# Create figure 13
fig = plt.figure(constrained_layout=True, figsize=figsize(0.5, 1.2))
gs = fig.add_gridspec(2,1, height_ratios=[1,0.3])

sfig1 = fig.add_subfigure(gs[0])
sfig2 = fig.add_subfigure(gs[1])
# label_figure(sfig2, pos=(0.1, 0.95), label="I")

thesis_figures["LightDark_D1D2_AL"] = {
    "main": fig,
    "A": sfig1,
    "I": sfig2,
}