# %%
import pandas as pd
import matplotlib.pyplot as plt

# %%
# ## Import data
dir_path = "/home/tobias/University"

# %%
df = pd.read_excel(dir_path + "/nondisclose_data/appel2022/WT 50x 190613.xlsx", header=None)

# %%
# Get the light intensities
intens = pd.read_excel(dir_path + "/nondisclose_data/appel2022/Lightintensities.xlsx", header=None, names=["AL", "light_intensity"])
intens.loc[:,"AL"] = ["AL"+"{:02d}".format(int(x)) for x in intens.loc[:,"AL"]]
intens = intens.set_index("AL").loc[:,"light_intensity"]
intens.head()

# %% [markdown]
# ### Clean the data
# Convert the actinic light identifier into a common format
light_numbers = df.iloc[0,1:].replace("^[^0-9]*([0-9]+)$", "\\1", regex=True)
lights = pd.Series(["{:02d}".format(int(x)) for x in light_numbers])
df.iloc[0,1:] = "AL" + lights

# %%
# Get the unique light identifiers
lights_unq = ["AL" + x for x in sorted(list(set(lights)))]

# %%
# Clean the data

# Rename the actinic light for better sorting
df.iloc[0,:]

# Restructure the header and remove the header rows
colnams = df.iloc[1,:] + "_" + df.iloc[0,:]
colnams[0] = "time/s"
colnams = colnams.replace("(^.*)-MT-Neu ([A-Za-z\.]+)_(.*)$", "\\3_\\1/\\2", regex=True)

colnams = colnams.replace("PC", "PC_ox", regex=True)
colnams = colnams.replace("P700", "P700+", regex=True)

df = df.set_axis(colnams, axis=1)

df = df.drop([0,1])

# Remove empty rows and rename index
df = df.dropna(how="any")
df = df.set_axis(df.iloc[:,0], axis=0)

# %%
# Rescale the data
# According to J. Appel the rescale factors to µM are 0.064 (P700) and 0.254 (PC)
rescale_columns = {
    "PC": {
        "which": df.columns.str.contains("_PC"), 
        "value": 0.254 # [µM AU^-1]
    },
    "P700": {
        "which":df.columns.str.contains("_P700"),
        "value": 0.064 # [µM AU^-1]
    },
    }

for i in rescale_columns:
    df.loc[:,rescale_columns[i]["which"]] = df.loc[:,rescale_columns[i]["which"]] * rescale_columns[i]["value"]

# %%
# Plot the data
def plot_sub(df, sub=None, lights=lights_unq):
    fig,axes = plt.subplots(len(lights), 1, sharey=True)

    if sub is not None:
        df_sub = df.loc[sub[0]:sub[1]]
    else:
        df_sub = df

    for i, (light, ax) in enumerate(zip(lights, axes.flatten())):
        df_sub.filter(regex=light).plot(ax=ax)
    fig.set_size_inches(7,10)
    fig.tight_layout()
    return fig, axes
