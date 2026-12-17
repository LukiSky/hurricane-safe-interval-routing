#%% md
# Safe re-routing of cargo ships around hurricanes: a time-dependent A\* with exact safe intervals

Two planners are built and run on the same voyage: a standard A\*, which
knows only distance, and the proposed A\*, which holds time as exact safe
intervals and lets the ship wait. A third planner, the delayed A\*, keeps the
standard A\*'s route and only delays the departure.

Parts 1 and 2 load the data and build the world the planners share. Part 3 is
the method and Part 4 builds the three planners on Hurricane Irma. Part 5 runs
them through ten hurricanes, one animated scenario each, and Part 6 evaluates
them on risk exposure, distance, time, fuel and fuel cost. Part 7 draws the
report's figures from these results.

**Contents**

- Setup: the libraries and folders
- Part 1: The data (1.1 to 1.5)
- Part 2: The environment both routers plan in (2.1 and 2.2)
- Part 3: The method (3.1 to 3.8)
- Part 4: The three planners (4.1 to 4.3)
- Part 5: Ten hurricanes, one scenario each (5.1 and 5.2)
- Part 6: Evaluation (6.1 to 6.4)
- Part 7: The report's figures
- References

## The problem

Pathfinding searches a graph of places and assumes the cost of a move never
changes. That assumption is what lets it tick a place off and never reconsider
it.

A hurricane breaks the assumption. Whether a patch of ocean is safe depends on
**when** you are in it, and a ship takes four days to get from the Windward
Passage to Houston, by which time the storm has moved a thousand miles.

So the question is not *"is this water passable?"*, which has no answer, but
*"is it passable **at the hour I will be there**?"* Answering that means the
search has to carry a **time** as well as a position, and doing so without the
search exploding is the whole method.

#%% md
---
## Setup

Every library the notebook uses is imported here, once, and the folders it reads
from are set. The notebook finds `Datasets/` from either the project folder or
`notebooks/`.

#%% code
import base64
import json
import math
import time
from collections import deque
from contextlib import contextmanager
from datetime import timedelta
from heapq import heappush, heappop
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import PIL.Image
import pyarrow.parquet
import xarray
from IPython.display import Image, Markdown, display
from matplotlib import patheffects
from matplotlib.lines import Line2D
from matplotlib.offsetbox import AnchoredOffsetbox, HPacker, TextArea, VPacker
from matplotlib.patches import FancyBboxPatch, Patch
from matplotlib.ticker import FuncFormatter, NullFormatter

import networkx     # the baseline A*, and the only algorithm I did not write myself

HERE = Path.cwd()
PROJECT_FOLDER = HERE.parent if HERE.name == "notebooks" else HERE
DATASET_FOLDER = PROJECT_FOLDER / "Datasets"

print("numpy    ", np.__version__)
print("pandas   ", pd.__version__)
print("networkx ", networkx.__version__)
print("datasets ", DATASET_FOLDER.relative_to(PROJECT_FOLDER))

#%% md
---
# Part 1: The data

Before the details, here is how the whole thing fits together. Both
routers get an identical environment, and one audit judges both.

![How the data becomes a comparison](images/fig_pipeline.png)

Four sources. I show the head of each and say what I use it for.

| source | provider | what I take from it |
|---|---|---|
| HURDAT2 best track | NOAA / National Hurricane Center | where the storm was, every 6 hours |
| WAVERYS wave reanalysis | Copernicus Marine Service | wave height, every 3 hours |
| World Port Index | US NGA, Publication 150 | start and end positions |
| AIS vessel traffic | NOAA Marine Cadastre | which water cargo ships actually use |

#%% md
## 1.1 HURDAT2: where the storm was

A plain text file with an unusual layout: a header line for each storm, then
that many lines of positions. So it needs parsing by hand.

#%% code
hurdat_file = DATASET_FOLDER / "HURDAT2" / "hurdat2-atlantic-1851-2025.txt"

def read_hurdat2_best_track(file_path):
    """Read NOAA's best-track file into a tidy table, one row per position fix.

    The file alternates between two kinds of line:
        header   AL092022,   IAN,  41,     <- storm id, name, number of fixes below
        fix      20220923, 1200, , TD, 13.2N, 60.3W, 30, 1006, ...
    """
    position_fixes = []
    lines = [line.strip() for line in open(file_path) if line.strip()]

    line_number = 0
    while line_number < len(lines):
        header_fields = [field.strip() for field in lines[line_number].split(",")]
        storm_identifier = header_fields[0]
        storm_name = header_fields[1]
        number_of_fixes = int(header_fields[2])
        line_number += 1

        for offset in range(number_of_fixes):
            fields = [field.strip() for field in lines[line_number + offset].split(",")]
            # position carries a hemisphere letter, e.g. "13.2N" or "60.3W"
            latitude_text, longitude_text = fields[4], fields[5]
            north = latitude_text[-1] == "N"
            east = longitude_text[-1] == "E"
            latitude = float(latitude_text[:-1]) * (1 if north else -1)
            longitude = float(longitude_text[:-1]) * (1 if east else -1)

            position_fixes.append({
                "storm_identifier": storm_identifier,
                "storm_name": storm_name,
                "time_utc": pd.to_datetime(fields[0] + fields[1], format="%Y%m%d%H%M"),
                "status": fields[3],
                "latitude": latitude,
                "longitude": longitude,
                "max_wind_knots": float(fields[6]),
            })
        line_number += number_of_fixes

    return pd.DataFrame(position_fixes)

all_storm_tracks = read_hurdat2_best_track(hurdat_file)

STORM_IDENTIFIER = "AL112017"                       # Hurricane Irma, September 2017
is_this_storm = all_storm_tracks["storm_identifier"] == STORM_IDENTIFIER
storm_track = all_storm_tracks[is_this_storm].reset_index(drop=True)

years = all_storm_tracks["time_utc"].dt.year
print(f"whole file : {len(all_storm_tracks):,} position fixes, "
      f"{all_storm_tracks['storm_identifier'].nunique():,} storms, "
      f"{years.min()}-{years.max()}")
print(f"Irma       : {len(storm_track)} fixes, "
      f"{storm_track['time_utc'].min().date()} to "
      f"{storm_track['time_utc'].max().date()}, "
      f"peak wind {storm_track['max_wind_knots'].max():.0f} knots")
print()
storm_track.head()

#%% md
## 1.2 Copernicus WAVERYS: the state of the sea

The variable is `VHM0`, **significant wave height**: the average height of the
highest third of the waves. It is the number a ship's weather limit is written
in, so everything here turns on it.

Worth noting: a reanalysis like this, and the post-season best track above, did
not exist while the storm was happening. Routing against them answers *"what was
the best route that existed?"*, not *"what could a bridge have done on the
day?"*

#%% code
wave_data = xarray.open_dataset(DATASET_FOLDER / "CMEMS" / "waverys_201709.nc")

print("variables :", list(wave_data.data_vars))
print("time      :", str(wave_data["time"].values[0])[:16], "to",
      str(wave_data["time"].values[-1])[:16],
      f"({wave_data.sizes['time']} steps, 3 hours apart)")
print(f"latitude  : {float(wave_data['latitude'].min())} "
      f"to {float(wave_data['latitude'].max())}")
print(f"longitude : {float(wave_data['longitude'].min())} "
      f"to {float(wave_data['longitude'].max())}")
print()

one_time_slice = (wave_data["VHM0"].sel(time="2017-09-09T00:00:00", method="nearest")
                  .to_dataframe().reset_index()
                  .rename(columns={"latitude": "latitude", "longitude": "longitude",
                                   "VHM0": "wave_height_metres"})
                  .dropna(subset=["wave_height_metres"]))

print(f"one 3-hourly slice has {len(one_time_slice):,} sea points, ranging "
      f"{one_time_slice['wave_height_metres'].min():.2f} to "
      f"{one_time_slice['wave_height_metres'].max():.2f} m")
one_time_slice[["time", "latitude", "longitude", "wave_height_metres"]].head()

#%% md
## 1.3 World Port Index: where the voyage starts and ends

#%% code
port_table = pd.read_csv(DATASET_FOLDER / "Ports" / "wpi_pub150.csv", low_memory=False)
port_table = port_table[["Main Port Name", "Latitude", "Longitude",
                         "Harbor Size", "Country Code"]]
port_table.columns = ["port_name", "latitude", "longitude", "harbour_size", "country"]

ORIGIN_PORT_NAME = "Cap Haitien"      # Haiti, on the Windward Passage
DESTINATION_PORT_NAME = "Houston"     # Texas, at the far end of the Gulf of Mexico

origin_latitude, origin_longitude = port_table.loc[
    port_table["port_name"] == ORIGIN_PORT_NAME, ["latitude", "longitude"]].iloc[0]
destination_latitude, destination_longitude = port_table.loc[
    port_table["port_name"] == DESTINATION_PORT_NAME, ["latitude", "longitude"]].iloc[0]

print(f"ports in the file: {len(port_table):,}")
print()
print(f"origin      {ORIGIN_PORT_NAME:10s} "
      f"{origin_latitude:8.3f} N {origin_longitude:9.3f} E")
print(f"destination {DESTINATION_PORT_NAME:10s} "
      f"{destination_latitude:8.3f} N {destination_longitude:9.3f} E")
print()
port_table[port_table["port_name"].isin([ORIGIN_PORT_NAME, DESTINATION_PORT_NAME])]

#%% md
## 1.4 AIS: which water a loaded ship can actually use

Not-land is not the same as navigable: the banks around the Bahamas show up as
sea, but they are about three metres deep. So near land I keep only water that
cargo ships were actually seen using. Building that mask from about 2.9 million
AIS points is slow, so it was done once in `scripts/build_nav_mask.py`; here I
load the result. The mask was built on the Natural Earth coastline, which is
not quite the wave model's, so 2.1 counts the water it removes by each cause.

#%% code
navigable_mask_info = json.loads(
    (PROJECT_FOLDER / "simulation/viewer/data/routing/navmask.json").read_text())

refused_cells = navigable_mask_info["refused_cells"]
water_cells = navigable_mask_info["water_cells"]

print(f"built from        {navigable_mask_info['built_from']}")
print(f"AIS position fixes{navigable_mask_info['fixes']:>12,}")
print(f"distinct vessels  {navigable_mask_info['vessels']:>12,}")
print(f"cells refused     {refused_cells:>12,} of {water_cells:,}"
      f"  ({refused_cells / water_cells * 100:.1f}%)")
print()
print("the rule used:")
print(" ", navigable_mask_info["rule"])
print()
print("why the rule is one-sided:")
print(" ", navigable_mask_info["why_one_sided"])

#%% md
## 1.5 The four sources in numbers

What each source holds and what it looks like. Every map is labelled with the
main ports and seas, so the start (**Cap Haitien**) and the end (**Houston**) are
easy to find.

#%% code
# Shared by every map from here on: the study box, the ports and seas that
# are named on the maps, and the WAVERYS land.
# The box every dataset in the project is clipped to.
STUDY_SOUTH, STUDY_NORTH = 15.0, 40.0
STUDY_WEST, STUDY_EAST = -100.0, -60.0

# Land, as the wave model sees it: a point with no wave value at ANY time in
# the month. Part 2 builds the same thing again on the finer routing grid.
monthly_wave_heights = wave_data["VHM0"].values          # (time, latitude, longitude)
waverys_is_land = np.isnan(monthly_wave_heights).all(axis=0)
waverys_extent = [float(wave_data["longitude"].min()), float(wave_data["longitude"].max()),
                  float(wave_data["latitude"].min()), float(wave_data["latitude"].max())]

port_is_in_box = (port_table["latitude"].between(STUDY_SOUTH, STUDY_NORTH)
                  & port_table["longitude"].between(STUDY_WEST, STUDY_EAST))
ports_in_box = port_table[port_is_in_box].copy()

# The ports worth naming on a map: display name -> name in the World Port Index.
# The index spells Havana "Bahai De La Habana", hence the mapping.
PORTS_TO_LABEL = {
    ORIGIN_PORT_NAME: ORIGIN_PORT_NAME,
    DESTINATION_PORT_NAME: DESTINATION_PORT_NAME,
    "New Orleans": "New Orleans", "Corpus Christi": "Corpus Christi",
    "Veracruz": "Veracruz", "Tampa": "Tampa", "Miami": "Miami",
    "Havana": "Bahai De La Habana", "Nassau": "Nassau", "Kingston": "Kingston",
    "Jacksonville": "Jacksonville", "Norfolk": "Norfolk",
}
labelled_ports = {}
for display_name, index_name in PORTS_TO_LABEL.items():
    match = ports_in_box[ports_in_box["port_name"] == index_name].iloc[0]
    labelled_ports[display_name] = (float(match["latitude"]), float(match["longitude"]))

# Seas and land masses, placed by hand. For orientation only.
SEA_NAMES = [("Gulf of Mexico", 25.6, -91.5), ("Caribbean Sea", 16.2, -80.0),
             ("Atlantic Ocean", 29.0, -72.5)]
LAND_NAMES = [("CUBA", 21.95, -79.5), ("FLORIDA", 27.6, -81.4),
              ("YUCATAN", 19.9, -89.4),
              ("UNITED STATES", 31.4, -89.0)]

# Most names sit up and to the right of their port. The origin's would run off
# the right-hand edge of the voyage maps, so it goes underneath.
LABEL_PLACEMENT = {ORIGIN_PORT_NAME: {"xytext": (0, -6), "ha": "center", "va": "top"}}


def add_place_names(axis, port_font=7.5, destination=DESTINATION_PORT_NAME):
    """Name the main ports and seas, so the reader knows where they are looking.

    The two ends of the voyage (`destination` defaults to Houston) are drawn
    larger and say which end they are.
    Anything outside the axis limits is clipped, so the same call works on a
    map of the whole box and on a close-up.
    """
    outline = [patheffects.withStroke(linewidth=2.6, foreground="white")]
    for name, (latitude, longitude) in labelled_ports.items():
        if name == ORIGIN_PORT_NAME:
            text, size, weight = f"{name}\n(departure)", port_font + 1.5, "bold"
        elif name == destination:
            text, size, weight = f"{name}\n(destination)", port_font + 1.5, "bold"
        else:
            text, size, weight = name, port_font, "normal"
        axis.plot(longitude, latitude, "o", color="black", markersize=3.2,
                  zorder=7, clip_on=True)
        placement = LABEL_PLACEMENT.get(name, {"xytext": (4, 3)})
        axis.annotate(text, (longitude, latitude), textcoords="offset points",
                      fontsize=size, weight=weight, path_effects=outline, zorder=8,
                      annotation_clip=True, **placement)
    for name, latitude, longitude in SEA_NAMES:
        axis.text(longitude, latitude, name, fontsize=port_font + 1.5, style="italic",
                  color="#1f4e79", ha="center", alpha=0.85, clip_on=True,
                  path_effects=outline, zorder=5)
    for name, latitude, longitude in LAND_NAMES:
        axis.text(longitude, latitude, name, fontsize=port_font, color="#404040",
                  ha="center", clip_on=True, zorder=5)


def draw_waverys_land(axis):
    """Grey land on the WAVERYS grid, for the maps in this section."""
    axis.imshow(np.where(waverys_is_land, 1.0, np.nan), cmap="Greys", vmin=0, vmax=1.6,
                extent=waverys_extent, origin="lower", zorder=1)
    axis.set_xlim(STUDY_WEST, STUDY_EAST)
    axis.set_ylim(STUDY_SOUTH, STUDY_NORTH)
    axis.set_xlabel("longitude")
    axis.set_ylabel("latitude")

#%% md
The four sources side by side:

#%% code
four_sources = pd.DataFrame([
    {"source": "HURDAT2 best track", "provider": "NOAA NHC",
     "what": "storm centre, wind",
     "time covered": f"{years.min()}-{years.max()}", "time step": "6 h",
     "spatial": "points, 0.1°",
     "size": f"{len(all_storm_tracks):,} fixes, "
             f"{all_storm_tracks['storm_identifier'].nunique():,} storms"},
    {"source": "WAVERYS (Sept 2017)", "provider": "Copernicus Marine",
     "what": "wave height VHM0",
     "time covered": f"{str(wave_data['time'].values[0])[:10]} to "
                     f"{str(wave_data['time'].values[-1])[:10]}",
     "time step": "3 h",
     "spatial": f"grid, {float(wave_data['latitude'][1] - wave_data['latitude'][0]):.1f}°",
     "size": f"{int(np.isfinite(monthly_wave_heights).sum()):,} wave values"},
    {"source": "World Port Index", "provider": "US NGA, Pub 150",
     "what": "port position, size",
     "time covered": "static", "time step": "-", "spatial": "points",
     "size": f"{len(port_table):,} ports, {len(ports_in_box)} in the box"},
    {"source": "AIS (navigable mask)", "provider": "NOAA Marine Cadastre",
     "what": "where cargo ships sail",
     "time covered": f"{len(navigable_mask_info['storms'])} storm windows, 2017-2024",
     "time step": "~minutes",
     "spatial": f"points, pooled to {navigable_mask_info['grid']['res']}°",
     "size": f"{navigable_mask_info['fixes']:,} fixes, "
             f"{navigable_mask_info['vessels']:,} vessels"},
])
four_sources

#%% md
### HURDAT2: how many storms, and how strong

The file goes back to 1851, but only five hurricane seasons are in this project,
and only storms that came into the study box matter. So the counts below are for
those, and a storm's strength is its **strongest wind while inside the box**,
banded by the Saffir-Simpson scale (a hurricane is 64 knots or more, a major
hurricane 96 or more).

#%% code
STUDY_YEARS = [2017, 2018, 2022, 2023, 2024]

def saffir_simpson_category(wind_knots):
    """0 for a tropical storm or weaker, otherwise the hurricane category 1-5."""
    for category, lowest_wind in ((5, 137), (4, 113), (3, 96), (2, 83), (1, 64)):
        if wind_knots >= lowest_wind:
            return category
    return 0

fix_is_in_box = (all_storm_tracks["latitude"].between(STUDY_SOUTH, STUDY_NORTH)
                 & all_storm_tracks["longitude"].between(STUDY_WEST, STUDY_EAST))
fix_is_in_study_year = all_storm_tracks["time_utc"].dt.year.isin(STUDY_YEARS)
study_fixes = all_storm_tracks[fix_is_in_box & fix_is_in_study_year]

storms_in_box = (study_fixes
                 .groupby("storm_identifier")
                 .agg(storm_name=("storm_name", "first"),
                      year=("time_utc", lambda times: times.dt.year.iloc[0]),
                      fixes_in_box=("latitude", "size"),
                      peak_wind_knots=("max_wind_knots", "max"))
                 .reset_index())
storms_in_box["category"] = storms_in_box["peak_wind_knots"].map(saffir_simpson_category)

storms_per_year = storms_in_box.groupby("year").agg(
    storms=("storm_identifier", "size"),
    hurricanes=("category", lambda c: int((c >= 1).sum())),
    major_hurricanes=("category", lambda c: int((c >= 3).sum())),
    position_fixes=("fixes_in_box", "sum"))
storms_per_year.loc["all five"] = storms_per_year.sum()

irma_in_box = study_fixes[study_fixes["storm_identifier"] == STORM_IDENTIFIER]
irma_as_hurricane = storm_track.loc[storm_track["max_wind_knots"] >= 64, "time_utc"]

print(f"storms that entered the box in the five study seasons: {len(storms_in_box)}")
print()
print(storms_per_year.to_string())
print()
print(f"Irma: {len(irma_in_box)} of its {len(storm_track)} fixes are inside the box, "
      f"peak {irma_in_box['max_wind_knots'].max():.0f} knots there "
      f"(category {saffir_simpson_category(irma_in_box['max_wind_knots'].max())})")
print(f"      a hurricane from {irma_as_hurricane.min():%d %b %H:%M} to "
      f"{irma_as_hurricane.max():%d %b %H:%M}, "
      f"{(irma_as_hurricane.max() - irma_as_hurricane.min()).total_seconds() / 86400:.1f} days")
print()
print("the ten strongest storms inside the box:")
(storms_in_box.sort_values("peak_wind_knots", ascending=False)
 .head(10)[["storm_name", "year", "peak_wind_knots", "category", "fixes_in_box"]]
 .reset_index(drop=True))

#%% code
CATEGORY_BANDS = [   # (name, lowest wind in knots, colour)
    ("tropical storm", 34, "#9ecae1"), ("category 1", 64, "#ffffb2"),
    ("category 2", 83, "#fecc5c"), ("category 3", 96, "#fd8d3c"),
    ("category 4", 113, "#f03b20"), ("category 5", 137, "#bd0026")]

figure, (count_axis, irma_axis) = plt.subplots(
    1, 2, figsize=(13, 4.6), gridspec_kw={"width_ratios": [1, 1.5]})

# left: storms per season, split by how strong they got inside the box
per_season = storms_in_box.assign(
    strength=pd.cut(storms_in_box["category"], [-1, 0, 2, 5],
                    labels=["tropical storm or weaker", "hurricane, cat 1-2",
                            "major hurricane, cat 3-5"]))
per_season = per_season.groupby(["year", "strength"], observed=False).size().unstack()
per_season.plot.bar(stacked=True, ax=count_axis, rot=0, width=0.7,
                    color=["#9ecae1", "#fecc5c", "#f03b20"], edgecolor="white")
count_axis.set_xlabel("season")
count_axis.set_ylabel("storms that entered the box")
count_axis.set_title("Storms in the study box, per season", fontsize=12, weight="bold")
count_axis.legend(fontsize=8.5, loc="upper left")
count_axis.grid(axis="y", alpha=0.25)

# right: Irma's wind over its life, against the category bands
for (name, lowest, colour), upper in zip(CATEGORY_BANDS,
                                         [band[1] for band in CATEGORY_BANDS[1:]] + [180]):
    irma_axis.axhspan(lowest, upper, color=colour, alpha=0.35, linewidth=0)
    irma_axis.text(storm_track["time_utc"].iloc[0], lowest + 2, name,
                   fontsize=8, color="#505050")
irma_axis.plot(storm_track["time_utc"], storm_track["max_wind_knots"],
               color="black", linewidth=2.2, marker="o", markersize=3)

# shade the hours Irma spent alongside Cuba's north coast, blocking the
# northern route this voyage was chosen to test
alongside_cuba = storm_track[storm_track["longitude"].between(-84, -76)
                             & storm_track["latitude"].between(20, 24.5)]
irma_axis.axvspan(alongside_cuba["time_utc"].min(), alongside_cuba["time_utc"].max(),
                  color="#1f4e79", alpha=0.15)
irma_axis.text(alongside_cuba["time_utc"].min(), 170, "  alongside\n  Cuba's north coast",
               fontsize=8.5, color="#1f4e79", va="top")

irma_axis.set_ylim(20, 180)
irma_axis.set_ylabel("maximum sustained wind (knots)")
irma_axis.set_title("Irma, from HURDAT2", fontsize=12, weight="bold")
irma_axis.grid(alpha=0.25)
irma_axis.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
plt.tight_layout()
plt.show()

days_alongside_cuba = (alongside_cuba["time_utc"].max()
                       - alongside_cuba["time_utc"].min()).total_seconds() / 86400
print(f"Irma alongside Cuba's north coast: {days_alongside_cuba:.2f} days "
      f"({alongside_cuba['time_utc'].min():%d %b %H:%M} to {alongside_cuba['time_utc'].max():%d %b %H:%M})")

#%% md
### WAVERYS: how rough the sea got, and where

One month, September 2017, every sea point every three hours. The two numbers
that matter for the ship are the share of the sea at or above the two limits in
2.2: **2.5 m**, where it would rather not be, and **4 m**, where it may never be.

#%% code
sea_values = monthly_wave_heights[np.isfinite(monthly_wave_heights)]
sea_points_per_slice = int((~waverys_is_land).sum())

# per 3-hourly slice: what share of the sea is over each limit, and the worst anywhere
share_over_rough = np.nanmean(np.where(waverys_is_land, np.nan,
                                       monthly_wave_heights >= 2.5), axis=(1, 2)) * 100
share_over_never = np.nanmean(np.where(waverys_is_land, np.nan,
                                       monthly_wave_heights >= 4.0), axis=(1, 2)) * 100
worst_per_slice = np.nan_to_num(monthly_wave_heights, nan=-1).max(axis=(1, 2))
waverys_times = pd.to_datetime(wave_data["time"].values)

worst_slice = int(np.argmax(worst_per_slice))
worst_row, worst_column = np.unravel_index(
    np.nan_to_num(monthly_wave_heights[worst_slice], nan=-1).argmax(),
    monthly_wave_heights[worst_slice].shape)

print(f"grid             {wave_data.sizes['latitude']} x {wave_data.sizes['longitude']} points, "
      f"{sea_points_per_slice:,} of them sea")
print(f"time             {wave_data.sizes['time']} slices, 3 hours apart")
print(f"stored as        whole centimetres (int16 x "
      f"{wave_data['VHM0'].encoding.get('scale_factor', 1)})")
print()
print(f"all {len(sea_values):,} sea values in the month:")
print(f"   mean {sea_values.mean():.2f} m, median {np.median(sea_values):.2f} m, "
      f"90th percentile {np.percentile(sea_values, 90):.2f} m, "
      f"99th {np.percentile(sea_values, 99):.2f} m, max {sea_values.max():.2f} m")
print(f"   at or over 2.5 m  {np.mean(sea_values >= 2.5) * 100:5.2f}% of sea-hours")
print(f"   at or over 4.0 m  {np.mean(sea_values >= 4.0) * 100:5.2f}% of sea-hours")
print()
print(f"worst moment     {waverys_times[worst_slice]:%d %b %H:%M}, "
      f"{worst_per_slice[worst_slice]:.2f} m at "
      f"{float(wave_data['latitude'][worst_row]):.1f} N "
      f"{float(wave_data['longitude'][worst_column]):.1f} E")
busiest_slice = int(np.argmax(share_over_never))
print(f"most sea over 4 m {share_over_never[busiest_slice]:.1f}% of the box, "
      f"at {waverys_times[busiest_slice]:%d %b %H:%M}")

#%% code
white_outline = [patheffects.withStroke(linewidth=2.5, foreground="white")]

# The worst wave height each point saw during the month. The storms leave
# their footprints; the best tracks from HURDAT2 are drawn over them.
figure, map_axis = plt.subplots(figsize=(13, 8.4))
monthly_worst = np.where(waverys_is_land, np.nan,
                         np.nan_to_num(monthly_wave_heights, nan=-1).max(axis=0))
footprint = map_axis.imshow(monthly_worst, cmap="YlOrRd", vmin=0, vmax=8,
                            extent=waverys_extent, origin="lower")
draw_waverys_land(map_axis)

in_september = study_fixes["time_utc"].between(waverys_times[0], waverys_times[-1])
for identifier, fixes in study_fixes[in_september].groupby("storm_identifier"):
    is_irma = identifier == STORM_IDENTIFIER
    map_axis.plot(fixes["longitude"], fixes["latitude"],
                  color="black" if is_irma else "#555555",
                  linewidth=2.0 if is_irma else 1.2,
                  linestyle="-" if is_irma else "--", zorder=4)
    last = fixes.iloc[-1]
    map_axis.annotate(fixes["storm_name"].iloc[0].title(),
                      (last["longitude"], last["latitude"]), xytext=(5, 3),
                      textcoords="offset points", fontsize=10, weight="bold",
                      path_effects=white_outline)
# a dot and a date on every other midnight along Irma's track
irma_dated = irma_in_box[(irma_in_box["time_utc"].dt.hour == 0)
                         & (irma_in_box["time_utc"].dt.day % 2 == 0)]
map_axis.plot(irma_dated["longitude"], irma_dated["latitude"], "o",
              color="black", markersize=4.5, zorder=5)
for _, fix in irma_dated.iterrows():
    map_axis.annotate(f"{fix['time_utc']:%d %b}", (fix["longitude"], fix["latitude"]),
                      xytext=(-5, 5), textcoords="offset points", fontsize=8,
                      ha="right", path_effects=white_outline)
add_place_names(map_axis)
figure.colorbar(footprint, ax=map_axis, label="worst significant wave height (m)",
                shrink=0.8, pad=0.01, extend="max")
map_axis.set_title("The worst sea every point saw in September 2017, "
                   "with that month's storm tracks", fontsize=12, weight="bold")
plt.show()

figure, (share_axis, histogram_axis) = plt.subplots(1, 2, figsize=(13, 4.4))

# left: how much of the sea was over each limit, through the month
share_axis.fill_between(waverys_times, share_over_rough, color="#e67e22", alpha=0.35,
                        label="at or over 2.5 m (rather not)")
share_axis.fill_between(waverys_times, share_over_never, color="#c0392b", alpha=0.7,
                        label="at or over 4 m (never)")
share_axis.set_ylabel("share of the sea in the box (%)")
share_axis.set_title("How much of the sea was over each limit", fontsize=12,
                     weight="bold")
share_axis.xaxis.set_major_locator(mdates.DayLocator(interval=5))
share_axis.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
share_axis.legend(fontsize=8.5, loc="upper right")
share_axis.grid(alpha=0.25)

# right: every sea value in the month
histogram_axis.hist(sea_values, bins=np.arange(0, sea_values.max() + 0.25, 0.25),
                    color="#3182bd", log=True)
histogram_axis.axvline(2.5, color="#e67e22", linestyle=":", linewidth=1.6,
                       label="rather not, 2.5 m")
histogram_axis.axvline(4.0, color="#c0392b", linestyle="--", linewidth=1.6,
                       label="never, 4 m")
histogram_axis.set_xlabel("significant wave height (m)")
histogram_axis.set_ylabel("sea values (log scale)")
histogram_axis.set_title("Every sea value in the month", fontsize=12, weight="bold")
histogram_axis.legend(fontsize=8.5)
histogram_axis.grid(alpha=0.25)
plt.tight_layout()
plt.show()

#%% md
### World Port Index: the ports in the box

The index is worldwide, so first it is cut down to the study box. Harbour size is
the index's own classification, and it is what the map below is drawn by.

#%% code
HARBOUR_SIZES = ["Large", "Medium", "Small", "Very Small", "unrecorded"]

ports_in_box["harbour_size"] = (ports_in_box["harbour_size"].fillna("").str.strip()
                                .replace("", "unrecorded"))
ports_by_size = ports_in_box["harbour_size"].value_counts().reindex(HARBOUR_SIZES)
ports_by_country = ports_in_box["country"].value_counts()

print(f"ports in the whole index  {len(port_table):>5,}")
print(f"ports inside the box      {len(ports_in_box):>5,}   "
      f"in {ports_in_box['country'].nunique()} countries and territories")
print()
print("by harbour size:")
for size, count in ports_by_size.items():
    print(f"   {size:<12}{count:>5}")
print()
print("the voyage runs between a very small port and a large one:")
ports_in_box[ports_in_box["port_name"].isin([ORIGIN_PORT_NAME, DESTINATION_PORT_NAME])]

#%% code
HARBOUR_SIZE_STYLE = {   # marker size and colour for each harbour size
    "Large": (70, "#08306b"), "Medium": (38, "#2171b5"), "Small": (18, "#6baed6"),
    "Very Small": (8, "#9ecae1"), "unrecorded": (8, "#bdbdbd")}

figure, (map_axis, country_axis) = plt.subplots(
    1, 2, figsize=(14, 6.2), gridspec_kw={"width_ratios": [2.4, 1]})

draw_waverys_land(map_axis)
map_axis.set_facecolor("#eaf3fb")
for size in reversed(HARBOUR_SIZES):
    marker_size, colour = HARBOUR_SIZE_STYLE[size]
    these = ports_in_box[ports_in_box["harbour_size"] == size]
    map_axis.scatter(these["longitude"], these["latitude"], s=marker_size, color=colour,
                     edgecolor="white", linewidth=0.4, zorder=3,
                     label=f"{size} ({len(these)})")
map_axis.plot([origin_longitude, destination_longitude],
              [origin_latitude, destination_latitude], "k*", markersize=15, zorder=6)
add_place_names(map_axis)
map_axis.legend(title="harbour size", fontsize=8.5, loc="upper right")
map_axis.set_title(f"The {len(ports_in_box)} ports in the study box", fontsize=12,
                   weight="bold")

top_countries = ports_by_country.head(12)[::-1]
country_axis.barh(top_countries.index, top_countries.values, color="#2171b5")
for position, count in enumerate(top_countries.values):
    country_axis.text(count + 1, position, str(count), va="center", fontsize=8.5)
country_axis.set_xlabel("ports in the box")
country_axis.set_title("Ports per country", fontsize=12, weight="bold")
country_axis.grid(axis="x", alpha=0.25)
plt.tight_layout()
plt.show()

#%% md
### AIS: how fast cargo ships sail, and what Irma did to them

The raw broadcast points for **September 2017**, cargo ships and tankers only (in
2017 the AVIS codes 1003, 1004, 1016, 1017 and 1024; from 2018 the ITU range
70-89). A ship counts as **under way** at 3 knots or more. Two numbers come out of
it: how fast ships really sail, which checks the ship's speed in 2.2, and how
traffic in the Florida Straits and the Old Bahama Channel reacted to Irma.

#%% code
AIS_FOLDER = DATASET_FOLDER / "AISBroadcast" / "2017"
CARGO_AND_TANKER_CODES_2017 = [1003, 1004, 1016, 1017, 1024]
UNDER_WAY_KNOTS = 3.0
TRAFFIC_MAP_DEGREES = 0.1

# The Florida Straits and the Old Bahama Channel: the water Irma crossed on
# 9-10 September. Traffic here is counted separately from the whole box.
STRAITS_SOUTH, STRAITS_NORTH, STRAITS_WEST, STRAITS_EAST = 22.0, 27.5, -84.0, -76.0

traffic_map_latitudes = np.arange(STUDY_SOUTH, STUDY_NORTH + 1e-9, TRAFFIC_MAP_DEGREES)
traffic_map_longitudes = np.arange(STUDY_WEST, STUDY_EAST + 1e-9, TRAFFIC_MAP_DEGREES)
position_reports_per_square = np.zeros((len(traffic_map_latitudes) - 1,
                                        len(traffic_map_longitudes) - 1))
days, speed_samples = [], []
ais_read_started = time.time()

for day_file in sorted(AIS_FOLDER.glob("AIS_2017_09_*.parquet")):
    reports = pyarrow.parquet.read_table(
        day_file, columns=["MMSI", "LAT", "LON", "SOG", "VesselType"],
        filters=[("VesselType", "in", CARGO_AND_TANKER_CODES_2017)]).to_pandas()
    under_way = reports[(reports["SOG"] >= UNDER_WAY_KNOTS) & (reports["SOG"] <= 30)]
    in_straits = under_way[under_way["LAT"].between(STRAITS_SOUTH, STRAITS_NORTH)
                           & under_way["LON"].between(STRAITS_WEST, STRAITS_EAST)]
    days.append({
        "date": pd.Timestamp(day_file.stem[4:].replace("_", "-")),
        "position_reports": len(reports),
        "vessels_seen": reports["MMSI"].nunique(),
        "vessels_under_way": under_way["MMSI"].nunique(),
        "under_way_in_straits": in_straits["MMSI"].nunique(),
    })
    position_reports_per_square += np.histogram2d(
        under_way["LAT"], under_way["LON"],
        bins=[traffic_map_latitudes, traffic_map_longitudes])[0]
    # every 20th under-way speed is plenty for a distribution
    speed_samples.append(under_way["SOG"].to_numpy()[::20])

ais_days = pd.DataFrame(days).set_index("date")
under_way_speeds = np.concatenate(speed_samples)

print(f"read {len(ais_days)} days in {time.time() - ais_read_started:.1f} s")
print(f"cargo and tanker position reports   {ais_days['position_reports'].sum():>12,}")
print(f"vessels seen on an average day      {ais_days['vessels_seen'].mean():>12,.0f}")
print(f"  of which under way                {ais_days['vessels_under_way'].mean():>12,.0f}")
print()
quietest_day = ais_days["under_way_in_straits"].idxmin()
print(f"under way in the Florida Straits and Old Bahama Channel: median "
      f"{ais_days['under_way_in_straits'].median():.0f} vessels a day, lowest "
      f"{ais_days['under_way_in_straits'].min()} on {quietest_day:%d %b}")
print()
print(f"speed when under way ({len(under_way_speeds):,} sampled reports):")
print(f"   median {np.median(under_way_speeds):.1f} kn, middle half "
      f"{np.percentile(under_way_speeds, 25):.1f}-{np.percentile(under_way_speeds, 75):.1f} kn, "
      f"90th percentile {np.percentile(under_way_speeds, 90):.1f} kn")

#%% md
### What the four sources say, in short

- **HURDAT2.** 49 storms entered the box across the five seasons, 28 of them
  hurricanes and 15 major hurricanes. Irma is the joint strongest of all of them
  inside the box (155 knots, level with Milton in 2024), and it spent nearly two
  days (1.75) alongside Cuba's north coast, which is the water the shortest route
  from Cap Haitien to Houston uses.
- **WAVERYS.** Across September 2017, about one sea-hour in five was at or over
  2.5 m and about one in seventeen at or over 4 m. The worst sea of the whole
  month, almost 13 m, was north of Hispaniola near the Turks and Caicos, late on
  7 September, hours before the voyage window opens.
- **World Port Index.** 266 ports in the box, most of them small. The voyage runs
  from a very small port to one of only 16 large ones.
- **AIS.** Cargo ships and tankers under way sailed at a median of 12.4 knots
  (middle half 10.4 to 14.1), so the **14 knots** of 2.2 is at the fast end of
  normal. Under-way traffic in the Florida Straits fell from a median of 132 a
  day to **none** on 10 September, though some of that may be receivers losing
  power rather than ships staying away.

#%% md
---
# Part 2: The environment both routers plan in

Both routers get exactly the same world: the same grid, the same
navigable water, the same ship, the same start and the same end. If any of that
differed, a difference in the results would be an artefact rather than a
finding.

#%% md
## 2.1 The grid and the wave cube

I turn the wave data into a three-dimensional array with shape
**(time, rows, columns)**. Row 0 is the northern edge, column 0 is the western
edge, and each layer is the state of the sea at one moment.

#%% code
# The routing grid.
GRID_NORTH_LATITUDE = 40.0        # latitude of row 0
GRID_WEST_LONGITUDE = -100.0      # longitude of column 0
GRID_CELL_DEGREES = 0.125         # size of one cell
GRID_ROWS = 201
GRID_COLUMNS = 321

grid_latitudes = GRID_NORTH_LATITUDE - np.arange(GRID_ROWS) * GRID_CELL_DEGREES
grid_longitudes = GRID_WEST_LONGITUDE + np.arange(GRID_COLUMNS) * GRID_CELL_DEGREES

# The time window. Irma runs west along Cuba's north coast on 8-9 September,
# which is exactly when a ship leaving the Windward Passage on the morning of
# the 8th would be in the Old Bahama Channel. I found this departure by
# trying one every 3 hours across the storm and taking the worst one (the rule of
# 5.1, which finds it again): I want the case where the shortest route is most
# badly wrong, not an average case.
WINDOW_START_TIME = np.datetime64("2017-09-08T06:00:00")
HOURS_BETWEEN_SLICES = 3.0
NUMBER_OF_TIME_SLICES = 65

slice_hours = np.arange(NUMBER_OF_TIME_SLICES) * HOURS_BETWEEN_SLICES
slice_times = WINDOW_START_TIME + slice_hours.astype("timedelta64[h]")

wave_cube = (wave_data["VHM0"]
             .sel(time=slice_times, method="nearest")
             .sel(latitude=grid_latitudes, longitude=grid_longitudes, method="nearest")
             .values)

times_returned = wave_data["VHM0"].sel(time=slice_times, method="nearest").time.values

print(f"grid        {GRID_ROWS} rows x {GRID_COLUMNS} columns at "
      f"{GRID_CELL_DEGREES} degrees (about {GRID_CELL_DEGREES * 60:.1f} nm per cell)")
print(f"window      {str(slice_times[0])[:16]} to {str(slice_times[-1])[:16]}  "
      f"({slice_hours[-1]:.0f} hours = {slice_hours[-1] / 24:.0f} days)")
print(f"wave cube   {wave_cube.shape}  (time, rows, columns)")
print(f"            {wave_cube.nbytes / 1e6:.0f} MB")
exact = bool((times_returned == slice_times).all())
print(f"every requested timestamp came back exactly: {exact}")
assert exact
print(f"biggest wave anywhere in the window: {np.nanmax(wave_cube):.2f} m")

# Where is the land? The wave model returns "no value" (NaN) over land, so a
# cell that is NaN in EVERY slice is land. A cell that is NaN only sometimes is
# the model dropping out, which is a different thing and must not be confused
# with it.
slices_missing_per_cell = np.isnan(wave_cube).sum(axis=0)
cell_is_land = slices_missing_per_cell == NUMBER_OF_TIME_SLICES
cell_is_water = ~cell_is_land

# AIS navigability, unpacked from the packed bitmask in the json
mask_bits = np.unpackbits(np.frombuffer(base64.b64decode(navigable_mask_info["nav"]),
                                        dtype=np.uint8))
cell_used_by_cargo = mask_bits[:GRID_ROWS * GRID_COLUMNS] \
                         .reshape(GRID_ROWS, GRID_COLUMNS).astype(bool)

# The mask was built on its own coastline (Natural Earth, stored with every
# storm file the mask script reads), not on the wave model's. Some cells the
# wave model calls sea are land on that coastline, and the mask leaves them out
# too, so the water it removes has two causes.
storm_file = next(path for path in sorted(
    (PROJECT_FOLDER / "simulation/viewer/data/routing").glob("*.json"))
    if path.name not in ("index.json", "navmask.json"))
land_bits = np.unpackbits(np.frombuffer(
    base64.b64decode(json.loads(storm_file.read_text())["land"]), dtype=np.uint8))
land_on_mask_coastline = land_bits[:GRID_ROWS * GRID_COLUMNS] \
                             .reshape(GRID_ROWS, GRID_COLUMNS).astype(bool)

print(f"land cells                    {cell_is_land.sum():,}")
print(f"water cells                   {cell_is_water.sum():,}")
print(f"  which cargo ships do use    {(cell_is_water & cell_used_by_cargo).sum():,}")
print(f"  which the mask removes       {(cell_is_water & ~cell_used_by_cargo).sum():,}")
print(f"    refused by the AIS rule     "
      f"{(cell_is_water & ~land_on_mask_coastline & ~cell_used_by_cargo).sum():,}")
print(f"    land on the mask's coastline "
      f"{(cell_is_water & land_on_mask_coastline & ~cell_used_by_cargo).sum():,}")

#%% code
def largest_connected_water_body(usable_mask):
    """Find the biggest single body of water a ship could sail around in.

    Some navigable water is cut off: a lagoon, or a pocket behind a shoal. If
    the start or the destination snapped into one of those, the search would
    simply fail and it would look like a weather problem rather than a
    geography problem. So I keep only the largest connected blob.

    This is a breadth-first flood fill: start somewhere, add all its neighbours
    to a queue, then their neighbours, and so on until nothing new is reachable.
    That is one blob. Repeat from any cell not yet labelled.

    One subtlety: the fill must use the SAME movement rule the search uses. If
    the fill thinks two cells are joined by a diagonal that the search refuses
    to take, it will report water as reachable when it is not.
    """
    blob_label = np.full((GRID_ROWS, GRID_COLUMNS), -1, dtype=np.int32)
    blob_sizes = []
    eight_neighbours = [(-1, -1), (-1, 0), (-1, 1), (0, -1),
                        (0, 1), (1, -1), (1, 0), (1, 1)]

    for start_row in range(GRID_ROWS):
        for start_column in range(GRID_COLUMNS):
            if not usable_mask[start_row, start_column]:
                continue
            if blob_label[start_row, start_column] >= 0:
                continue

            this_blob = len(blob_sizes)
            cells_in_blob = 0
            queue = deque([(start_row, start_column)])
            blob_label[start_row, start_column] = this_blob

            while queue:
                row, column = queue.popleft()
                cells_in_blob += 1
                for row_step, column_step in eight_neighbours:
                    neighbour_row = row + row_step
                    neighbour_column = column + column_step
                    if not (0 <= neighbour_row < GRID_ROWS
                            and 0 <= neighbour_column < GRID_COLUMNS):
                        continue
                    if not usable_mask[neighbour_row, neighbour_column]:
                        continue
                    if blob_label[neighbour_row, neighbour_column] >= 0:
                        continue
                    # a diagonal must not squeeze between two blocked cells
                    if row_step != 0 and column_step != 0:
                        if (not usable_mask[row + row_step, column]
                                or not usable_mask[row, column + column_step]):
                            continue
                    blob_label[neighbour_row, neighbour_column] = this_blob
                    queue.append((neighbour_row, neighbour_column))

            blob_sizes.append(cells_in_blob)

    biggest_blob = int(np.argmax(blob_sizes))
    print(f"found {len(blob_sizes)} separate bodies of water")
    print(f"the biggest has {blob_sizes[biggest_blob]:,} cells; "
          f"the next few are {sorted(blob_sizes, reverse=True)[1:5]}")
    return blob_label == biggest_blob

sea_the_ship_can_use = largest_connected_water_body(cell_is_water & cell_used_by_cargo)
print(f"usable sea: {sea_the_ship_can_use.sum():,} cells")

#%% md
## 2.2 The ship, the limits, and the grid

Two wave-height limits, used in different ways: 4 m is a hard refusal (3.6
explains why it is not a cost), and 2.5 m only marks rough water in the plots
and the animation. Both values are illustrative; a real limit depends on the ship,
the wave period and the heading.

| limit | value | meaning |
|---|---|---|
| **NEVER** | 4.0 m | refused outright, not priced, not weighed against anything |
| **RATHER NOT** | 2.5 m | allowed; not used by the planner, only marks rough water |

### The two formulas the environment needs

**Great circle distance**, by the haversine formula. With $\varphi$ latitude and
$\lambda$ longitude in radians, and $R$ the earth's radius in nautical miles:

$$
a=\sin^{2}\!\Big(\tfrac{\Delta\varphi}{2}\Big)
 +\cos\varphi_{1}\cos\varphi_{2}\sin^{2}\!\Big(\tfrac{\Delta\lambda}{2}\Big),
\qquad
d = 2R\arcsin\!\big(\sqrt{a}\big)
$$

**Time to sail a leg.** Everything is kept in nautical miles because one knot is
one nautical mile per hour, so the conversion is a single division:

$$\tau = \frac{d}{v}$$

with $v$ the ship's speed in knots. A leg that starts at hour $t$ ends at
$t+\tau$.

**Grid indexing.** Row 0 is the northern edge and column 0 the western edge, so
for a cell size $\delta$:

$$
r=\operatorname{round}\!\Big(\frac{\varphi_{0}-\varphi}{\delta}\Big),
\qquad
c=\operatorname{round}\!\Big(\frac{\lambda-\lambda_{0}}{\delta}\Big)
$$

#%% code
NEVER_ENTER_WAVE_HEIGHT = 4.0      # metres. hard refusal.
RATHER_NOT_WAVE_HEIGHT = 2.5       # metres. not used by the planner; marks rough water
SHIP_SPEED_KNOTS = 14.0            # a loaded handysize bulk carrier
DEPARTURE_HOUR = 0.0               # hours from the start of my window

def distance_in_nautical_miles(latitude_one, longitude_one,
                               latitude_two, longitude_two):
    """Great-circle distance, the haversine formula.

    Everything in this notebook is in nautical miles because ship speed is in
    knots, and one knot is exactly one nautical mile per hour. That keeps the
    arithmetic simple: hours = nautical_miles / knots.
    """
    earth_radius_nautical_miles = 3440.065
    delta_latitude = math.radians(latitude_two - latitude_one)
    delta_longitude = math.radians(longitude_two - longitude_one)
    # `a` is the squared half-chord between the two points on a unit sphere;
    # 2 * asin(sqrt(a)) turns it into the angle between them, and multiplying
    # by the Earth's radius turns that angle into a distance.
    a = (math.sin(delta_latitude / 2) ** 2
         + math.cos(math.radians(latitude_one)) * math.cos(math.radians(latitude_two))
         * math.sin(delta_longitude / 2) ** 2)
    return 2 * earth_radius_nautical_miles * math.asin(math.sqrt(a))

def latlon_to_grid_cell(latitude, longitude):
    # Rows count DOWN from the northern edge, columns count RIGHT from the
    # western edge, one per 0.125 degrees. Rounding picks the nearest cell centre.
    row = int(round((GRID_NORTH_LATITUDE - latitude) / GRID_CELL_DEGREES))
    column = int(round((longitude - GRID_WEST_LONGITUDE) / GRID_CELL_DEGREES))
    return row, column

def grid_cell_to_latlon(row, column):
    # the reverse: the latitude and longitude of a cell's centre
    return (GRID_NORTH_LATITUDE - row * GRID_CELL_DEGREES,
            GRID_WEST_LONGITUDE + column * GRID_CELL_DEGREES)

# check the two functions are inverses of each other
check_row, check_column = latlon_to_grid_cell(25.0, -80.0)
print("25.0 N, 80.0 W  ->  cell", (check_row, check_column),
      "->", [round(v, 4) for v in grid_cell_to_latlon(check_row, check_column)])
assert grid_cell_to_latlon(check_row, check_column) == (25.0, -80.0)

new_orleans_to_houston = distance_in_nautical_miles(29.95, -90.05, 29.75, -95.28)
print()
print("New Orleans to Houston should be about 275 nm:",
      round(new_orleans_to_houston), "nm")
assert abs(new_orleans_to_houston - 275) < 5

#%% md
### Reading the sea between measurements

The wave model gives a value every $\Delta t = 3$ hours. Between two of them I
interpolate linearly, so for a cell holding values $H_{k}$ at slice $k$, the
wave height at any hour $t$ is

$$
H(t) = H_{k} + \big(H_{k+1}-H_{k}\big)\Big(\frac{t}{\Delta t}-k\Big),
\qquad k=\Big\lfloor \frac{t}{\Delta t} \Big\rfloor
$$

That this is **linear** is not a convenience. Section 3.3 solves for the exact
moment a cell crosses the safety limit, and that solve only exists because
$H(t)$ is a straight line between samples.

#%% code
def wave_height_at_cell(row, column, hour):
    """Wave height in one grid cell at any hour, not just at a 3-hourly slice.

    Between two slices I interpolate in a straight line. That the interpolation
    is LINEAR is not just a convenience. Section 3.3 solves the exact moment a
    cell becomes dangerous, and that solve only works because it is a straight
    line between the two samples.

    Returns NaN where the wave model produced no value.
    """
    # Which slice is this hour at, counting in slices rather than hours?
    # Example: hour 31.5 / 3 = 10.5, i.e. halfway between slice 10 and slice 11.
    position_in_slices = hour / HOURS_BETWEEN_SLICES
    slice_below = int(math.floor(position_in_slices))

    # before the window starts or after it ends there is no data at all
    if slice_below < 0 or slice_below >= NUMBER_OF_TIME_SLICES:
        return float("nan")
    # exactly on the last slice there is no "slice above" to interpolate towards
    if slice_below == NUMBER_OF_TIME_SLICES - 1:
        return float(wave_cube[slice_below, row, column])

    # How far between the two slices (0 = on the one below, 1 = on the one
    # above), then walk that fraction of the way from one value to the other.
    # A NaN in either slice makes the answer NaN, which callers read as "no value".
    fraction_between = position_in_slices - slice_below
    value_below = wave_cube[slice_below, row, column]
    value_above = wave_cube[slice_below + 1, row, column]
    return float(value_below + (value_above - value_below) * fraction_between)

def wave_height_at_position(latitude, longitude, hour):
    # the same thing for a latitude and longitude: find the cell, then read it
    row, column = latlon_to_grid_cell(latitude, longitude)
    if not (0 <= row < GRID_ROWS and 0 <= column < GRID_COLUMNS):
        return float("nan")    # outside the grid altogether
    return wave_height_at_cell(row, column, hour)

# check the interpolation: halfway between two slices should be their average
test_row, test_column = latlon_to_grid_cell(25.0, -88.0)   # open water, Gulf of Mexico
at_slice = wave_height_at_cell(test_row, test_column, 30.0)
halfway = wave_height_at_cell(test_row, test_column, 31.5)
average = float((wave_cube[10, test_row, test_column]
                 + wave_cube[11, test_row, test_column]) / 2)

print(f"at slice 10 exactly     {at_slice:.4f}")
print(f"the cube's own value    {float(wave_cube[10, test_row, test_column]):.4f}")
print(f"halfway to slice 11     {halfway:.4f}")
print(f"average of slices 10,11 {average:.4f}")
assert np.isfinite(halfway), "the test cell must be sea, not land"
assert math.isclose(at_slice, float(wave_cube[10, test_row, test_column]), abs_tol=1e-5)
assert math.isclose(halfway, average, abs_tol=1e-5)

#%% md
### The two ends of the voyage

Ports sit on land cells, so each end of the voyage moves to the nearest cell of
usable sea.

#%% code
def nearest_usable_cell(latitude, longitude, usable_mask):
    """Ports sit on land cells, so step outward until we find usable sea."""
    row, column = latlon_to_grid_cell(latitude, longitude)
    row = min(max(row, 0), GRID_ROWS - 1)
    column = min(max(column, 0), GRID_COLUMNS - 1)
    if usable_mask[row, column]:
        return row, column

    for ring_radius in range(1, 20):
        closest_cell, closest_distance = None, float("inf")
        for row_offset in range(-ring_radius, ring_radius + 1):
            for column_offset in range(-ring_radius, ring_radius + 1):
                # only the edge of the square ring; the inside was already checked
                if max(abs(row_offset), abs(column_offset)) != ring_radius:
                    continue
                candidate_row = row + row_offset
                candidate_column = column + column_offset
                if not (0 <= candidate_row < GRID_ROWS
                        and 0 <= candidate_column < GRID_COLUMNS):
                    continue
                if not usable_mask[candidate_row, candidate_column]:
                    continue
                gap = distance_in_nautical_miles(
                    latitude, longitude,
                    *grid_cell_to_latlon(candidate_row, candidate_column))
                if gap < closest_distance:
                    closest_distance = gap
                    closest_cell = (candidate_row, candidate_column)
        if closest_cell is not None:
            return closest_cell
    return None

origin_cell = nearest_usable_cell(origin_latitude, origin_longitude,
                                  sea_the_ship_can_use)
destination_cell = nearest_usable_cell(destination_latitude, destination_longitude,
                                       sea_the_ship_can_use)
straight_line_nautical_miles = distance_in_nautical_miles(
    origin_latitude, origin_longitude, destination_latitude, destination_longitude)

origin_at = grid_cell_to_latlon(*origin_cell)
destination_at = grid_cell_to_latlon(*destination_cell)

print(f"limits: NEVER {NEVER_ENTER_WAVE_HEIGHT} m, "
      f"rather-not {RATHER_NOT_WAVE_HEIGHT} m, ship {SHIP_SPEED_KNOTS:.0f} knots")
print()
print(f"origin cell      {origin_cell} = "
      f"{origin_at[0]:.3f} N {origin_at[1]:.3f} E")
print(f"destination cell {destination_cell} = "
      f"{destination_at[0]:.3f} N {destination_at[1]:.3f} E")
print()
print(f"straight line {straight_line_nautical_miles:,.0f} nm "
      f"= {straight_line_nautical_miles / SHIP_SPEED_KNOTS:.1f} hours "
      f"({straight_line_nautical_miles / SHIP_SPEED_KNOTS / 24:.1f} days) at "
      f"{SHIP_SPEED_KNOTS:.0f} knots")

#%% md
---
# Part 3: The method

Sections 3.1 to 3.5 build the idea, 3.6 and 3.7 state the objective and the
method step by step, and 3.8 is the code.

#%% md
## 3.1 The sea is a volume, not a map, and the route is a line through it

This is the idea the whole method rests on, so it is worth stating carefully.

A chart is two dimensional: every point is an $(x, y)$, a latitude and a
longitude, and an obstacle is a region you route around. That is the picture
ordinary pathfinding works with, and for a rock or a coastline it is the right
one, because a rock is in the same place tomorrow.

A storm is not. The honest picture has **three axes**: $x$, $y$ and $t$. Stack
the wave field's three-hourly slices on top of each other, one layer per
measurement, and you get a solid block as tall as the window is long. The
hurricane is not a circle in that block. It is a **tube**, running diagonally
upward as the storm travels west through time.

A voyage is a **line threading through that block**. It cannot go backwards up
the time axis and it cannot move sideways faster than the ship can steam, so it
climbs at a bounded angle. The routing problem is to find a line from the origin
at the departure hour to the destination at some later hour, which never passes
through the tube.

#%% code
# a cell in the south-east Gulf of Mexico, just west of the Straits of Florida,
# that Irma's seas sweep over
demonstration_cell = latlon_to_grid_cell(24.0, -84.0)       # -> (row, column)
# the last hour the wave cube covers: 64 gaps of 3 hours after hour 0 = hour 192
window_end_hour = (NUMBER_OF_TIME_SLICES - 1) * HOURS_BETWEEN_SLICES

# Walk up the time axis of ONE cell, i.e. one vertical column through the
# (x, y, t) block described above, and print what a ship would meet there every
# 12 hours. The same place goes from fine to refused and back to fine, which is
# why a flat map cannot say whether a cell is "safe": it depends on the hour.
print(f"cell {demonstration_cell} = 24.0 N, 84.0 W, over eight days\n")
print(f"{'hour':>6}{'wave height':>14}   verdict")
for hour in range(0, int(window_end_hour) + 1, 12):
    height = wave_height_at_cell(*demonstration_cell, hour)
    # the same two thresholds the rest of the notebook uses (2.2)
    if height >= NEVER_ENTER_WAVE_HEIGHT:
        verdict = "REFUSED, over the limit"
    elif height >= RATHER_NOT_WAVE_HEIGHT:
        verdict = "rough"
    else:
        verdict = "fine"
    print(f"{hour:>6}{height:>12.2f} m   {verdict}")

#%% md
## 3.2 Putting time into the state: two ways

So the search has to remember *when*. There are two ways to do it, and the
choice matters enormously.

**Way 1, time steps.** Chop the window into fixed buckets and make the state
`(row, column, which bucket)`. Simple, and it works. But it creates a state for
every bucket whether anything changes in it or not, and it **rounds**: if a cell
becomes dangerous at hour 20.8, this can only say "bucket 6" or "bucket 7".

**Way 2, safe intervals.** Store, for each cell, the *stretches of time during
which it stays safe*. A cell the storm never reaches becomes **one** state
instead of 65. This is Safe Interval Path Planning (SIPP), from robotics
(Phillips & Likhachev, 2011).

Way 1 is the discrete-time approach of Chabini & Lan (2002). The proposed A\*
uses Way 2, and 3.3 counts how many states each way would need.

#%% md
## 3.3 Safe intervals can be made *exact*

This is what this project adds to SIPP, and it is specific to this problem.

I have a wave measurement every three hours, and between them I interpolate in a
**straight line**. A straight line crossing a horizontal line is school algebra,
so I can **solve** for the exact moment a cell becomes dangerous instead of
searching for it, and an interval can end at, say, hour 20.80: nothing is snapped
to the 3-hour grid.

**A safe interval, defined.** For a cell and a limit $L$, a safe interval is a
maximal connected set of times during which that cell stays below the limit:

$$
I = [\,t_{\text{open}},\, t_{\text{close}}\,] \quad\text{with}\quad
H(t) < L \ \ \text{for all } t \in I
$$

and no larger interval containing $I$ has that property. Its boundaries are
where $H(t) = L$, and because $H$ is linear between samples that equation is
solved rather than searched for. Writing $a = H_{k}$ and $b = H_{k+1}$:

$$
w = \frac{L-a}{b-a},
\qquad
t^{*} = (k+w)\,\Delta t
$$

Each boundary is then pulled inward by $\varepsilon = 0.01$ h, so that any
floating point error can only ever make the router more cautious.

#%% code
EDGE_MARGIN_HOURS = 0.01       # pull each end in by 36 seconds
MINIMUM_INTERVAL_HOURS = 0.05  # ignore intervals shorter than 3 minutes

def find_safe_intervals(row, column, limit_metres):
    """The stretches of time during which this cell stays below the limit.

    Each interval is (hour it opens, hour it closes), with both ends solved by
    the algebra in 3.3 rather than rounded to a 3-hourly measurement.

    NaN is filled with -1 so that it reads as "not over the limit". NaN does not
    mean dangerous. It means the wave model produced no value here, and the
    model systematically produces no value in shallow harbour approaches. If I
    read "unknown" as "dangerous", the cells around every port would have no
    safe interval at all and no voyage could ever leave. The finished route is
    checked against the real wave field afterwards either way.
    """
    # The 65 wave heights of this one cell, in time order (one per 3-hour slice).
    # float64 so the division in the solve below is done at full precision.
    values = np.nan_to_num(wave_cube[:, row, column].astype(np.float64), nan=-1.0)
    intervals = []               # the finished (opens, closes) pairs
    # The hour the safe stretch we are currently inside began, or None while
    # the cell is shut. It is the only thing carried from one slice to the next.
    interval_open_since = None

    # Walk the slices in time order and compare each with the one before it.
    # There are four possible cases:
    #     safe -> safe        nothing happens, the current interval carries on
    #     shut -> shut        nothing happens, the cell stays shut
    #     shut -> safe        the cell REOPENS somewhere in the 3 h between them
    #     safe -> shut        the cell SHUTS somewhere in the 3 h between them
    # Only the last two do anything, and both solve for the exact hour.
    for slice_index in range(NUMBER_OF_TIME_SLICES):
        hour_of_slice = slice_index * HOURS_BETWEEN_SLICES
        is_safe_now = values[slice_index] < limit_metres

        # The first slice has nothing before it to compare with: if it is safe,
        # an interval is simply open from hour 0.
        if slice_index == 0:
            interval_open_since = hour_of_slice if is_safe_now else None
            continue

        was_safe_before = values[slice_index - 1] < limit_metres

        if is_safe_now and not was_safe_before:
            # the cell reopens somewhere in this gap: solve for exactly where
            #
            # This is the formula from 3.3. `before` is a (at or over the
            # limit), `after` is b (under it), so the straight line between
            # them crosses the limit a fraction w = (limit - a) / (b - a) of the
            # way across the gap. Worked example with a 4 m limit: 4.6 m at
            # slice 6 (hour 18) falling to 3.4 m at slice 7 (hour 21) gives
            # w = (4 - 4.6) / (3.4 - 4.6) = 0.5, so the cell reopens at
            # (6 + 0.5) x 3 = hour 19.5.
            before, after = values[slice_index - 1], values[slice_index]
            if after != before:
                fraction = (limit_metres - before) / (after - before)
                exact = (slice_index - 1 + fraction) * HOURS_BETWEEN_SLICES
                # open a little LATER than the exact crossing (inward = safer)
                interval_open_since = exact + EDGE_MARGIN_HOURS
            else:
                # Guard against dividing by zero. It cannot actually happen
                # here (one value is under the limit and the other is not, so
                # they differ), but the code does not rely on that.
                interval_open_since = hour_of_slice

        elif was_safe_before and not is_safe_now:
            # the cell shuts somewhere in this gap: same solve
            # (now `before` is under the limit and `after` is at or over it)
            before, after = values[slice_index - 1], values[slice_index]
            if after != before:
                fraction = (limit_metres - before) / (after - before)
                exact = (slice_index - 1 + fraction) * HOURS_BETWEEN_SLICES
                # close a little EARLIER than the exact crossing (inward = safer)
                interval_closes_at = exact - EDGE_MARGIN_HOURS
            else:
                interval_closes_at = (slice_index - 1) * HOURS_BETWEEN_SLICES

            # Keep the interval only if it lasts at least 3 minutes. Anything
            # shorter is too brief for any move to use, and this also drops the
            # odd case where pulling both ends in by the margin leaves nothing.
            long_enough = (interval_open_since is not None
                           and interval_closes_at - interval_open_since
                           >= MINIMUM_INTERVAL_HOURS)
            if long_enough:
                intervals.append((interval_open_since, interval_closes_at))
            interval_open_since = None      # the cell is shut until it reopens

    # Still safe at the last slice: the interval runs to the end of the window
    # (hour 192). There is no data beyond that, so nothing later is promised.
    if interval_open_since is not None:
        end_of_window = (NUMBER_OF_TIME_SLICES - 1) * HOURS_BETWEEN_SLICES
        if end_of_window - interval_open_since >= MINIMUM_INTERVAL_HOURS:
            intervals.append((interval_open_since, end_of_window))

    # The demonstration cell below gets [(0.00, 40.40), (77.42, 80.24),
    # (81.30, 192.00)]: safe until Irma arrives, shut while it passes, a short
    # lull, then safe to the end. A cell the storm never reaches gets the single
    # interval (0.0, 192.0); a cell shut for the whole window gets [].
    return intervals

# Try it on the cell from 3.1 and print its intervals.
demonstration_intervals = find_safe_intervals(*demonstration_cell,
                                              NEVER_ENTER_WAVE_HEIGHT)
print(f"safe intervals for that cell, limit {NEVER_ENTER_WAVE_HEIGHT} m:")
for number, (opens, closes) in enumerate(demonstration_intervals, start=1):
    print(f"   interval {number}:  hour {opens:7.2f} to {closes:7.2f}"
          f"   ({closes - opens:6.2f} hours long)")
# Check the boundary against the algebra in 3.3, done by hand here: find the
# first slice at which the cell is over the limit, and solve the crossing
# between it and the slice before.
heights = np.nan_to_num(wave_cube[:, demonstration_cell[0], demonstration_cell[1]],
                        nan=-1.0)
# np.argmax on a True/False array returns the index of the first True
first_shut = int(np.argmax(heights >= NEVER_ENTER_WAVE_HEIGHT))
before, after = heights[first_shut - 1], heights[first_shut]
fraction = (NEVER_ENTER_WAVE_HEIGHT - before) / (after - before)
crossing_hour = (first_shut - 1 + fraction) * HOURS_BETWEEN_SLICES
# the function's first interval must close exactly one margin before that
assert math.isclose(demonstration_intervals[0][1], crossing_hour - EDGE_MARGIN_HOURS)

print()
print(f"solving by hand: {before:.2f} m at hour "
      f"{(first_shut - 1) * HOURS_BETWEEN_SLICES:.0f} rises to {after:.2f} m at "
      f"hour {first_shut * HOURS_BETWEEN_SLICES:.0f}")
print(f"   so it crosses {NEVER_ENTER_WAVE_HEIGHT} m at hour {crossing_hour:.2f}")
print(f"   and the interval closes at "
      f"{demonstration_intervals[0][1]:.2f}, which is {EDGE_MARGIN_HOURS:.2f} h earlier")
print()
print("That margin is taken off deliberately, so any rounding error can only")
print("ever make the router more cautious, never less.")

#%% md
Now build them for every cell of usable water. This happens **once**, before any
searching, and it is what makes the search cheap afterwards.

#%% code
interval_build_started = time.time()

def build_safe_intervals(limit_metres):
    """Phase 1 of 3.7: find_safe_intervals on every usable sea cell, once.

    The result is a lookup table
        (row, column)  ->  [(opens, closes), (opens, closes), ...]
    From here on the proposed search asks this table whether a cell is open at
    an hour. It only goes back to the wave data to check one crossing at a time
    (crossing_is_clear, 3.8). Part 5 calls it again for each hurricane's sea.
    """
    table = {}
    # np.argwhere lists the (row, column) of every cell where the mask is True
    for row, column in np.argwhere(sea_the_ship_can_use):
        # int() turns numpy integers into plain Python ones, so the keys are the
        # same kind of (row, column) tuple the search builds later
        found = find_safe_intervals(int(row), int(column), limit_metres)
        # A cell shut for the whole window has no intervals and is simply left
        # out. The search looks cells up with .get(cell, []), so a missing cell
        # means "never safe", and no move can land in it.
        if found:
            table[(int(row), int(column))] = found
    return table

safe_intervals_by_cell = build_safe_intervals(NEVER_ENTER_WAVE_HEIGHT)

# How big each search's state space is (the formulas at the end of 3.5):
#   the proposed A* has one state per safe interval, i.e. the total number of
#   intervals; keeping time in 3-hour steps instead would need one state per
#   usable cell per slice, whatever the sea does.
intervals_per_cell = np.array([len(v) for v in safe_intervals_by_cell.values()])
states_with_intervals = int(intervals_per_cell.sum())
states_with_buckets = int(sea_the_ship_can_use.sum()) * NUMBER_OF_TIME_SLICES

print(f"built in {time.time() - interval_build_started:.1f} seconds")
print(f"cells with at least one safe interval  {len(safe_intervals_by_cell):>10,}")
print(f"intervals per cell, on average         {intervals_per_cell.mean():>10.3f}")
print(f"the most any cell needs                {intervals_per_cell.max():>10}")
print()
print(f"states if time were kept in 3 h buckets {states_with_buckets:>9,}")
print(f"states using safe intervals             {states_with_intervals:>9,}")
print(f"                                        "
      f"{states_with_buckets / states_with_intervals:>9.0f}x fewer")

#%% md
## 3.4 The moves a ship may make

The "places" the search moves between are grid cells. A ship can go to any of
**16** neighbours, not just 8: the 8 basic moves plus 8 "knight" moves, as in
the 16-way search of Shin et al. (2020). With only 8 the routes come out as
45-degree staircases, which adds distance that is not really there.

A long move, such as two rows and one column, **passes over** cells it never
lands on. Those have to be navigable too, or the ship cuts the corner off a
headland.

#%% code
# the 16 moves, and the rule about what a move passes over
#
# Each move is (row step, column step). Rows count DOWN from the north, so a
# row step of -1 is one cell north and +1 is one cell south; a column step of
# -1 is one cell west and +1 is one cell east.
SIXTEEN_MOVES = [(-1, 0), (1, 0), (0, -1), (0, 1),          # north south west east
                 (-1, -1), (-1, 1), (1, -1), (1, 1),        # the four diagonals
                 (-2, -1), (-2, 1), (2, -1), (2, 1),        # long moves north-south
                 (-1, -2), (-1, 2), (1, -2), (1, 2)]        # long moves east-west
# Every move's opposite is also in the list, so whatever the ship can sail from
# A to B it can also sail from B back to A.

def cells_a_move_passes_over(row_step, column_step):
    """Which cells does this move cross without landing on them?"""
    # The answer is given as offsets from the cell the ship starts in, the same
    # way the moves are. The search adds them to the current (row, column) and
    # refuses the move if any of the resulting cells is not usable sea.
    #
    # A pure diagonal crosses no cell, but it squeezes between two, so I
    # require both of them.
    #     (1, 1) squeezes between (1, 0), the cell to the south, and (0, 1),
    #     the cell to the east; if either were land the ship would clip a corner.
    if abs(row_step) == 1 and abs(column_step) == 1:
        return [(row_step, 0), (0, column_step)]
    # A long move crosses two cells, not one: (2, 1) runs through (1, 0) and
    # then (1, 1), changing column exactly halfway along.
    #     row_step // 2 is the halfway row: 1 for a step of 2, -1 for a step of -2.
    if abs(row_step) == 2:
        return [(row_step // 2, 0), (row_step // 2, column_step)]
    # the same, turned sideways: (1, 2) runs through (0, 1) and then (1, 1)
    if abs(column_step) == 2:
        return [(0, column_step // 2), (row_step, column_step // 2)]
    # a one-cell step north, south, east or west lands straight in the
    # neighbour and passes over nothing else
    return []

for move in [(1, 0), (1, 1), (2, 1), (1, 2)]:
    print(f"move {move} passes over {cells_a_move_passes_over(*move)}")

#%% md
## 3.5 The state, and what happens in one step of the search

Here is the whole difference between the two routers:

```
    standard A*     state = (row, column)
    the proposed A*       state = (row, column, which safe interval)
```

That third element changes what a **neighbour** means. In standard A\* a
neighbouring cell gives you one option. In the proposed A* it gives you **one option
per safe interval of that neighbour**, because the ship could arrive during the
interval that is open now, or **wait where it is** and arrive during a later
one.

To work out whether one of those options is possible, three questions have to be
answered; 3.7 (Phase 2, step 8) walks through all three.

#%% md
### The search, stated formally

A\* (Hart, Nilsson & Raphael, 1968) orders its frontier by

$$f(n) = g(n) + h(n)$$

where $g(n)$ is the cost already paid to reach state $n$ and $h(n)$ estimates
what remains. Here the quantity being minimised is arrival time, so $g(n)$ is
simply the hour the ship reaches $n$, and the estimate is the fastest it could
possibly cover the distance left:

$$h(r,c) = \frac{d\big((r,c),\ \text{destination}\big)}{v}$$

This can never overestimate, because nothing beats a straight line at full
speed. That property, **admissibility**,

$$h(n) \le h^{*}(n) \quad\text{for every state } n$$

is what guarantees A\* returns the optimal route.

**The state.** Writing $\mathcal{I}(r,c)$ for the safe intervals of a cell, the
two searches in Part 4 differ only in their state space:

$$
\begin{aligned}
\text{standard A*:}\quad & S = \{(r,c)\} \\
\text{proposed A*:}\quad & S = \{(r,c,I)\ :\ I \in \mathcal{I}(r,c)\}
\end{aligned}
$$

giving state counts of $|C|$ and $\sum_{(r,c)}\big|\mathcal{I}(r,c)\big|$ for
$|C|$ usable cells. Keeping time in fixed 3-hour steps instead,
$S = \{(r,c,k)\ :\ k = 0,\ldots,N_{t}-1\}$, would need $|C|\cdot N_{t}$ states
(3.3 counts both).

#%% md
### Why waiting is not just a nice extra

This is the theoretical justification for the whole design and it is easy to
skip past.

A moving wave field is what the research literature calls **non-FIFO**: leaving
later can get you there *earlier*, because the storm has moved out of the way.
In a non-FIFO time-dependent network, finding the shortest path is **NP-hard if
waiting is forbidden** (Orda & Rom, 1990; Zeitz, 2023). The best route can double back on itself, and the
property A\* relies on (that a piece of a cheapest route is itself a cheapest
route) stops holding. A\* would not be merely slow; it would be **wrong**.

If waiting *is* allowed, the problem converts into an equivalent well-behaved
one (Orda & Rom, 1990), and A\* is valid again. So the wait is load-bearing.

The plot below shows the effect in the real data.

#%% code
# the same track, sailed at four different departure times
#
# One fixed track (a straight line on the chart from origin to destination),
# sailed four times at the same speed, leaving 12 hours apart. Nothing about the
# route changes between the four runs, only the clock, so any difference in the
# sea the ship meets comes from the departure hour alone.
figure, axis = plt.subplots(figsize=(12, 4.6))

for departure, colour in zip((0, 12, 24, 36),
                             ("#c0392b", "#e67e22", "#8e44ad", "#1e8449")):
    hours_along, heights_along = [], []
    # 201 evenly spaced points along the track, from fraction 0 (origin) to 1
    # (destination)
    for step_number in range(201):
        fraction = step_number / 200
        # the position that fraction of the way along the straight line
        latitude = origin_latitude + (destination_latitude - origin_latitude) * fraction
        longitude = (origin_longitude
                     + (destination_longitude - origin_longitude) * fraction)
        # At constant speed the ship is a fraction f of the way along after f of
        # the total passage time, so this is the hour it reaches that point.
        clock = departure + fraction * straight_line_nautical_miles / SHIP_SPEED_KNOTS
        hours_along.append(clock)
        # the sea at that point AT THAT HOUR, not at the departure hour
        heights_along.append(wave_height_at_position(latitude, longitude, clock))
    # Where the wave model has no value (over land, say) the height is NaN:
    # matplotlib leaves a gap in the line there, and nanmax skips it.
    worst = np.nanmax(heights_along)
    axis.plot(hours_along, heights_along, color=colour, linewidth=2.1,
              label=f"leave at hour {departure:2d}:  worst sea {worst:.1f} m"
                    + ("   BLOCKED" if worst >= NEVER_ENTER_WAVE_HEIGHT
                 else "   clear"))

# the 4 m limit, as a dashed line across the plot
axis.axhline(NEVER_ENTER_WAVE_HEIGHT, color="#c0392b", linestyle="--", linewidth=1.4)
axis.set_xlabel("hours from the start of the window")
axis.set_ylabel("wave height at the ship (m)")
axis.set_title("The SAME track, four different departure times",
               fontsize=12, weight="bold")
axis.legend(loc="upper right", fontsize=9)
axis.grid(alpha=0.25)
plt.tight_layout()
plt.show()

#%% md
Same cells, same order, same speed. Only the departure hour changes. A search
with no time in its state cannot tell these four voyages apart, so it cannot
possibly choose between them.

#%% md
## 3.6 The objective

The search minimises **arrival time**, subject to one hard constraint: the ship
never enters water at or over 4 m.

That is the whole objective. There is no scoring, no weighting, no tuned
constants and no reward term anywhere in the method. The 4 m limit is not a cost
weighed against time, it is a **refusal**. A cell at or over the limit has no
safe interval at that hour, so no move can ever land there, and there is nothing
to trade it against.

Two things follow from keeping it this simple, and both matter.

**A refusal cannot be bought past.** The tempting alternative is to make the
limit an expensive penalty instead, say a cost of 100 hours for sailing into the
storm, and let the search weigh it up. That fails, and not because the number is
badly chosen. A penalty is a price, and a price can be paid: if sailing through
the hurricane costs 100 and going round costs 140, a cost-minimising search
sails through the hurricane. Raising the penalty only changes how long a voyage
has to be before that happens, and the detours here run to several hundred
miles. No finite penalty is safe, because the detour is unbounded.

**The proof of optimality survives.** Because the quantity being minimised *is*
arrival time, reaching a state earlier is never worse than reaching it later, so
keeping one best entry per `(cell, interval)` is provably sufficient and the
proposed A\* remains an optimal A\*. Any weighted objective breaks that:
a later arrival through calmer water could carry a lower weighted cost, so the
search would have to keep several entries per state or risk discarding the
optimum.

One qualification, so as not to claim more than the code does. When a crossing
is blocked, the search tries leaving again half an hour later (3.7, Phase 2,
step 8). The departure it finds is the earliest on that half-hour grid, so the
route is optimal **up to that step**, not exactly, and a difference in arrival
time smaller than the step is not a result.

#%% md
## 3.7 The whole method, step by step

Everything above, written out in the order it actually happens. There are three
phases, and they run once each, in sequence.

### Phase 1: build the safe intervals

This happens **once, before any searching**, for the whole map. Each navigable
cell's 65 measurements become exact safe intervals by the formula of 3.3, each
edge pulled in by 0.01 h and anything shorter than three minutes dropped. The
result is a table mapping each cell to its `(opens, closes)` pairs, about 1.5 per
cell; after it, the search reads the wave cube only to check a crossing.

### Phase 2: the search

This is A\* over states of the form `(row, column, safe interval)`. The loop is
the textbook one:

1. Start at the origin cell, in whichever of its intervals contains the
   departure hour. Push that state onto the frontier with $f = g + h$.
2. If the frontier is empty, no route exists. Stop.
3. Otherwise pop the state with the smallest $f$. If it has already been
   expanded, discard it and go back to step 2.
4. If its cell is the destination, go to Phase 3.
5. Otherwise expand it, which means looking at each of the 16 neighbouring
   cells in turn.

Steps 1 to 5 are what any A\* does. The next part is what makes this different:

6. For a neighbour to be usable, it must be navigable sea, and so must every
   cell the move passes over.
7. **For each safe interval of that neighbour**, ask whether the ship can get
   there during that interval. This is the step that gives one neighbour
   several options rather than one, and it is what makes waiting possible: the
   ship may go now and land in the interval that is open, or sit still and land
   in a later one.
8. Answering that means three questions. Q1 fixes the earliest
   useful departure, Q2 the latest possible one. If the window between them is
   empty, this option is refused. Otherwise Q3 asks whether the water is under
   the limit at every moment of the crossing, each point at the hour the ship
   would actually be there. That is worked out exactly, not sampled (3.8). If
   it is not under the limit throughout, try departing thirty minutes later and
   ask again, because the sea is not monotone and a blocked crossing can clear
   on its own as the storm moves.
9. If a legal departure is found and it reaches that `(cell, interval)` earlier
   than anything seen so far, record the parent, the hour the ship left and the
   hour it arrived, and push the new state onto the frontier.
10. Go back to step 2.

**Only steps 7 and 8 differ from standard A\*.** Remove them, keep only the
cell in the state, and you have the standard A\* of 4.1.

### Phase 3: turn the chain of states into a route

Walk the parent chain back from the destination to the start, then convert each
state into a waypoint of latitude, longitude and hour.

One detail matters more than it looks. Where the ship waited, the route records
**two** waypoints in the same place: the hour it arrived and the hour it left.
Without that, anything reading the route afterwards sees a single very slow leg
and concludes the ship was in the water for all of it, rather than sitting
safely in one cell. The audit is one of the things that reads the route, so
getting this wrong would make a safe route look dangerous.

#%% md
## 3.8 The code

The whole search is one function, `plan()`. The two places where it differs
from a standard A\* are marked `SAFE INTERVALS, 1 of 2` and `2 of 2`: what the
starting state is, and what a neighbouring cell offers. Everything else is the
textbook A\* loop of 3.7.

Before the search itself, two helpers it needs: is a crossing clear, and when
may the ship leave.

### The crossing check is exact

Whether a crossing is clear could be checked by sampling it every few minutes,
and that is how it is often done. Sampling leaves gaps: between two samples the
ship can be in a cell for minutes before the first sample there, or squeeze past
the corner of a cell that no sample touches. Here the check is worked out
exactly instead. It needs only two facts about how this notebook reads the sea
(2.2).

**In space, the sea under the ship is that of the nearest grid point.** So it
changes only where the track crosses the line halfway between two rows or two
columns. A one-cell move is over its first cell for the first half of the
crossing and its second cell for the second half. A long move such as (2, 1) is
over four cells, a quarter of the crossing each. A diagonal goes through the
corner that four cells share, and touches all four at that instant.

**In time, each cell's wave height is a straight line between 3-hourly
slices.** So while the ship is over one cell, from hour $t_{\text{in}}$ to hour
$t_{\text{out}}$, the highest the sea gets is at one of the two ends or at a
slice between them:

$$
\max_{t_{\text{in}}\le t\le t_{\text{out}}} H(t)
 = \max\Big\{H(t_{\text{in}}),\ H(t_{\text{out}}),\
   H_{k}\ \text{for every slice with}\ t_{\text{in}} < k\,\Delta t < t_{\text{out}}\Big\}
$$

A crossing is clear when that maximum is under the limit in every cell it
touches. Nothing is sampled, so there is no step for a wave to hide inside: for
the interpolated sea, the answer holds at every moment of the crossing. 6.2
measures what this buys over a 3-minute sampled check.

#%% code
LEG_CHECK_STEP_HOURS = 0.05        # 3 minutes: the step the audit samples a route at (4.1)
DEPARTURE_RETRY_HOURS = 0.5        # a blocked crossing is tried again this much later


def cells_along_leg(from_row, from_column, to_row, to_column):
    """Every cell a straight leg touches, as (row, column, enters, leaves).

    `enters` and `leaves` are fractions of the leg: 0 at its start, 1 at its
    end. The sea under the ship is read from the nearest grid point (2.2), so
    it changes only where the track crosses the line halfway between two rows
    or two columns. Those crossings cut the leg into pieces, and on each piece
    the ship is over one cell. Rows and columns may be fractional, so this
    works for any straight leg, not only the 16 moves.
    """
    row_change, column_change = to_row - from_row, to_column - from_column
    # The fractions of the leg at which the track crosses a halfway line. The
    # lines are at k + 0.5 for whole numbers k, in rows and in columns.
    crossings = set()
    for start, change in ((from_row, row_change), (from_column, column_change)):
        if change == 0:
            continue                       # the track runs along this axis
        low, high = sorted((start, start + change))
        for k in range(math.floor(low - 0.5) + 1, math.ceil(high - 0.5)):
            crossings.add((k + 0.5 - start) / change)
    fractions = [0.0] + sorted(crossings) + [1.0]

    # Between two neighbouring crossings the ship is over one cell: the one its
    # position rounds to halfway along the piece.
    pieces = []
    for enters, leaves in zip(fractions, fractions[1:]):
        middle = (enters + leaves) / 2
        pieces.append((int(round(from_row + row_change * middle)),
                       int(round(from_column + column_change * middle)),
                       enters, leaves))
    # A track that crosses a row line and a column line at the same moment goes
    # through the corner four cells share, and touches all four at that
    # instant. Every diagonal move does this: (1, 1) squeezes between the cell
    # to the south and the cell to the east (3.4). The cells it does not
    # otherwise enter are added for that instant alone, so the sea must be
    # under the limit in them too as the ship squeezes past.
    for fraction in crossings:
        row = from_row + row_change * fraction
        column = from_column + column_change * fraction
        on_a_row_line = abs(row - math.floor(row) - 0.5) < 1e-9
        on_a_column_line = abs(column - math.floor(column) - 0.5) < 1e-9
        if on_a_row_line and on_a_column_line:
            already = {(piece_row, piece_column)
                       for piece_row, piece_column, enters, leaves in pieces
                       if enters <= fraction <= leaves}
            for corner_row in (math.floor(row), math.floor(row) + 1):
                for corner_column in (math.floor(column), math.floor(column) + 1):
                    if (corner_row, corner_column) not in already:
                        pieces.append((corner_row, corner_column, fraction, fraction))
    return pieces


def wave_knots_in_cell(row, column, hour_from, hour_to):
    """One cell's wave height over a stretch of time, as (hour, height) points.

    The points are the two ends of the stretch and every 3-hourly slice inside
    it. Between two slices the wave height is a straight line (2.2), so between
    two neighbouring points here it is a straight line as well: the list is the
    whole curve, with nothing left out between its points.
    """
    if not (0 <= row < GRID_ROWS and 0 <= column < GRID_COLUMNS):
        return []                          # off the grid: no sea to read
    knots = [(hour_from, wave_height_at_cell(row, column, hour_from))]
    # the slices strictly inside the stretch; the ends are already in the list
    first_inside = max(0, math.floor(hour_from / HOURS_BETWEEN_SLICES) + 1)
    last_inside = min(NUMBER_OF_TIME_SLICES - 1,
                      math.ceil(hour_to / HOURS_BETWEEN_SLICES) - 1)
    for slice_index in range(first_inside, last_inside + 1):
        knots.append((slice_index * HOURS_BETWEEN_SLICES,
                      float(wave_cube[slice_index, row, column])))
    if hour_to > hour_from:
        knots.append((hour_to, wave_height_at_cell(row, column, hour_to)))
    return knots


def worst_wave_in_cell(row, column, hour_from, hour_to):
    """The highest the sea gets in one cell between two hours, exactly.

    A curve made of straight lines is highest at one of its points, so the
    answer is the largest height wave_knots_in_cell returns: at one of the two
    ends, or at a slice in between. Nothing is sampled. NaN where the wave
    model has no value at all.
    """
    heights = [height for _, height in wave_knots_in_cell(row, column, hour_from, hour_to)
               if np.isfinite(height)]
    return max(heights) if heights else float("nan")


def crossing_is_clear(from_row, from_column, to_row, to_column,
                      departure_hour, crossing_hours, limit_metres):
    """Is the water under the limit at every moment of the crossing?

    Exact, not sampled. A move can touch up to four cells, and the sea in the
    middle of a crossing can be worse than at either end. For each cell the
    move touches, the ship is over it from one known hour to another, and the
    highest the sea gets there in that time is known exactly.
    """
    for row, column, enters, leaves in cells_along_leg(from_row, from_column,
                                                       to_row, to_column):
        # The ship sails at constant speed, so it is over this cell from the
        # hour it has covered `enters` of the crossing to the hour it has
        # covered `leaves` of it.
        worst = worst_wave_in_cell(row, column,
                                   departure_hour + crossing_hours * enters,
                                   departure_hour + crossing_hours * leaves)
        # one moment at or over the limit is enough to refuse the whole crossing
        # (NaN, "no value", is not counted as dangerous, as in 3.3)
        if np.isfinite(worst) and worst >= limit_metres:
            return False
    return True


def earliest_possible_departure(from_row, from_column, to_row, to_column,
                                hour_i_arrived, my_interval_closes_at,
                                crossing_hours, target_interval, limit_metres):
    """The three questions of 3.7 (Phase 2, step 8), answered together.

    Returns the earliest hour the ship may leave so that it lands inside
    `target_interval` with a clear crossing, or None if there is no such hour.

    THIS IS WHERE WAITING HAPPENS: the hour returned may be later than the hour
    the ship arrived, and the difference is the ship sitting still.
    """
    # A worked example, to follow the three questions with. The ship reached
    # this cell at hour 10, and this cell's safe interval runs until hour 30.
    # The move takes 0.5 h, and the neighbour's target interval is (12, 40).
    target_opens, target_closes = target_interval

    # Question 1: leaving earlier than this would arrive before the target opens.
    #     max(10, 12 - 0.5) = 11.5. The ship cannot leave before it has
    #     arrived (10), and leaving before 11.5 would land it at the neighbour
    #     before 12, while the neighbour is still shut. So it waits 1.5 h here.
    departure_hour = max(hour_i_arrived, target_opens - crossing_hours)

    # Question 2: I cannot wait past the end of my own safe interval, and
    # leaving later than this would arrive after the target has shut.
    #     min(30, 40 - 0.5) = 30. Waiting past 30 would mean sitting in this
    #     cell after it has become dangerous. Capping the wait here is what
    #     makes waiting safe: the ship only ever waits inside its own interval.
    latest_departure = min(my_interval_closes_at, target_closes - crossing_hours)

    # If Q1's earliest is already later than Q2's latest, the window is empty,
    # the loop below never runs, and the option is refused (None). That is also
    # what happens for a target interval that closed before the ship got here.
    # The 1e-9 only stops floating-point noise from rejecting an exact tie.
    while departure_hour <= latest_departure + 1e-9:
        # Question 3: is the water clear the whole way across?
        if crossing_is_clear(from_row, from_column, to_row, to_column,
                             departure_hour, crossing_hours, limit_metres):
            return departure_hour
        # Blocked. Try again half an hour later: 11.5, 12.0, 12.5, ... up to
        # 30 in the example. A crossing blocked now can clear on its own as the
        # storm moves on, so giving up at the first refusal would miss routes.
        departure_hour += DEPARTURE_RETRY_HOURS   # the sea is not monotone: try later

    return None

# what each kind of move is over, and for which part of the crossing
for move in [(1, 0), (1, 1), (2, 1)]:
    print(f"move {move}:")
    for row, column, enters, leaves in cells_along_leg(0, 0, *move):
        when = (f"at {enters:.2f}" if enters == leaves
                else f"from {enters:.2f} to {leaves:.2f}")
        print(f"   over cell ({row}, {column}) {when} of the crossing")

# check on the cell of 3.1, which reaches 4 m at the hour solved in 3.3
assert worst_wave_in_cell(*demonstration_cell, 39.0, crossing_hour - 0.001) < NEVER_ENTER_WAVE_HEIGHT
assert worst_wave_in_cell(*demonstration_cell, 39.0, crossing_hour + 0.001) >= NEVER_ENTER_WAVE_HEIGHT
print()
print(f"the cell of 3.1 between hour 39 and hour {crossing_hour:.2f}: under "
      f"{NEVER_ENTER_WAVE_HEIGHT} m a moment before, at it a moment after")

#%% code
def rebuild_route(chain, hour_reached, hour_departed):
    """Turn a chain of states into (latitude, longitude, hour) waypoints.

    A wait becomes TWO waypoints in the same place: the hour the ship
    arrived and the hour it left. Without that, anything reading the route
    sees one very slow leg and thinks the ship was in the water the whole
    time, instead of sitting still beside it.
    """
    # Phase 3 of 3.7. `chain` is the list of states from the start to the
    # destination. Two look-up tables come from the search:
    #     hour_reached[state]    when the ship arrived in that state's cell
    #     hour_departed[state]   when the ship LEFT THE PREVIOUS cell to get here
    # Note the second one is stored on the state the ship arrives at, not the
    # one it leaves, because that is where the search records it (in plan()).
    waypoints = []
    for position, state in enumerate(chain):
        latitude, longitude = grid_cell_to_latlon(state[0], state[1])
        arrived = hour_reached[state]
        waypoints.append((latitude, longitude, arrived))

        is_last = position + 1 >= len(chain)
        if is_last:
            continue      # the destination: the ship arrives and stops
        # so the hour it left THIS cell is stored on the NEXT state in the chain
        left = hour_departed[chain[position + 1]]
        # If it left later than it arrived, it waited here: add a second
        # waypoint at the same place, at the hour it left. (1e-6 h is about
        # 4 ms, so floating-point noise is not mistaken for a wait.)
        if left > arrived + 1e-6:
            waypoints.append((latitude, longitude, left))
    return waypoints

#%% code
def plan(origin_cell, destination_cell, departure_hour, ship_speed_knots,
         limit_metres, expansion_budget=400_000):
    """The proposed A*: A* over states of the form (row, column, safe interval).

    The third element of the state says WHICH of the cell's safe intervals the
    ship is in, so the search knows when the ship is there, not only where. A
    neighbouring cell then offers one option per safe interval: go now, or
    wait here and arrive during a later interval.

    Everything else is a standard A*: the same heuristic, the same 16 moves,
    the same navigable mask. The two places that use safe intervals are marked
    SAFE INTERVALS below.
    """
    # The third element of a state is the position of a safe interval in that
    # cell's list in safe_intervals_by_cell, e.g. 2 = the cell's third interval.
    # The step numbers in the comments below are those of 3.7, Phase 2.

    # the destination's latitude and longitude, worked out once for the heuristic
    goal_latitude, goal_longitude = grid_cell_to_latlon(*destination_cell)

    def hours_still_to_go(row, column):
        """The heuristic. Never an overestimate, so A* stays correct."""
        # h(n) of 3.5: the straight-line (great-circle) distance left, at full
        # speed. No real route can be shorter or faster than this.
        remaining = distance_in_nautical_miles(
            *grid_cell_to_latlon(row, column), goal_latitude, goal_longitude)
        return remaining / ship_speed_knots

    def legal_moves_from(row, column):
        """The neighbours this cell can actually reach."""
        # Step 6. A move is legal if it stays on the grid, lands on usable sea,
        # and every cell it passes over (3.4) is usable sea as well. This is
        # geography only: the weather is checked later, per option.
        for row_step, column_step in SIXTEEN_MOVES:
            neighbour = (row + row_step, column + column_step)
            if not (0 <= neighbour[0] < GRID_ROWS
                    and 0 <= neighbour[1] < GRID_COLUMNS):
                continue                     # off the edge of the grid
            if not sea_the_ship_can_use[neighbour]:
                continue                     # lands on land or unusable water
            crossed = cells_a_move_passes_over(row_step, column_step)
            if any(not sea_the_ship_can_use[row + r, column + cc]
                   for r, cc in crossed):
                continue                     # would clip land on the way
            # `yield` hands back one legal neighbour at a time
            yield neighbour

    # ============ SAFE INTERVALS, 1 of 2 : the starting state ===============
    # Step 1: the ship starts in whichever of the origin's safe intervals
    # contains the departure hour (the 1e-9 lets a departure exactly on a
    # boundary count). If none does, the origin is dangerous at that hour and
    # the voyage cannot start.
    start_interval = None
    for index, (opens, closes) in enumerate(
            safe_intervals_by_cell.get(origin_cell, [])):
        if opens - 1e-9 <= departure_hour <= closes + 1e-9:
            start_interval = index
            break
    if start_interval is None:
        return {"found": False,
                "reason": "the origin is not safe at the departure hour"}
    # ========================================================================

    # The search's bookkeeping. Every state it has reached so far has an entry:
    #   hour_reached   the earliest hour found so far for arriving in it; this
    #                  is g(n) of 3.5, since the cost being minimised is time
    #   hour_departed  the hour the ship left the PREVIOUS cell to get here
    #                  (later than that cell's arrival hour if it waited there)
    #   came_from      the previous state, so the route can be walked back
    start_state = (origin_cell[0], origin_cell[1], start_interval)
    hour_reached = {start_state: departure_hour}
    hour_departed = {start_state: departure_hour}
    came_from = {start_state: None}

    # The frontier is a heap: heappop always returns the entry with the smallest
    # first element. Each entry is (f, g, state), with f = g + h: the earliest
    # the ship could possibly reach the destination by way of that state. So A*
    # always expands the most promising state next; on a tie in f, the earlier
    # arrival g goes first.
    frontier = [(departure_hour + hours_still_to_go(*origin_cell),
                 departure_hour, start_state)]
    already_explored = set()     # states already expanded (the "closed set")
    states_expanded = 0          # how much work the search did, reported in Part 4
    moves_refused = 0            # options turned down in step 8

    # Step 2: keep going while there is anything left to look at. The budget is
    # a safety cap, so a hopeless search stops instead of running for ever.
    while frontier and states_expanded < expansion_budget:
        # Step 3: take the most promising state.
        _, _, state = heappop(frontier)
        # The same state can be on the heap more than once, pushed again each
        # time a quicker way to it was found. The first copy popped is the best
        # one, so any later copy is old news and is skipped.
        if state in already_explored:
            continue
        already_explored.add(state)
        states_expanded += 1

        # Step 4: is this the destination? Checking when a state is POPPED, not
        # when it is pushed, is what makes A* optimal: since h never
        # overestimates, nothing still on the frontier could get there sooner.
        # Arriving in any of the destination's safe intervals counts.
        row, column, interval_index = state
        if (row, column) == destination_cell:
            # Phase 3: follow came_from back to the start, then reverse it so
            # the chain runs start -> destination
            chain, walk = [], state
            while walk is not None:
                chain.append(walk)
                walk = came_from[walk]
            chain.reverse()
            return {"found": True,
                    "waypoints": rebuild_route(chain, hour_reached, hour_departed),
                    "states_expanded": states_expanded,
                    "moves_refused": moves_refused,
                    "cells_in_route": len(chain)}

        # Step 5: expand it. hour_now is when the ship arrived in this cell.
        hour_now = hour_reached[state]
        # The latest the ship may sit in this cell: the end of the safe
        # interval it is in now.
        my_interval_closes = safe_intervals_by_cell[(row, column)][interval_index][1]

        for neighbour_row, neighbour_column in legal_moves_from(row, column):
            # how long this move takes: centre-to-centre distance / speed
            crossing_hours = distance_in_nautical_miles(
                *grid_cell_to_latlon(row, column),
                *grid_cell_to_latlon(neighbour_row, neighbour_column)
            ) / ship_speed_knots

            # ============ SAFE INTERVALS, 2 of 2 : what this neighbour offers =
            #
            # A standard A* would offer one option: go now. Here there is one
            # option per safe interval of the neighbour: go now, or wait here
            # and arrive during a later interval. That loop is what makes
            # waiting possible at all.
            #
            options = []        # each entry: (hour left, hour arrived, interval index)
            neighbour_intervals = safe_intervals_by_cell.get(
                (neighbour_row, neighbour_column), [])
            # Step 7: one try per safe interval of the neighbour.
            for index, target in enumerate(neighbour_intervals):
                # Step 8: the three questions (earliest_possible_departure).
                # None means no departure works for this interval; that
                # includes intervals that shut before the ship could get there.
                departure = earliest_possible_departure(
                    row, column, neighbour_row, neighbour_column,
                    hour_now, my_interval_closes, crossing_hours,
                    target, limit_metres)
                if departure is None:
                    moves_refused += 1
                    continue
                # If departure > hour_now, the ship waits here until then.
                options.append((departure, departure + crossing_hours, index))
            # ================================================================

            # Step 9: keep an option only if it reaches its (cell, interval)
            # state EARLIER than anything found so far. That loses nothing:
            # arriving earlier in the same safe interval is never worse, because
            # the ship can always wait there to do whatever a later arrival
            # could do (up to the half-hour retry step, 3.6), so one entry per
            # state is enough.
            for left_at, arrival, next_interval in options:
                neighbour_state = (neighbour_row, neighbour_column, next_interval)
                if (neighbour_state in hour_reached
                        and hour_reached[neighbour_state] <= arrival + 1e-9):
                    continue                 # already reached at least as early
                # a new best way in: record it and put it on the frontier
                hour_reached[neighbour_state] = arrival
                hour_departed[neighbour_state] = left_at
                came_from[neighbour_state] = state
                heappush(frontier,
                         (arrival + hours_still_to_go(neighbour_row, neighbour_column),
                          arrival, neighbour_state))
        # step 10: back to the top of the loop

    # Only reached if the destination was never popped: either the frontier ran
    # dry (no safe route exists at all) or the expansion budget ran out.
    return {"found": False,
            "reason": "no route found within the search budget",
            "states_expanded": states_expanded,
            "moves_refused": moves_refused}


print("the proposed A* is ready:")
print("   plan(origin, destination, departure hour, speed, limit)")

#%% md
---
# Part 4: The three planners

Three planners make the same voyage in the same sea, and are judged by the same
audit. The grid, the moves, the ship and the audit are identical; only what
each planner knows and may decide differs.

| | planner | state | what the ship knows | what it decides |
|---|---|---|---|---|
| **1** | standard A\* | `(row, column)` | nothing about the sea | the path |
| **2** | proposed A\* | `(row, column, safe interval)` | the sea for the whole voyage, before it leaves | path, timing, waits |
| **3** | delayed A\* | `(row, column)` | when the standard path will be clear | departure time only |

Part 4 builds them on Hurricane Irma, the worked example. Part 5 runs all three
through ten hurricanes, and Part 6 evaluates them.

#%% code
# The three planners, in the order every table, chart and animation shows them,
# and their colours in the charts (the maps of 5.2 use brighter ones)
PLANNERS = ["standard A*", "proposed A*", "delayed A*"]
PLANNER_COLOURS = {"standard A*": "#2a78d6", "proposed A*": "#1baf7a",
                   "delayed A*": "#eb6834"}

#%% md
## 4.1 The standard A*: no clock at all

`networkx.astar_path` (Hagberg, Schult & Swart, 2008) over exactly the same
navigable water, weighted by distance. It has no time axis, and there is no way
to give it one, which is the point of including it rather than a flaw in the
implementation. I use a library implementation rather than writing my own so
that nobody can suggest the baseline was built to lose.

It sails into the storm, because nothing in the graph it searched could tell it
that the water it picked would be a hurricane by the time it arrived.

#%% code
graph_build_started = time.time()

# Build a plain graph of the sea. Each node is a place, a (row, column) of
# usable sea; each edge is a legal move between two places, weighted by its
# length in nautical miles. The legal-move rule is exactly the one plan() uses
# (3.4), so both planners sail the same water. No hour appears anywhere.
sea_graph = networkx.Graph()       # undirected: a move A -> B is also B -> A
usable_rows, usable_columns = np.where(sea_the_ship_can_use)

for row, column in zip(usable_rows.tolist(), usable_columns.tolist()):
    latitude, longitude = grid_cell_to_latlon(row, column)
    for row_step, column_step in SIXTEEN_MOVES:
        neighbour = (row + row_step, column + column_step)
        # Every move's opposite is also one of the 16, so each pair of cells is
        # met twice, once from each end. Python compares tuples row first, then
        # column; keeping only the end where the neighbour sorts later adds each
        # edge exactly once.
        if neighbour <= (row, column):        # undirected, add each edge once
            continue
        if not (0 <= neighbour[0] < GRID_ROWS and 0 <= neighbour[1] < GRID_COLUMNS):
            continue                          # off the edge of the grid
        if not sea_the_ship_can_use[neighbour]:
            continue                          # lands on land or unusable water
        if any(not sea_the_ship_can_use[row + cr, column + cc]
               for cr, cc in cells_a_move_passes_over(row_step, column_step)):
            continue                          # would clip land on the way
        sea_graph.add_edge((row, column), neighbour,
                           nautical_miles=distance_in_nautical_miles(
                               latitude, longitude, *grid_cell_to_latlon(*neighbour)))


def shortest_route(start_cell, end_cell):
    """The standard A*: the shortest navigable path, as a list of cells.

    The library's A*. Its heuristic is the same straight-line distance to the
    destination as plan()'s, in nautical miles here rather than hours, because
    this graph's edges are weighted in nautical miles. networkx calls it as
    heuristic(cell, destination); the second argument is not needed, so it is `_`.
    """
    goal_latitude, goal_longitude = grid_cell_to_latlon(*end_cell)
    return networkx.astar_path(
        sea_graph, start_cell, end_cell,
        heuristic=lambda cell, _: distance_in_nautical_miles(
            *grid_cell_to_latlon(*cell), goal_latitude, goal_longitude),
        weight="nautical_miles")


def sail_at_constant_speed(path_cells, departure_hour, ship_speed_knots):
    """Turn a list of places into (latitude, longitude, hour) by sailing them."""
    # Times are added only AFTER the search: start at the departure hour and,
    # for each next cell, add the leg's length divided by the speed. This is
    # when the ship would actually be at each place, sea or no sea.
    waypoints = [(*grid_cell_to_latlon(*path_cells[0]), departure_hour)]
    for cell in path_cells[1:]:
        latitude, longitude = grid_cell_to_latlon(*cell)
        leg = distance_in_nautical_miles(waypoints[-1][0], waypoints[-1][1],
                                         latitude, longitude)
        waypoints.append((latitude, longitude,
                          waypoints[-1][2] + leg / ship_speed_knots))
    return waypoints

# The answer is a list of cells: the shortest path, with no times attached.
baseline_cells = shortest_route(origin_cell, destination_cell)
baseline_waypoints = sail_at_constant_speed(baseline_cells, DEPARTURE_HOUR,
                                            SHIP_SPEED_KNOTS)

print(f"graph: {sea_graph.number_of_nodes():,} places, "
      f"{sea_graph.number_of_edges():,} moves, "
      f"built in {time.time() - graph_build_started:.1f} s")
print(f"route: {len(baseline_cells)} cells, "
      f"arrives at hour {baseline_waypoints[-1][2]:.1f}")
print()
print("Note what is in that graph: positions and distances. No hour anywhere.")

#%% md
### The audit: one check for all three planners

Every route, from all three planners, is judged by the same function,
`audit_the_route`. It is defined here because this is the first route that needs
judging, and it knows nothing about how the route was planned. It measures a
route in two ways:

- **Every 3 minutes** it reads the sea where the ship is at that moment. These
  samples give the measures of Part 6: the hours over a limit and the risk
  exposure.
- **Exactly**, it works out the highest sea the route meets at any moment, by
  the reasoning of 3.8. This is the verdict on the 4 m limit. A sample can step
  over a peak; the exact maximum cannot.

#%% code
def position_at_hour(waypoints, hour):
    """Where is the ship at this moment? Interpolated along the route."""
    # Find the leg (pair of consecutive waypoints) whose time span contains this
    # hour, then go the same fraction of the way along it in space. During a
    # wait both waypoints are the same place, so the answer is that place.
    for index in range(1, len(waypoints)):
        latitude_one, longitude_one, hour_one = waypoints[index - 1]
        latitude_two, longitude_two, hour_two = waypoints[index]
        if hour > hour_two + 1e-9:
            continue                 # this leg is already over by then
        span = hour_two - hour_one
        fraction = 0.0 if span <= 0 else (hour - hour_one) / span
        return (latitude_one + (latitude_two - latitude_one) * fraction,
                longitude_one + (longitude_two - longitude_one) * fraction)
    return waypoints[-1][0], waypoints[-1][1]    # after arrival: at the destination


def route_length_nautical_miles(waypoints):
    # the sum of the legs; a wait adds a leg of length 0
    return sum(distance_in_nautical_miles(waypoints[i - 1][0], waypoints[i - 1][1],
                                          waypoints[i][0], waypoints[i][1])
               for i in range(1, len(waypoints)))


def hours_spent_waiting(waypoints):
    """A wait is two waypoints in the same place, so look for repeats."""
    # waypoints[i][:2] is (latitude, longitude); the same place twice in a row
    # means the ship sat still between those two hours
    return sum(waypoints[i][2] - waypoints[i - 1][2]
               for i in range(1, len(waypoints))
               if waypoints[i][:2] == waypoints[i - 1][:2])


def sea_met_exactly(waypoints, limit_metres=NEVER_ENTER_WAVE_HEIGHT):
    """The highest sea a finished route meets at any moment, and the hours it
    spends at or over the limit. Both exact, by the reasoning of 3.8.

    On every leg, for every cell the leg touches, the wave height while the
    ship is over that cell is a curve of straight lines (wave_knots_in_cell).
    Its highest point and its time at or over a limit are worked out from the
    points of the curve, so no peak can fall between two samples.
    """
    worst, hours_over = float("nan"), 0.0
    for (latitude_one, longitude_one, hour_one), (latitude_two, longitude_two, hour_two) \
            in zip(waypoints, waypoints[1:]):
        # the two ends of the leg in grid units, where a cell centre is a whole
        # number of rows and columns (the reverse of grid_cell_to_latlon)
        row_one = (GRID_NORTH_LATITUDE - latitude_one) / GRID_CELL_DEGREES
        column_one = (longitude_one - GRID_WEST_LONGITUDE) / GRID_CELL_DEGREES
        row_two = (GRID_NORTH_LATITUDE - latitude_two) / GRID_CELL_DEGREES
        column_two = (longitude_two - GRID_WEST_LONGITUDE) / GRID_CELL_DEGREES
        leg_hours = hour_two - hour_one
        # a wait is a leg that goes nowhere: one cell, for the whole of it
        for row, column, enters, leaves in cells_along_leg(row_one, column_one,
                                                           row_two, column_two):
            knots = wave_knots_in_cell(row, column, hour_one + leg_hours * enters,
                                       hour_one + leg_hours * leaves)
            for _, height in knots:
                if np.isfinite(height) and (np.isnan(worst) or height > worst):
                    worst = height
            # the time at or over the limit, one straight line at a time
            for (hour_a, height_a), (hour_b, height_b) in zip(knots, knots[1:]):
                if not (np.isfinite(height_a) and np.isfinite(height_b)):
                    continue               # no value: cannot be judged
                lower, higher = sorted((height_a, height_b))
                if lower >= limit_metres:
                    hours_over += hour_b - hour_a
                elif higher >= limit_metres:
                    # the line crosses the limit: count the part above it
                    hours_over += (hour_b - hour_a) * (higher - limit_metres) / (higher - lower)
    return worst, hours_over


def audit_the_route(waypoints, limit_metres=NEVER_ENTER_WAVE_HEIGHT,
                    step_hours=LEG_CHECK_STEP_HOURS):
    """Re-check a finished route against the sea that actually happened.

    It knows nothing about graphs or safe intervals, only where the ship was
    and when, and it measures the route in two ways. Every `step_hours` (3
    minutes by default) it takes a sample, which gives the hours over a limit
    and the risk exposure of 6.1. And it works out the highest sea the route
    meets at any moment, exactly (sea_met_exactly), which is the verdict on the
    limit: a sample can step over a peak, the exact maximum cannot.
    """
    # Walk every leg of the route and take one sample every `step_hours`,
    # including both ends of the leg. Each sample records where the ship was,
    # when, and the interpolated wave height there at that moment.
    samples = []
    for index in range(1, len(waypoints)):
        latitude_one, longitude_one, hour_one = waypoints[index - 1]
        latitude_two, longitude_two, hour_two = waypoints[index]
        leg_hours = hour_two - hour_one
        steps = max(1, int(math.ceil(leg_hours / step_hours)))

        for step in range(steps + 1):
            fraction = step / steps
            # The trapezoid rule: each end of a leg stands for half a step, so a
            # leg's samples add up to exactly the leg's duration, and the shared
            # point between two legs counts once in total.
            weight = leg_hours / steps * (0.5 if step in (0, steps) else 1.0)
            latitude = latitude_one + (latitude_two - latitude_one) * fraction
            longitude = longitude_one + (longitude_two - longitude_one) * fraction
            hour = hour_one + leg_hours * fraction
            samples.append({
                "hour": hour,
                "latitude": latitude,
                "longitude": longitude,
                "wave_height_metres": wave_height_at_position(
                    latitude, longitude, hour),
                # How much sailing time this one sample stands for. Adding it up
                # over the samples that are over the limit gives "hours over
                # the limit"; weighting the wave height by it gives the risk
                # exposure of 6.1.
                "hours_represented": weight})

    table = pd.DataFrame(samples)
    # samples where the wave model has no value cannot be judged, so leave them out
    solved = table.dropna(subset=["wave_height_metres"])
    # True/False per sample: at or over the limit, or rough but under it
    over_limit = solved["wave_height_metres"] >= limit_metres
    in_rough = (solved["wave_height_metres"] >= RATHER_NOT_WAVE_HEIGHT) & ~over_limit
    worst = float(solved["wave_height_metres"].max())
    worst_exactly, hours_over_exactly = sea_met_exactly(waypoints, limit_metres)

    return {
        "samples": table,
        "nautical_miles": route_length_nautical_miles(waypoints),
        "passage_hours": waypoints[-1][2] - waypoints[0][2],    # waiting included
        "hours_waiting": hours_spent_waiting(waypoints),
        "worst_wave_metres": worst,
        "metres_over_limit": max(0.0, worst - limit_metres),    # 0 if never over
        # the same two things at every moment, not only at the samples
        "exact_worst_wave_metres": worst_exactly,
        "exact_hours_over_limit": hours_over_exactly,
        "hours_over_limit": float(solved.loc[over_limit, "hours_represented"].sum()),
        "hours_in_rough_water": float(solved.loc[in_rough, "hours_represented"].sum()),
        # the risk exposure of 6.1: the area between the wave height and a limit,
        # wherever the sea is above it, in metre-hours
        "risk_above_limit": float(((solved["wave_height_metres"] - limit_metres)
                                   .clip(lower=0) * solved["hours_represented"]).sum()),
        "risk_above_rough": float(((solved["wave_height_metres"] - RATHER_NOT_WAVE_HEIGHT)
                                   .clip(lower=0) * solved["hours_represented"]).sum()),
    }

#%% code
# The standard A*'s route was planned without any sea at all; this is the first time
# anyone looks at what that sea was doing when the ship got there.
baseline_result = audit_the_route(baseline_waypoints)

print("STANDARD A*, checked against the sea that happened")
print(f"   distance        {baseline_result['nautical_miles']:>8,.0f} nm")
print(f"   passage         {baseline_result['passage_hours']:>8.1f} hours")
print(f"   worst sea met   {baseline_result['exact_worst_wave_metres']:>8.2f} m  (exact)")
print(f"   hours at or over {NEVER_ENTER_WAVE_HEIGHT} m"
      f"{baseline_result['exact_hours_over_limit']:>7.2f}  (exact; "
      f"{baseline_result['hours_over_limit']:.2f} from the 3-minute samples)")

#%% md
## 4.2 The proposed A*: exact safe intervals

The same voyage again, planned by `plan()` from 3.8. Its state carries a **safe
interval** as well as a cell, so it knows when each cell is safe, and the ship
may wait.

#%% code
# The proposed A*: plan() from 3.8, on the same voyage as 4.1
search_started = time.time()
proposed_output = plan(origin_cell, destination_cell, DEPARTURE_HOUR,
                       SHIP_SPEED_KNOTS, NEVER_ENTER_WAVE_HEIGHT)
search_seconds = time.time() - search_started

# the same audit as the standard A* in 4.1
proposed_waypoints = proposed_output["waypoints"]
proposed_result = audit_the_route(proposed_waypoints)

print(f"PROPOSED A*: {search_seconds:.1f} s, "
      f"{proposed_output['states_expanded']:,} states explored, "
      f"{proposed_output['moves_refused']:,} moves refused")
print(f"   distance          {proposed_result['nautical_miles']:,.0f} nm")
print(f"   passage           {proposed_result['passage_hours']:.1f} hours "
      f"(of which waiting {proposed_result['hours_waiting']:.1f})")
print(f"   worst sea met     {proposed_result['exact_worst_wave_metres']:.4f} m  (exact)")
print(f"   time at or over {NEVER_ENTER_WAVE_HEIGHT} m: "
      f"{proposed_result['exact_hours_over_limit'] * 3600:.0f} s  (exact)")

# "Never over 4 m" holds at every moment of the voyage, not at a sampling step:
# every crossing was checked exactly (3.8), every wait is inside a safe
# interval, and the audit's exact maximum confirms both.
assert proposed_result["exact_worst_wave_metres"] < NEVER_ENTER_WAVE_HEIGHT
print(f"   under the limit by "
      f"{NEVER_ENTER_WAVE_HEIGHT - proposed_result['exact_worst_wave_metres']:.4f} m "
      f"(the wave data itself is stored in steps of 0.01 m)")

#%% md
Note the `waiting` figure: **the ship never actually waits on this voyage.** It
always finds a way round instead.

So what does the work here is knowing *when* it will be at each cell, not the
ability to stop and let the storm pass. Both follow from putting time in the
state, and waiting still has to be **available** for the search to be valid
(section 3.5), but on this voyage it is never the best move. I should not claim more
for it than that. (In Part 5 it is the best move in Nate and Maria.)

**What "never over 4 m" means.** It holds at every moment of the voyage, not at
a sampling step. Every crossing is checked exactly (3.8), every wait is inside a
safe interval, and the audit's exact maximum confirms both. 6.2 shows what a
3-minute sampled check would have let through instead.

Two limits on that guarantee remain. It is exact for the *interpolated* sea: the
straight line drawn between two 3-hourly measurements, in the nearest grid cell.
The sea between the measurements is not measured. And the route rides the limit:
its worst sea is under 4 m by less than the 0.01 m the data is stored in, so it
has no margin against that.

#%% md
## 4.3 The delayed A*: the shortest route, later

The ship keeps the standard A\*'s route and chooses only **when to leave**: the
shortest whole-hour wait in port after which the voyage never meets 4 m at any
moment, by the exact maximum of the audit, so it is held to the same standard as
the proposed A\*. This is the effect plotted in 3.5, now on the navigable route. Time in port is not
audited, because a ship alongside is sheltered.

This is how waiting usually enters weather routing: some studies compare routes
for different departure times (Song et al., 2025), but the departure is fixed
before each search and the ship does not wait once it sails. Here that idea is a
separate planner, so waiting in port can be compared with re-routing, which can
also wait at sea.

#%% code
def shortest_safe_wait(path_cells):
    """Scenario 3: how long to wait in port before sailing `path_cells`.

    Tries every whole-hour wait from 0 up to the latest one that still arrives
    inside the wave data, and sails the path at constant speed after each.
    Returns the shortest wait after which the voyage never meets the limit at
    any moment (None if there is none), and the worst sea met after every wait
    tried. The verdict is the exact one of the audit (sea_met_exactly), the
    same standard the proposed A* is held to.
    """
    route_hours = sail_at_constant_speed(path_cells, 0.0, SHIP_SPEED_KNOTS)[-1][2]
    latest_delay = int(window_end_hour - route_hours)   # must arrive inside the wave data
    worst_sea_after_waiting = {}
    for delay in range(latest_delay + 1):
        waypoints = sail_at_constant_speed(path_cells, DEPARTURE_HOUR + delay,
                                           SHIP_SPEED_KNOTS)
        worst_sea_after_waiting[delay] = sea_met_exactly(waypoints)[0]
    safe_delays = [delay for delay, worst in worst_sea_after_waiting.items()
                   if worst < NEVER_ENTER_WAVE_HEIGHT]
    return (min(safe_delays) if safe_delays else None), worst_sea_after_waiting


departure_delay, worst_sea_after_waiting = shortest_safe_wait(baseline_cells)
latest_delay = max(worst_sea_after_waiting)
safe_delays = [delay for delay, worst in worst_sea_after_waiting.items()
               if worst < NEVER_ENTER_WAVE_HEIGHT]
delayed_waypoints = sail_at_constant_speed(baseline_cells, DEPARTURE_HOUR + departure_delay,
                                           SHIP_SPEED_KNOTS)

print(f"waits tried: 0 to {latest_delay} h, in 1 h steps")
print(f"shortest safe wait in port: {departure_delay} h")
print(f"every longer wait is also safe: "
      f"{safe_delays == list(range(departure_delay, latest_delay + 1))}")

# the delayed voyage, through the same audit as 4.1 and 4.2
delayed_result = audit_the_route(delayed_waypoints)
print()
print(f"the delayed ship arrives at hour {delayed_waypoints[-1][2]:.1f}, "
      f"{delayed_waypoints[-1][2] - proposed_waypoints[-1][2]:.1f} h after the "
      f"re-routed one (4.2)")
print(f"   worst sea met     {delayed_result['exact_worst_wave_metres']:.4f} m  (exact)")
print(f"   time at or over {NEVER_ENTER_WAVE_HEIGHT} m: "
      f"{delayed_result['exact_hours_over_limit'] * 3600:.0f} s  (exact)")

#%% md
---
# Part 5: Ten hurricanes, one scenario each

Part 4 is one storm, chosen as the worst case for this voyage, so its result
could be an accident of that storm. Part 5 runs the three planners through ten
hurricanes, one scenario each. Nothing changes but the sea: the same ship,
limits, grid, navigable water, planners and audit, with each hurricane's own
8-day window of the same WAVERYS reanalysis.

**Two voyages, one port of departure.** Every ship leaves Cap Haitien. Gulf
hurricanes are tested on the voyage to Houston of Parts 1–4; Atlantic hurricanes
never reach that route, so they are tested on a voyage to Norfolk, Virginia, on
the US East Coast. Each hurricane is used once, on the Houston voyage if it
qualifies there.

#%% md
### Any hurricane's sea, in place of Irma's

Parts 3 and 4 read Irma's sea. These helpers load the wave cube of any 8-day
window from the monthly WAVERYS files, across month ends, and swap it in for
Irma's for the length of a `with` block.

#%% code
# Every monthly WAVERYS file on disk, by "yyyymm"
WAVE_FILES = {path.stem[-6:]: path
              for path in (DATASET_FOLDER / "CMEMS").glob("waverys_*.nc")}


def months_and_times(first_time, number_of_slices):
    """The 3-hourly times of a window, and the months ("yyyymm") it touches."""
    times = first_time + np.arange(number_of_slices) * np.timedelta64(3, "h")
    return sorted({str(time)[:7].replace("-", "") for time in times}), times


def wave_cube_from(first_time, number_of_slices):
    """2.1's wave cube for any window the monthly files cover, across month ends."""
    months, times = months_and_times(first_time, number_of_slices)
    heights = (xarray.concat([xarray.open_dataset(WAVE_FILES[month])["VHM0"]
                              for month in months], dim="time")
               .sel(time=times, method="nearest"))
    assert (heights.time.values == times).all(), "a 3-hourly time is missing"
    return (heights.sel(latitude=grid_latitudes, longitude=grid_longitudes,
                        method="nearest").values)


@contextmanager
def the_sea_of(cube, with_safe_intervals=True):
    """Swap another hurricane's sea in for Irma's, and put Irma's back afterwards.

    Parts 3 and 4 read the sea from three globals: the wave cube, its number of
    slices, and the safe intervals built from it. Inside a `with` block they
    belong to `cube`; leaving the block restores Irma's, even after an error.
    """
    global wave_cube, NUMBER_OF_TIME_SLICES, safe_intervals_by_cell
    irma = wave_cube, NUMBER_OF_TIME_SLICES, safe_intervals_by_cell
    wave_cube, NUMBER_OF_TIME_SLICES = cube, len(cube)
    if with_safe_intervals:
        safe_intervals_by_cell = build_safe_intervals(NEVER_ENTER_WAVE_HEIGHT)
    try:
        yield
    finally:
        wave_cube, NUMBER_OF_TIME_SLICES, safe_intervals_by_cell = irma


# check: rebuilt this way, Irma's window is exactly the cube of 2.1
assert np.array_equal(wave_cube_from(WINDOW_START_TIME, NUMBER_OF_TIME_SLICES),
                      wave_cube, equal_nan=True)

#%% md
### The two voyages

Both leave Cap Haitien: one to Houston, as in Parts 1 to 4, and one to Norfolk.
Each has its own shortest route, found by the standard A\* of 4.1.

#%% code
# The two voyages: destination cell and the standard A*'s path to it
norfolk = port_table[(port_table["port_name"] == "Norfolk")
                     & (port_table["country"] == "United States")].iloc[0]
norfolk_cell = nearest_usable_cell(norfolk["latitude"], norfolk["longitude"],
                                   sea_the_ship_can_use)
VOYAGES = {DESTINATION_PORT_NAME: (destination_cell, baseline_cells),
           "Norfolk": (norfolk_cell, shortest_route(origin_cell, norfolk_cell))}

for voyage, (_, path_cells) in VOYAGES.items():
    route = sail_at_constant_speed(path_cells, DEPARTURE_HOUR, SHIP_SPEED_KNOTS)
    print(f"{ORIGIN_PORT_NAME} to {voyage:<8} shortest route "
          f"{route_length_nautical_miles(route):>6,.0f} nm, {route[-1][2]:5.1f} h")

#%% md
## 5.1 Choosing the hurricanes

**The hurricanes are chosen by three rules, not by hand:**

1. **It crosses the route.** A hurricane of the five seasons in 1.5 whose best
   track crosses the voyage's shortest route.
2. **It blocks the route.** Its worst departure is found by the rule that
   picked Irma's (2.1): try one every 3 hours, from 5 days before the storm
   enters the box (but never before the first of that month, so that only that
   month's wave file and later ones are needed) until it leaves, and keep the one with the largest risk
   exposure above 4 m (the area of wave height above the limit over the voyage,
   measured by the audit and defined in Part 6). If even that departure meets no
   4 m sea, the hurricane never blocks the voyage.
3. **The routes differ.** From that departure, the proposed A\*'s route must go
   at least 10 grid cells (75 nm) away from the shortest route somewhere.
   Closer than that, the two are nearly the same line and there is no
   re-routing to compare.

#%% code
# The three rules of 5.1, and Part 4's three planners in any 8-day window
ROUTES_APART_AT_LEAST_NM = 10 * GRID_CELL_DEGREES * 60     # 10 cells = 75 nm
DAYS_BEFORE_THE_STORM = 5


def tracks_cross(path_one, path_two):
    """Rule 1: do two lines of (longitude, latitude) points cross anywhere?"""
    def side(a, b, c):    # which side of the line a->b the point c is on
        return np.sign((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))
    for a, b in zip(path_one, path_one[1:]):
        for c, d in zip(path_two, path_two[1:]):
            if side(a, b, c) != side(a, b, d) and side(c, d, a) != side(c, d, b):
                return True
    return False


def worst_departure(fixes, path_cells):
    """Rule 2: the departure with the largest risk exposure above 4 m on the
    shortest route, trying one every 3 h from 5 days before the hurricane enters
    the box until it leaves. The first try is never before the first of the
    month the hurricane enters the box, so only that month's wave file and later
    ones are needed. None if those months are not on disk."""
    enters = np.datetime64(fixes["time_utc"].min(), "h")
    first = max(enters - np.timedelta64(DAYS_BEFORE_THE_STORM * 24, "h"),
                enters.astype("datetime64[M]").astype("datetime64[h]"))
    first -= first.astype(int) % 3 * np.timedelta64(1, "h")    # on a 3-hourly slice
    departures = int((np.datetime64(fixes["time_utc"].max(), "h") - first)
                     / np.timedelta64(3, "h")) + 1
    # one long cube covers every departure plus the 8 days after the last
    slices = departures + NUMBER_OF_TIME_SLICES - 1
    if not all(month in WAVE_FILES for month in months_and_times(first, slices)[0]):
        return None, 0.0
    with the_sea_of(wave_cube_from(first, slices), with_safe_intervals=False):
        exposures = [audit_the_route(sail_at_constant_speed(
                         path_cells, 3.0 * k, SHIP_SPEED_KNOTS))["risk_above_limit"]
                     for k in range(departures)]
    worst = int(np.argmax(exposures))              # the first, if there is a tie
    return first + np.timedelta64(3 * worst, "h"), exposures[worst]


def furthest_apart(route, reference, points_per_leg=8):
    """Rule 3: the furthest `route` gets from `reference`, in nautical miles
    (the largest distance from a point of one to the nearest point of the other)."""
    def points_along(waypoints):
        latitudes, longitudes = [], []
        for (lat_one, lon_one, _), (lat_two, lon_two, _) in zip(waypoints, waypoints[1:]):
            fraction = np.linspace(0, 1, points_per_leg, endpoint=False)
            latitudes.extend(lat_one + (lat_two - lat_one) * fraction)
            longitudes.extend(lon_one + (lon_two - lon_one) * fraction)
        return np.radians(latitudes), np.radians(longitudes)
    lat_a, lon_a = points_along(route)
    lat_b, lon_b = points_along(reference)
    # the haversine of 2.2, every point of one route against every point of the other
    a = (np.sin((lat_a[:, None] - lat_b[None, :]) / 2) ** 2
         + np.cos(lat_a[:, None]) * np.cos(lat_b[None, :])
         * np.sin((lon_a[:, None] - lon_b[None, :]) / 2) ** 2)
    return float((2 * 3440.065 * np.arcsin(np.sqrt(a))).min(axis=1).max())


def run_three_planners(departure, destination, path_cells):
    """Part 4's three planners, in the 8-day window that starts at `departure`."""
    with the_sea_of(wave_cube_from(departure, NUMBER_OF_TIME_SLICES)):
        searched = plan(origin_cell, destination, DEPARTURE_HOUR, SHIP_SPEED_KNOTS,
                        NEVER_ENTER_WAVE_HEIGHT)
        assert searched["found"], searched["reason"]
        wait, _ = shortest_safe_wait(path_cells)
        assert wait is not None, "no safe wait in port inside the window"
        routes = {
            "standard A*": sail_at_constant_speed(path_cells, DEPARTURE_HOUR,
                                                  SHIP_SPEED_KNOTS),
            "proposed A*": searched["waypoints"],
            "delayed A*": sail_at_constant_speed(path_cells, DEPARTURE_HOUR + wait,
                                                 SHIP_SPEED_KNOTS)}
        audits = {planner: audit_the_route(route) for planner, route in routes.items()}
    return {"routes": routes, "audits": audits, "wait_in_port": wait,
            "states_expanded": searched["states_expanded"]}

#%% code
selection_started = time.time()
hurricanes = {storm: fixes for storm, fixes in study_fixes.groupby("storm_identifier")
              if fixes["max_wind_knots"].max() >= 64}
scenarios, funnel = [], []
for voyage, (destination, path_cells) in VOYAGES.items():
    shortest_line = [(longitude, latitude) for latitude, longitude, _ in
                     sail_at_constant_speed(path_cells, DEPARTURE_HOUR, SHIP_SPEED_KNOTS)]
    for storm, fixes in sorted(hurricanes.items(), key=lambda item: item[1]["time_utc"].min()):
        track = list(zip(fixes["longitude"], fixes["latitude"]))
        if not tracks_cross(track, shortest_line):                       # rule 1
            continue
        row = {"voyage": voyage, "hurricane": fixes["storm_name"].iloc[0].title(),
               "year": fixes["time_utc"].min().year}
        if any(scenario["storm"] == storm for scenario in scenarios):
            funnel.append({**row, "outcome": f"already a {DESTINATION_PORT_NAME} scenario"})
            continue
        departure, exposure = worst_departure(fixes, path_cells)         # rule 2
        if departure is None:
            funnel.append({**row, "outcome": "no wave data on disk"})
            continue
        row.update({"worst departure": departure, "risk above 4 m (m·h)": round(exposure, 1)})
        if exposure == 0:
            outcome = "never blocks the route"
        else:
            run = run_three_planners(departure, destination, path_cells)
            apart = furthest_apart(run["routes"]["proposed A*"],
                                   run["routes"]["standard A*"])
            row["routes apart (nm)"] = round(apart)
            outcome = "kept" if apart >= ROUTES_APART_AT_LEAST_NM else "routes too similar"
            if outcome == "kept":                                           # rule 3
                scenarios.append({**row, "storm": storm, "departure": departure, **run})
        funnel.append({**row, "outcome": outcome})

funnel = pd.DataFrame(funnel)
for number, scenario in enumerate(scenarios, 1):
    scenario["number"] = number
    scenario["title"] = (f"Scenario {number}: Hurricane {scenario['hurricane']} "
                         f"({scenario['year']}), {ORIGIN_PORT_NAME} to {scenario['voyage']}")

# check: the rule finds Irma's own departure, and scenario 1 is Part 4's voyage
assert scenarios[0]["hurricane"] == "Irma" and scenarios[0]["departure"] == WINDOW_START_TIME
assert scenarios[0]["routes"]["proposed A*"] == proposed_waypoints

print(f"hurricanes in the box, five seasons: {len(hurricanes)}; "
      f"chosen in {time.time() - selection_started:.0f} s")
for voyage in VOYAGES:
    print(f"   {voyage:<8} crossing {(funnel['voyage'] == voyage).sum():>2}, kept "
          f"{sum(scenario['voyage'] == voyage for scenario in scenarios)}")
funnel

#%% md
## 5.2 The ten scenarios, animated

Each scenario is the three planners on one shared clock, as in Part 4: the
standard A\* (no wave-height planning), the proposed A\* (wave height and the
hurricane's track known, re-routed) and the delayed A\* (the shortest route
after the shortest safe wait in port).

- **Colours** are significant wave height.
- **The hurricane**: the dotted black line is its full best track (where it
  *will* go), the solid part is where it has been, and the ring is its centre.
- **The box** in each map's corner says what the ship is doing and the sea under
  it. It turns red at or above 4 m.

The GIFs are also saved in `notebooks/images/` for use in slides.

#%% code
ANIMATION_FOLDER = PROJECT_FOLDER / "notebooks" / "images"
HOURS_PER_FRAME = 3.0
# The YlOrRd of the maps in half-metre steps. A GIF holds at most 256 colours,
# and bands of flat colour compress several times better than a smooth ramp.
WAVE_BANDS = plt.get_cmap("YlOrRd", 16)
# Colours picked against the YlOrRd wave field: an orange line vanishes into it.
ROUTE_COLOURS = {"standard A*": "#0000ee", "proposed A*": "#00e000",
                 "delayed A*": "#00a6c8"}
STATUS_COLOURS = {"in port": "#e8f4fd", "over": "#f5b7b1",
                  "rough": "#fde2c0", "calm": "#d5f5e3"}
# What each voyage's maps show: (west, east), (south, north), figure size
MAP_WINDOWS = {DESTINATION_PORT_NAME: ((-98, -68), (15, 32), (14, 8.9)),
               "Norfolk": ((-84, -60), (16, 40), (12, 12.2))}


def sea_at_hour(hour):
    """The whole wave field at any hour: the interpolation of wave_height_at_cell,
    done for every cell at once."""
    position = min(max(hour / HOURS_BETWEEN_SLICES, 0.0), NUMBER_OF_TIME_SLICES - 1)
    below = min(int(math.floor(position)), NUMBER_OF_TIME_SLICES - 2)
    fraction = position - below
    return wave_cube[below] + (wave_cube[below + 1] - wave_cube[below]) * fraction


def ship_at_hour(waypoints, hour):
    """Where the ship is at this hour, and what it is doing."""
    first, last = waypoints[0], waypoints[-1]
    if hour >= last[2]:
        return last[0], last[1], "arrived"
    if hour < first[2]:
        return first[0], first[1], "in port"
    latitude, longitude = position_at_hour(waypoints, hour)
    for previous, following in zip(waypoints, waypoints[1:]):
        if previous[2] <= hour < following[2] and previous[:2] == following[:2]:
            return latitude, longitude, "waiting at sea"
    return latitude, longitude, "sailing"


def status_box(doing, height):
    """The text and colour of the box in the corner of each map."""
    if doing == "in port":
        return doing, STATUS_COLOURS["in port"]
    if not np.isfinite(height):
        return f"{doing}\nsea at ship   n/a", "white"
    if height >= NEVER_ENTER_WAVE_HEIGHT:
        return f"{doing}\nsea at ship {height:4.1f} m  OVER LIMIT", STATUS_COLOURS["over"]
    if height >= RATHER_NOT_WAVE_HEIGHT:
        return f"{doing}\nsea at ship {height:4.1f} m  rough", STATUS_COLOURS["rough"]
    return f"{doing}\nsea at ship {height:4.1f} m", STATUS_COLOURS["calm"]


def save_gif(frames, gif_path, colours_to_keep, seconds_per_frame=0.2,
             seconds_on_last_frame=2.5):
    """Write the frames as a looping GIF on one shared, undithered palette.

    Dithering scatters noise over the wave field, which flickers and makes the
    file several times larger. A route is only a few pixels wide, so the palette
    could merge its colour into a nearby one; each colour in `colours_to_keep`
    is given a large swatch while the palette is chosen, so that it cannot.
    """
    samples = [frames[0], frames[len(frames) // 2], frames[-1]]
    width, height, swatch = samples[0].width, samples[0].height, 60
    montage = PIL.Image.new("RGB", (width, height * 3 + swatch * len(colours_to_keep)))
    for position, sample in enumerate(samples):
        montage.paste(sample, (0, height * position))
    for position, colour in enumerate(colours_to_keep):
        top = height * 3 + swatch * position
        montage.paste(colour, (0, top, width, top + swatch))
    palette = montage.quantize(colors=96, method=PIL.Image.Quantize.MEDIANCUT,
                               dither=PIL.Image.Dither.NONE)
    indexed = [frame.quantize(palette=palette, dither=PIL.Image.Dither.NONE)
               for frame in frames]
    durations = [int(seconds_per_frame * 1000)] * (len(frames) - 1)
    durations.append(int(seconds_on_last_frame * 1000))
    indexed[0].save(gif_path, save_all=True, append_images=indexed[1:],
                    duration=durations, loop=0)


def animate(scenario):
    """Sail one scenario's three ships hour by hour over the moving sea, and save
    a GIF. Call it inside `the_sea_of` that scenario's wave cube."""
    track = all_storm_tracks[all_storm_tracks["storm_identifier"] == scenario["storm"]]
    start = pd.Timestamp(scenario["departure"])
    hour_of_each_fix = ((track["time_utc"] - start).dt.total_seconds() / 3600).to_numpy()
    (west, east), (south, north), figure_size = MAP_WINDOWS[scenario["voyage"]]
    last_hour = max(route[-1][2] for route in scenario["routes"].values())
    frame_hours = list(np.arange(0.0, last_hour, HOURS_PER_FRAME)) + [last_hour]
    titles = {"standard A*": "standard A*: no wave-height planning",
              "proposed A*": "proposed A*: storm known, re-routed",
              "delayed A*": f"delayed A*: {scenario['wait_in_port']} h in port, "
                            f"then the shortest route"}

    figure, panels = plt.subplot_mosaic([["1", "1", "2", "2"], [".", "3", "3", "."]],
                                        figsize=figure_size, dpi=68, layout="constrained")
    extent = [grid_longitudes[0], grid_longitudes[-1], grid_latitudes[-1], grid_latitudes[0]]
    outline = [patheffects.withStroke(linewidth=2.5, foreground="white")]
    maps = []
    for axis, planner in zip([panels["1"], panels["2"], panels["3"]], PLANNERS):
        sea = axis.imshow(sea_at_hour(0.0), cmap=WAVE_BANDS, vmin=0, vmax=8,
                          extent=extent, origin="upper", interpolation="nearest")
        axis.imshow(np.where(cell_is_land, 1.0, np.nan), cmap="Greys", vmin=0, vmax=1.6,
                    extent=extent, origin="upper", interpolation="nearest")
        add_place_names(axis, destination=scenario["voyage"])
        axis.plot(track["longitude"], track["latitude"], color="black",
                  linewidth=1.1, linestyle=":", zorder=4)
        maps.append({
            "waypoints": scenario["routes"][planner], "sea": sea,
            "storm_path": axis.plot([], [], color="black", linewidth=1.8, zorder=4)[0],
            "storm_eye": axis.plot([], [], "o", markersize=15, markerfacecolor="none",
                                   markeredgecolor="black", markeredgewidth=2.4,
                                   zorder=6)[0],
            "storm_label": axis.text(0, 0, "", fontsize=8.5, weight="bold", zorder=6,
                                     path_effects=outline, clip_on=True),
            "trail": axis.plot([], [], color=ROUTE_COLOURS[planner], linewidth=2.6,
                               zorder=7, label=planner)[0],
            "ship": axis.plot([], [], "o", color=ROUTE_COLOURS[planner], markersize=10,
                              markeredgecolor="white", markeredgewidth=1.6, zorder=8)[0],
            "status": axis.text(0.988, 0.985, "", transform=axis.transAxes, va="top",
                                ha="right", fontsize=9, family="monospace", zorder=9,
                                bbox={"boxstyle": "round,pad=0.35", "facecolor": "white",
                                      "edgecolor": "#606060"}),
        })
        axis.set_xlim(west, east)
        axis.set_ylim(south, north)
        axis.set_xticks([])
        axis.set_yticks([])
        axis.set_title(titles[planner], fontsize=10.5, weight="bold")
        axis.legend(loc="lower left", fontsize=8.5, framealpha=0.9)
    figure.colorbar(maps[0]["sea"], ax=list(panels.values()), shrink=0.8, extend="max",
                    label="significant wave height (m)")
    clock = figure.suptitle("", fontsize=12, weight="bold")

    def draw_frame(hour):
        moment = start.to_pydatetime() + timedelta(hours=float(hour))
        clock.set_text(f"{scenario['title']}\n"
                       f"{moment:%a %d %b %Y, %H:%M} UTC   (hour {hour:.0f})")
        field = sea_at_hour(hour)
        on_track = hour_of_each_fix[0] <= hour <= hour_of_each_fix[-1]
        if on_track:
            # the hurricane's centre now, in a straight line between best-track fixes
            storm_latitude = float(np.interp(hour, hour_of_each_fix, track["latitude"]))
            storm_longitude = float(np.interp(hour, hour_of_each_fix, track["longitude"]))
            wind = float(np.interp(hour, hour_of_each_fix, track["max_wind_knots"]))
            category = saffir_simpson_category(wind)
            fixes_passed = hour_of_each_fix <= hour
        for drawn in maps:
            drawn["sea"].set_data(field)
            if not on_track:
                drawn["storm_eye"].set_data([], [])
                drawn["storm_label"].set_text("")
            else:
                drawn["storm_path"].set_data(
                    list(track["longitude"][fixes_passed]) + [storm_longitude],
                    list(track["latitude"][fixes_passed]) + [storm_latitude])
                drawn["storm_eye"].set_data([storm_longitude], [storm_latitude])
                drawn["storm_label"].set_position((storm_longitude + 0.7,
                                                   storm_latitude + 0.5))
                drawn["storm_label"].set_text(
                    f"{scenario['hurricane']}, "
                    f"{'cat ' + str(category) if category else 'storm'}, {wind:.0f} kt")
            latitude, longitude, doing = ship_at_hour(drawn["waypoints"], hour)
            sailed = ([p for p in drawn["waypoints"] if p[2] <= hour]
                      + [(latitude, longitude, hour)])
            drawn["trail"].set_data([p[1] for p in sailed], [p[0] for p in sailed])
            drawn["ship"].set_data([longitude], [latitude])
            text, fill = status_box(doing, wave_height_at_position(latitude, longitude, hour))
            drawn["status"].set_text(text)
            drawn["status"].get_bbox_patch().set_facecolor(fill)

    frames = []
    for hour in frame_hours:
        draw_frame(hour)
        figure.canvas.draw()
        frames.append(PIL.Image.fromarray(np.asarray(figure.canvas.buffer_rgba())[..., :3]))
    plt.close(figure)

    ANIMATION_FOLDER.mkdir(exist_ok=True)
    gif_path = (ANIMATION_FOLDER
                / f"scenario_{scenario['number']:02d}_{scenario['hurricane'].lower()}.gif")
    save_gif(frames, gif_path,
             list(ROUTE_COLOURS.values()) + list(STATUS_COLOURS.values()))
    return gif_path

#%% code
animation_started = time.time()
for scenario in scenarios:
    with the_sea_of(wave_cube_from(scenario["departure"], NUMBER_OF_TIME_SLICES),
                    with_safe_intervals=False):
        gif_path = animate(scenario)
    departs = pd.Timestamp(scenario["departure"])
    display(Markdown(f"### {scenario['title']}\n"
                     f"Departs {departs:%d %B %Y, %H:%M} UTC. "
                     f"`{gif_path.relative_to(PROJECT_FOLDER)}`"))
    display(Image(filename=str(gif_path)))
print(f"{len(scenarios)} animations saved in {time.time() - animation_started:.0f} s")

#%% md
---
# Part 6: Evaluation

Every voyage of Part 5 is measured the same way: 6.1 defines the measures, and
6.2 to 6.4 report them.

#%% md
## 6.1 The measures

Hours over the limit say **how long** a ship was in dangerous water, not **how
dangerous** it was: an hour at 4.1 m and an hour at 9 m count the same. So each
voyage is also measured by its **risk exposure**, the area between the wave
height at the ship and a limit $L$, wherever the sea is above it:

$$
E_L=\int_{t_{\text{dep}}}^{t_{\text{arr}}}\max\bigl(0,\;H_{\text{ship}}(t)-L\bigr)\,dt
\qquad\text{in metre-hours (m·h)}
$$

with $H_{\text{ship}}(t)$ the wave height where the ship is at hour $t$. An hour
at 6 m adds 2 m·h to $E_4$; an hour at 4.1 m adds 0.1. $E_4$ is the exposure to
dangerous water and $E_{2.5}$ to rough water. The audit of 4.1 computes both from
its 3-minute samples by the trapezoid rule (each sample stands for its share of
the voyage, and the two ends of a leg for half a step each), so the integral
becomes a sum. Time in port is not counted.

| measure | what it is |
|---|---|
| distance | nautical miles sailed |
| arrival | hours from the **planned** departure (hour 0) to arrival, waiting included |
| delay | arrival minus the standard A\*'s arrival in the same scenario |
| fuel and CO₂ | the fuel model below; 3.114 t of CO₂ per tonne of fuel |
| fuel cost | tonnes of fuel burned × the fuel price |

#%% md
### The fuel model and the fuel price

**Fuel.** The ship is the average 10,000–34,999 dwt bulk carrier of the Fourth
IMO GHG Study (Faber et al., 2021): 5,941 kW of main engine and a design speed
of 13.8 knots (its Table 35). Propulsion power grows with the cube of speed,
the Admiralty formula of its Equation 8, with the draught, weather and fouling
terms left at 1:

$$
P(v)=P_{\text{ref}}\Big(\frac{v}{v_{\text{ref}}}\Big)^{3},
\qquad
\text{fuel per hour}=\sum_{\text{engines}} P\times \text{SFC}
$$

The auxiliary engines and the boiler run whatever the ship is doing, at the
powers of its Table 17, and each engine burns heavy fuel at the specific fuel
consumption (SFC) of its Table 19:

| engine | sailing | waiting at sea | waiting in port | SFC |
|---|---|---|---|---|
| main engine | 5,941 × (14/13.8)³ kW | off | off | 175 g/kWh |
| auxiliary engines | 190 kW | 180 kW | 110 kW | 195 g/kWh |
| boiler | off | 70 kW | 70 kW | 340 g/kWh |

Waiting at sea uses the study's *anchored* powers (main engine stopped), and
waiting in port its *at berth* powers. A ship holding its position in a swell
would burn more than that, so the cost of the proposed A\*'s waits at sea is a
lower estimate.

**Does 26.9 t a day make sense?** Until 2020 the Baltic Exchange's benchmark
Handysize was a 28,000 dwt bulk carrier, described as making 14 knots on 22 t of
fuel a day; its current benchmark, a larger 38,200 dwt ship, burns 24 t (ballast)
to 26 t (laden) at 14 knots, main and auxiliary engines included (Baltic Exchange,
via BMTI). The model burns more than both: 22% more than the old benchmark, which
is in this size class, and 3-12% more than the larger current one. The IMO study
explains why: it assumes a ship reaches its design speed at 100% of its engine's
rated power, and notes that this slightly over-estimates fuel against ships'
measured consumption (Faber et al., 2021, pp. 132 and 136-137). At 14 knots the
average ship of this class is just above that design speed (6,203 kW against
5,941 kW). So the fuel costs here are an upper estimate. That makes the longer,
re-routed voyages look dearer, not cheaper.

**Cost.** Only fuel is priced, at US\$535 a tonne, the 2025 average of Ship &
Bunker's G20 VLSFO index (Ship & Bunker, 2026). The price is illustrative and is
set once, at the top of the cell below. Time is not priced: it is measured as
the delay.

#%% code
# The ship as a fuel burner (Faber et al., 2021; table numbers are theirs)
MAIN_ENGINE_KW = 5941            # Table 35: average main engine power
DESIGN_SPEED_KNOTS = 13.8        # Table 35: average design speed
AUXILIARY_KW = {"sailing": 190, "waiting at sea": 180, "in port": 110}   # Table 17
BOILER_KW = {"sailing": 0, "waiting at sea": 70, "in port": 70}          # Table 17
MAIN_ENGINE_GRAMS_PER_KWH = 175  # Table 19: slow-speed diesel, heavy fuel, 2001+
AUXILIARY_GRAMS_PER_KWH = 195    # Table 19: auxiliary engines, heavy fuel, 2001+
BOILER_GRAMS_PER_KWH = 340       # Table 19: boilers, heavy fuel
CO2_TONNES_PER_FUEL_TONNE = 3.114   # Table 21: heavy fuel oil, low-sulphur included

FUEL_DOLLARS_PER_TONNE = 535     # VLSFO, Ship & Bunker G20 average for 2025


def fuel_tonnes_per_hour(doing, ship_speed_knots=SHIP_SPEED_KNOTS):
    """Fuel burned in one hour of sailing, waiting at sea, or waiting in port."""
    # the Admiralty formula: propulsion power grows with the cube of speed
    main_engine_kw = (MAIN_ENGINE_KW * (ship_speed_knots / DESIGN_SPEED_KNOTS) ** 3
                      if doing == "sailing" else 0.0)
    grams = (main_engine_kw * MAIN_ENGINE_GRAMS_PER_KWH
             + AUXILIARY_KW[doing] * AUXILIARY_GRAMS_PER_KWH
             + BOILER_KW[doing] * BOILER_GRAMS_PER_KWH)
    return grams / 1e6


print("fuel burned per day:")
for doing in AUXILIARY_KW:
    print(f"   {doing:<15} {fuel_tonnes_per_hour(doing) * 24:6.2f} t")

#%% md
### Every voyage, measured

`measure()` applies the measures above to one voyage. The table `evaluation`
holds them for every scenario and planner, and 6.2 to 6.4 read from it.

#%% code
def measure(waypoints, audited):
    """Every measure of 6.1, for one voyage, from the planned departure."""
    hours_in_port = waypoints[0][2] - DEPARTURE_HOUR      # only the delayed A* has any
    hours_waiting_at_sea = audited["hours_waiting"]       # only the proposed A* can
    arrival_hour = waypoints[-1][2] - DEPARTURE_HOUR
    hours_sailing = arrival_hour - hours_in_port - hours_waiting_at_sea
    fuel = (hours_sailing * fuel_tonnes_per_hour("sailing")
            + hours_waiting_at_sea * fuel_tonnes_per_hour("waiting at sea")
            + hours_in_port * fuel_tonnes_per_hour("in port"))
    return {
        "risk above 4 m (m·h)": audited["risk_above_limit"],
        "risk above 2.5 m (m·h)": audited["risk_above_rough"],
        "hours at or over 4 m": audited["hours_over_limit"],
        "hours in 2.5-4 m": audited["hours_in_rough_water"],
        "worst wave (m)": audited["exact_worst_wave_metres"],     # at any moment
        "distance (nm)": audited["nautical_miles"],
        "arrival (h)": arrival_hour,
        "waiting (h)": hours_in_port + hours_waiting_at_sea,
        "fuel (t)": fuel,
        "CO2 (t)": fuel * CO2_TONNES_PER_FUEL_TONNE,
        "fuel cost ($)": fuel * FUEL_DOLLARS_PER_TONNE,
    }


names = [f"{scenario['number']} {scenario['hurricane']}" for scenario in scenarios]
evaluation = pd.DataFrame([
    {"scenario": f"{scenario['number']} {scenario['hurricane']}", "planner": planner,
     **measure(scenario["routes"][planner], scenario["audits"][planner])}
    for scenario in scenarios for planner in PLANNERS]).set_index(["scenario", "planner"])
# delay and extra fuel cost against the standard A* of the same scenario
shortest = evaluation.xs("standard A*", level="planner").reindex(
    evaluation.index.get_level_values("scenario"))
evaluation["delay (h)"] = evaluation["arrival (h)"].to_numpy() - shortest["arrival (h)"].to_numpy()
evaluation["extra fuel cost ($)"] = (evaluation["fuel cost ($)"].to_numpy()
                                     - shortest["fuel cost ($)"].to_numpy())

#%% md
The two areas of the risk exposure, drawn for scenario 1 (Irma):

#%% code
# The two integrals of 6.1 are these shaded areas: scenario 1, Irma
figure, panels = plt.subplots(3, 1, figsize=(12, 8.4), sharex=True, sharey=True,
                              layout="constrained")
for panel, planner in zip(panels, PLANNERS):
    waypoints, audited = scenarios[0]["routes"][planner], scenarios[0]["audits"][planner]
    hour = audited["samples"]["hour"].to_numpy()
    height = audited["samples"]["wave_height_metres"].to_numpy()
    panel.fill_between(hour, RATHER_NOT_WAVE_HEIGHT, height,
                       where=height >= RATHER_NOT_WAVE_HEIGHT, color="#f0a64a",
                       alpha=0.45, linewidth=0, label="area above 2.5 m")
    panel.fill_between(hour, NEVER_ENTER_WAVE_HEIGHT, height,
                       where=height >= NEVER_ENTER_WAVE_HEIGHT, color="#c0392b",
                       alpha=0.55, linewidth=0, label="area above 4 m")
    panel.plot(hour, height, color=PLANNER_COLOURS[planner], linewidth=2,
               label=f"wave height at the {planner} ship")
    if waypoints[0][2] > DEPARTURE_HOUR:
        panel.axvspan(DEPARTURE_HOUR, waypoints[0][2], color="#d9d9d9", alpha=0.6,
                      linewidth=0)
        panel.text(waypoints[0][2] / 2, 10.5, "in port\n(sheltered, not counted)",
                   ha="center", va="top", fontsize=9, color="#52514e")
    panel.axhline(NEVER_ENTER_WAVE_HEIGHT, color="#c0392b", linestyle="--", linewidth=1)
    panel.axhline(RATHER_NOT_WAVE_HEIGHT, color="#e67e22", linestyle=":", linewidth=1)
    row = evaluation.loc[("1 Irma", planner)]
    panel.set_title(f"{planner}:  {row['risk above 4 m (m·h)']:.1f} m·h above 4 m,  "
                    f"{row['risk above 2.5 m (m·h)']:.1f} m·h above 2.5 m,  "
                    f"arrives hour {row['arrival (h)']:.1f}", loc="left", fontsize=10.5)
    panel.set_ylabel("wave height (m)")
    panel.set_yticks([0, 2.5, 4, 8, 12])
    panel.grid(alpha=0.25)
panels[0].set_ylim(0, 12)
panels[1].legend(loc="upper right", fontsize=8.5, ncol=3)
panels[-1].set_xlabel(f"hours since the planned departure from {ORIGIN_PORT_NAME}")
figure.suptitle("Risk exposure is the area above the line: scenario 1, Irma",
                fontsize=12, weight="bold")
plt.show()

#%% md
## 6.2 Safety, distance and time

One row per scenario and planner. Delay is against the standard A\* of the same
scenario. The worst wave is the exact maximum of the audit (4.1), the highest sea
the ship meets at any moment; the hours and the risk exposure are from its
3-minute samples.

#%% code
DECIMALS = {"risk above 4 m (m·h)": 1, "risk above 2.5 m (m·h)": 1,
            "hours at or over 4 m": 1, "hours in 2.5-4 m": 1, "worst wave (m)": 4, "distance (nm)": 0,
            "arrival (h)": 1, "delay (h)": 1, "waiting (h)": 1}
safety_and_time = (evaluation[list(DECIMALS)].round(DECIMALS)
                   .astype({"distance (nm)": int}))

by_scenario = evaluation.unstack("planner").reindex(names)     # in scenario order
n = len(scenarios)
print(f"over {n} scenarios:")
print(f"   the standard A* meets 4 m seas in "
      f"{(by_scenario[('risk above 4 m (m·h)', 'standard A*')] > 0).sum()} of {n}, "
      f"with {by_scenario[('risk above 4 m (m·h)', 'standard A*')].min():.1f} to "
      f"{by_scenario[('risk above 4 m (m·h)', 'standard A*')].max():.1f} m·h above 4 m")
for planner in ("proposed A*", "delayed A*"):
    print(f"   the {planner} stays below 4 m at every moment in "
          f"{(by_scenario[('worst wave (m)', planner)] < NEVER_ENTER_WAVE_HEIGHT).sum()} of {n} "
          f"(worst sea {by_scenario[('worst wave (m)', planner)].max():.4f} m)")
proposed, delayed = by_scenario.xs("proposed A*", level="planner", axis=1), \
                    by_scenario.xs("delayed A*", level="planner", axis=1)
print(f"   the proposed A* arrives before the delayed A* in "
      f"{(proposed['arrival (h)'] < delayed['arrival (h)']).sum()} of {n}, and meets "
      f"more water above 2.5 m in "
      f"{(proposed['risk above 2.5 m (m·h)'] > delayed['risk above 2.5 m (m·h)']).sum()} of {n}, "
      f"and spends longer between 2.5 and 4 m in "
      f"{(proposed['hours in 2.5-4 m'] > delayed['hours in 2.5-4 m']).sum()} of {n}")
safety_and_time

#%% code
positions = np.arange(len(names))
figure, axes = plt.subplots(2, 2, figsize=(15, 8.6), layout="constrained")
panels_to_draw = [
    (axes[0, 0], "risk above 4 m (m·h)", PLANNERS, "Danger: risk exposure above 4 m"),
    (axes[0, 1], "risk above 2.5 m (m·h)", PLANNERS, "Rough water: risk exposure above 2.5 m"),
    (axes[1, 0], "delay (h)", PLANNERS[1:], "Delay: arrival after the standard A*"),
    (axes[1, 1], "extra fuel cost ($)", PLANNERS[1:], "Fuel cost: extra over the standard A* (US$)"),
]
for axis, column, planners, title in panels_to_draw:
    width = 0.8 / len(planners)
    for offset, planner in enumerate(planners):
        values = evaluation.xs(planner, level="planner").loc[names, column]
        axis.bar(positions + (offset - (len(planners) - 1) / 2) * width, values,
                 width * 0.92, color=PLANNER_COLOURS[planner], label=planner)
    axis.set_xticks(positions, names, rotation=30, ha="right")
    axis.set_title(title, loc="left", fontsize=11, weight="bold")
    axis.grid(axis="y", alpha=0.25)
    axis.set_axisbelow(True)
    axis.spines[["top", "right"]].set_visible(False)
handles, labels = axes[0, 0].get_legend_handles_labels()
figure.legend(handles, labels, loc="outside upper center", ncol=3, frameon=False)
plt.show()

#%% md
### What the exact check buys

A crossing is often checked by sampling it, and an earlier version of this
planner did so every 3 minutes. Here the ten scenarios are planned again with
that sampled check, and the routes it produces are judged by the exact maximum
of the audit.

A 3-minute sample is about 0.7 nm of sailing. Between two samples the ship can
be in a cell for up to 3 minutes before the first sample there, or squeeze past
the corner of a cell that no sample touches. The table shows what gets through
those gaps, and what closing them costs.

The last column is an independent test of the exact check. The exact route is
sampled every 1.8 seconds, a hundred times finer than the audit's step, by the
audit's plain sampling loop, which shares no code with the exact check. It must
never find a sea above the exact maximum, and never one at 4 m.

#%% code
def crossing_is_clear_if_sampled(from_row, from_column, to_row, to_column,
                                 departure_hour, crossing_hours, limit_metres):
    """The crossing check as it is often done: one sample every 3 minutes."""
    number_of_samples = max(2, int(math.ceil(crossing_hours / LEG_CHECK_STEP_HOURS)))
    for sample_number in range(number_of_samples + 1):
        fraction = sample_number / number_of_samples
        height = wave_height_at_cell(
            int(round(from_row + (to_row - from_row) * fraction)),
            int(round(from_column + (to_column - from_column) * fraction)),
            departure_hour + crossing_hours * fraction)
        if np.isfinite(height) and height >= limit_metres:
            return False
    return True


@contextmanager
def the_crossing_check(check):
    """Plan with another crossing check, and put the exact one back afterwards."""
    global crossing_is_clear
    exact_check = crossing_is_clear
    crossing_is_clear = check
    try:
        yield
    finally:
        crossing_is_clear = exact_check


comparison_rows = []
for scenario in scenarios:
    destination = VOYAGES[scenario["voyage"]][0]
    exact_route = scenario["routes"]["proposed A*"]
    exact_worst = scenario["audits"]["proposed A*"]["exact_worst_wave_metres"]
    with the_sea_of(wave_cube_from(scenario["departure"], NUMBER_OF_TIME_SLICES)):
        with the_crossing_check(crossing_is_clear_if_sampled):
            sampled_route = plan(origin_cell, destination, DEPARTURE_HOUR,
                                 SHIP_SPEED_KNOTS, NEVER_ENTER_WAVE_HEIGHT)["waypoints"]
        sampled_worst, sampled_hours_over = sea_met_exactly(sampled_route)
        # 0.05 h / 100 = 0.0005 h = 1.8 seconds between samples
        every_1_8_seconds = audit_the_route(exact_route,
                                            step_hours=LEG_CHECK_STEP_HOURS / 100)
    assert every_1_8_seconds["worst_wave_metres"] <= exact_worst + 1e-9
    assert exact_worst < NEVER_ENTER_WAVE_HEIGHT
    comparison_rows.append({
        "scenario": f"{scenario['number']} {scenario['hurricane']}",
        "sampled check: worst sea (m)": round(sampled_worst, 3),
        "sampled check: seconds at or over 4 m": round(sampled_hours_over * 3600),
        "exact check: worst sea (m)": round(exact_worst, 4),
        "exact check: extra distance (nm)": round(
            route_length_nautical_miles(exact_route)
            - route_length_nautical_miles(sampled_route), 1),
        "exact check: later arrival (h)": round(exact_route[-1][2] - sampled_route[-1][2], 2),
        "exact route every 1.8 s: worst sea (m)": round(
            every_1_8_seconds["worst_wave_metres"], 4)})
exact_or_sampled = pd.DataFrame(comparison_rows).set_index("scenario")

sampled_worst_seas = exact_or_sampled["sampled check: worst sea (m)"]
went_over = sampled_worst_seas >= NEVER_ENTER_WAVE_HEIGHT
lasting = exact_or_sampled["sampled check: seconds at or over 4 m"] > 0
print(f"with the 3-minute sampled check, the route reaches 4 m in {went_over.sum()} of {n} "
      f"scenarios: at worst {sampled_worst_seas.max():.3f} m")
print(f"   for longer than an instant in {lasting.sum()} of them, at most "
      f"{exact_or_sampled['sampled check: seconds at or over 4 m'].max():.0f} s; "
      f"in the other {(went_over & ~lasting).sum()} only while passing a cell corner")
print(f"with the exact check, in {(exact_or_sampled['exact check: worst sea (m)'] >= NEVER_ENTER_WAVE_HEIGHT).sum()} "
      f"of {n}: at worst {exact_or_sampled['exact check: worst sea (m)'].max():.4f} m")
print(f"the exact check costs at most "
      f"{exact_or_sampled['exact check: extra distance (nm)'].max():.1f} nm and "
      f"{exact_or_sampled['exact check: later arrival (h)'].max():.2f} h")
exact_or_sampled

#%% md
## 6.3 Fuel and its cost

The fuel cost is the tonnes of fuel burned × US\$535 a tonne, from the planned
departure to arrival. The tonnes come from the fuel model of 6.1: sailing at
14 knots the ship burns 26.9 t a day; waiting, with the main engine off, only
1.4 t a day at sea or 1.1 t in port.

So a longer route burns more fuel, and waiting burns very little. In Irma, the
proposed A\* burns 7.5 t more fuel than the delayed A\* (about US\$4,000) and
arrives 21.2 h earlier. The tables below give every voyage.

#%% code
DOLLARS = ["fuel cost ($)", "extra fuel cost ($)"]
fuel_and_cost = (evaluation[["fuel (t)", "CO2 (t)"] + DOLLARS]
                 .round({"fuel (t)": 1, "CO2 (t)": 0, **{column: -2 for column in DOLLARS}})
                 .astype({"CO2 (t)": int, **{column: int for column in DOLLARS}}))

# The proposed A* buys its earlier arrival with extra fuel: how many hours
# earlier than the delayed A*, for how much more fuel?
fuel_for_time = pd.DataFrame({
    "arrives earlier (h)": delayed["arrival (h)"] - proposed["arrival (h)"],
    "extra fuel (t)": proposed["fuel (t)"] - delayed["fuel (t)"]})
fuel_for_time["extra fuel cost ($)"] = fuel_for_time["extra fuel (t)"] * FUEL_DOLLARS_PER_TONNE
extra_fuel = fuel_for_time["extra fuel (t)"]
print(f"against the delayed A*, the proposed A* arrives earlier in "
      f"{(fuel_for_time['arrives earlier (h)'] > 0).sum()} of {n} and burns more fuel in "
      f"{(extra_fuel > 0).sum()} of {n}: {extra_fuel.min():.1f} to {extra_fuel.max():.1f} t more "
      f"(median {extra_fuel.median():.1f} t, US${fuel_for_time['extra fuel cost ($)'].median():,.0f})")
display(fuel_for_time.round({"arrives earlier (h)": 1, "extra fuel (t)": 1})
        .astype({"extra fuel cost ($)": int}))
fuel_and_cost

#%% md
## 6.4 The delay: is it worth it?

Both safe planners arrive later than the standard A\*. Whether that delay is a
cost of the method or a cost of the storm is the real question.

**The standard A\*'s arrival time is not a real option.** It is worked out at
14 knots straight through the storm's seas. A real ship loses speed there: added
wave resistance slows it at the same engine power, and masters reduce speed
themselves to avoid slamming (Kytariolou & Themelis, 2022, Sect. 3.4). So its
real arrival would be later than the tables say, and its zero delay is a floor,
not a schedule.

**Of the two safe planners, the proposed A\* is always earlier, but burns more
fuel.** It arrives before the delayed A\* in all ten scenarios, by 2.6 to 25.4 h,
and burns more fuel in all ten, by 1.4 to 56.3 t: its route is longer, while a
ship waiting in port burns only about 1.1 t a day. So the choice between them is
time against fuel. Usually the trade is small: in Irma, 21.2 h earlier for 7.5 t
(about US\$4,000). Where a long detour saves few hours it is not: in Florence and
Nicole the re-routed ship burns 20 and 56 t more to arrive 14.7 and 2.6 h
earlier, and waiting in port is the better choice. The table in 6.3 gives the
hours and tonnes for each scenario.

**But it is not the calmer of the two.** The delayed A\* waits for the sea to go
down, so it meets less water above 2.5 m in nine of the ten scenarios. The proposed A\* keeps just
below 4 m and, in nine of the ten, also spends longer between 2.5 and 4 m (6.2). The choice is between a faster
voyage that rides the limit and burns more fuel, and a slower one with more
margin that burns less.
A lower limit, or the 2.5 m line as a cost, would move the proposed A\* towards
the delayed one; that is not tested here.

#%% code
# The three planners side by side over the ten scenarios: a range over the
# scenarios, with the median in brackets (delay and extra fuel cost are against the
# standard A* of the same scenario)
def value_range(values, decimals=0):
    low, high = values.min(), values.max()
    if np.isclose(low, high):
        return f"{low:,.{decimals}f}"
    return f"{low:,.{decimals}f} to {high:,.{decimals}f} (median {values.median():,.{decimals}f})"

shortest_rows = evaluation.xs("standard A*", level="planner")
three_planners = {}
for planner in PLANNERS:
    rows = evaluation.xs(planner, level="planner")
    three_planners[planner] = {
        "scenarios with seas of 4 m or more": f"{(rows['hours at or over 4 m'] > 0).sum()} of {len(rows)}",
        "risk above 4 m (m·h)": value_range(rows["risk above 4 m (m·h)"]),
        "risk above 2.5 m (m·h)": value_range(rows["risk above 2.5 m (m·h)"]),
        "extra distance (nm)": value_range(rows["distance (nm)"] - shortest_rows["distance (nm)"]),
        "later than the standard A* (h)": value_range(rows["delay (h)"], 1),
        "extra fuel cost ($)": value_range(rows["extra fuel cost ($)"]),
    }
pd.DataFrame(three_planners)

#%% code
# The three planners compared as a chart, for the slides: how many storms put
# the ship in 4 m seas, and the median over the ten scenarios of rough water,
# delay and extra fuel cost (delay and fuel cost against the standard A*)
comparison_panels = [
    ("Storms in seas of 4 m or more\n(out of 10)", lambda rows: (rows["hours at or over 4 m"] > 0).sum(), "{:.0f}"),
    ("Rough water above 2.5 m\n(median m·h)", lambda rows: rows["risk above 2.5 m (m·h)"].median(), "{:.0f}"),
    ("Hours later than the\nshortest route (median)", lambda rows: rows["delay (h)"].median(), "{:.1f} h"),
    ("Extra fuel cost\n(median US$)", lambda rows: round(rows["extra fuel cost ($)"].median(), -2), "${:,.0f}"),
]
figure, axes = plt.subplots(1, 4, figsize=(18, 5.2), layout="constrained")
for axis, (title, measure_of, label_format) in zip(axes, comparison_panels):
    heights = [measure_of(evaluation.xs(planner, level="planner")) for planner in PLANNERS]
    tallest = max(heights)
    for position, (planner, height) in enumerate(zip(PLANNERS, heights)):
        axis.bar(position, height, width=0.62, color=PLANNER_COLOURS[planner])
        axis.text(position, height + tallest * 0.03, "0" if height == 0 else label_format.format(height), ha="center", va="bottom",
                  fontsize=17, fontweight="bold", color=PLANNER_COLOURS[planner])
    axis.set_xticks(range(len(PLANNERS)), ["standard\nA*", "proposed\nA*", "delayed\nA*"], fontsize=14)
    axis.set_ylim(0, tallest * 1.25)
    axis.set_yticks([])
    axis.set_title(title, fontsize=15)
    for side in ("top", "right", "left"):
        axis.spines[side].set_visible(False)
figure.savefig(Path("images") / "three_planners.png", dpi=110)
plt.show()

#%% md
---
# Part 7: The report's figures

The report's figures, drawn from the results of Parts 1 to 6 and saved in
`Paper on Work/Images/`, where the report's LaTeX reads them, so rerunning the
notebook redraws them. Each is 4.8 inches wide, the report's text width, and is saved as
a vector PDF, which stays sharp at any size (a map's wave field is an image inside
the PDF, at 300 dpi).

They come in the report's order, under the report's figure numbers (1 to 8); Figure 6 has
two parts, (a) and (b). Figure 3, the pipeline diagram, is drawn here as well, and
saved a second time as the PNG shown at the start of Part 1.

#%% code
# The report's figures: 4.8 inches wide, the report's text width, at 300 dpi.
# They are drawn from the results above and saved where the report's LaTeX
# looks for them, so rerunning the notebook redraws them.
REPORT_FIGURE_FOLDER = PROJECT_FOLDER / "Paper on Work" / "Images"
REPORT_FIGURE_FOLDER.mkdir(parents=True, exist_ok=True)
REPORT_STYLE = {"font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7.5,
                "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
                "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                "lines.linewidth": 1.0,
                "pdf.fonttype": 42}     # TrueType fonts in the PDFs, not Type 3
REPORT_ROUTE_COLOURS = {"standard A*": "#0000ee", "proposed A*": "#00a000",
                        "delayed A*": "#00a6c8"}   # the cyan of the animations (5.2)
# The delayed A* sails the standard route, later, so its line is dashed and drawn
# on top of the standard A*'s: the blue shows between its dashes.
REPORT_ROUTE_STYLES = {"standard A*": "-", "proposed A*": "-", "delayed A*": (0, (2.2, 1.8))}
REPORT_TEXT_COLOURS = {"standard A*": "#0000ee", "proposed A*": "#007a00",
                       "delayed A*": "#00728a"}   # darker, to read on white


def save_report_figure(figure, name):
    """Save a report figure as a vector PDF, then show it here as well."""
    path = REPORT_FIGURE_FOLDER / f"{name}.pdf"
    figure.savefig(path, dpi=300)      # dpi only sets how fine an image inside is
    plt.show()
    print(f"saved {path.relative_to(PROJECT_FOLDER)}")


def name_places(axis, ports, destination=DESTINATION_PORT_NAME, font=6.5, seas=True):
    """add_place_names of 1.5, for a smaller map: only the ports listed."""
    outline = [patheffects.withStroke(linewidth=2.0, foreground="white")]
    for name in ports:
        latitude, longitude = labelled_ports[name]
        if name == ORIGIN_PORT_NAME:
            text, weight, size = f"{name}\n(departure)", "bold", font + 1
            placement = {"xytext": (0, -5), "ha": "center", "va": "top"}
        elif name == destination:
            text, weight, size = f"{name}\n(destination)", "bold", font + 1
            placement = {"xytext": (4, 3), "ha": "left", "va": "bottom"}
        else:
            text, weight, size = name, "normal", font
            placement = {"xytext": (4, 2), "ha": "left", "va": "bottom"}
        axis.plot(longitude, latitude, "o", color="black", markersize=2.5, zorder=7)
        axis.annotate(text, (longitude, latitude), textcoords="offset points",
                      fontsize=size, weight=weight, path_effects=outline, zorder=8,
                      annotation_clip=True, **placement)
    if seas:
        for name, latitude, longitude in SEA_NAMES:
            axis.text(longitude, latitude, name, fontsize=font + 0.5, style="italic",
                      color="#1f4e79", ha="center", path_effects=outline, zorder=5,
                      clip_on=True)
        for name, latitude, longitude in LAND_NAMES:
            if name not in ("CUBA", "YUCATAN"):
                continue
            axis.text(longitude, latitude, name, fontsize=font - 0.5, color="#404040",
                      ha="center", zorder=5, clip_on=True)


def fuel_cost_of(scenario, planner, column="fuel cost ($)"):
    """A voyage's fuel cost from the evaluation of 6.1, to the nearest US$100 as
    in the tables of 6.3."""
    return round(evaluation.loc[(f"{scenario['number']} {scenario['hurricane']}",
                                 planner), column], -2)


def worst_hour_of(audited):
    """The hour at which a route meets its worst sea, from its audit samples."""
    samples = audited["samples"].dropna(subset=["wave_height_metres"])
    return float(samples.loc[samples["wave_height_metres"].idxmax(), "hour"])

#%% md
### Figure 1: Worst significant wave height in September 2017, with that month's storm tracks

#%% code
# Figure 1: the worst sea of September 2017, with that month's storm tracks (1.5)
with plt.rc_context(REPORT_STYLE):
    figure, map_axis = plt.subplots(figsize=(4.8, 3.0), layout="constrained")
    footprint = map_axis.imshow(monthly_worst, cmap="YlOrRd", vmin=0, vmax=8,
                                extent=waverys_extent, origin="lower")
    draw_waverys_land(map_axis)
    outline = [patheffects.withStroke(linewidth=2.0, foreground="white")]
    for identifier, fixes in study_fixes[in_september].groupby("storm_identifier"):
        is_irma = identifier == STORM_IDENTIFIER
        map_axis.plot(fixes["longitude"], fixes["latitude"],
                      color="black" if is_irma else "#555555",
                      linewidth=1.3 if is_irma else 0.8,
                      linestyle="-" if is_irma else "--", zorder=4)
        last = fixes.iloc[-1]
        map_axis.annotate(fixes["storm_name"].iloc[0].title(),
                          (last["longitude"], last["latitude"]), xytext=(4, 3),
                          textcoords="offset points", fontsize=7, weight="bold",
                          path_effects=outline, zorder=6)
    map_axis.plot(irma_dated["longitude"], irma_dated["latitude"], "o", color="black",
                  markersize=3, zorder=5)
    for _, fix in irma_dated.iterrows():
        map_axis.annotate(f"{fix['time_utc']:%d %b}", (fix["longitude"], fix["latitude"]),
                          xytext=(-4, 3), textcoords="offset points", fontsize=6,
                          ha="right", path_effects=outline, zorder=6)
    name_places(map_axis, [ORIGIN_PORT_NAME, DESTINATION_PORT_NAME, "Miami", "Nassau"])
    figure.colorbar(footprint, ax=map_axis, label="worst significant wave height (m)",
                    shrink=0.9, pad=0.01, extend="max")
    save_report_figure(figure, "fig_irma_sea")

#%% md
### Figure 2: Wave height at the ship along one straight track, for four departure times

#%% code
# Figure 2: the same straight track at four departure times (3.5, on Irma's sea)
with plt.rc_context(REPORT_STYLE):
    figure, axis = plt.subplots(figsize=(4.8, 2.05), layout="constrained")
    for departure, colour in zip((0, 12, 24, 36),
                                 ("#c0392b", "#e67e22", "#8e44ad", "#1e8449")):
        fractions = np.linspace(0, 1, 201)
        hours_along = departure + fractions * straight_line_nautical_miles / SHIP_SPEED_KNOTS
        heights_along = [wave_height_at_position(
                             origin_latitude + (destination_latitude - origin_latitude) * f,
                             origin_longitude + (destination_longitude - origin_longitude) * f,
                             hour)
                         for f, hour in zip(fractions, hours_along)]
        worst = np.nanmax(heights_along)
        axis.plot(hours_along, heights_along, color=colour, linewidth=1.1,
                  label=f"depart at hour {departure}: worst {worst:.1f} m"
                        + (", blocked" if worst >= NEVER_ENTER_WAVE_HEIGHT else ""))
    axis.axhline(NEVER_ENTER_WAVE_HEIGHT, color="#c0392b", linestyle="--", linewidth=0.9)
    axis.text(axis.get_xlim()[1] - 1, NEVER_ENTER_WAVE_HEIGHT + 0.25, "4 m limit",
              color="#c0392b", ha="right", va="bottom")
    axis.set_xlabel(f"hours after {pd.Timestamp(WINDOW_START_TIME):%H:%M} UTC on "
                    f"{pd.Timestamp(WINDOW_START_TIME):%-d %B %Y}")
    axis.set_ylabel("wave height at the ship (m)")
    axis.legend(loc="upper right", frameon=False)
    axis.grid(alpha=0.3, linewidth=0.5)
    save_report_figure(figure, "fig_departures")

#%% md
### Figure 3: Pipeline: four data sources, one shared environment, three scenarios and one audit

#%% code
# Figure 3: the pipeline. Four data sources feed one shared environment, three
# planners plan in it, and one audit judges all three. Drawn here, not by hand,
# so it is a vector figure like the others and its numbers come from Part 2.
PIPELINE_COLOURS = {            # (fill, edge, text) of each kind of box
    "data": ("#ece8fb", "#8a7fc7", "#241f4a"),
    "environment": ("#fdf0dc", "#d9aa62", "#3d2c08"),
    "standard": ("#fdecea", "#cc8d88", "#4a1c1c"),
    "proposed": ("#e2f2e6", "#74b587", "#12351f"),
    "delayed": ("#e6f1f8", "#82a9cc", "#17324f"),
}


def pipeline_box(axis, left, bottom, width, height, kind, title, lines, heavy=False):
    """One rounded box: a bold title, then lines of text (italic if in *stars*)."""
    fill, edge, text_colour = PIPELINE_COLOURS[kind]
    axis.add_patch(FancyBboxPatch((left, bottom), width, height,
                                  boxstyle="round,pad=0,rounding_size=0.8",
                                  facecolor=fill, edgecolor=edge,
                                  linewidth=1.6 if heavy else 0.9, zorder=2))
    line_gap, title_gap = 3.3, 3.9         # between lines, and under the title
    top = bottom + height / 2 + (title_gap + line_gap * (len(lines) - 1)) / 2
    axis.text(left + width / 2, top, title, ha="center", va="center", fontsize=6.6,
              weight="bold", color=text_colour, zorder=3)
    for number, line in enumerate(lines, start=1):
        italic = line.startswith("*") and line.endswith("*")
        axis.text(left + width / 2, top - title_gap - line_gap * (number - 1), line.strip("*"), ha="center",
                  va="center", fontsize=5.6, style="italic" if italic else "normal",
                  color=text_colour, zorder=3)


def pipeline_arrow(axis, start, end):
    axis.annotate("", xy=end, xytext=start, zorder=1,
                  arrowprops={"arrowstyle": "-|>", "color": "#555555", "linewidth": 0.8,
                              "mutation_scale": 6, "shrinkA": 0, "shrinkB": 0})


def draw_pipeline(cells_removed, grid_rows, grid_columns, days):
    figure, axis = plt.subplots(figsize=(4.8, 2.0))
    figure.subplots_adjust(left=0.005, right=0.995, bottom=0.01, top=0.99)
    axis.set_xlim(0, 160)
    axis.set_ylim(0, 66)
    axis.axis("off")

    # the four data sources, top to bottom
    data = [("HURDAT2", ["*best track, NOAA*", "where the storm was"]),
            ("WAVERYS", ["*waves, CMEMS*", "wave height every 3 h"]),
            ("AIS", ["*ship positions, NOAA*", "also checks ship speed"]),
            ("World Port Index", ["*ports, NGA*", "origin and destination"])]
    for position, (title, lines) in enumerate(data):
        pipeline_box(axis, 0.6, 49.8 - 16.2 * position, 33.5, 14.2, "data", title, lines)

    # the shared environment: a dashed frame round three boxes
    axis.add_patch(FancyBboxPatch((39.5, 0.8), 42.5, 64.4,
                                  boxstyle="round,pad=0,rounding_size=0.8", facecolor="none",
                                  edgecolor="#aaaaaa", linewidth=0.8, linestyle=(0, (3, 2)),
                                  zorder=1))
    axis.text(60.75, 62.6, "shared environment", ha="center", va="center", fontsize=5.8,
              style="italic", color="#666666")
    pipeline_box(axis, 41.3, 43.8, 38.9, 16.0, "environment", "wave cube",
                 ["*time x rows x columns*", f"{grid_rows} x {grid_columns} cells, {days} days"])
    pipeline_box(axis, 41.3, 19.0, 38.9, 22.0, "environment", "usable sea (from AIS)",
                 ["coastal water that no cargo", "ship used is removed:",
                  f"{cells_removed:,} cells, e.g. the", "shallow Bahama Banks"])
    pipeline_box(axis, 41.3, 3.0, 38.9, 13.0, "environment", "start and end",
                 ["*ports snapped to usable sea*"])

    # the three planners, and the audit
    pipeline_box(axis, 86.0, 45.4, 36.0, 17.6, "standard", "1 · standard A*",
                 ["shortest route, no weather", "*(cell)*"])
    pipeline_box(axis, 86.0, 24.2, 36.0, 17.6, "proposed", "2 · proposed A*",
                 ["re-routes, can wait at sea", "*(cell, safe interval)*"], heavy=True)
    pipeline_box(axis, 86.0, 3.0, 36.0, 17.6, "delayed", "3 · delayed A*",
                 ["route of 1, but waits", "in port first"])
    pipeline_box(axis, 127.4, 15.5, 32.0, 35.0, "standard", "audit",
                 ["*the worst sea, exactly,*", "*and a sample every*", "*3 min, against the*",
                  "*sea that occurred*"])

    # data -> environment, environment -> planners, planners -> audit
    for start, end in [((34.1, 56.9), (41.3, 55.3)), ((34.1, 40.7), (41.3, 48.5)),
                       ((34.1, 24.5), (41.3, 30.0)), ((34.1, 8.3), (41.3, 9.5)),
                       ((82.0, 54.2), (86.0, 54.2)), ((82.0, 33.0), (86.0, 33.0)),
                       ((82.0, 11.8), (86.0, 11.8)),
                       ((122.0, 54.2), (127.4, 44.0)), ((122.0, 33.0), (127.4, 33.0)),
                       ((122.0, 11.8), (127.4, 22.0))]:
        pipeline_arrow(axis, start, end)
    return figure


with plt.rc_context(REPORT_STYLE):
    figure = draw_pipeline(cells_removed=int((cell_is_water & ~cell_used_by_cargo).sum()),
                           grid_rows=GRID_ROWS, grid_columns=GRID_COLUMNS,
                           days=int((NUMBER_OF_TIME_SLICES - 1) * HOURS_BETWEEN_SLICES / 24))
    # the same drawing as a PNG, for the top of Part 1
    figure.savefig(Path("images") / "fig_pipeline.png", dpi=300)
    save_report_figure(figure, "fig_pipeline")

#%% md
### Figure 4: Wave height in one cell (24.0° N, 84.0° W) during Irma, and its exact safe intervals

#%% code
# Figure 4: the wave height in one cell over Irma's window, and the cell's exact
# safe intervals (the cell of 3.1, its intervals from 3.3)
cell_intervals = find_safe_intervals(*demonstration_cell, NEVER_ENTER_WAVE_HEIGHT)
assert cell_intervals == demonstration_intervals          # Irma's sea, as in 3.3
cell_hours = np.linspace(0, (NUMBER_OF_TIME_SLICES - 1) * HOURS_BETWEEN_SLICES, 1921)
cell_heights = [wave_height_at_cell(*demonstration_cell, hour) for hour in cell_hours]
slice_hours = np.arange(NUMBER_OF_TIME_SLICES) * HOURS_BETWEEN_SLICES
slice_heights = wave_cube[:, demonstration_cell[0], demonstration_cell[1]].astype(float)
first_close = cell_intervals[0][1] + EDGE_MARGIN_HOURS       # the sea reaches 4 m here
next_sample = math.ceil(first_close / HOURS_BETWEEN_SLICES) * HOURS_BETWEEN_SLICES
cell_latitude, cell_longitude = grid_cell_to_latlon(*demonstration_cell)
with plt.rc_context(REPORT_STYLE):
    figure, axis = plt.subplots(figsize=(4.8, 2.1), layout="constrained")
    for opens, closes in cell_intervals:
        axis.axvspan(opens, closes, color="#1baf7a", alpha=0.18, linewidth=0)
    axis.plot(cell_hours, cell_heights, color="black", linewidth=0.9)
    axis.plot(slice_hours, slice_heights, "o", color="#2a78d6", markersize=2.0)
    axis.axhline(NEVER_ENTER_WAVE_HEIGHT, color="#c0392b", linestyle="--", linewidth=0.9)
    axis.axvline(first_close, color="#c0392b", linewidth=0.6)
    axis.annotate(f"closes at hour {first_close:.2f}\n(next sample: hour {next_sample:.0f})",
                  (first_close, NEVER_ENTER_WAVE_HEIGHT), xytext=(10, -42),
                  textcoords="offset points", fontsize=6,
                  arrowprops={"arrowstyle": "->", "linewidth": 0.6})
    axis.set_xlim(0, slice_hours[-1])
    axis.set_ylim(0, max(slice_heights) * 1.15)
    axis.set_xlabel(f"hours after {pd.Timestamp(WINDOW_START_TIME):%H:%M} UTC on "
                    f"{pd.Timestamp(WINDOW_START_TIME):%-d %B %Y}")
    axis.set_ylabel("wave height (m)")
    axis.grid(alpha=0.3, linewidth=0.5)
    axis.legend(handles=[
        Line2D([], [], color="black", linewidth=0.9, label="wave height (linear between samples)"),
        Line2D([], [], marker="o", linestyle="none", color="#2a78d6", markersize=2.5,
               label="3-hourly sample"),
        Line2D([], [], color="#c0392b", linestyle="--", linewidth=0.9, label="4 m limit"),
        Patch(facecolor="#1baf7a", alpha=0.18, label="safe interval")],
        loc="upper right", frameon=True, framealpha=0.9, fontsize=6)
    save_report_figure(figure, "fig_cell_intervals")
print(f"cell {demonstration_cell} = {cell_latitude:.1f} N, {-cell_longitude:.1f} W")
for opens, closes in cell_intervals:
    print(f"   safe from hour {opens:.2f} to {closes:.2f}")
print(f"the sea first reaches {NEVER_ENTER_WAVE_HEIGHT} m at hour {first_close:.2f}; "
      f"the next 3-hourly sample is at hour {next_sample:.0f}")

#%% md
### Figure 5: Risk exposure on Irma

#%% code
# Figure 5: risk exposure on Irma, the areas of 6.1 (as in the chart of 6.1)
with plt.rc_context(REPORT_STYLE):
    figure, panels = plt.subplots(3, 1, figsize=(4.8, 3.7), sharex=True, sharey=True,
                                  layout="constrained")
    for panel, planner in zip(panels, PLANNERS):
        waypoints, audited = scenarios[0]["routes"][planner], scenarios[0]["audits"][planner]
        hour = audited["samples"]["hour"].to_numpy()
        height = audited["samples"]["wave_height_metres"].to_numpy()
        panel.fill_between(hour, RATHER_NOT_WAVE_HEIGHT, height,
                           where=height >= RATHER_NOT_WAVE_HEIGHT, color="#f5cf9f",
                           linewidth=0, label="area above 2.5 m")
        panel.fill_between(hour, NEVER_ENTER_WAVE_HEIGHT, height,
                           where=height >= NEVER_ENTER_WAVE_HEIGHT, color="#d9826a",
                           linewidth=0, label="area above 4 m")
        panel.plot(hour, height, color="#222222", linewidth=0.8,
                   label="wave height at the ship")
        if waypoints[0][2] > DEPARTURE_HOUR:
            panel.axvspan(DEPARTURE_HOUR, waypoints[0][2], color="#e3e3e3", linewidth=0)
            panel.text(waypoints[0][2] / 2, 10.5, "in port", ha="center", va="top",
                       color="#555555")
        panel.axhline(NEVER_ENTER_WAVE_HEIGHT, color="#c0392b", linestyle="--", linewidth=0.8)
        panel.axhline(RATHER_NOT_WAVE_HEIGHT, color="#e67e22", linestyle=":", linewidth=0.8)
        row = evaluation.loc[("1 Irma", planner)]
        panel.set_title(f"{planner}:  $E_4$ = {row['risk above 4 m (m·h)']:.1f} m·h,  "
                        f"$E_{{2.5}}$ = {row['risk above 2.5 m (m·h)']:.1f} m·h,  "
                        f"arrives at hour {row['arrival (h)']:.1f}", loc="left")
        panel.set_ylabel("wave height (m)")
        panel.set_yticks([0, 2.5, 4, 8, 12])
        panel.grid(alpha=0.3, linewidth=0.5)
    panels[0].set_ylim(0, 12)
    panels[1].legend(loc="upper right", ncol=3, frameon=False)
    panels[-1].set_xlabel(f"hours since the planned departure from {ORIGIN_PORT_NAME}")
    save_report_figure(figure, "fig_exposure")

#%% md
### Figure 6(a): Risk exposure, delay and extra fuel cost in each scenario

#%% code
# Figure 6(a): risk exposure, delay and extra fuel cost in the ten scenarios (6.2, 6.3)
with plt.rc_context({**REPORT_STYLE, "xtick.major.size": 6, "ytick.major.size": 3}):
    figure, axes = plt.subplots(2, 2, figsize=(4.8, 3.6), layout="constrained")
    short_names = [name.split(" ", 1)[1] for name in names]
    houston_scenarios = sum(scenario["voyage"] == DESTINATION_PORT_NAME for scenario in scenarios)
    bar_panels = [
        (axes[0, 0], "risk above 4 m (m·h)", PLANNERS, "$E_4$, area above 4 m (m·h)", 1),
        (axes[0, 1], "risk above 2.5 m (m·h)", PLANNERS, "$E_{2.5}$, area above 2.5 m (m·h)", 1),
        (axes[1, 0], "delay (h)", PLANNERS[1:], "arrival after the standard A* (h)", 1),
        (axes[1, 1], "extra fuel cost ($)", PLANNERS[1:], "extra fuel cost (US$ thousand)", 1e3),
    ]
    for axis, column, planners, label, scale in bar_panels:
        width = 0.8 / len(planners)
        for offset, planner in enumerate(planners):
            values = evaluation.xs(planner, level="planner").loc[names, column] / scale
            axis.bar(positions + (offset - (len(planners) - 1) / 2) * width, values,
                     width * 0.92, color=PLANNER_COLOURS[planner], label=planner)
        axis.set_xticks(positions, short_names, rotation=35, ha="right",
                        rotation_mode="anchor")
        axis.set_ylabel(label)
        axis.grid(axis="y", alpha=0.3, linewidth=0.5)
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
        top = axis.get_ylim()[1] * 1.12
        axis.set_ylim(0, top)
        axis.axvline(houston_scenarios - 0.5, color="#7a8399", linestyle=":", linewidth=0.9)
        axis.text((houston_scenarios - 1) / 2, top * 0.97, f"to {DESTINATION_PORT_NAME}",
                  ha="center", va="top", color="#555555")
        axis.text((houston_scenarios + len(names) - 1) / 2, top * 0.97, "to Norfolk",
                  ha="center", va="top", color="#555555")
    axes[0, 0].text((houston_scenarios - 1) / 2 + 0.3, axes[0, 0].get_ylim()[1] * 0.6,
                    "proposed and\ndelayed A*:\n0 in all ten", ha="center", va="center",
                    color="#555555")
    handles, labels = axes[0, 1].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside upper center", ncol=3, frameon=False,
                  handlelength=2.2, columnspacing=2.2)
    save_report_figure(figure, "fig_hurricane_bars")

#%% md
### Figure 6(b): Storms with seas of 4 m or more, and medians over the ten scenarios

#%% code
# Figure 6(b): the three planners over the ten scenarios, as in the chart of 6.4: how
# many storms put the ship in 4 m seas, and the median rough water, delay and
# extra fuel cost (delay and fuel cost against the standard A*)
with plt.rc_context(REPORT_STYLE):
    figure, axes = plt.subplots(1, 4, figsize=(4.8, 1.8), layout="constrained")
    report_titles = ["Storms in seas of\n4 m or more (of 10)", "Rough water above\n2.5 m (median m·h)",
                     "Hours after the\nstandard A* (median)", "Extra fuel cost\n(median US$)"]
    for axis, title, (_, measure_of, label_format) in zip(axes, report_titles, comparison_panels):
        heights = [measure_of(evaluation.xs(planner, level="planner")) for planner in PLANNERS]
        tallest = max(heights)
        for position, (planner, height) in enumerate(zip(PLANNERS, heights)):
            axis.bar(position, height, width=0.62, color=PLANNER_COLOURS[planner])
            axis.text(position, height + tallest * 0.03,
                      "0" if height == 0 else label_format.format(height),
                      ha="center", va="bottom", fontsize=6, fontweight="bold",
                      color=PLANNER_COLOURS[planner])
        axis.set_xticks(range(len(PLANNERS)), ["standard\nA*", "proposed\nA*", "delayed\nA*"],
                        fontsize=5.5)
        axis.tick_params(axis="x", length=0)
        axis.set_ylim(0, tallest * 1.3)
        axis.set_yticks([])
        axis.set_title(title, fontsize=6)
        for side in ("top", "right", "left"):
            axis.spines[side].set_visible(False)
    save_report_figure(figure, "fig_planner_medians")
for title, measure_of, label_format in comparison_panels:
    print(title.replace("\n", " "), [measure_of(evaluation.xs(planner, level="planner"))
                                     for planner in PLANNERS])

#%% md
### Figure 7: Extra fuel cost of the proposed A\* over the delayed A\*, against the hours it saves

#%% code
# Figure 7: what the proposed A* pays in fuel for arriving before the delayed A*,
# one point per scenario (the table of 6.3)
with plt.rc_context(REPORT_STYLE):
    figure, axis = plt.subplots(figsize=(4.8, 2.3), layout="constrained")
    for scenario in scenarios:
        name = f"{scenario['number']} {scenario['hurricane']}"
        earlier = fuel_for_time.loc[name, "arrives earlier (h)"]
        thousands = fuel_for_time.loc[name, "extra fuel cost ($)"] / 1000
        to_houston = scenario["voyage"] == DESTINATION_PORT_NAME
        axis.scatter(earlier, thousands, marker="o" if to_houston else "s", s=20,
                     color=PLANNER_COLOURS["proposed A*"], edgecolor="black",
                     linewidth=0.4, zorder=3)
        axis.annotate(scenario["hurricane"], (earlier, thousands), xytext=(4, 1),
                      textcoords="offset points", fontsize=6)
    axis.set_yscale("log")
    axis.set_yticks([0.5, 1, 2, 5, 10, 20, 50])
    axis.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    axis.yaxis.set_minor_formatter(NullFormatter())
    axis.set_xlim(0, 30)
    axis.set_ylim(0.4, 60)
    axis.set_xlabel("hours the proposed A* arrives before the delayed A*")
    axis.set_ylabel("extra fuel cost over the\ndelayed A* (US$ thousand)")
    axis.grid(alpha=0.3, linewidth=0.5)
    axis.legend(handles=[
        Line2D([], [], marker="o", linestyle="none", markerfacecolor=PLANNER_COLOURS["proposed A*"],
               markeredgecolor="black", markersize=4, label=f"to {DESTINATION_PORT_NAME}"),
        Line2D([], [], marker="s", linestyle="none", markerfacecolor=PLANNER_COLOURS["proposed A*"],
               markeredgecolor="black", markersize=4, label="to Norfolk")],
        loc="upper right", frameon=False)
    save_report_figure(figure, "fig_fuel_time")
print(f"under US$5,000 in {(fuel_for_time['extra fuel cost ($)'] < 5000).sum()} of {n} scenarios")

#%% md
### Figure 8: Routes of the three planners on Irma, at the standard route's worst hour

#%% code
# Figure 8: the three planners' routes on Irma, over the sea at the hour the
# standard route meets its worst sea, with each voyage's fuel cost (6.3)
irma = scenarios[0]
shown_hour = round(worst_hour_of(irma["audits"]["standard A*"]))
hours_of_irma_fixes = ((storm_track["time_utc"] - pd.Timestamp(WINDOW_START_TIME))
                       .dt.total_seconds() / 3600).to_numpy()
irma_now = (np.interp(shown_hour, hours_of_irma_fixes, storm_track["longitude"]),
            np.interp(shown_hour, hours_of_irma_fixes, storm_track["latitude"]))
grid_extent = [grid_longitudes[0], grid_longitudes[-1], grid_latitudes[-1], grid_latitudes[0]]
with plt.rc_context(REPORT_STYLE):
    figure, axis = plt.subplots(figsize=(4.8, 2.75), layout="constrained")
    sea = axis.imshow(sea_at_hour(shown_hour), cmap="YlOrRd", vmin=0, vmax=8,
                      extent=grid_extent, origin="upper", interpolation="nearest")
    axis.imshow(np.where(cell_is_land, 1.0, np.nan), cmap="Greys", vmin=0, vmax=1.6,
                extent=grid_extent, origin="upper", interpolation="nearest")
    axis.plot(storm_track["longitude"], storm_track["latitude"], color="black",
              linestyle=":", linewidth=1.0, zorder=4)
    axis.plot(*irma_now, "o", markersize=11, markerfacecolor="none",
              markeredgecolor="black", markeredgewidth=1.6, zorder=6)
    for planner, colour in REPORT_ROUTE_COLOURS.items():
        route = irma["routes"][planner]
        axis.plot([p[1] for p in route], [p[0] for p in route], color=colour,
                  linewidth=1.4, linestyle=REPORT_ROUTE_STYLES[planner], zorder=5)
        latitude, longitude, _ = ship_at_hour(route, shown_hour)
        axis.plot(longitude, latitude, "o", color=colour, markersize=5,
                  markeredgecolor="white", markeredgewidth=1.0, zorder=7)
    axis.plot([origin_longitude, destination_longitude],
              [origin_latitude, destination_latitude], "k*", markersize=8, zorder=8)
    name_places(axis, [ORIGIN_PORT_NAME, DESTINATION_PORT_NAME, "Miami", "Nassau", "Havana"])
    # each voyage's fuel cost and arrival, from the planned departure (6.3)
    cost_lines = [TextArea("fuel cost, arrival", textprops={"fontsize": 6, "weight": "bold"})]
    for planner in REPORT_ROUTE_COLOURS:
        arrival = irma["routes"][planner][-1][2] - DEPARTURE_HOUR
        cost_lines.append(TextArea(
            f"{planner}: US${fuel_cost_of(irma, planner):,.0f}, hour {arrival:.1f}",
            textprops={"fontsize": 6, "color": REPORT_TEXT_COLOURS[planner]}))
    cost_box = AnchoredOffsetbox(loc="lower left", borderpad=0.4, frameon=True,
                                 child=VPacker(children=cost_lines, pad=0, sep=1.5))
    cost_box.patch.set(facecolor="white", alpha=0.9, edgecolor="#999999", linewidth=0.5)
    cost_box.set_zorder(9)
    axis.add_artist(cost_box)
    axis.set_xlim(-96.3, -69.2)
    axis.set_ylim(15.8, 30.8)
    axis.set_xticks([])
    axis.set_yticks([])
    figure.colorbar(sea, ax=axis, label="significant wave height (m)", shrink=0.95, pad=0.01)
    legend_handles = [
        Line2D([], [], color="black", linestyle=":", linewidth=1.0, label="Irma best track"),
        Line2D([], [], marker="o", linestyle="none", markersize=9, markerfacecolor="none",
               markeredgecolor="black", markeredgewidth=1.4, label=f"Irma at hour {shown_hour}"),
        *[Line2D([], [], color=colour, linewidth=1.4, linestyle=REPORT_ROUTE_STYLES[planner],
                 label=planner + (" (standard route, later)" if planner == "delayed A*" else ""))
          for planner, colour in REPORT_ROUTE_COLOURS.items()]]
    figure.legend(handles=legend_handles, loc="outside lower center", ncol=3, frameon=False)
    save_report_figure(figure, "fig_routes")
print(f"the standard route's worst sea is at hour {worst_hour_of(irma['audits']['standard A*']):.2f}, "
      f"shown at hour {shown_hour}")

#%% md
### Not in the report: routes of the three planners in the ten scenarios

This map was dropped from the report because its ten panels were too small at the
report's text width. It is still drawn here and saved in `notebooks/images/`; the routes are also in the
animations of 5.2.

#%% code
# Not in the report: the three planners' routes in the ten scenarios, each over the sea at
# the hour its standard route meets its worst sea, with the extra fuel cost of the
# proposed and delayed A* over the standard A* (6.3)
REPORT_MAP_WINDOWS = {DESTINATION_PORT_NAME: ((-98.0, -70.5), (17.5, 31.0)),
                      "Norfolk": ((-82.0, -60.0), (18.5, 38.5))}
with plt.rc_context(REPORT_STYLE):
    figure = plt.figure(figsize=(4.8, 3.2), layout="constrained")
    top, bottom = figure.subfigures(2, 1, height_ratios=[1.0, 1.05], hspace=0.02)
    top.suptitle(f"{ORIGIN_PORT_NAME} to {DESTINATION_PORT_NAME}", fontsize=7.5, weight="bold")
    bottom.suptitle(f"{ORIGIN_PORT_NAME} to Norfolk", fontsize=7.5, weight="bold")
    top_axes = top.subplots(2, 4).flatten()
    bottom_axes = bottom.subplots(1, 4, width_ratios=[1, 1, 1, 0.35])
    to_houston = [s for s in scenarios if s["voyage"] == DESTINATION_PORT_NAME]
    to_norfolk = [s for s in scenarios if s["voyage"] == "Norfolk"]
    panel_for = list(zip(to_houston, top_axes)) + list(zip(to_norfolk, bottom_axes))
    for scenario, axis in panel_for:
        hour = worst_hour_of(scenario["audits"]["standard A*"])
        with the_sea_of(wave_cube_from(scenario["departure"], NUMBER_OF_TIME_SLICES),
                        with_safe_intervals=False):
            field = sea_at_hour(hour)
        sea = axis.imshow(field, cmap="YlOrRd", vmin=0, vmax=8, extent=grid_extent,
                          origin="upper", interpolation="nearest")
        axis.imshow(np.where(cell_is_land, 1.0, np.nan), cmap="Greys", vmin=0, vmax=1.6,
                    extent=grid_extent, origin="upper", interpolation="nearest")
        track = all_storm_tracks[all_storm_tracks["storm_identifier"] == scenario["storm"]]
        axis.plot(track["longitude"], track["latitude"], color="black", linestyle="--",
                  linewidth=0.6, zorder=4)
        for planner, colour in REPORT_ROUTE_COLOURS.items():
            route = scenario["routes"][planner]
            axis.plot([p[1] for p in route], [p[0] for p in route], color=colour,
                      linewidth=0.9, linestyle=REPORT_ROUTE_STYLES[planner], zorder=5)
            latitude, longitude, _ = ship_at_hour(route, hour)
            axis.plot(longitude, latitude, "o", color=colour, markersize=3,
                      markeredgecolor="white", markeredgewidth=0.5, zorder=6)
        (west, east), (south, north) = REPORT_MAP_WINDOWS[scenario["voyage"]]
        axis.set_xlim(west, east)
        axis.set_ylim(south, north)
        axis.set_xticks([])
        axis.set_yticks([])
        axis.set_title(f"{scenario['number']} {scenario['hurricane']} {scenario['year']}",
                       fontsize=7, pad=7.5)
        # under the name, the extra fuel cost of the proposed and the delayed A*
        proposed_extra, delayed_extra = (
            TextArea(f"+${fuel_cost_of(scenario, planner, 'extra fuel cost ($)') / 1000:.1f}k",
                     textprops={"fontsize": 4.5, "color": REPORT_TEXT_COLOURS[planner],
                                "weight": "bold"})
            for planner in ("proposed A*", "delayed A*"))
        extra_box = AnchoredOffsetbox(
            loc="lower center", bbox_to_anchor=(0.5, 1.0), bbox_transform=axis.transAxes,
            borderpad=0.1, pad=0, frameon=False,
            child=HPacker(children=[proposed_extra, TextArea("/", textprops={"fontsize": 4.5}),
                                    delayed_extra], pad=0, sep=1))
        extra_box.set_zorder(9)
        axis.add_artist(extra_box)
    legend_axis = top_axes[-1]
    legend_axis.axis("off")
    legend_axis.legend(handles=[
        Line2D([], [], color="black", linestyle="--", linewidth=0.8, label="hurricane track"),
        *[Line2D([], [], color=colour, linewidth=1.2, linestyle=REPORT_ROUTE_STYLES[planner],
                 label=planner) for planner, colour in REPORT_ROUTE_COLOURS.items()]],
        title="dots: ships at the standard\nroute's worst hour; under each\nname: extra fuel cost (US$)",
        title_fontsize=6,
        loc="center", frameon=False, fontsize=6.5, alignment="left")
    figure.colorbar(sea, cax=bottom_axes[-1], label="wave height (m)")
    figure.savefig(Path("images") / "routes_in_ten_scenarios.png", dpi=300)
    plt.show()

#%% md
---
## References

- Baltic Exchange (n.d.). Baltic Handysize Index (BHSI): current (38,200 dwt) and pre-2020 (28,000 dwt) vessel descriptions, as published by BMTI Technik & Informations GmbH. <https://www.bmti-report.com/baltic-handysize-index-bhsi/> (accessed 26 October 2026)
- Chabini, I. and Lan, S. (2002). Adaptations of the A\* algorithm for the computation of fastest paths in deterministic discrete-time dynamic networks. *IEEE Transactions on Intelligent Transportation Systems*, 3(1), 60-74.
- Faber, J., Hanayama, S., Zhang, S., Pereda, P., Comer, B., Hauerhof, E. et al. (2021). *Fourth IMO GHG Study 2020: Full Report*. London: International Maritime Organization.
- Hagberg, A. A., Schult, D. A. and Swart, P. J. (2008). Exploring network structure, dynamics, and function using NetworkX. *Proceedings of the 7th Python in Science Conference*, 11-15.
- Hart, P. E., Nilsson, N. J. and Raphael, B. (1968). A formal basis for the heuristic determination of minimum cost paths. *IEEE Transactions on Systems Science and Cybernetics*, 4(2), 100-107.
- Kytariolou, A. and Themelis, N. (2022). Ship routing optimisation based on forecasted weather data and considering safety criteria. *The Journal of Navigation*, 75(6), 1310-1331.
- Landsea, C. W. and Franklin, J. L. (2013). Atlantic hurricane database uncertainty and presentation of a new database format. *Monthly Weather Review*, 141(10), 3576-3592.
- Law-Chune, S., Aouf, L., Dalphinet, A., Levier, B., Drillet, Y. and Drévillon, M. (2021). WAVERYS: a CMEMS global wave reanalysis during the altimetry period. *Ocean Dynamics*, 71(3), 357-378.
- Orda, A. and Rom, R. (1990). Shortest-path and minimum-delay algorithms in networks with time-dependent edge-length. *Journal of the ACM*, 37(3), 607-625.
- Phillips, M. and Likhachev, M. (2011). SIPP: Safe interval path planning for dynamic environments. *Proceedings of the IEEE International Conference on Robotics and Automation (ICRA)*, 5628-5635.
- Shin, Y. W., Abebe, M., Noh, Y., Lee, S., Lee, I., Kim, D., Bae, J. and Kim, K. C. (2020). Near-optimal weather routing by using improved A\* algorithm. *Applied Sciences*, 10(17), 6010.
- Ship & Bunker (2026). Analysis: average VLSFO bunker prices at key ports fall 20% in 2025. *Ship & Bunker News*, 7 January 2026.
- Song, Z., Zhang, J., Wan, C. and Guedes Soares, C. (2025). A data-driven method for ship route planning under dynamic environments. *Journal of Marine Science and Engineering*, 13(10), 1901.
- Zeitz, T. (2023). NP-hardness of shortest path problems in networks with non-FIFO time-dependent travel times. *Information Processing Letters*, 179, 106287.

Data: HURDAT2 (NOAA National Hurricane Center); Global Ocean Waves Reanalysis WAVERYS, GLOBAL_MULTIYEAR_WAV_001_032 (European Union-Copernicus Marine Service, Mercator Ocean International, 2019, doi:10.48670/moi-00022); World Port Index, Pub. 150 (US National Geospatial-Intelligence Agency); Nationwide AIS (BOEM and NOAA, MarineCadastre.gov).
