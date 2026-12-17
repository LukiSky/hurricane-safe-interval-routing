# Re-routing ships around hurricanes with exact safe intervals

Code for the paper *Safe Re-routing of Cargo Ships Around Hurricanes: A Time-Dependent
A\* with Exact Safe Intervals*, by Lukita Iswara (University of Technology Sydney),
supervised by Associate Professor Adriana-Simona Mihaita. It began as the prototype for
the 32933 Research Project (UTS, Spring 2026).

One notebook re-routes a 14-knot cargo ship leaving Cap Haitien through ten hurricanes
(2017-2024), one scenario each: Irma, Nate, Michael, Ian, Idalia, Helene and Milton on
the voyage to Houston, and Maria, Florence and Nicole on the voyage to Norfolk. It
compares three ways to make the voyage:

- **proposed A\*** (the re-routing algorithm), which works out exactly when each patch of
  sea is safe, can wait for a closed patch to reopen, and allows a move only if the
  highest sea along it, found exactly and not by sampling, is below the 4 m limit;
- **standard A\*** (baseline), which knows only distance;
- **delayed A\*** (wait in port), which keeps the standard A\*'s route and leaves after
  the shortest safe wait (29 hours for Irma).

Each scenario is animated as a GIF of the three ships on one clock. Every route is
checked against the same wave data: its highest sea at any moment is computed exactly,
and it is evaluated by its risk exposure (the area of wave height above 4 m and 2.5 m
over the voyage), distance, arrival delay, fuel, CO2 and fuel cost. Section 6.2 also
shows what the exact check buys: with an ordinary 3-minute sampled check the route
reaches 4 m in eight of the ten scenarios, and with the exact check in none. The notebook is saved with
its outputs, so it can be read without running anything.

## What is in the package

| Path | What it is |
|---|---|
| `notebooks/Proposed_AStar.ipynb` | The prototype. A Setup cell imports every library, then Part 1 data, Part 2 the planning environment, Part 3 the method, Part 4 the three planners on Irma, Part 5 the ten hurricane scenarios (with an animation each), Part 6 the evaluation (risk exposure, distance, time, fuel and cost), Part 7 the report's figures, in the report's order and numbering. |
| `notebooks/_Proposed_AStar_source.py` | Every cell as plain text, for reading or diffing. Generated from the notebook. |
| `notebooks/images/` | Written by the notebook: the pipeline figure shown in Part 1 (`fig_pipeline.png`, the paper's Figure 3), the ten scenario animations of section 5.2 (`scenario_01_irma.gif` to `scenario_10_nicole.gif`), the comparison chart of Part 6 (`three_planners.png`) and a map of the routes in all ten scenarios (`routes_in_ten_scenarios.png`, not in the paper). |
| `Paper on Work/Images/` | The paper's figures, written by Part 7 as vector PDFs. |
| `tests/test_proposed_astar.py` | Eleven unit tests of the planner. |
| `simulation/viewer/data/routing/navmask.json` | Which coastal water cargo ships actually use, built from AIS traffic (13 KB). |
| `simulation/viewer/data/routing/AL042024.json` | One storm file, read only for the coastline the mask was built on (55 KB). |
| `scripts/build_nav_mask.py` | How `navmask.json` was built from AIS traffic. |
| `scripts/fetch_*.py` | Download scripts for the data (see below). |
| `requirements.txt` | Pinned Python packages. |
| `LICENSE`, `CITATION.cff` | The licence (MIT) and how to cite the code. |

The rest of the repository is not needed to run the notebook.

## Setting up

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Tested with Python 3.14.4 on Linux. To open the notebook interactively, use VS Code with
the Jupyter extension, or `pip install jupyterlab` and run `jupyter lab`.

## Data

The notebook reads these files, about 510 MB in total:

| File | Size | Source | How to get it |
|---|---|---|---|
| `Datasets/HURDAT2/hurdat2-atlantic-1851-2025.txt` | 7 MB | NOAA National Hurricane Center, HURDAT2 best track | Download the Atlantic file from <https://www.nhc.noaa.gov/data/#hurdat> and save it under this name. |
| `Datasets/CMEMS/waverys_YYYYMM.nc`, August to November of 2017, 2018, 2022, 2023 and 2024 (twenty files) | 24-25 MB each | Copernicus Marine Service, WAVERYS reanalysis (GLOBAL_MULTIYEAR_WAV_001_032) | `python scripts/fetch_cmems_waves.py --product waverys --years 2017 2018 2022 2023 2024 --months 8 9 10 11` fetches all twenty. Parts 1-4 need only `waverys_201709.nc`; Part 5 needs the rest. Needs a free Copernicus Marine account: `pip install copernicusmarine`, then `copernicusmarine login` once. |
| `Datasets/Ports/wpi_pub150.csv` | 3.5 MB | US NGA World Port Index, Pub. 150 | `python scripts/fetch_wpi_ports.py` |
| `simulation/viewer/data/routing/navmask.json` and `AL042024.json` | 13 KB, 55 KB | Built from AIS by `scripts/build_nav_mask.py` | Included. |

Section 1.5 also summarises a month of AIS ship positions. That needs the 30 daily files
`Datasets/AISBroadcast/2017/AIS_2017_09_01.parquet` to `AIS_2017_09_30.parquet` (3.3 GB),
from NOAA and BOEM's MarineCadastre.gov:

```bash
python scripts/fetch_ais_broadcast.py --start 2017-09-01 --end 2017-09-30 --mode parquet --bbox -100 15 -60 40
```

The AIS files are used only in section 1.5. Nothing after it depends on them.

## Running

Open `notebooks/Proposed_AStar.ipynb`, choose the `.venv` kernel and run all cells.
A full run takes about three minutes, most of it drawing the ten animations. The notebook finds `Datasets/` from either
the project folder or `notebooks/`.

From the command line, in the project folder:

```bash
jupyter execute notebooks/Proposed_AStar.ipynb --output=Proposed_AStar_run
```

This writes the executed copy to `notebooks/Proposed_AStar_run.ipynb` and leaves the
original untouched. Without the AIS files, add `--allow-errors`. The two AIS cells in
section 1.5 then fail, and every other cell, including all of Parts 4 to 6, gives the
same output as the saved notebook.

## Tests

```bash
python -m pytest tests
```

The tests load the planner's functions straight from the notebook, so they test the
code that produced the results. They cover:

- interval boundaries solved where the sea crosses the limit;
- a cell that never reaches the limit staying open for the whole window;
- waiting for a closed cell to reopen;
- going round a cell that is closed the whole time;
- returning no route when the storm closes the way;
- a straight route through calm sea;
- a two-by-one move needing both cells it crosses;
- every move being cut into pieces that cover the whole crossing;
- the highest sea in a cell being found between two ends that are both calm;
- a crossing being refused for a peak that falls between two samples;
- a diagonal move being refused while a cell at its corner is over the limit.

## Citing and licence

The code is released under the MIT licence (`LICENSE`). To cite it, use `CITATION.cff`
(GitHub shows it as "Cite this repository") or the DOI of the archived release.

## Data credits

HURDAT2: NOAA National Hurricane Center. WAVERYS: E.U. Copernicus Marine Service
Information. World Port Index: US National Geospatial-Intelligence Agency. AIS: NOAA and
BOEM, MarineCadastre.gov. Full citations are in the notebook's References cell and in
the paper.
