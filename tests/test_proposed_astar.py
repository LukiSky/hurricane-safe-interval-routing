"""Tests for the planner in notebooks/Proposed_AStar.ipynb.

The planner lives in the notebook, so these tests read its definitions straight
out of the notebook, without the demonstration code around them, and run them
on tiny made-up seas where the right answer is known in advance. Nothing here
touches the real datasets, and an edit to the notebook's planner is tested the
next time this runs.

    .venv/bin/python -m pytest tests/test_proposed_astar.py
"""
import ast
import json
import math
from heapq import heappop, heappush
from pathlib import Path

import numpy as np
import pytest

NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks" / "Proposed_AStar.ipynb"

FUNCTIONS = {"distance_in_nautical_miles", "latlon_to_grid_cell", "grid_cell_to_latlon",
             "wave_height_at_cell", "wave_height_at_position", "cells_a_move_passes_over",
             "find_safe_intervals", "cells_along_leg", "wave_knots_in_cell",
             "worst_wave_in_cell", "crossing_is_clear", "earliest_possible_departure",
             "rebuild_route", "plan"}
CONSTANTS = {"SIXTEEN_MOVES", "EDGE_MARGIN_HOURS", "MINIMUM_INTERVAL_HOURS",
             "LEG_CHECK_STEP_HOURS", "DEPARTURE_RETRY_HOURS"}

LIMIT = 4.0          # metres, the notebook's NEVER limit
SPEED = 14.0         # knots
CALM, STORM = 1.0, 6.0


def read_planner_from_notebook():
    """The planner's functions and constants, compiled from the notebook's cells."""
    kept = []
    for cell in json.loads(NOTEBOOK.read_text())["cells"]:
        if cell["cell_type"] != "code":
            continue
        for node in ast.parse("".join(cell["source"])).body:
            if isinstance(node, ast.FunctionDef) and node.name in FUNCTIONS:
                kept.append(node)
            elif (isinstance(node, ast.Assign) and len(node.targets) == 1
                  and isinstance(node.targets[0], ast.Name)
                  and node.targets[0].id in CONSTANTS):
                kept.append(node)
    found = {node.name if isinstance(node, ast.FunctionDef) else node.targets[0].id
             for node in kept}
    missing = (FUNCTIONS | CONSTANTS) - found
    assert not missing, f"no longer defined in the notebook: {sorted(missing)}"
    return compile(ast.Module(body=kept, type_ignores=[]), str(NOTEBOOK), "exec")


PLANNER = read_planner_from_notebook()


def make_sea(wave_cube, usable=None):
    """The notebook's planner, set up on a made-up sea.

    `wave_cube` is (time slices, rows, columns), one slice every 3 hours. At
    20 N one cell is 0.125 degrees, about 7 nm, so a ship at 14 knots crosses a
    cell in about half an hour.
    """
    slices, rows, columns = wave_cube.shape
    sea = {"np": np, "math": math, "heappush": heappush, "heappop": heappop,
           "GRID_NORTH_LATITUDE": 20.0, "GRID_WEST_LONGITUDE": -80.0,
           "GRID_CELL_DEGREES": 0.125, "GRID_ROWS": rows, "GRID_COLUMNS": columns,
           "HOURS_BETWEEN_SLICES": 3.0, "NUMBER_OF_TIME_SLICES": slices,
           "wave_cube": wave_cube.astype(np.float32),
           "sea_the_ship_can_use": (np.ones((rows, columns), dtype=bool)
                                    if usable is None else usable)}
    exec(PLANNER, sea)
    intervals = {}
    for row, column in np.argwhere(sea["sea_the_ship_can_use"]):
        found = sea["find_safe_intervals"](int(row), int(column), LIMIT)
        if found:
            intervals[(int(row), int(column))] = found
    sea["safe_intervals_by_cell"] = intervals
    return sea


def plan(sea, origin, destination):
    return sea["plan"](origin, destination, 0.0, SPEED, LIMIT)


def worst_sea_on_route(sea, waypoints, step_hours=0.001):
    """The worst wave height anywhere along the route, sampled every 3.6 s."""
    worst = -1.0
    for (lat_one, lon_one, hour_one), (lat_two, lon_two, hour_two) in zip(
            waypoints, waypoints[1:]):
        steps = max(1, math.ceil((hour_two - hour_one) / step_hours))
        for step in range(steps + 1):
            fraction = step / steps
            height = sea["wave_height_at_position"](
                lat_one + (lat_two - lat_one) * fraction,
                lon_one + (lon_two - lon_one) * fraction,
                hour_one + (hour_two - hour_one) * fraction)
            worst = max(worst, height)
    return worst


def cells_visited(sea, waypoints):
    return [sea["latlon_to_grid_cell"](latitude, longitude)
            for latitude, longitude, _ in waypoints]


def test_interval_boundaries_are_solved_where_the_sea_crosses_the_limit():
    # one cell: 2 m, a storm at 6 m for three slices, then 2 m again
    cube = np.array([2, 6, 6, 6, 2], dtype=float).reshape(5, 1, 1)
    sea = make_sea(cube)
    margin = sea["EDGE_MARGIN_HOURS"]

    # 2 -> 6 m between hours 0 and 3 crosses 4 m halfway, at hour 1.5;
    # 6 -> 2 m between hours 9 and 12 crosses it at hour 10.5
    assert sea["find_safe_intervals"](0, 0, LIMIT) == pytest.approx(
        [(0.0, 1.5 - margin), (10.5 + margin, 12.0)])
    assert sea["wave_height_at_cell"](0, 0, 1.5) == pytest.approx(LIMIT)
    assert sea["wave_height_at_cell"](0, 0, 10.5) == pytest.approx(LIMIT)


def test_a_cell_that_never_reaches_the_limit_has_one_interval_for_the_whole_window():
    cube = np.full((5, 1, 1), 3.9)
    assert make_sea(cube)["find_safe_intervals"](0, 0, LIMIT) == [(0.0, 12.0)]


def test_the_ship_waits_for_a_closed_cell_to_reopen():
    # a one-row channel; the cell in the middle is closed until about hour 10
    cube = np.full((9, 1, 6), CALM)
    cube[:4, 0, 3] = STORM
    sea = make_sea(cube)
    reopens = sea["safe_intervals_by_cell"][(0, 3)][0][0]

    output = plan(sea, (0, 0), (0, 5))

    assert output["found"]
    waypoints = output["waypoints"]
    waits = [(one, two) for one, two in zip(waypoints, waypoints[1:])
             if one[:2] == two[:2]]
    assert waits, "the only way through is to wait, so the route must contain a wait"
    for (latitude, longitude, hour), cell in zip(waypoints, cells_visited(sea, waypoints)):
        if cell == (0, 3):
            assert hour >= reopens
    assert worst_sea_on_route(sea, waypoints) < LIMIT


def test_the_route_goes_round_a_cell_that_is_closed_the_whole_time():
    cube = np.full((9, 3, 5), CALM)
    cube[:, 1, 2] = STORM
    sea = make_sea(cube)

    output = plan(sea, (1, 0), (1, 4))

    assert output["found"]
    assert (1, 2) not in cells_visited(sea, output["waypoints"])
    assert worst_sea_on_route(sea, output["waypoints"]) < LIMIT


def test_no_route_is_returned_when_the_storm_closes_the_way_for_the_whole_window():
    cube = np.full((9, 3, 5), CALM)
    cube[:, :, 2] = STORM          # a wall across every row
    sea = make_sea(cube)

    assert not plan(sea, (1, 0), (1, 4))["found"]


def test_with_calm_sea_the_ship_sails_straight_at_full_speed():
    sea = make_sea(np.full((9, 1, 6), CALM))

    output = plan(sea, (0, 0), (0, 5))

    straight = sea["distance_in_nautical_miles"](
        *sea["grid_cell_to_latlon"](0, 0), *sea["grid_cell_to_latlon"](0, 5))
    assert output["waypoints"][-1][2] == pytest.approx(straight / SPEED)


def test_a_two_by_one_move_needs_both_cells_it_crosses():
    # (2, 1) runs through (1, 0) and then (1, 1), so both must be usable sea;
    # here (1, 1) is not, and the straight move from (0, 0) to (2, 1) cuts it
    usable = np.ones((3, 2), dtype=bool)
    usable[1, 1] = False
    sea = make_sea(np.full((9, 3, 2), CALM), usable)
    assert sorted(sea["cells_a_move_passes_over"](2, 1)) == [(1, 0), (1, 1)]

    output = plan(sea, (0, 0), (2, 1))

    assert output["found"]
    cells = cells_visited(sea, output["waypoints"])
    assert (1, 1) not in cells
    for (row, column), (next_row, next_column) in zip(cells, cells[1:]):
        for step_row, step_column in sea["cells_a_move_passes_over"](
                next_row - row, next_column - column):
            assert usable[row + step_row, column + step_column]


def test_every_move_is_cut_into_pieces_that_cover_the_whole_crossing():
    sea = make_sea(np.full((2, 5, 5), CALM))
    for row_step, column_step in sea["SIXTEEN_MOVES"]:
        pieces = sea["cells_along_leg"](2, 2, 2 + row_step, 2 + column_step)
        lasting = sorted((enters, leaves, (row, column))
                         for row, column, enters, leaves in pieces if leaves > enters)
        # the pieces start in the cell the ship leaves, end in the one it lands
        # in, and follow one another with no gap and no overlap
        assert lasting[0][0] == 0.0 and lasting[0][2] == (2, 2)
        assert lasting[-1][1] == 1.0 and lasting[-1][2] == (2 + row_step, 2 + column_step)
        for (_, leaves, _), (enters, _, _) in zip(lasting, lasting[1:]):
            assert leaves == enters
        # the cells in between are the ones the move is said to pass over (3.4)
        between = {cell for _, _, cell in lasting[1:-1]}
        passed = {(2 + r, 2 + c) for r, c in sea["cells_a_move_passes_over"](row_step, column_step)}
        if abs(row_step) == 1 and abs(column_step) == 1:
            # a diagonal lands in no cell between, but touches two at the corner
            touched = {(row, column) for row, column, enters, leaves in pieces if enters == leaves}
            assert between == set() and touched == passed
        else:
            assert between == passed


def test_the_highest_sea_in_a_cell_is_found_between_two_ends_that_are_both_calm():
    # 1 m, a peak of 4.01 m at hour 3, then 1 m: at or over 4 m for 72 seconds
    cube = np.array([1.0, 4.01, 1.0]).reshape(3, 1, 1)
    sea = make_sea(cube)

    assert sea["wave_height_at_cell"](0, 0, 2.9) < LIMIT
    assert sea["wave_height_at_cell"](0, 0, 3.1) < LIMIT
    assert sea["worst_wave_in_cell"](0, 0, 2.9, 3.1) == pytest.approx(4.01)
    assert sea["worst_wave_in_cell"](0, 0, 0.0, 2.9) < LIMIT


def test_a_crossing_is_refused_for_a_peak_that_falls_between_two_samples():
    # the same 72-second peak, in the second cell of a one-row channel
    cube = np.full((3, 1, 2), CALM)
    cube[1, 0, 1] = 4.01
    sea = make_sea(cube)
    crossing_hours = sea["distance_in_nautical_miles"](
        *sea["grid_cell_to_latlon"](0, 0), *sea["grid_cell_to_latlon"](0, 1)) / SPEED

    # leaving at hour 2.6 the ship is over the second cell at hour 3
    departure = 2.6
    assert departure + crossing_hours / 2 < 3.0 < departure + crossing_hours
    # a sample every 3 minutes steps over the peak...
    samples = max(2, math.ceil(crossing_hours / sea["LEG_CHECK_STEP_HOURS"]))
    heights = [sea["wave_height_at_position"](
                   *sea["grid_cell_to_latlon"](0, round(step / samples)),
                   departure + crossing_hours * step / samples)
               for step in range(samples + 1)]
    assert max(heights) < LIMIT
    # ...but the exact check does not
    assert not sea["crossing_is_clear"](0, 0, 0, 1, departure, crossing_hours, LIMIT)
    assert sea["crossing_is_clear"](0, 0, 0, 1, 0.0, crossing_hours, LIMIT)


def test_a_diagonal_is_refused_while_a_cell_at_its_corner_is_over_the_limit():
    # (0, 0) to (1, 1) squeezes between (0, 1) and (1, 0); (0, 1) is stormy
    cube = np.full((9, 2, 2), CALM)
    cube[:, 0, 1] = STORM
    sea = make_sea(cube)
    crossing_hours = sea["distance_in_nautical_miles"](
        *sea["grid_cell_to_latlon"](0, 0), *sea["grid_cell_to_latlon"](1, 1)) / SPEED

    assert not sea["crossing_is_clear"](0, 0, 1, 1, 0.0, crossing_hours, LIMIT)

    output = plan(sea, (0, 0), (1, 1))

    assert output["found"]
    assert cells_visited(sea, output["waypoints"]) == [(0, 0), (1, 0), (1, 1)]
    assert worst_sea_on_route(sea, output["waypoints"]) < LIMIT

