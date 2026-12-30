"""Stage D — GreenLight simulation data.

Generates the downstream-task dataset: season-long GreenLight runs of a Katzin
(2021) Venlo greenhouse with a tomato crop, for each world location and both HPS
and LED lighting. Ported from GreenLight-v2's ``scripts/generate_sim_data.py``,
itself a port of GreenLight v1's ``runWorldSimulations.m``.

``greenlight`` is an optional dependency (``uv sync --extra simdata``); it is
imported lazily so the rest of the pipeline runs without the simulator stack.

Weather inputs are read from ``data/weather/`` — populate it once with
``scripts/get_weather.py``.

Artifact contract (written to ``data/world-sim/<label>/``):

- ``<loc>_<lamp>_<label>.csv``  the full model trajectory, 351 variables, with a
                               three-row header (name, description, unit)
- ``<loc>_<lamp>_<label>_model_struct_log.json``  every resolved parameter
                               definition, unit and solver option
- ``<loc>_<lamp>_<label>_simulation_log.txt``     the solver log
- ``provenance.json``          config, git sha, tool versions, per-run status

Column layout and file names match GreenLight-v2 byte for byte, so the artifacts
are interchangeable with previously generated ``world-sim`` data.

Sub-steps live in sibling modules:
- ``locations``  the 15-location table and weather-path resolution
- ``weather``    EnergyPlus -> GreenLight weather conversion, with caching
- ``simulate``   the ``Scenario`` payload and the (parallel) simulation runners
- ``pipeline``   the ``SimDataBuilder`` runner wiring the above together
"""
