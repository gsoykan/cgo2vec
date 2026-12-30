# Stage D — GreenLight simulation data

`src/build_simdata.py` produces the downstream-task dataset: season-long GreenLight
runs of a Katzin (2021) Venlo greenhouse with a tomato crop, across 15 world
locations and both HPS and LED lighting.

It is a port of `scripts/generate_sim_data.py` from
[GreenLight-v2](https://github.com/gsoykan/greenlight-v2-pg) (itself a port of
GreenLight v1's `runWorldSimulations.m`). Output columns and file names match that
script byte for byte, so the artifacts are interchangeable with the `world-sim`
data generated earlier.

## Setup

```bash
# 1. the simulator (an optional extra, so a plain `uv sync` stays light)
uv sync --all-extras            # or: uv sync --extra simdata

# 2. the weather inputs -> data/weather/
uv run python scripts/get_weather.py
```

`greenlight` is installed from our fork (`gsoykan/greenlight-v2-pg`) via
`[tool.uv.sources]`. For local simulator development, install a sibling checkout
editable instead: `uv pip install -e ../GreenLight-v2`.

### Weather inputs come from the GreenLight **v1** repository

The 15 EnergyPlus location files are **not** in GreenLight-v2, which bundles
Amsterdam only. `scripts/get_weather.py` copies them out of the v1 MATLAB
repository (`<GreenLight-v1>/Code/inputs/energyPlus/data`, by default a sibling
checkout; override with `--source` or `$GREENLIGHT_WEATHER`) into `data/weather/`,
preserving the per-location directory layout.

> ⚠️ **Do not commit `data/weather/`.** 8 of the 15 locations are ASHRAE IWEC data
> whose licence forbids transfer to third parties; their
> `ASHRAE_Copyright_and_IWEC_License.txt` is copied alongside the data. `.gitignore`
> ignores all of `data/`, which keeps these files local — do not add a negation rule.

## Run

```bash
# default scenario (reference setting, all 15 locations, both lamps)
uv run python src/build_simdata.py

# one scenario
uv run python src/build_simdata.py simdata=colder

# several scenarios in one sweep
uv run python src/build_simdata.py -m simdata=reference,colder,warmer

# the study's 5-min resolution, 8 workers
uv run python src/build_simdata.py simdata.output_step=300 simdata.workers=8

# resume an interrupted run
uv run python src/build_simdata.py simdata.skip_existing=true

# a quick smoke test (quote the list — zsh globs brackets)
uv run python src/build_simdata.py simdata.season_length=3 'simdata.locations=[ams]'
```

On a cluster, set `simdata.workers` to your `--cpus-per-task`.

## Configuration

| File | Purpose |
|---|---|
| `configs/build_simdata.yaml` | Root config: selects the scenario, sets `version`, `seed`, `task_name` |
| `configs/simdata/base.yaml` | Fields shared by every scenario (season, resolution, paths, workers) |
| `configs/simdata/<scenario>.yaml` | One per scenario; inherits `base` and overrides only what differs |

Any field can be overridden from the command line, e.g.
`simdata.season_length=30 simdata.first_day=100`.

## Scenarios

| Scenario | Locations | Variation |
|---|---|---|
| `reference` | all 15 | none (baseline) |
| `heat_adjustment` | all 15 | `heatCorrection=1` |
| `more_light_hours` | cal, ams, che | `lampsOffSun=600`, `lampRadSumLimit=14` |
| `colder` / `warmer` | cal, ams, che | temperature setpoints ∓2 °C |
| `low_insulation` / `high_insulation` | cal, ams, che | `cLeakage`, `hRf` |
| `ppfd100` / `ppfd400` | cal, ams, che | lamp intensity (separate HPS and LED parameter sets) |
| `reference_5min` | all 15 | `reference` at 5-minute output — reproduces the released dataset |

Each scenario runs with both lamp types, so a full sweep is 102 simulations.

`reference_5min` is the configuration behind the existing
`world-sim/referenceSetting` dataset (30 simulations, 350 days,
`output_step: 300`), verified against its model-structure logs: all 265 constants,
the 28 states / 311 auxiliary states / 11 inputs, and the CSV header match exactly.

## ⚠️ Known issue: pandas ≥3.0 corrupts the weather time axis

GreenLight's converter builds its `Time` column with

```python
df["datetime"].values.astype(float) // 1e09      # greenlight/energy_plus.py
```

which assumes pandas returns `datetime64[ns]`. **pandas 3.0 defaults to
`datetime64[us]`**, so the divisor is 1000× too large: a one-day file ends at `87`
instead of `86400`, with non-uniform steps from the rounding. The weather *values*
stay correct, so only the time axis is wrong — but the simulation then interpolates
the weather over the wrong time base and the trajectories are wrong (observed:
7.5 °C error in `tAir` within the first day).

`src/simdata/weather.py::validate_weather_file` checks every converted file and
raises rather than let this pass silently. Until the converter is fixed, generation
fails fast with a diagnostic.

Fixes, either of which resolves it:

1. **Patch the fork** (`gsoykan/greenlight-v2-pg`) to be resolution-agnostic:
   `(df["datetime"] - df["datetime"].iloc[0]).dt.total_seconds()`, or
   `df["datetime"].astype("datetime64[s]").values.astype(float)`. Both verified to
   give `[0, 3600, 7200, …]` under pandas 3.0.3.
2. **Pin `pandas<3`** for data generation, matching the environment the released
   dataset was produced in.

## ⚠️ Known issue: a stale weather cache freezes the weather

The originally released `ams_hps_referenceSetting.csv` was generated against a
3-day weather file left behind by the generator's `--test` mode (the cache name
does not encode the season length), so every outdoor driver is frozen at its day-3
value for the remaining 347 days. Both generators now validate cached weather
against the requested season (`src/simdata/weather.py::_reusable`; the fork's
`generate_sim_data.py` since `7efb4a4`). Check any generated dataset before
training on it — the script is stdlib-only, so it also runs on the cluster:

```bash
python3 scripts/validate_simdata.py <dir-or-csv> --expect-days 350
```

It fails a file when `tOut`, `vpOut` or `tSky` is constant for more than a day, or
when the time axis is irregular (the pandas bug above); `iGlob`, `wind` and the
day/night switches are informational only, since polar winters legitimately flatten
those for weeks.

## Output

Written to `data/world-sim/<scenario>/` (`simdata.output_dir`, or
`$PROJECT_DATA_ROOT` to redirect the whole `data/` tree, as in
`configs/local/default.yaml`):

```
data/world-sim/
├── referenceSetting/
│   ├── ams_hps_referenceSetting.csv                     # 351 variables
│   ├── ams_hps_referenceSetting_model_struct_log.json   # resolved parameters
│   ├── ams_hps_referenceSetting_simulation_log.txt
│   ├── ...
│   └── provenance.json      # config, git sha, tool versions, per-run status
├── colder/
│   └── ...
└── _weather_cache/          # converted EnergyPlus files, shared across scenarios
```

Raw generated data lives under `data/`, alongside `data/cgo/` and `data/weather/`;
`data/artifacts/` is reserved for the Stage A–C pipeline outputs. Provenance is
written **per scenario** (so `-m` sweeps do not clobber each other) using the same
helper as those stages (`src/utils/provenance.py`).

Each CSV has a three-row header (variable name, description, unit) and one row per
output step. At the default 350-day season and 5-minute resolution that is 100,800
steps per run (≈450 MB per file, ≈13 GB for the 30 reference-setting runs).

## Season timing

`simdata.first_day` is a 1-indexed day of year against a fixed reference year of
2020. 2020 is a **leap** year, so the default (`270`) resolves to **26 September**,
and the converted weather files are named `weather_<loc>_from_sep_26_000000.csv`.
