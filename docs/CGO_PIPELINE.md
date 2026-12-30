# CGO2Vec pipeline — running Stages A–D

Hydra stages turn the Common Greenhouse Ontology into concept embeddings and a
visual comparison, and generate the simulated data the downstream tasks train on:

| Stage | Entry point | Env | Output (`data/artifacts/…`) |
|---|---|---|---|
| **A · ontology** | `src/build_ontology.py` | main (py3.13) | `ontology/<version>/` — `entities.parquet`, `triples.tsv`, `hierarchy_edges.tsv`, `relations.txt`, `stats.json`, `provenance.json` |
| **B · embeddings** | `src/build_embeddings.py` | **sidecars** | `embeddings/<method>/<version>/` — `vectors.npy`, `entities.json`, `entity_ids.json`, `meta.json` |
| **C · visualization** | `src/build_visualization.py` | main (py3.13) | `visualization/<version>/` — `comparison_report.json`, `compare_2d.png`, `cgo2vec_embeddings.html`, `provenance.json` |
| **D · simdata** | `src/build_simdata.py` | main + `simdata` extra | *(not under `artifacts/`)* `data/world-sim/<scenario>/` — simulation CSVs, model-structure logs, `provenance.json` |

`<version>` defaults to `cgo-v2.4` (a `version` key in each root config). Stages A–C
are the ontology chain and run in order; Stage D is independent of them and needs the
GreenLight simulator plus weather inputs — see [SIM_DATA.md](SIM_DATA.md).

## Why Stage B uses sidecar environments

The official embedding tools can't run in the main env (Python 3.13 / numpy 2.x):
`owl2vec-star` pins `python <3.9`, and `pyrdf2vec==0.2.3` needs `numpy 1.x` + an
old `rdflib`. So each runs in its own pinned `uv` virtualenv under `envs/`; the
Stage B runner shells out to it with a `job.json` and reads the results back. See
`envs/README.md` for the rationale.

## One-time setup

```bash
# main env (Stage A + C, tests, tooling)
uv sync --all-extras

# sidecar env for pyRDF2Vec (Python 3.10)
uv python install 3.10
uv venv --python 3.10 envs/pyrdf2vec/.venv
uv pip install --python envs/pyrdf2vec/.venv -r envs/pyrdf2vec/requirements.txt

# sidecar env for owl2vec-star (Python 3.8) — note the two-step, --no-deps install
uv python install 3.8
uv venv --python 3.8 envs/owl2vec/.venv
uv pip install --python envs/owl2vec/.venv -r envs/owl2vec/requirements.txt
uv pip install --python envs/owl2vec/.venv owl2vec-star==0.2.0 --no-deps

# CGO data
uv run python scripts/get_cgo.py        # -> data/cgo/cgo.ttl + data/cgo/imports/
```

## Run the pipeline

```bash
uv run python src/build_ontology.py
uv run python src/build_embeddings.py -m embeddings=rdf2vec,owl2vec   # or one at a time
uv run python src/build_visualization.py
```

Open `data/artifacts/visualization/cgo-v2.4/cgo2vec_embeddings.html` to view the
result offline.

Stage D is separate — it needs the simulator extra and the weather inputs:

```bash
uv sync --extra simdata
uv run python scripts/get_weather.py                          # -> data/weather/
uv run python src/build_simdata.py -m simdata=reference,colder  # -> data/world-sim/
```

## Expected results (cross-check against the feasibility spike)

| Signal | Expected |
|---|---|
| Stage A `stats.json` | 4397 triples, 453 CGO classes, 614 `subClassOf`, 14 individuals |
| Stage B `rdf2vec` | `vectors.npy` shape **662 × 100** |
| Stage B `owl2vec` | `vectors.npy` shape **467 × 100** |
| Stage C structure gap | rdf2vec **≈ +0.41**, owl2vec **≈ +0.33** (subClassOf − random cosine) |

> The spike figures above predate Stage B's `imports` setting, which merges the SOSA,
> SSN and DUL ontologies into the graph before walking. CGO declares seven
> `owl:imports` and nothing used to resolve them, so 81 of the 105 externally
> referenced IRIs reached the walker as bare dead ends. Merging them changes every
> rdf2vec number, in two directions:
>
> | | imports unresolved | imports merged |
> |---|---|---|
> | Structure gap | +0.412 | +0.409 |
> | subClassOf MRR | 0.171 | 0.155 |
> | Mean cosine, 22 channel priors | 0.657 | 0.623 |
> | Effective rank of those priors | 6.2 / 20 | 6.8 / 20 |
> | `cgo:Temperature` ~ `cgo:AbsoluteHumidity` | 0.959 | 0.790 |
>
> The two metric families disagree, and the disagreement is the point. Hierarchy
> retrieval asks whether a concept's vector recovers its own parent; once a concept
> also encodes its position in the upper ontology, that gets slightly harder. The
> channel priors — what the downstream model actually consumes — separate
> substantially. Set `embeddings.imports=[]` to
> reproduce the older artifacts without the resolved imports.

## Configuration knobs

- Select method(s): `embeddings=rdf2vec` / `embeddings=owl2vec` / `-m embeddings=rdf2vec,owl2vec`.
- Change params from the CLI, e.g. `embeddings.params.vector_size=128`.
- Turn import merging off: `embeddings.imports=[]` walks CGO alone. Bump `version` or
  override `embeddings.output_dir` when comparing, or the second run overwrites the first.
- Restrict the comparison: `visualization.methods=[rdf2vec]`.
- Relocate data/logs via `PROJECT_DATA_ROOT` / `PROJECT_LOG_ROOT` (see `configs/local/default.yaml`).

## Extending

Poincaré and KGE (TransE/DistMult/ComplEx/RotatE) drop in as new
`configs/embeddings/<method>.yaml` + a runner class, reading Stage A's
`triples.tsv` / `hierarchy_edges.tsv`. They are out of scope for now.
