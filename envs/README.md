# Sidecar environments (Stage B — embeddings)

The official embedding tools cannot run in the main project env (Python 3.13 /
numpy 2.x):

- **`owl2vec-star`** declares `python_requires >=3.7,<3.9`.
- **`pyrdf2vec==0.2.3`** needs `numpy 1.x` and an old `rdflib`.

So each method runs in its own **pinned virtualenv** here, created with `uv`. The
Hydra stage (`src/build_embeddings.py`) shells out to the right venv's
`worker.py` with a small `job.json`, then reads the resulting `vectors.npy` /
`entities.json` / `meta.json` back into `data/artifacts/embeddings/<method>/`.

| Dir | Python | Tool | Runner |
|---|---|---|---|
| `pyrdf2vec/` | 3.10 | official pyRDF2Vec (predict-idlab) | `src/embeddings/rdf2vec.py` |
| `owl2vec/` | 3.8 | official owl2vec-star (KRR-Oxford) | `src/embeddings/owl2vec.py` |

Each dir ships `requirements.txt` (frozen pins from the feasibility spike) +
`worker.py` (the adapted spike script) + a `README.md` with the exact setup
commands. The `.venv/` dirs are gitignored; the specs are tracked.

`uv`'s isolated venvs also sidestep the user-site-shadowing blocker the spike
hit — no `--ignore-installed` gymnastics needed. Setup is a one-time step; see
each dir's README or `docs/CGO_PIPELINE.md`.
