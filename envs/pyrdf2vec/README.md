# pyRDF2Vec sidecar (Python 3.10)

Official predict-idlab **pyRDF2Vec** for Stage B. Runs `worker.py` (KG +
RandomWalker + Word2Vec) out-of-process from the main env.

## Setup (once)

From the repo root:

```bash
uv python install 3.10
uv venv --python 3.10 envs/pyrdf2vec/.venv
uv pip install --python envs/pyrdf2vec/.venv -r envs/pyrdf2vec/requirements.txt
```

## Run

Normally you don't call this directly — `src/build_embeddings.py` does:

```bash
uv run python src/build_embeddings.py embeddings=rdf2vec
```

Direct invocation (for debugging) takes a job spec written by the runner:

```bash
envs/pyrdf2vec/.venv/Scripts/python.exe envs/pyrdf2vec/worker.py --job <job.json>
```

## Notes

- The 0.2.3 wheel omits dependency metadata, so `gensim`/`rdflib`/`nest_asyncio`/
  `aiohttp`/`requests` are pinned explicitly.
- `worker.py` applies the issue-#76 identity-hash monkeypatch at module level so
  it survives Windows `spawn` multiprocessing workers.
- Expected output on CGO v2.4: a **662 × 100** matrix, ~1 min.
