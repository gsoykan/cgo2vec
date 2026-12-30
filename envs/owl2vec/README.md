# owl2vec-star sidecar (Python 3.8)

Official KRR-Oxford **owl2vec-star** for Stage B. Runs `worker.py`
(OntologyProjection + walks + lexical docs + Word2Vec) out-of-process.

## Setup (once)

From the repo root. Note the **two-step** install: deps first, then
owl2vec-star with `--no-deps` (its metadata pins a broken old stack):

```bash
uv python install 3.8
uv venv --python 3.8 envs/owl2vec/.venv
uv pip install --python envs/owl2vec/.venv -r envs/owl2vec/requirements.txt
uv pip install --python envs/owl2vec/.venv owl2vec-star==0.2.0 --no-deps
```

First run downloads the NLTK `punkt` tokenizer (needs network once).

## Run

```bash
uv run python src/build_embeddings.py embeddings=owl2vec
```

The runner (`src/embeddings/owl2vec.py`) first strips `owl:imports` from
`cgo.ttl` into an RDF/XML file under the output `_cache/` and hands the worker a
plain posix path (owlready2 >=0.46 loads that on Windows; `file:///C:/...`
fails).

## Notes

- owlready2 pinned to **0.46**: 0.25 crashes on CGO's integer RDF lists, and 0.51
  did not build cleanly on 3.8.
- The final Word2Vec call uses the gensim-4 API on purpose (the bundled CLI's
  gensim-3 kwargs crash).
- Expected output on CGO v2.4: a **467 × 100** matrix, ~1.5 min. Java is not
  required (`Reasoner.STRUCTURAL`).
