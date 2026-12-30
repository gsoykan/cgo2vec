"""Stage B — CGO embeddings.

Turns the CGO ontology into per-concept vectors with the *official* embedding
tools. Because ``pyrdf2vec`` and ``owl2vec-star`` cannot run in this project's
Python 3.13 / numpy 2.x environment, each method runs in a **pinned sidecar
virtualenv** under ``envs/`` (see docs/CGO_PIPELINE.md); the runner classes here
only build the subprocess call, then read and validate the results. No official
embedding library is imported in this package.

Artifact contract (written to ``data/artifacts/embeddings/<method>/<version>/``):

- ``vectors.npy``     float32 matrix ``(n_entities, dim)`` — one row per entity
- ``entities.json``   list of entity IRIs, aligned row-for-row with the matrix
- ``entity_ids.json`` canonical ``entity_id`` per row (joined from Stage A's
                      ``entities.parquet``); ``-1`` if the entity is not in the
                      registry. Written only when a registry is available.
- ``meta.json``       method, params, counts, runtime
- ``job.json``        the exact job spec handed to the sidecar worker

Runners:
- ``base.SidecarRunner``   shared subprocess + validation logic
- ``rdf2vec.RDF2VecRunner`` official pyRDF2Vec (predict-idlab), py3.10 sidecar
- ``owl2vec.OWL2VecRunner`` official owl2vec-star (KRR-Oxford), py3.8 sidecar
"""
