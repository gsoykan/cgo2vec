"""pyRDF2Vec sidecar worker (runs in envs/pyrdf2vec/.venv, Python 3.10).

Reads a job.json written by src/embeddings/base.py and produces the embedding
artifacts (vectors.npy, entities.json, meta.json) with the OFFICIAL predict-idlab
pyRDF2Vec: KG (local Turtle) + RandomWalker + Word2Vec via RDF2VecTransformer.

This file is intentionally OUTSIDE the `src` package: it imports libraries that
exist only in this sidecar, and must not be collected by the main env / pytest.

Invoked as:  python worker.py --job <path/to/job.json>
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

# --- pyRDF2Vec issue #76 workaround (MODULE level, on purpose) ---------------
# KG / SPARQLConnector are unhashable (attrs eq=True -> __hash__=None) yet appear
# inside cachetools cache keys during walk extraction -> "unhashable type: 'KG'".
# extract() always uses multiprocessing.Pool; on Windows 'spawn' each worker
# re-imports THIS file, so the patch must be at module scope to reach them.
from pyrdf2vec.connectors import SPARQLConnector as _SC
from pyrdf2vec.graphs import KG as _KG

_KG.__hash__ = lambda self: id(self)
_SC.__hash__ = lambda self: id(self)
# -----------------------------------------------------------------------------


def cgo_seed_entities(ontology_path, namespace):
    """CGO classes + object/data properties + individuals that are graph subjects."""
    import rdflib
    from rdflib import OWL, RDF, URIRef

    g = rdflib.Graph()
    g.parse(ontology_path, format="turtle")

    def typed(t):
        return [
            str(x)
            for x in g.subjects(RDF.type, t)
            if isinstance(x, URIRef) and str(x).startswith(namespace)
        ]

    ents = sorted(
        set(typed(OWL.Class))
        | set(typed(OWL.ObjectProperty))
        | set(typed(OWL.DatatypeProperty))
        | set(typed(OWL.NamedIndividual))
    )
    subjects = {str(s) for s in g.subjects()}
    return [e for e in ents if e in subjects]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", required=True)
    job = json.loads(Path(parser.parse_args().job).read_text(encoding="utf-8"))

    ontology_path = job["ontology_path"]
    namespace = job["namespace"]
    out = Path(job["output_dir"])
    p = job["params"]

    import pyrdf2vec
    import rdflib
    from pyrdf2vec import RDF2VecTransformer
    from pyrdf2vec.embedders import Word2Vec
    from pyrdf2vec.graphs import KG
    from pyrdf2vec.walkers import RandomWalker

    print("pyrdf2vec", pyrdf2vec.__version__, "| rdflib", rdflib.__version__)
    t0 = time.time()

    entities = job.get("seed_entities") or cgo_seed_entities(ontology_path, namespace)
    print(f"entities: {len(entities)} CGO classes/properties/individuals")

    # Dropped before the graph is built, so these edges never enter a walk. See
    # configs/embeddings/rdf2vec.yaml for why label/comment predicates are in here.
    skip_predicates = set(p.get("skip_predicates") or [])
    if skip_predicates:
        print(f"skip_predicates: dropping {len(skip_predicates)} predicate(s) before walking")

    kg = KG(ontology_path, skip_predicates=skip_predicates)
    walker = RandomWalker(
        max_depth=p["max_depth"],
        max_walks=p["max_walks"],
        n_jobs=1,
        with_reverse=False,
        random_state=p["seed"],
    )
    transformer = RDF2VecTransformer(
        Word2Vec(epochs=p["epochs"], vector_size=p["vector_size"], window=p["window"], sg=p["sg"]),
        walkers=[walker],
        verbose=1,
    )

    print("fit_transform (walks + Word2Vec) ...")
    embeddings, _literals = transformer.fit_transform(kg, entities)
    mat = np.asarray(embeddings, dtype=np.float32)
    seconds = round(time.time() - t0, 1)
    print(f"embeddings matrix: {mat.shape} in {seconds}s")

    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "vectors.npy", mat)
    (out / "entities.json").write_text(json.dumps(entities, indent=2), encoding="utf-8")
    meta = {
        "method": "OFFICIAL pyRDF2Vec (predict-idlab) RandomWalker + Word2Vec",
        "library_version": pyrdf2vec.__version__,
        "params": p,
        "n_entities": len(entities),
        "matrix_shape": list(mat.shape),
        "seconds": seconds,
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[pyrdf2vec] wrote vectors.npy / entities.json / meta.json -> {out}")


if __name__ == "__main__":
    main()
