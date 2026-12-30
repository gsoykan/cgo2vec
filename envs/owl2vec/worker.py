"""owl2vec-star sidecar worker (runs in envs/owl2vec/.venv, Python 3.8).

Reads a job.json written by src/embeddings/owl2vec.py and produces the embedding
artifacts (vectors.npy, entities.json, meta.json) with the GENUINE owl2vec-star
pipeline: OntologyProjection (OWL -> enriched RDF projection, rewriting
`A SubClassOf P some B` into a direct edge A --P--> B) -> random walks ->
URI document (walks + Manchester axioms) -> literal/lexical document -> Word2Vec.

The final Word2Vec call uses the gensim-4 API (vector_size/epochs) because
owl2vec-star 0.2.0's bundled CLI calls the removed gensim-3 kwargs (size/iter) and
crashes; everything upstream of training is the authentic owl2vec-star code.

This file is intentionally OUTSIDE the `src` package (sidecar-only imports).
The ontology_path handed in is an imports-stripped RDF/XML file at a plain posix
path (owlready2 >=0.46 loads that on Windows; file:///C:/... fails).

Invoked as:  python worker.py --job <path/to/job.json>
"""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", required=True)
    job = json.loads(Path(parser.parse_args().job).read_text(encoding="utf-8"))

    ontology_path = job["ontology_path"]
    namespace = job["namespace"]
    out = Path(job["output_dir"])
    p = job["params"]
    seed = p["seed"]

    import nltk

    for pkg in ("punkt",):
        try:
            nltk.data.find("tokenizers/{}".format(pkg))
        except LookupError:
            nltk.download(pkg)

    import gensim
    from owl2vec_star.lib.Label import URI_parse, pre_process_words
    from owl2vec_star.lib.Onto_Projection import OntologyProjection, Reasoner
    from owl2vec_star.lib.RDF2Vec_Embed import get_rdf2vec_walks

    print("gensim", gensim.__version__)
    random.seed(seed)
    t0 = time.time()

    print("Loading ontology (owlready2) + projection ...\n ", ontology_path)
    projection = OntologyProjection(
        ontology_path,
        reasoner=Reasoner.STRUCTURAL,
        only_taxonomy=False,
        bidirectional_taxonomy=True,
        include_literals=True,
        avoid_properties=set(),
        additional_preferred_labels_annotations=set(),
        additional_synonyms_annotations=set(),
        memory_reasoner="13351",
    )
    if not getattr(projection, "loadingSuccessful", False):
        raise SystemExit("owlready2 failed to load the ontology (see log above).")

    print("Extracting RDF projection ...")
    projection.extractProjection()
    cache = out / "_cache"
    cache.mkdir(parents=True, exist_ok=True)
    proj_file = cache / "projection.ttl"
    projection.saveProjectionGraph(str(proj_file))

    projection.extractEntityURIs()
    classes = projection.getClassURIs()
    individuals = projection.getIndividualURIs()
    entities = classes.union(individuals)
    cgo_entities = {e for e in entities if str(e).startswith(namespace)}
    print(
        "entities: {} (classes={}, individuals={}, CGO-ns={})".format(
            len(entities), len(classes), len(individuals), len(cgo_entities)
        )
    )

    print("Extracting Manchester-syntax axioms ...")
    projection.createManchesterSyntaxAxioms()
    axiom_sentences = [ax.split() for ax in projection.axioms_manchester]

    print("Indexing annotations ...")
    projection.indexAnnotations()
    uri_label, annotations = {}, []
    for e in entities:
        prefs = projection.entityToPreferredLabels.get(e)
        if prefs:
            uri_label[e] = pre_process_words(words=list(prefs)[0].split())
    for e in entities:
        for v in projection.entityToAllLexicalLabels.get(e, []):
            if v is not None and not (
                e in projection.entityToPreferredLabels
                and v in projection.entityToPreferredLabels[e]
            ):
                annotations.append([e] + v.split())

    print("Generating random walks over the projection ...")
    walks_ = get_rdf2vec_walks(
        onto_file=str(proj_file),
        walker_type="random",
        walk_depth=p["walk_depth"],
        classes=entities,
    )
    walk_sentences = [list(map(str, x)) for x in walks_]
    print("walks: {} for {} seed entities".format(len(walk_sentences), len(entities)))
    URI_Doc = walk_sentences + axiom_sentences

    def label_item(item):
        if item in uri_label:
            return uri_label[item]
        if item.startswith("http://www.w3.org"):
            return [item.split("#")[1].lower()] if "#" in item else [item.rsplit("/", 1)[-1].lower()]
        if item.startswith("http://") or item.startswith("https://"):
            return URI_parse(uri=item)
        return [item.lower()]

    print("Building literal document ...")
    Lit_Doc = []
    for annotation in annotations:
        processed = pre_process_words(annotation[1:])
        if processed:
            Lit_Doc.append(label_item(annotation[0]) + processed)
    for sentence in walk_sentences:
        lit = []
        for item in sentence:
            lit += label_item(item)
        Lit_Doc.append(lit)
    for sentence in axiom_sentences:
        lit = []
        for item in sentence:
            lit += label_item(item)
        Lit_Doc.append(lit)

    all_doc = URI_Doc + Lit_Doc
    print("URI_Doc={} Lit_Doc={} total={}".format(len(URI_Doc), len(Lit_Doc), len(all_doc)))
    random.shuffle(all_doc)

    print("Training Word2Vec (gensim-4 API) ...")
    model = gensim.models.Word2Vec(
        all_doc,
        vector_size=p["embed_size"],
        window=p["window"],
        workers=4,
        sg=1,
        epochs=p["epochs"],
        negative=p["negative"],
        min_count=p["min_count"],
        seed=seed,
    )
    print("vocab:", len(model.wv))

    out.mkdir(parents=True, exist_ok=True)
    model.save(str(out / "word2vec.model"))

    keys, vecs, missing = [], [], 0
    for e in sorted(cgo_entities):
        if e in model.wv:
            keys.append(e)
            vecs.append(model.wv[e])
        else:
            missing += 1
    mat = np.vstack(vecs).astype(np.float32)
    np.save(out / "vectors.npy", mat)
    (out / "entities.json").write_text(json.dumps(keys, indent=2), encoding="utf-8")
    meta = {
        "method": "OWL2Vec* (official owl2vec-star projection+walks+lexical; gensim-4 training)",
        "params": p,
        "n_walk_sentences": len(walk_sentences),
        "n_axiom_sentences": len(axiom_sentences),
        "n_lit_sentences": len(Lit_Doc),
        "vocab_size": len(model.wv),
        "n_entities_embedded": len(keys),
        "n_missing": missing,
        "matrix_shape": list(mat.shape),
        "seconds": round(time.time() - t0, 1),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("[owl2vec] embedded {} CGO entities; matrix {}; {}s -> {}".format(
        len(keys), mat.shape, meta["seconds"], out
    ))


if __name__ == "__main__":
    main()
