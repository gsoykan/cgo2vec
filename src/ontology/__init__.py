"""Stage A — CGO ontology processing.

Parses the Common Greenhouse Ontology (CGO) and emits the canonical
knowledge-graph artifacts that every downstream embedding method consumes.
This is pure ``rdflib`` / ``owlready2`` processing — not a training loop.

Artifact contract (written to ``data/artifacts/ontology/<version>/``):

- ``entities.parquet``       entity registry: ``entity_id`` (canonical int),
                             ``iri``, ``local_name``, ``kind``
                             (class / individual / object_property /
                             data_property / annotation_property),
                             ``label``, ``comment``, ``definition``
- ``triples.tsv``            ``(head, relation, tail)`` KG triples — the input
                             to RDF2Vec / OWL2Vec* / KGE
- ``hierarchy_edges.tsv``    ``subClassOf`` / ``partOf`` / ``hasPart`` edges
                             only — the input to Poincaré
- ``relations.txt``          relation vocabulary
- ``stats.json``             sanity-check counts (entities, triples, depth,
                             connectivity)
- ``provenance.json``        source hash, config, seed, git sha

The canonical ``iri -> entity_id`` mapping produced here is shared across all
embedding methods so downstream joins are trivial.

Sub-steps live in sibling modules:
- ``loader``    load the CGO source into an rdflib graph (+ optional reasoning)
- ``extract``   derive entities, triples and hierarchy edges from the graph
- ``artifacts`` write the standardized artifact set + provenance record
- ``pipeline``  the ``OntologyBuilder`` runner wiring the above together
"""
