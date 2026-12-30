"""Derive the canonical KG artifacts from a loaded RDF graph.

Produces the entity registry (with a stable ``iri -> entity_id`` map), the
``(head, relation, tail)`` triple set, the hierarchy edge list, and the
sanity-check stats, applying the relation-name normalization declared in the
stage config.
"""

from collections import Counter

import pandas as pd
from rdflib import OWL, RDF, RDFS, Graph, Literal, URIRef
from rdflib.namespace import SKOS

# Priority order for assigning a single ``kind`` when an entity is typed as
# several things (punning). Properties win over class/individual.
_KIND_BY_TYPE: list[tuple[URIRef, str]] = [
    (OWL.ObjectProperty, "object_property"),
    (OWL.DatatypeProperty, "data_property"),
    (OWL.AnnotationProperty, "annotation_property"),
    (OWL.Class, "class"),
    (OWL.NamedIndividual, "individual"),
]

ENTITY_COLUMNS = ["entity_id", "iri", "local_name", "kind", "label", "comment", "definition"]


def local_name(iri: str) -> str:
    """Return the local name of an IRI (after the last ``#`` or ``/``)."""
    return iri.rsplit("#", 1)[-1].rsplit("/", 1)[-1]


def _pick_text(graph: Graph, subj: URIRef, preds: list[URIRef], lang: str = "en") -> str | None:
    """Return a literal for ``subj`` from ``preds``, preferring language ``lang``."""
    fallback: str | None = None
    for pred in preds:
        for obj in graph.objects(subj, pred):
            if not isinstance(obj, Literal):
                continue
            if obj.language == lang:
                return str(obj)
            if fallback is None:
                fallback = str(obj)
    return fallback


def build_entity_registry(graph: Graph, namespace: str) -> pd.DataFrame:
    """Extract entities with their kind and lexical fields (label/comment/def).

    :param graph: A loaded RDF graph.
    :param namespace: The ontology namespace prefix to keep (e.g. the CGO IRI base).
    :return: The entity registry (one row per entity) with canonical ``entity_id``.
    """
    kind_of: dict[URIRef, str] = {}
    for rdf_type, kind in _KIND_BY_TYPE:
        for subj in graph.subjects(RDF.type, rdf_type):
            if not isinstance(subj, URIRef) or not str(subj).startswith(namespace):
                continue
            kind_of.setdefault(subj, kind)  # first (highest-priority) type wins

    rows = []
    for iri in sorted(kind_of, key=str):
        rows.append(
            {
                "iri": str(iri),
                "local_name": local_name(str(iri)),
                "kind": kind_of[iri],
                "label": _pick_text(graph, iri, [RDFS.label, SKOS.prefLabel]),
                "comment": _pick_text(graph, iri, [RDFS.comment]),
                "definition": _pick_text(graph, iri, [SKOS.definition]),
            }
        )

    registry = pd.DataFrame(rows, columns=[c for c in ENTITY_COLUMNS if c != "entity_id"])
    registry.insert(0, "entity_id", range(len(registry)))
    return registry


def build_triples(
    graph: Graph, registry: pd.DataFrame, *, relation_map: dict[str, str], namespace: str
) -> tuple[pd.DataFrame, list[str]]:
    """Extract ``(head, relation, tail)`` triples among registry entities.

    Keeps only edges whose head and tail are both entities in the registry
    (blank-node-mediated restriction axioms are intentionally left to
    OWL2Vec*'s projection, which reads the raw ontology). Predicate IRIs/local
    names are normalized through ``relation_map`` when present.

    :param graph: A loaded RDF graph.
    :param registry: The entity registry from :func:`build_entity_registry`.
    :param relation_map: Map of predicate IRI or local name to a short relation.
    :param namespace: The ontology namespace prefix (unused filter hook, kept for parity).
    :return: ``(triples_df[head, relation, tail], sorted_relation_vocab)``.
    """
    entities = set(registry["iri"])
    rows = []
    relations: set[str] = set()
    for s, p, o in graph:
        if not (isinstance(s, URIRef) and isinstance(o, URIRef)):
            continue
        sh, oh = str(s), str(o)
        if sh not in entities or oh not in entities:
            continue
        p_str = str(p)
        rel = relation_map.get(p_str) or relation_map.get(local_name(p_str)) or local_name(p_str)
        relations.add(rel)
        rows.append({"head": sh, "relation": rel, "tail": oh})

    triples = pd.DataFrame(rows, columns=["head", "relation", "tail"]).drop_duplicates()
    return triples, sorted(relations)


def build_hierarchy_edges(triples: pd.DataFrame, hierarchy_relations: list[str]) -> pd.DataFrame:
    """Extract ``subClassOf`` / ``partOf`` / ``hasPart`` edges for Poincaré.

    :param triples: The triple set from :func:`build_triples` (normalized relations).
    :param hierarchy_relations: Relation names treated as hierarchy edges.
    :return: Edge list ``[child, parent, relation]`` (``child`` is-a ``parent``).
    """
    wanted = set(hierarchy_relations)
    edges = triples[triples["relation"].isin(wanted)].copy()
    edges = edges.rename(columns={"head": "child", "tail": "parent"})
    return edges[["child", "parent", "relation"]].reset_index(drop=True)


def build_stats(
    graph: Graph,
    registry: pd.DataFrame,
    triples: pd.DataFrame,
    hierarchy: pd.DataFrame,
    namespace: str,
) -> dict:
    """Compute sanity-check statistics (mirrors the feasibility-spike report).

    :param graph: The loaded RDF graph.
    :param registry: The entity registry.
    :param triples: The triple set.
    :param hierarchy: The hierarchy edge list.
    :param namespace: The ontology namespace prefix.
    :return: A JSON-serializable stats dict.
    """

    def count_type(t: URIRef) -> int:
        return sum(1 for _ in graph.subjects(RDF.type, t))

    def count_edges(p: URIRef) -> int:
        return sum(1 for _ in graph.triples((None, p, None)))

    cgo_classes = {
        c
        for c in graph.subjects(RDF.type, OWL.Class)
        if isinstance(c, URIRef) and str(c).startswith(namespace)
    }
    labeled = set(graph.subjects(RDFS.label, None)) | set(graph.subjects(SKOS.prefLabel, None))

    return {
        "namespace": namespace,
        "total_triples": len(graph),
        "type_counts": {
            "owl:Class": count_type(OWL.Class),
            "owl:ObjectProperty": count_type(OWL.ObjectProperty),
            "owl:DatatypeProperty": count_type(OWL.DatatypeProperty),
            "owl:AnnotationProperty": count_type(OWL.AnnotationProperty),
            "owl:NamedIndividual": count_type(OWL.NamedIndividual),
            "owl:Restriction": count_type(OWL.Restriction),
        },
        "edge_counts": {
            "rdfs:subClassOf": count_edges(RDFS.subClassOf),
            "rdf:type": count_edges(RDF.type),
            "rdfs:subPropertyOf": count_edges(RDFS.subPropertyOf),
            "rdfs:domain": count_edges(RDFS.domain),
            "rdfs:range": count_edges(RDFS.range),
        },
        "registry": {
            "n_entities": len(registry),
            "by_kind": {k: int(v) for k, v in Counter(registry["kind"]).items()},
            "labeled_classes": sum(1 for c in cgo_classes if c in labeled),
            "total_classes_ns": len(cgo_classes),
        },
        "artifacts": {
            "n_triples": len(triples),
            "n_relations": int(triples["relation"].nunique()) if len(triples) else 0,
            "n_hierarchy_edges": len(hierarchy),
        },
    }
