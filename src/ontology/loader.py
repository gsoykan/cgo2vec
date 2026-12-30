"""Load the CGO source into an in-memory RDF graph.

Reads a CGO ``.owl`` / ``.ttl`` / ``.rdf`` / ``.nt`` file and, optionally,
materializes inferred triples (RDFS/OWL-RL closure) so the class hierarchy is
complete before extraction.

Tooling: ``rdflib`` for parsing, optional ``owlrl`` for inference. The
``owl:imports`` closure is *not* resolved — CGO is embedded standalone for this
pipeline.
"""

from pathlib import Path

from rdflib import Graph
from rdflib.util import guess_format

from src.utils.pylogger import RankedLogger

log = RankedLogger(__name__, rank_zero_only=True)


def load_graph(source_path: str, *, materialize_inference: bool = False) -> Graph:
    """Load CGO into an RDF graph, optionally materializing inferred triples.

    :param source_path: Path to the CGO ontology file.
    :param materialize_inference: Whether to run RDFS/OWL-RL closure.
    :return: The loaded ``rdflib.Graph``.
    """
    path = Path(source_path)
    if not path.is_file():
        raise FileNotFoundError(f"CGO source not found: {path}")

    fmt = guess_format(path.name) or "turtle"
    graph = Graph()
    log.info(f"Parsing {path.name} as {fmt} (owl:imports NOT resolved)...")
    graph.parse(path.as_posix(), format=fmt)
    log.info(f"Loaded {len(graph)} triples")

    if materialize_inference:
        from owlrl import DeductiveClosure, RDFS_OWLRL_Semantics

        before = len(graph)
        log.info("Materializing RDFS/OWL-RL closure...")
        DeductiveClosure(RDFS_OWLRL_Semantics).expand(graph)
        log.info(f"Closure added {len(graph) - before} triples ({len(graph)} total)")

    return graph
