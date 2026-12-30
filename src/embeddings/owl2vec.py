"""OWL2Vec* runner — official owl2vec-star (KRR-Oxford) in the py3.8 sidecar.

owl2vec-star's ``OntologyProjection`` (via owlready2) is what surfaces CGO's
blank-node restriction axioms as direct edges. owlready2 will try to fetch
``owl:imports`` from the web and mishandles the ``file:///C:/...`` URI on
Windows, so this runner first produces an imports-stripped RDF/XML copy with the
main-env rdflib (port of the spike's ``03_prep_owl2vec_input.py``) and hands the
worker a plain posix path.
"""

from src.embeddings.base import SidecarRunner
from src.utils.pylogger import RankedLogger

log = RankedLogger(__name__, rank_zero_only=True)


class OWL2VecRunner(SidecarRunner):
    """Embed CGO with the official OWL2Vec* projection + walks + lexical docs."""

    method = "owl2vec"

    def _prepare(self) -> str:
        """Strip ``owl:imports`` and serialize RDF/XML for owlready2 to load.

        Runs on top of the base hook, so when imports are configured their content
        is already merged in. Merging the content and dropping the declarations are
        complementary: with the terms present, owlready2 has nothing left to fetch.
        """
        from rdflib import OWL, Graph

        source = super()._prepare()
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        dst = self.cache_dir / "cgo-noimports.owl"

        graph = Graph()
        graph.parse(source, format="turtle")
        removed = 0
        for triple in list(graph.triples((None, OWL.imports, None))):
            graph.remove(triple)
            removed += 1
        graph.serialize(destination=dst.as_posix(), format="xml")
        log.info(f"[owl2vec] stripped {removed} owl:imports -> {dst}")
        # Plain posix path: owlready2 >=0.46 loads this on Windows; file:///C:/ fails.
        return dst.as_posix()
