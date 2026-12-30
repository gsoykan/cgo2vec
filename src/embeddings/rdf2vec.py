"""RDF2Vec runner — official pyRDF2Vec (predict-idlab) in the py3.10 sidecar.

The heavy lifting (KG + RandomWalker + Word2Vec) happens in
``envs/pyrdf2vec/worker.py``; this class only configures and validates the run.
"""

from src.embeddings.base import SidecarRunner


class RDF2VecRunner(SidecarRunner):
    """Embed CGO with the official pyRDF2Vec random-walk method."""

    method = "rdf2vec"
