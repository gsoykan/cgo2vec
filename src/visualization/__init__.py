"""Stage C — CGO embedding visualization & comparison.

Consumes Stage A (``entities.parquet``, ``hierarchy_edges.tsv``) and Stage B
(``vectors.npy``, ``entities.json`` per method) and produces, under
``data/artifacts/visualization/<version>/``:

- ``comparison_report.json`` nearest-neighbour queries + the ``subClassOf``-vs-
                             random structure test, per method
- ``compare_2d.png``         side-by-side 2D t-SNE, coloured by top-level CGO
                             category (one panel per method)
- ``cgo2vec_embeddings.html`` a self-contained (offline) report with the figure
                             embedded as base64 and the headline numbers

Sub-modules:
- ``compare``   nearest neighbours + structure test  (port of spike 05)
- ``plot``      side-by-side t-SNE figure             (port of spike 06)
- ``artifact``  self-contained HTML                   (port of spike 07)
- ``pipeline``  ``VisualizationBuilder`` orchestrating the three
"""
