"""Building blocks composed by :mod:`src.data.greenlight_datamodule`.

Each module owns one concern, so the datamodule is left with only the split policy
and the dataloaders:

- ``channels``       canonical channel sets and the ordering contract
- ``normalization``  fixed-bounds min-max scaling, nothing fit on data
- ``windowing``      window geometry and the flat ``(series, start)`` index
- ``loader``         world-sim CSV to ``(T, N)`` float32
- ``mapping``        variable mapping YAML to concept ids, with coverage
- ``datasets``       ``ForecastDataset`` / ``ImputationDataset`` over a shared base

The dependency order is one-way: ``datasets`` builds on ``loader``,
``normalization`` and ``windowing``; nothing here imports the datamodule.
"""
