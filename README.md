# CGO2Vec

**Does an ontology help a neural network understand a greenhouse?**

CGO2Vec turns the [Common Greenhouse Ontology](https://gitlab.com/ddings/common-greenhouse-ontology)
(CGO) into vectors and gives them to time-series models, so that a model knows what each
sensor channel means. We then test, with strict controls, whether that knowledge improves
predictions of greenhouse climate, missing sensor data and crop yield.

*Gürkan Soykan, Mustafa Abdullah Hakkoz, Serra Talaslı*

> **Status: research in progress.** The pipeline, the controls and the first full set of
> experiments (1,440 training runs) are done. The next experiments are listed in the
> [roadmap](#roadmap). Results can still change.

![How an ontology vector reaches the forecasting model, and the four arms](docs/figures/method.png)

## What we found so far

1. **Ontology vectors improve the forecasts.** On greenhouse sites that the model never saw in
   training, they lower the error by 6.7 % (iTransformer) and 4.8 % (TimeXer) compared with
   the same model without them.
2. **So far, the gain most likely comes from telling the channels apart.** Random vectors, and
   CGO vectors placed on the wrong channels, give about the same gain. We do not see an extra
   benefit from what the ontology says about each channel yet. Our next experiments aim to
   make better use of that knowledge (see the [roadmap](#roadmap)).
3. **The model matters.** iTransformer, TimeXer and PatchTST forecast better with a channel
   vector. DLinear forecasts worse (+4.9 %). GRU and Linear can already learn the same
   information by themselves, and there the vectors make no measurable difference, as expected.
4. **The other tasks agree on content.** In imputation, a channel vector helps PatchTST and
   DLinear but not iTransformer. In yield, the models beat the simple "same as last week"
   forecast (best 11.0 % error against 15.3 %), but no arm is consistently better. In neither
   task does CGO beat the shuffled control reliably.
5. **Less training data does not change the picture.** With 2 to 33 % of the history,
   iTransformer still gains from a channel vector, and CGO still equals the controls. TimeXer
   shows a measurable gain only with the full history.

The second result is the reason for the controls. A comparison of CGO against "no vector"
alone would have credited the whole gain to the ontology.

| Forecast error (RRMSE, %) | Model | Naive | Random | Shuffled | CGO |
|---|---|---|---|---|---|
| Known sites, later period | iTransformer | 11.36 ± 0.18 | 10.87 ± 0.32 | 10.87 ± 0.07 | 10.80 ± 0.21 |
| | TimeXer | 10.86 ± 0.14 | 10.55 ± 0.10 | 10.59 ± 0.13 | 10.55 ± 0.15 |
| Unseen sites | iTransformer | 8.67 ± 0.58 | 8.10 ± 0.59 | 8.12 ± 0.60 | 8.10 ± 0.59 |
| | TimeXer | 8.47 ± 0.60 | 8.09 ± 0.59 | 8.08 ± 0.61 | 8.08 ± 0.60 |

Lower is better. Mean over air temperature, vapour pressure and CO₂, with 95 % confidence
intervals over 5 seeds (known sites) or 5 sites × 5 seeds (unseen sites). CGO is the RDF2Vec
version. The intervals for unseen sites are wide because the sites differ. Paired by site and
seed on the unseen sites (iTransformer, TimeXer), CGO against naive is −6.7 ± 1.0 % and
−4.8 ± 0.6 %, random against naive is −6.9 ± 1.2 % and −4.6 ± 0.8 %, and CGO against shuffled
is −0.1 ± 0.6 % and +0.1 ± 0.5 %.

All tables, contrasts and figures: [RQ results](docs/rq-results-2026-10-23.md).

## How it works

1. **Embed the ontology.** RDF2Vec and OWL2Vec\* turn each CGO concept into a vector. The
   vectors stay frozen.
2. **Map the channels.** A hand-written
   [mapping](configs/mapping/variable_cgo_mapping_v1.1.yaml) links each simulator variable to
   up to four concepts: the observed property, one or two features of interest, and the
   device that controls it.
3. **Add a gated prior.** The concept vectors of a channel are combined, projected and added
   to the model's representation of that channel. A learned gate starts at zero, so every
   model starts out identical to the one without a prior.
4. **Compare four arms.** Naive, random, shuffled and CGO share the model, the data and the
   training settings. Random against naive measures *identity*. CGO against shuffled measures
   *content*.

The exact place where the prior enters differs per model
([details](docs/mapping-v1.1/backbone-prior-routes.md)). Only in iTransformer and TimeXer can
the vector of one channel change the forecast of another, so these two carry the content
question.

## Tasks

| Task | Question | Setup |
|---|---|---|
| **Climate forecast**<br><img src="docs/figures/task_forecast.png" width="260" alt="Forecast task"> | What will the climate be in the next 8 hours? | 16 h of history, 5 min steps, 15 sites, 6 models |
| **Imputation**<br><img src="docs/figures/task_imputation.png" width="260" alt="Imputation task"> | What did a sensor read during an outage? | Hidden 8 h blocks, 20 % missing, 15 sites, 3 of the 6 models so far |
| **Yield**<br><img src="docs/figures/task_yield.png" width="260" alt="Yield task"> | How much fruit will be harvested next week? | One week of history, unseen sites, 8 sites, 6 models |

We ask three research questions on these tasks: does content help beyond identity (RQ1), does
the prior help on an unseen site (RQ2), and does it help when training data is scarce (RQ3)?
The data comes from the GreenLight simulator: season-long tomato crops in a modern greenhouse,
simulated for 15 locations around the world.

## Try it

The steps below need [uv](https://docs.astral.sh/uv/) and work without any project data.

```bash
git clone https://github.com/gsoykan/cgo2vec.git
cd cgo2vec
git submodule update --init TimeSeriesLibrary
uv sync --extra dev --extra tslib

uv run pytest -k "not slow"               # about 2 minutes
```

Do not clone with `--recursive`: the `paper` submodule is private while we write.

**Build the ontology vectors.** The two embedding tools need their own Python environments:

```bash
uv venv --python 3.10 envs/pyrdf2vec/.venv
uv pip install --python envs/pyrdf2vec/.venv -r envs/pyrdf2vec/requirements.txt
uv venv --python 3.8 envs/owl2vec/.venv
uv pip install --python envs/owl2vec/.venv -r envs/owl2vec/requirements.txt
uv pip install --python envs/owl2vec/.venv owl2vec-star==0.2.0 --no-deps

uv run python scripts/get_cgo.py          # download CGO v2.4
uv run python src/build_ontology.py       # extract entities and triples
uv run python src/build_embeddings.py -m embeddings=rdf2vec,owl2vec
uv run python src/build_visualization.py  # interactive map of the concept vectors
```

Then open `data/artifacts/visualization/cgo-v2.4/cgo2vec_embeddings.html` in a browser.

**Train a model.** This step needs the simulated greenhouse data (see [below](#data)):

```bash
uv run python src/train.py experiment=optimized/forecast_itransformer_naive
uv run python src/train.py experiment=optimized/forecast_itransformer_cgo
```

The experiments expect a GPU. Add `trainer=cpu` to run on a processor, which is also needed
for some models on a Mac. The full experiment grid is described in the
[developer guide](docs/DEVELOPMENT.md).

## Data

The simulated data is not in this repository, for two reasons:

- It contains outdoor weather, and the weather files of 8 of the 15 sites have an ASHRAE
  license that does not allow us to pass them on.
- Our fork of the simulator is not public yet. The original
  [GreenLight](https://github.com/davkat1/GreenLight) model is.

The per-run results behind every table are included in
[`docs/results`](docs/results/rq-2026-10-23). If you want to work with the data
or the simulator fork, please open an issue.

## Roadmap

- **Make better use of the ontology.** Study when knowledge about a channel helps a model
  beyond telling the channels apart.
- **Broaden the comparison.** Add further baselines and other sources of prior knowledge.
- **Complete the imputation task.** Cover the same six models as in the other tasks.

## Limitations

- All results come from simulated greenhouses with one crop and one greenhouse design.
- The channel mapping is a draft by the authors and still needs review by an ontology expert.
- With 5 seeds, effects smaller than about 1 to 2 % can go unnoticed on the known sites.

## Repository

| Path | Content |
|---|---|
| `src/` | Ontology, embedding and simulation stages, data loading, models, training |
| `configs/` | Hydra configs: models, experiments, channel mappings |
| `scripts/` | Experiment grid, hyperparameter search, data preparation, analysis |
| `envs/` | Separate environments of the two embedding tools |
| `docs/` | Setup guides, channel mapping, results and figures |
| `tests/` | Test suite |

Good starting points in `docs/`:
[results](docs/rq-results-2026-10-23.md),
[channel mapping](docs/mapping-v1.1/task-channel-mapping.md),
[embedding pipeline](docs/CGO_PIPELINE.md),
[yield task](docs/yield-task.md),
[developer guide](docs/DEVELOPMENT.md).

## Citation

There is no paper yet. Until then, please cite the repository:

```bibtex
@software{cgo2vec2026,
  author = {Soykan, G{\"u}rkan and Hakkoz, Mustafa Abdullah and Talasl{\i}, Serra},
  title  = {{CGO2Vec}: Ontology-derived priors for greenhouse time-series models},
  year   = {2026},
  url    = {https://github.com/gsoykan/cgo2vec}
}
```

## Acknowledgements

CGO2Vec started in the inzva AI Projects programme. The project builds on the
[Common Greenhouse Ontology](https://gitlab.com/ddings/common-greenhouse-ontology),
[GreenLight](https://github.com/davkat1/GreenLight),
[Time-Series-Library](https://github.com/thuml/Time-Series-Library),
[pyRDF2Vec](https://github.com/IBCNServices/pyRDF2Vec),
[OWL2Vec\*](https://github.com/KRR-Oxford/OWL2Vec-Star) and the
[Lightning-Hydra-Template](https://github.com/ashleve/lightning-hydra-template).

## License

The code and documentation are released under the [MIT License](LICENSE). Third-party components
keep their own licenses, see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
