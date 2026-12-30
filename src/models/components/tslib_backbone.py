"""Adapter that makes Time-Series-Library models usable as cgo2vec backbones.

The ``TimeSeriesLibrary/`` submodule is our fork of thuml/Time-Series-Library and
carries reference implementations of 40-odd forecasters. Using them for the baselines
means nobody can argue a baseline was handicapped by our reimplementation, which
matters more for the comparison than any code we would write ourselves.

Three mismatches have to be bridged, all of them here rather than in the
LightningModule, which stays free of any per-model branching:

1. **Layout.** Their models take ``(B, L, N)``; the data layer here is channel first,
   ``(B, N, L)``.
2. **Config.** They take one argparse-style namespace. Hydra configs stay declarative
   and explicit, so the namespace is assembled from named arguments.
3. **Signature.** They take ``(x_enc, x_mark_enc, x_dec, x_mark_dec)``. Only the
   encoder inputs come from our batch, so the decoder inputs are built here.

**Conditioning happens inside the wrapped model, never on the input.** That is a
consequence of measurement. Adding the prior to the raw normalised values leaves nothing
to tie the prior's scale to theirs: on DLinear the prior's RMS grew from 0.5 to 13.5 over
ten epochs against data in [0, 1], and validation RMSE went from 0.68 to 15 degC, in both
an additive and a multiplicative form. ``GRUForecaster`` is stable because it adds a
LayerNorm'd, gated prior to a **learned representation** whose scale the model controls.
So each model in the fork that supports conditioning accepts a ready ``prior`` tensor and
adds it at its own learned site; ``PRIOR_SITES`` records where, and this adapter enforces
the width and normalisation that make the site safe.

The threading follows ExoPrompt (Soykan et al., 2026, Computers and Electronics in
Agriculture 246, 111673): an optional ``prior=None`` keyword on ``forward``, so upstream
call sites and the other tasks are untouched and the fork stays cheap to rebase. One
deliberate difference: ExoPrompt's projector lived inside the fork, whereas the whole conditioning branch here stays in
``OntologyConditioner`` and the fork only accepts and adds a finished tensor. Every
backbone then shares one implementation and one test suite, and each fork edit is a few
lines.
"""

import importlib
import inspect
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

# The fork's own imports are absolute (``from layers.Autoformer_EncDec import ...``), so
# its root has to be importable. Confined to this module: importing any other part of
# the project must not quietly mutate sys.path.
_TSLIB_ROOT = Path(__file__).resolve().parents[3] / "TimeSeriesLibrary"

# The allowed models, and for each the ``configs`` attribute that names the width of the
# prior its fork edit accepts, or ``None`` for a naive-only baseline. Being listed here is
# what makes a model usable at all: the registry is the review gate for the fork.
#
# A site has to be a *learned* representation, so the model can co-adapt its scale to the
# prior. Cross-variate interaction is not required: a channel-independent model with a
# learned embedding (PatchTST) is conditionable, and the prior then acts as channel
# identity. Models with no embedding at all (TiDE, LightTS, ...) have no site short of
# their output, and an output offset can only express a per-channel bias, so they stay
# naive until someone makes the case for a specific site.
PRIOR_SITES: dict[str, str | None] = {
    # Added to the (B, N, pred_len) forecast, the only learned representation DLinear
    # has. Non-absorbable with shared weights, which have no per-channel bias, but it can
    # only carry a per-channel forecast-profile offset; see dlinear_forecaster_cgo.yaml.
    "DLinear": "pred_len",
    # Added to the N variate tokens after the inverted embedding, before cross-variate
    # attention: the GRU's site, and the first backbone where the ontology's relational
    # content has a computation it can change. The time-feature tokens are untouched.
    "iTransformer": "d_model",
    # Added to every patch token of variate n, after the patch embedding and before the
    # encoder. Naive PatchTST folds the variate axis into the batch and shares all
    # weights, so the prior is its *only* source of variate identity: related channels
    # get related processing, which is the ontology acting as soft weight sharing.
    "PatchTST": "d_model",
    # Added to the exogenous variate tokens, before the endogenous stream cross-attends to
    # them, and to the endogenous patch tokens. Used as upstream ships it (features=M).
    "TimeXer": "d_model",
    "TSMixer": None,
    "TiDE": None,
    "SegRNN": None,
    "LightTS": None,
    "FreTS": None,
    "TimesNet": None,
    # Its DataEmbedding (fork) accepts the prior: each channel's row, weighted by that
    # channel's value, is added to the per-timestep token. The value embedding is a Conv1d
    # with a free weight vector per channel, so this folds into those weights; read the
    # pair like the GRU's, an optimisation effect rather than added capability.
    "Transformer": "d_model",
    "Informer": None,
    # Added to every segment token of variate n, after the positional embedding and before
    # pre_norm. Kept for a consistent naive/CGO pair on every backbone, but read it like
    # the GRU's: Crossformer already owns a free per-variate embedding (enc_pos_embedding,
    # shape (1, N, seg, d_model)), so this prior folds into that parameter exactly
    # (verified to 1e-6 in test_forecasting.py). Any gap is an optimisation effect, not
    # added capability. Naive Crossformer is already the counterpart of patchtst_ctrl.
    "Crossformer": "d_model",
    "FiLM": None,
    "Reformer": None,
    "PAttn": None,
}

# Sites whose width is task dependent. Imputation reconstructs the lookback rather than a
# horizon: their heads become ``nn.Linear(d_model, seq_len)``, and DLinear goes further and
# sets ``self.pred_len = configs.seq_len`` in its own constructor. Sites named ``d_model``
# are unaffected, so only the one entry moves.
_SITE_BY_TASK: dict[str, dict[str, str]] = {"imputation": {"DLinear": "seq_len"}}


def prior_site(model_name: str, task_name: str) -> str | None:
    """Return the ``configs`` attribute naming the width of a model's prior site.

    :param model_name: A key of :data:`PRIOR_SITES`.
    :param task_name: Their ``configs.task_name``, e.g. ``imputation``.
    :return: The attribute name, or ``None`` for a naive-only baseline.
    """
    site = PRIOR_SITES[model_name]
    if site is None:
        return None
    return _SITE_BY_TASK.get(task_name, {}).get(model_name, site)


def _ensure_importable() -> None:
    """Put the submodule on the path, failing loudly if it was never checked out.

    :raises FileNotFoundError: If the submodule directory is missing or empty, which
        is what a clone without ``--recursive`` looks like.
    """
    if not (_TSLIB_ROOT / "models").is_dir():
        raise FileNotFoundError(
            f"The Time-Series-Library submodule is missing at {_TSLIB_ROOT}. "
            "Run: git submodule update --init --recursive"
        )
    if str(_TSLIB_ROOT) not in sys.path:
        sys.path.insert(0, str(_TSLIB_ROOT))


def load_tslib_model_class(name: str) -> type[nn.Module]:
    """Resolve an allowed ``TimeSeriesLibrary/models/<name>.py`` to its ``Model`` class.

    Resolved by import rather than by a match statement, so adding a baseline is a
    registry entry and a config, never a code branch.

    :param name: Module name under their ``models/``, e.g. ``DLinear``.
    :return: The ``Model`` class.
    :raises ValueError: If the model is not in :data:`PRIOR_SITES`.
    """
    if name not in PRIOR_SITES:
        raise ValueError(
            f"{name!r} is not an allowed Time-Series-Library model. Allowed: "
            f"{', '.join(sorted(PRIOR_SITES))}. Add it to PRIOR_SITES in "
            f"{Path(__file__).name} once its conditioning site has been decided."
        )
    _ensure_importable()
    return importlib.import_module(f"models.{name}").Model


# Their time-feature embedding sizes itself from ``freq`` via this table, so ``freq``
# must describe **how many time features we pass**, not how often the data is sampled.
# Reading it as a sampling rate is a trap: our 5-minute data looks like ``t``, but ``t``
# means five features and the data layer emits four, which fails as an opaque matmul
# shape error deep inside their embedding.
_FREQ_FOR_N_FEATURES = {4: "h", 5: "t", 6: "s", 1: "a", 2: "w", 3: "d"}


def freq_code_for(n_time_features: int) -> str:
    """Pick the ``freq`` code whose expected feature count matches ours.

    :param n_time_features: Number of time features the data layer emits.
    :return: The matching code for their ``TimeFeatureEmbedding``.
    :raises ValueError: If no code expects that many features.
    """
    if n_time_features not in _FREQ_FOR_N_FEATURES:
        raise ValueError(
            f"No Time-Series-Library freq code expects {n_time_features} time features. "
            f"Supported counts: {sorted(_FREQ_FOR_N_FEATURES)}."
        )
    return _FREQ_FOR_N_FEATURES[n_time_features]


class TSLibBackbone(nn.Module):
    """Wrap a Time-Series-Library forecaster in the cgo2vec backbone contract."""

    #: Their ``configs.task_name``, and the method their ``forward`` dispatches to for it.
    #: A subclass overrides both to speak a different task; everything else is shared.
    TASK_NAME = "long_term_forecast"
    TASK_METHOD = "forecast"

    def __init__(
        self,
        model_name: str,
        num_channels: int,
        target_indices: list[int],
        lookback: int,
        horizon: int,
        label_len: int = 0,
        n_time_features: int = 0,
        conditioner: nn.Module | None = None,
        output_conditioner: nn.Module | None = None,
        model_kwargs: dict | None = None,
        **tslib_config,
    ) -> None:
        """Build the wrapped model.

        :param model_name: A key of :data:`PRIOR_SITES`.
        :param num_channels: Channel count, their ``enc_in``/``dec_in``/``c_out``.
        :param target_indices: Which channels to return, applied to their output.
        :param label_len: Length of the teacher-forcing prefix in the decoder input.
            Their models expect ``label_len + horizon`` steps; the prefix is filled
            from the tail of the lookback rather than left as zeros.
        :param conditioner: ``None`` for the naive baseline. Otherwise an
            :class:`~src.models.components.ontology_conditioner.OntologyConditioner`
            whose ``out_dim`` equals the width of the model's prior site.
        :param output_conditioner: ``None``, or a second conditioner whose prior is added
            to every channel's forecast ``(B, N, pred_len)`` after the wrapped model. Its
            ``out_dim`` equals their ``pred_len``. It works with or without ``conditioner``.
        :param model_kwargs: Extra keyword arguments for their constructor, e.g.
            ``{"individual": false}`` for DLinear.
        :param tslib_config: Any further attribute their model reads off ``configs``,
            such as ``d_model`` or ``n_heads``. Passed through verbatim.
        :raises ValueError: If the model has no conditioning site, or the conditioner
            does not fit it.
        :raises RuntimeError: If the registry says the model accepts a prior but the
            checked-out fork does not, i.e. the submodule is behind.
        """
        super().__init__()
        self.model_name = model_name
        self.num_channels = num_channels
        self.target_indices = list(target_indices)
        self.lookback = lookback
        self.horizon = horizon
        self.label_len = label_len
        self.n_time_features = n_time_features

        # Their models read plain attributes off a namespace, so give them one whose
        # names match ours where they overlap.
        defaults = {
            "task_name": self.TASK_NAME,
            "seq_len": lookback,
            "pred_len": horizon,
            "label_len": label_len,
            "enc_in": num_channels,
            "dec_in": num_channels,
            "c_out": num_channels,
            "moving_avg": 25,
            "embed": "timeF" if n_time_features else "fixed",
            "freq": freq_code_for(n_time_features) if n_time_features else "h",
            "dropout": 0.1,
            "activation": "gelu",
            "output_attention": False,
            "num_class": 0,
        }
        self.configs = SimpleNamespace(**(defaults | dict(tslib_config)))
        self.net = load_tslib_model_class(model_name)(self.configs, **(model_kwargs or {}))

        if conditioner is not None:
            self._check_conditioner_fits(conditioner)
        self.conditioner = conditioner
        if output_conditioner is not None:
            self._check_output_conditioner_fits(output_conditioner)
        self.output_conditioner = output_conditioner

    def _check_conditioner_fits(self, conditioner: nn.Module) -> None:
        """Refuse any conditioner the model's site cannot take safely.

        :raises ValueError: No site, wrong width, or no scale control.
        :raises RuntimeError: The fork is behind the registry.
        """
        site = prior_site(self.model_name, self.TASK_NAME)
        if site is None:
            raise ValueError(
                f"{self.model_name} is a naive-only baseline: it has no conditioning "
                "site in the fork. Use conditioner=null, or add a site to PRIOR_SITES "
                "together with the fork edit."
            )

        expected = getattr(self.configs, site)
        if conditioner.out_dim != expected:
            raise ValueError(
                f"conditioner.out_dim ({conditioner.out_dim}) must equal {site} "
                f"({expected}) so the prior can be added at {self.model_name}'s site. "
                f"Set model.net.conditioner.out_dim={expected}."
            )

        # The two properties that kept the GRU's prior at RMS 0.2 while an input-side
        # prior ran to 13.5: wide enough to normalise, and actually normalised.
        if conditioner.out_dim < 2 or not isinstance(
            getattr(conditioner, "norm", None), nn.LayerNorm
        ):
            raise ValueError(
                "A prior injected into a Time-Series-Library model must be at least 2 "
                "wide and LayerNorm'd, or nothing controls its scale relative to the "
                "representation it is added to. Set conditioner.layer_norm=true."
            )

        if "prior" not in inspect.signature(self.net.forward).parameters:
            raise RuntimeError(
                f"The fork's {self.model_name}.forward does not accept prior=, but "
                "PRIOR_SITES says it should. The TimeSeriesLibrary submodule is behind: "
                "run git submodule update --init --recursive."
            )

        # `forward` taking prior= is not enough: it dispatches per task, and a model can
        # accept the keyword for forecasting while dropping it on the floor for another
        # task. Without this check an aware imputation config would pass the gate and
        # silently train a naive model.
        task_fn = getattr(self.net, self.TASK_METHOD, None)
        if task_fn is not None and "prior" not in inspect.signature(task_fn).parameters:
            raise RuntimeError(
                f"The fork's {self.model_name}.{self.TASK_METHOD} does not accept prior=, "
                "but PRIOR_SITES says it should. The TimeSeriesLibrary submodule is "
                "behind: run git submodule update --init --recursive."
            )

    def _check_output_conditioner_fits(self, conditioner: nn.Module) -> None:
        """Refuse an output conditioner that does not fit the forecast it is added to.

        :raises ValueError: Wrong width, no scale control, or a shuffled control.
        """
        if conditioner.out_dim != self.configs.pred_len:
            raise ValueError(
                f"output_conditioner.out_dim ({conditioner.out_dim}) must equal pred_len "
                f"({self.configs.pred_len}): its prior is added to every forecast step. "
                f"Set model.net.output_conditioner.out_dim={self.configs.pred_len}."
            )
        if conditioner.out_dim < 2 or not isinstance(
            getattr(conditioner, "norm", None), nn.LayerNorm
        ):
            raise ValueError(
                "The output prior must be at least 2 wide and LayerNorm'd, like every other "
                "prior site. Set output_conditioner.layer_norm=true."
            )
        # NOTE: every channel's forecast takes the channel's own prior. The shuffled control
        # permutes the input branch only.
        if getattr(conditioner, "shuffle_seed", None) is not None:
            raise ValueError(
                "output_conditioner.shuffle_seed must be null: the output branch always "
                "takes each channel's own prior. Shuffle the input conditioner instead."
            )

    @property
    def is_ontology_aware(self) -> bool:
        """Whether a conditioning branch is attached, at the input or at the output."""
        return self.conditioner is not None or self.output_conditioner is not None

    @staticmethod
    def _require_ids(concept_ids: torch.Tensor | None) -> torch.Tensor:
        """The concept ids an ontology-aware model needs.

        :raises ValueError: If they are missing.
        """
        if concept_ids is None:
            raise ValueError(
                "This model is ontology-aware but received no concept_ids. "
                "Set data.mapping_path and data.registry_path, or use a config "
                "with net.conditioner=null for the naive baseline."
            )
        return concept_ids

    def _prior(self, concept_ids: torch.Tensor | None) -> dict[str, torch.Tensor]:
        """Build the ``prior=`` keyword for the wrapped model, or none at all.

        :param concept_ids: ``(N, R)`` ids, required when a conditioner is present.
        :return: ``{"prior": (N, out_dim)}``, or ``{}`` for the naive baseline.
        :raises ValueError: If the model is ontology-aware but got no concept ids.
        """
        if self.conditioner is None:
            return {}
        # (N, out_dim). The fork model broadcasts it over the batch at its own
        # site; the input is never touched.
        return {"prior": self.conditioner(self._require_ids(concept_ids))}

    def forward(
        self,
        x: torch.Tensor,
        x_time: torch.Tensor | None = None,
        y_time: torch.Tensor | None = None,
        concept_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Forecast the target channels over the horizon.

        :param x: ``(B, N, L)`` normalised lookback window.
        :param x_time: ``(B, L, F)`` time features, their ``x_mark_enc``.
        :param y_time: ``(B, H, F)`` future time features, their ``x_mark_dec``.
        :param concept_ids: ``(N, R)`` ids, required when a conditioner is present.
        :return: ``(B, M, H)`` forecast.
        :raises ValueError: If the input shape or the conditioning inputs do not match.
        """
        return self._run(x, x_time, y_time, concept_ids)[:, self.target_indices]

    def _run(
        self,
        x: torch.Tensor,
        x_time: torch.Tensor | None = None,
        y_time: torch.Tensor | None = None,
        concept_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run the wrapped model over every channel: ``(B, N, L)`` -> ``(B, N, H)``."""
        b, n, seq_len = x.shape
        if (n, seq_len) != (self.num_channels, self.lookback):
            raise ValueError(
                f"Expected (N={self.num_channels}, L={self.lookback}), got ({n}, {seq_len})"
            )

        extra = self._prior(concept_ids)

        x_enc = x.transpose(1, 2)  # (B, L, N)

        # Decoder input: the label prefix is real history, the horizon is zeros. Slicing
        # it from anything that contains future values would leak the target.
        # Sized by their pred_len, not self.horizon: the yield regressor keeps horizon=1
        # for the module contract while the wrapped model forecasts readout_horizon steps.
        x_dec = torch.zeros(
            b, self.label_len + self.configs.pred_len, n, dtype=x_enc.dtype, device=x_enc.device
        )
        if self.label_len > 0:
            x_dec[:, : self.label_len] = x_enc[:, -self.label_len :]

        x_mark_dec = None
        if y_time is not None and self.label_len > 0 and x_time is not None:
            x_mark_dec = torch.cat([x_time[:, -self.label_len :], y_time], dim=1)
        elif y_time is not None:
            x_mark_dec = y_time

        out = self.net(x_enc, x_time, x_dec, x_mark_dec, **extra).transpose(1, 2)  # (B, N, H)
        if self.output_conditioner is not None:
            # (N, H), broadcast over the batch: each channel's forecast gets its own prior.
            out = out + self.output_conditioner(self._require_ids(concept_ids))
        return out


class TSLibYieldRegressor(TSLibBackbone):
    """Wrap a Time-Series-Library forecaster in the cgo2vec **yield** contract.

    Yield asks for one number per window (the mean harvest rate over the coming week),
    and its target ``mcFruitHar`` is a *target-only* channel: index 27 past the 27
    inputs, so it is not among the channels their forecaster emits and the base class's
    ``[:, target_indices]`` slice would fail. This sibling keeps the wrapped model as a
    short-horizon forecaster over every input channel (``readout_horizon`` steps, their
    ``pred_len``) and adds one linear readout from that ``(N, readout_horizon)`` map to
    the ``M`` targets, so the GRU's ``horizon: 1`` yield framing is available to every
    TSLib backbone with the same conditioning site and the same naive/CGO pairing.

    DLinear's prior site is ``pred_len``, so a DLinear yield conditioner has
    ``out_dim: ${model.net.readout_horizon}``; the ``d_model`` sites are unaffected.
    """

    def __init__(
        self,
        model_name: str,
        num_channels: int,
        target_indices: list[int],
        lookback: int,
        horizon: int = 1,
        readout_horizon: int = 8,
        **kwargs,
    ) -> None:
        """Build the wrapped model plus the readout.

        :param target_indices: Indices of the ``M`` targets in the datamodule's channel
            list (target-only channels sit past the inputs), checked by
            ``ForecastingModule.setup`` like every other backbone's.
        :param horizon: Values per target the readout emits; 1 for the aggregate.
        :param readout_horizon: Their ``pred_len``; at least 2 so DLinear's prior site
            can be LayerNorm'd.
        """
        if readout_horizon < 2:
            raise ValueError("readout_horizon must be at least 2 (DLinear's prior site width).")
        super().__init__(
            model_name,
            num_channels,
            target_indices=[],
            lookback=lookback,
            horizon=readout_horizon,
            **kwargs,
        )
        self.target_indices = list(target_indices)
        self.horizon = horizon
        self.readout_horizon = readout_horizon
        self.readout = nn.Linear(num_channels * readout_horizon, len(self.target_indices) * horizon)

    def forward(
        self,
        x: torch.Tensor,
        x_time: torch.Tensor | None = None,
        y_time: torch.Tensor | None = None,
        concept_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Predict ``(B, M, horizon)`` aggregates from the lookback window."""
        if y_time is not None and y_time.shape[1] != self.readout_horizon:
            # The data layer's y_time spans the aggregated week; the wrapped forecaster
            # only wants its own pred_len of decoder marks.
            y_time = y_time[:, : self.readout_horizon]
            if y_time.shape[1] < self.readout_horizon:
                pad = self.readout_horizon - y_time.shape[1]
                y_time = torch.cat([y_time, y_time[:, -1:].expand(-1, pad, -1)], dim=1)
        feats = self._run(x, x_time, y_time, concept_ids).flatten(1)  # (B, N*readout)
        return self.readout(feats).view(x.shape[0], len(self.target_indices), self.horizon)


class TSLibImputer(TSLibBackbone):
    """Wrap a Time-Series-Library model in the cgo2vec **imputation** contract.

    The three mismatches :class:`TSLibBackbone` bridges are bridged the same way here.
    Two more belong to the task rather than to any model, which is why this is a sibling
    class and not a branch inside one ``forward``:

    4. **Mask.** The data layer emits ``(B, N, L)`` bool where ``True`` means observed.
       Their models want ``(B, L, N)`` float where ``1`` means *remained*. Those are the
       **same polarity** — only the layout and the dtype change. Inverting it here would
       train every model on the complement of the intended missingness, silently, so the
       conversion is one line and a test pins it.
    5. **Output.** Imputation reconstructs every input channel over the lookback, so
       there is no target subset to slice and the result is ``(B, N, L)``.

    ``configs.pred_len`` is forced to **0**, which is what their own imputation scripts
    pass (``--pred_len 0``) and what the heads expect: every imputation head is
    ``seq_len`` wide, and TimesNet reads ``seq_len + pred_len`` when it reshapes by
    detected period, where a non-zero ``pred_len`` raises a shape error. ``horizon`` stays
    in the signature so an imputation config can carry ``horizon: ${data.horizon}`` like
    every other experiment config, but it never reaches their namespace.

    **hidden_fill** decides what the fork sees at the hidden positions. The fork's
    imputation paths re-zero them (``masked_fill(mask == 0, 0)``) and use the mask only
    for observed-only normalisation statistics — the mask never reaches the embedding as
    a signal, and a filled input would be silently wiped. So the non-default modes hand
    the fork an **all-observed mask** and carry the missingness in-band instead:

    - ``zero`` (default): upstream-faithful. Hidden entries are 0 in min-max space —
      which is a legitimate physical value (``iGlob`` is 0 half of every day, 0 in
      ``tAir`` is -20 °C), the confound the other two modes are ablations against.
    - ``learned``: a per-channel learned scalar replaces the zeros, so "missing" gets a
      value the model can tell apart from data. Initialised at zero, so the arm starts
      numerically at the zero-fill input.
    - ``keep``: trust ``x`` as the dataset filled it (``data.fill=interp``) — the same
      information diet the classical bar's ridge gets.

    ``ImputationModule.setup`` refuses mismatched ``data.fill``/``hidden_fill`` pairs.
    The loss always uses the batch's true mask; only what the fork sees changes here.
    """

    TASK_NAME = "imputation"
    TASK_METHOD = "imputation"

    #: What the model may carry at hidden positions; see the class docstring.
    HIDDEN_FILLS = ("zero", "learned", "keep")

    def __init__(
        self,
        model_name: str,
        num_channels: int,
        lookback: int,
        horizon: int = 1,
        hidden_fill: str = "zero",
        **kwargs,
    ) -> None:
        """Build the wrapped model; see :class:`TSLibBackbone` for the shared arguments.

        :param horizon: Accepted and ignored, so imputation experiment configs keep the
            same shape as the forecasting ones. Their ``pred_len`` is always 0.
        :param hidden_fill: ``zero``, ``learned`` or ``keep``; see the class docstring.
        :raises ValueError: If ``target_indices`` is passed, the model has no
            imputation path in the fork, or ``hidden_fill`` is unknown.
        """
        if hidden_fill not in self.HIDDEN_FILLS:
            raise ValueError(
                f"hidden_fill must be one of {self.HIDDEN_FILLS}, got {hidden_fill!r}"
            )
        if kwargs.get("output_conditioner") is not None:
            raise ValueError(
                "TSLibImputer has no forecast to add an output prior to. "
                "Set model.net.output_conditioner=null."
            )
        if "target_indices" in kwargs:
            raise ValueError(
                "TSLibImputer reconstructs every input channel, so it takes no "
                "target_indices. Remove it from the config: left in, **tslib_config "
                "would swallow it into their namespace and it would be silently ignored."
            )
        # Checked on the class, before construction: a model with no imputation path may
        # also fail to build under task_name="imputation" (TimeXer reads configs.features,
        # which only its forecasting configs set), and that error says nothing useful.
        if not hasattr(load_tslib_model_class(model_name), "imputation"):
            raise ValueError(
                f"{model_name} has no imputation() path in the fork, so it cannot be an "
                "imputer: its forward returns None for this task. TimeXer is the known "
                "case. Use a model that implements it, e.g. iTransformer, PatchTST, "
                "Crossformer, DLinear or TimesNet."
            )
        super().__init__(
            model_name,
            num_channels,
            target_indices=[],
            lookback=lookback,
            horizon=0,
            **kwargs,
        )
        self.horizon = horizon
        self.hidden_fill = hidden_fill
        if hidden_fill == "learned":
            self.missing_value = nn.Parameter(torch.zeros(num_channels))

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
        x_time: torch.Tensor | None = None,
        concept_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Reconstruct the whole lookback window.

        :param x: ``(B, N, L)`` normalised window, hidden entries zero-filled.
        :param mask: ``(B, N, L)`` bool, ``True`` where the entry was observed.
        :param x_time: ``(B, L, F)`` time features, their ``x_mark_enc``.
        :param concept_ids: ``(N, R)`` ids, required when a conditioner is present.
        :return: ``(B, N, L)`` reconstruction over every input channel.
        :raises ValueError: If the input shapes or the conditioning inputs do not match.
        """
        _, n, seq_len = x.shape
        if (n, seq_len) != (self.num_channels, self.lookback):
            raise ValueError(
                f"Expected (N={self.num_channels}, L={self.lookback}), got ({n}, {seq_len})"
            )
        if mask.shape != x.shape:
            raise ValueError(
                f"mask {tuple(mask.shape)} must have the same shape as x {tuple(x.shape)}"
            )

        extra = self._prior(concept_ids)
        if self.hidden_fill == "learned":
            x = torch.where(mask, x, self.missing_value[None, :, None].to(x.dtype))
        x_enc = x.transpose(1, 2)  # (B, L, N)
        if self.hidden_fill == "zero":
            # Same polarity, different layout and dtype: True/1 both mean "observed".
            mask_tsl = mask.transpose(1, 2).to(x_enc.dtype)
        else:
            # 'learned'/'keep' carry the missingness in-band, so the fork must not
            # re-zero the filled entries: it is told everything is observed.
            mask_tsl = torch.ones_like(x_enc)
        out = self.net(x_enc, x_time, None, None, mask_tsl, **extra)  # (B, L, N)
        return out.transpose(1, 2)
