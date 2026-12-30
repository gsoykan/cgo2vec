"""Is the yield task actually a forecasting problem, or an algebraic identity?

The yield target, ``mcFruitHar``, is the instantaneous fruit harvest rate, and in
GreenLight that rate is computed from the fruit carbon pool ``cFruit`` at the *same*
timestep: a nonparametric 1-D fit of one on the other explains R2 = 0.9999 of it. So if
the aggregation horizon is short enough that ``cFruit`` barely moves across it, a model
does not have to forecast anything — it only has to rediscover that formula from a
channel it was handed. The measured symptom on the earlier 6-hour framing: a 1-D fit on
``cFruit`` alone reached test R2 = 0.9968.

This script closes that hole permanently. It fits, on the **training** split and with the
exact windowing, channels and split policy of a chosen experiment, the strongest possible
one-dimensional predictor of the target from a single input channel at the last lookback
step, and scores it on the test split. Read the output as two checks:

- **Circularity.** If ``cFruit`` (or any crop channel) scores near 1, the horizon is too
  short and the task has collapsed into inverting the simulator. Lengthen it.
- **Degenerate data.** If a pure climate channel like ``tAir`` also scores near 1, the run
  is not being forced — every channel is acting as a clock for one repeated day. That is
  the signature of the defective reference CSV described in
  ``configs/data/greenlight_yield.yaml``; no channel choice fixes it.

A trained model that does not clear the best baseline here has not learned anything, no
matter what its own R2 says. Run::

    uv run python scripts/yield_baselines.py
    uv run python scripts/yield_baselines.py --experiment gru_yield_naive --top 10
"""

import argparse

import numpy as np
import rootutils
import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from omegaconf import open_dict

ROOT = rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

# Below this coefficient of variation the target carries no resolvable signal, so R2 is
# meaningless (it divides by a near-zero total sum of squares) and is reported as such.
_DEGENERATE_CV = 1e-3


def load_split_tails(experiment: str) -> tuple:
    """Materialise the last lookback step of every window, per split.

    Only the final timestep is kept: these are one-dimensional baselines, and holding the
    full week-long lookback for every window would be pure memory for no gain.

    :param experiment: Experiment config name, e.g. ``gru_yield_naive``.
    :return: ``(datamodule, {split: (x_last, y)})`` with ``x_last`` ``(n, N)`` and ``y``
        ``(n,)``, both normalised exactly as the model sees them.
    """
    with initialize_config_dir(version_base="1.3", config_dir=str(ROOT / "configs")):
        cfg = compose(config_name="train.yaml", overrides=[f"experiment={experiment}"])
        with open_dict(cfg):
            cfg.paths.root_dir = str(ROOT)
        if cfg.data.task != "yield":
            raise SystemExit(f"experiment={experiment} is not a yield task ({cfg.data.task})")
        dm = instantiate(cfg.data)

    dm.setup()
    splits = {}
    for name, loader in (("train", dm.train_dataloader()), ("test", dm.test_dataloader())):
        xs, ys = [], []
        for batch in loader:
            xs.append(batch["x"][:, :, -1])  # (B, N) — the last lookback step
            ys.append(batch["y"][:, 0, 0])  # (B,) — one aggregate, one target
        splits[name] = (torch.cat(xs).numpy(), torch.cat(ys).numpy())
    return dm, splits


def fit_1d(x_train: np.ndarray, y_train: np.ndarray, x_eval: np.ndarray) -> np.ndarray:
    """Fit an unconstrained 1-D lookup and evaluate it.

    Duplicate inputs are averaged and the rest linearly interpolated, clamped outside the
    training range. This is deliberately the *strongest* honest 1-D predictor: no
    functional form is assumed, so a low score here means the channel genuinely does not
    determine the target rather than that a linear fit was a bad choice.

    :param x_train: ``(n_train,)`` values of one channel.
    :param y_train: ``(n_train,)`` targets.
    :param x_eval: ``(n_eval,)`` values to predict at.
    :return: ``(n_eval,)`` predictions.
    """
    order = np.argsort(x_train)
    xs, inverse = np.unique(x_train[order], return_inverse=True)
    ys = np.bincount(inverse, weights=y_train[order]) / np.bincount(inverse)
    return np.interp(x_eval, xs, ys)


def r2(pred: np.ndarray, truth: np.ndarray) -> float:
    """Coefficient of determination, pooled over the whole split.

    Pooled, not averaged per batch: a mean of per-batch R2 over 32 scalars is a different
    and much noisier quantity than the split-level figure.

    :param pred: Predictions.
    :param truth: Ground truth.
    :return: R-squared.
    """
    ss_tot = float(((truth - truth.mean()) ** 2).sum())
    return 1.0 - float(((truth - pred) ** 2).sum()) / ss_tot if ss_tot > 0 else float("nan")


def main() -> None:
    """Fit every single-channel baseline and print them worst error first."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--experiment", default="gru_yield_naive", help="experiment config name")
    ap.add_argument("--top", type=int, default=8, help="how many channels to list")
    args = ap.parse_args()

    dm, splits = load_split_tails(args.experiment)
    target = dm.targets[0]
    span = float(dm.normalizer.span[dm.normalizer.channels.index(target)])
    # A mean rate over the horizon becomes a cumulative amount over it.
    to_cumulative = dm.spec.horizon * dm.dt_seconds

    x_tr, y_tr = splits["train"]
    x_te, y_te = splits["test"]
    print(f"\nexperiment {args.experiment}   target {target}")
    print(
        f"train {len(y_tr)} windows, test {len(y_te)}   "
        f"lookback {dm.spec.lookback}, horizon {dm.spec.horizon} steps of {dm.dt_seconds:.0f}s"
    )

    phys_sd = float(y_te.std()) * span
    phys_mean = float(y_te.mean()) * span
    cv = phys_sd / abs(phys_mean) if phys_mean else float("inf")
    print(f"\ntest target: mean {phys_mean:.6g}, sd {phys_sd:.3g} mg m**-2 s**-1  (CV {cv:.2e})")
    if cv < _DEGENERATE_CV:
        print(
            "  ⚠️  The target is effectively constant on the test split. Nothing can be\n"
            "      resolved here and every R2 below is meaningless. This is the defective\n"
            "      reference run — see configs/data/greenlight_yield.yaml."
        )

    rows = [
        ("train mean", "-", *_score(np.full_like(y_te, y_tr.mean()), y_te, span, to_cumulative))
    ]
    for i, name in enumerate(dm.channels):
        pred = fit_1d(x_tr[:, i], y_tr, x_te[:, i])
        rows.append((f"f({name}_last)", name, *_score(pred, y_te, span, to_cumulative)))

    baselines = sorted(rows[1:], key=lambda r: r[2])[: args.top]
    print("\nstrongest single-channel baselines (fitted on train, scored on test):")
    print(f"  {'baseline':24s} {'RMSE rate':>12s} {'RMSE g m**-2':>14s} {'test R2':>12s}")
    for label, _, rmse_rate, rmse_cum, score in [*baselines, rows[0]]:
        shown = f"{score:12.4f}" if cv >= _DEGENERATE_CV else f"{'n/a':>12s}"
        print(f"  {label:24s} {rmse_rate:12.6f} {rmse_cum:14.3f} {shown}")

    best = baselines[0]
    print(
        f"\nA trained model must beat RMSE {best[2]:.6f} mg m**-2 s**-1 "
        f"({best[3]:.3f} g m**-2 per horizon)\nto have learned anything beyond "
        f"`{best[0]}`."
    )
    if cv >= _DEGENERATE_CV and best[4] > 0.99:
        print(
            f"  ⚠️  `{best[1]}` alone explains R2 = {best[4]:.4f} of the target. The task is\n"
            "      circular at this horizon: lengthen it, or drop that channel."
        )


def _score(pred: np.ndarray, truth: np.ndarray, span: float, to_cumulative: float) -> tuple:
    """Return ``(rmse_rate, rmse_cumulative_g, r2)`` for one baseline."""
    rmse_norm = float(np.sqrt(((pred - truth) ** 2).mean()))
    rmse_rate = rmse_norm * span
    return rmse_rate, rmse_rate * to_cumulative / 1000.0, r2(pred, truth)


if __name__ == "__main__":
    main()
