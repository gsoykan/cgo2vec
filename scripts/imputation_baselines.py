"""Is the imputation task measuring anything, or is it measuring arithmetic?

Greenhouse channels are smooth and strongly diurnal, and at 5-minute sampling they barely
move between steps. That makes several classical fills extremely strong, and it makes an
imputation RMSE uninterpretable on its own: a model can post a respectable number while
losing to four lines of numpy. This script establishes, per channel and per regime, the
bar a trained model has to clear before its result means anything.

It fits every baseline on the **training** split, with the exact windowing, channels,
split policy and missingness of a chosen experiment, and scores them on the test split
over the hidden entries only. The masks are the model's own: ``ImputationDataset`` seeds
them from ``(seed, index)``, so iterating the same dataloader reproduces them exactly and
nothing is re-drawn here.

Read the output as three verdicts.

- **Degeneracy.** A channel whose hidden-cell spread is essentially zero is constant over
  the run. Its RMSE is identically zero for everything and its R2 is 0/0.
- **Temporal triviality.** If linear interpolation reaches R2 > 0.99 on a channel, the
  regime is solved by ``np.interp`` there and no model comparison can resolve anything.
  This fires on every channel under ``point`` missingness, which is why that regime is
  reported as a guard rather than as a headline.
- **Cross-channel circularity.** If a lagged ridge on the co-observed channels reaches
  R2 > 0.99, that channel is an algebraic function of its siblings. The claim "the
  ontology helps infer a variate from its relatives" is unfalsifiable there, because the
  work is arithmetic rather than semantics. This is the imputation analogue of the
  ``f(cFruit_last)`` guard in ``scripts/yield_baselines.py``.

The **lagged cross-channel ridge** is the comparator that matters. The hypothesis under
test is that the ontology tells a model which sibling channels to borrow from; the ridge
borrows from all of them with optimal linear weights and no ontology at all. A
CGO-conditioned model that cannot beat it has bought nothing that least squares did not
already have. Reporting both gaps separates two effects: ridge to naive measures
nonlinearity, naive to CGO measures the ontology.

Run::

    uv run python scripts/imputation_baselines.py
    uv run python scripts/imputation_baselines.py --experiment imp_channel_patchtst_naive
    uv run python scripts/imputation_baselines.py --experiment imp_block_patchtst_naive --max-windows 500
"""

import argparse
import json

import numpy as np
import rootutils
import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from omegaconf import open_dict
from sklearn.linear_model import Ridge

ROOT = rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

# Below this coefficient of variation a channel carries no resolvable signal, so R2 is
# meaningless (it divides by a near-zero total sum of squares) and is reported as such.
_DEGENERATE_CV = 1e-3

# A baseline at or above this R2 has solved the channel outright.
_SOLVED = 0.99

# Steps either side used by the lagged ridge. Wide enough to see a diurnal neighbourhood
# at 5-minute sampling without making the design matrix unwieldy.
_LAGS = (-24, -12, -6, -3, 0, 3, 6, 12, 24)


def load_windows(
    experiment: str, max_windows: int | None, overrides: list[str] | None = None
) -> tuple:
    """Materialise train and test windows with the experiment's own masks.

    :param experiment: Experiment config name, e.g. ``imp_itransformer_naive``.
    :param max_windows: Cap on windows per split, or ``None`` for all of them.
    :param overrides: Extra Hydra overrides, e.g. ``["data.block_len=96"]``, so a regime
        can be probed without writing an experiment config for it.
    :return: ``(datamodule, {split: (y, mask, tod)})`` with ``y`` ``(n, N, L)`` truth,
        ``mask`` ``(n, N, L)`` bool where ``True`` is observed, and ``tod`` ``(n, L)``
        the time-of-day bin per step. Everything normalised, exactly as the model sees it.
    :raises SystemExit: If the experiment is not an imputation task.
    """
    with initialize_config_dir(version_base="1.3", config_dir=str(ROOT / "configs")):
        cfg = compose(
            config_name="train.yaml",
            overrides=[f"experiment={experiment}", *(overrides or [])],
        )
        with open_dict(cfg):
            cfg.paths.root_dir = str(ROOT)
        if cfg.data.task != "imputation":
            raise SystemExit(
                f"experiment={experiment} is not an imputation task ({cfg.data.task})"
            )
        dm = instantiate(cfg.data)

    dm.setup()
    bins = max(1, round(86400 / dm.dt_seconds))
    splits = {}
    for name, loader in (("train", dm.train_dataloader()), ("test", dm.test_dataloader())):
        ys, ms, ts, seen = [], [], [], 0
        for batch in loader:
            ys.append(batch["y"])
            ms.append(batch["mask"])
            # The time-of-day bin is recovered from the cyclic features the data layer
            # already emits, so this needs no second pass over the CSV and cannot drift
            # from what the model is shown. time_features puts [sin(tod), cos(tod)] first.
            xt = batch["x_time"]
            angle = torch.atan2(xt[..., 0], xt[..., 1]) % (2 * np.pi)
            ts.append(torch.round(angle / (2 * np.pi) * bins).long() % bins)
            seen += len(batch["y"])
            if max_windows and seen >= max_windows:
                break
        splits[name] = (
            torch.cat(ys).numpy(),
            torch.cat(ms).numpy(),
            torch.cat(ts).numpy(),
        )
    return dm, splits, bins


def fill_interp(x: np.ndarray, obs: np.ndarray) -> np.ndarray:
    """Two-sided linear interpolation per channel; endpoints held, all-missing left NaN.

    :param x: ``(N, L)`` window with hidden entries zeroed.
    :param obs: ``(N, L)`` bool, ``True`` where observed.
    :return: ``(N, L)`` filled window.
    """
    out = x.astype(np.float64, copy=True)
    t = np.arange(x.shape[1])
    for c in range(x.shape[0]):
        o = obs[c]
        if not o.any():
            out[c] = np.nan
        elif not o.all():
            out[c] = np.interp(t, t[o], x[c][o])
    return out


def fill_locf(x: np.ndarray, obs: np.ndarray) -> np.ndarray:
    """Forward fill, with backward fill for a leading gap; all-missing left NaN.

    :param x: ``(N, L)`` window with hidden entries zeroed.
    :param obs: ``(N, L)`` bool, ``True`` where observed.
    :return: ``(N, L)`` filled window.
    """
    out = x.astype(np.float64, copy=True)
    length = x.shape[1]
    for c in range(x.shape[0]):
        o = obs[c]
        if not o.any():
            out[c] = np.nan
            continue
        idx = np.where(o, np.arange(length), 0)
        np.maximum.accumulate(idx, out=idx)
        filled = x[c][idx].astype(np.float64)
        first = int(np.argmax(o))
        filled[:first] = x[c][first]
        out[c] = filled
    return out


def lagged_design(values: np.ndarray, target: int, lags=_LAGS) -> np.ndarray:
    """Stack the other channels at several lags into a regression design.

    Lags are clamped at the window edges rather than dropped, so every timestep of every
    window contributes and the design has no ragged boundary.

    :param values: ``(n, N, L)`` windows.
    :param target: Channel index being predicted, excluded from the regressors.
    :param lags: Offsets in steps.
    :return: ``(n * L, (N - 1) * len(lags))`` design matrix.
    """
    n, n_ch, length = values.shape
    others = [c for c in range(n_ch) if c != target]
    t = np.arange(length)
    blocks = [values[:, others][:, :, np.clip(t + lag, 0, length - 1)] for lag in lags]
    # (n, N-1, L) per lag -> (n * L, (N-1) * n_lags)
    return np.concatenate([b.transpose(0, 2, 1).reshape(n * length, -1) for b in blocks], axis=1)


def calendar(tod: np.ndarray, bins: int) -> np.ndarray:
    """Cyclic time-of-day features, flattened to match :func:`lagged_design`.

    Without these the ridge extrapolates a seasonally drifting channel off a cliff on a
    chronological split: ``tSoOut`` scores R2 = 0.10 with them and far worse without.

    :param tod: ``(n, L)`` time-of-day bin per step.
    :param bins: Number of bins in a day.
    :return: ``(n * L, 2)`` sine and cosine.
    """
    angle = 2 * np.pi * tod.reshape(-1) / bins
    return np.c_[np.sin(angle), np.cos(angle)]


def score(pred: np.ndarray, truth: np.ndarray) -> tuple[float, float]:
    """Return ``(rmse, r2)`` over finite entries, with R2 against the truth's own spread.

    :param pred: Predictions.
    :param truth: Ground truth.
    :return: RMSE and R-squared; ``nan`` when nothing is finite or the truth is constant.
    """
    ok = np.isfinite(pred) & np.isfinite(truth)
    if not ok.any():
        return float("nan"), float("nan")
    p, y = pred[ok], truth[ok]
    rmse = float(np.sqrt(((p - y) ** 2).mean()))
    ss_tot = float(((y - y.mean()) ** 2).sum())
    return rmse, (1.0 - float(((y - p) ** 2).sum()) / ss_tot if ss_tot > 0 else float("nan"))


def main() -> None:
    """Fit every baseline and print the per-channel skill ceiling."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--experiment", default="imp_itransformer_naive", help="experiment config name"
    )
    ap.add_argument("--max-windows", type=int, default=2000, help="cap per split; 0 = all")
    ap.add_argument("--alpha", type=float, default=1.0, help="ridge regularisation")
    ap.add_argument(
        "--out",
        default=None,
        help="also write the per-channel bars as JSON",
    )
    ap.add_argument(
        "overrides",
        nargs="*",
        help="extra Hydra overrides, e.g. data.missing_pattern=point data.block_len=96",
    )
    args = ap.parse_args()

    cap = args.max_windows or None
    dm, splits, bins = load_windows(args.experiment, cap, args.overrides)
    channels = list(dm.channel_names[: dm.n_channels])
    scored = set(dm.scored_channels or channels)
    always = set(dm.hparams.always_observed or ())
    span = {c: float(dm.normalizer.span[dm.normalizer.channels.index(c)]) for c in channels}

    y_tr, _, tod_tr = splits["train"]
    y_te, m_te, tod_te = splits["test"]
    print(f"\nexperiment {args.experiment}")
    print(
        f"  {dm.hparams.missing_pattern} missingness, rate {dm.hparams.missing_rate}"
        + (f", block_len {dm.hparams.block_len}" if dm.hparams.missing_pattern == "block" else "")
    )
    print(
        f"  train {len(y_tr)} windows, test {len(y_te)}   lookback {dm.spec.lookback} steps "
        f"of {dm.dt_seconds:.0f}s   {len(channels)} channels, {len(scored)} scored"
        + (f"   (capped at {cap}/split)" if cap else "")
    )

    # Train-split statistics. y is the untouched truth, so these are fit on complete data.
    train_mean = y_tr.mean(axis=(0, 2))
    diurnal = np.zeros((len(channels), bins))
    flat_tod = np.repeat(tod_tr[:, None, :], len(channels), axis=1)
    for c in range(len(channels)):
        counts = np.bincount(flat_tod[:, c].reshape(-1), minlength=bins)
        sums = np.bincount(
            flat_tod[:, c].reshape(-1), weights=y_tr[:, c].reshape(-1), minlength=bins
        )
        diurnal[c] = np.divide(sums, counts, out=np.full(bins, train_mean[c]), where=counts > 0)

    # Window-local fills, on the test split only: they need the mask, not a fit.
    x_te = np.where(m_te, y_te, 0.0)
    interp = np.stack([fill_interp(x_te[i], m_te[i]) for i in range(len(x_te))])
    locf = np.stack([fill_locf(x_te[i], m_te[i]) for i in range(len(x_te))])

    # The ridges see an interpolation-filled matrix at test time, because their regressors
    # are themselves partly hidden. They are fit on the complete training truth, which is
    # the strongest honest version: a weaker fit would understate the bar.
    #
    # A regressor channel can be hidden outright — under `loco` a different channel goes
    # in every window, under `channel` several do — and interpolation leaves those NaN.
    # The honest substitute is the diurnal mean: it is what a practitioner would know
    # about that channel without observing it, and it keeps the design finite without
    # smuggling in the truth.
    regressors = np.where(
        np.isnan(interp),
        diurnal[np.arange(len(channels))[None, :, None], tod_te[:, None, :]],
        interp,
    )
    cal_tr, cal_te = calendar(tod_tr, bins), calendar(tod_te, bins)
    flat_tr = y_tr.transpose(0, 2, 1).reshape(-1, len(channels))
    interp_flat = regressors.transpose(0, 2, 1).reshape(-1, len(channels))

    rows = []
    for i, name in enumerate(channels):
        hid = ~m_te[:, i]
        truth = y_te[:, i][hid]
        if truth.size == 0:
            rows.append((name, None))
            continue
        sd = float(truth.std())
        cv = sd / max(abs(float(truth.mean())), 1e-12)

        cand = {
            "zero": np.zeros_like(truth),
            "train mean": np.full_like(truth, train_mean[i]),
            "diurnal": diurnal[i][tod_te][hid],
            "LOCF": locf[:, i][hid],
            "interp": interp[:, i][hid],
        }
        others = [c for c in range(len(channels)) if c != i]
        flat_hid = hid.reshape(-1)
        same = Ridge(alpha=args.alpha).fit(flat_tr[:, others], flat_tr[:, i])
        cand["ridge same-t"] = same.predict(interp_flat[:, others])[flat_hid]
        lag_tr = np.hstack([lagged_design(y_tr, i), cal_tr])
        lag_te = np.hstack([lagged_design(regressors, i), cal_te])
        lagged = Ridge(alpha=args.alpha).fit(lag_tr, flat_tr[:, i])
        cand["ridge lagged"] = lagged.predict(lag_te)[flat_hid]

        results = {k: score(v, truth) for k, v in cand.items()}
        rows.append((name, {"sd": sd, "cv": cv, "n": int(hid.sum()), "res": results}))

    order = ["zero", "train mean", "diurnal", "LOCF", "interp", "ridge same-t", "ridge lagged"]
    header = f"  {'channel':11s} {'sd':>7s} {'hidden':>8s}" + "".join(f"{k:>13s}" for k in order)
    print("\nnormalised RMSE over hidden cells (fitted on train, scored on test):")
    print(header)
    print("  " + "-" * (len(header) - 2))
    for name, r in rows:
        if r is None:
            tag = "always observed" if name in always else "never hidden"
            print(f"  {name:11s} {'-':>7s} {'0':>8s}   {tag}")
            continue
        line = f"  {name:11s} {r['sd']:7.4f} {r['n']:8d}"
        best = min((v[0] for v in r["res"].values() if np.isfinite(v[0])), default=np.nan)
        for k in order:
            v = r["res"][k][0]
            mark = "*" if np.isfinite(v) and np.isclose(v, best) else " "
            line += f"{v:12.4f}{mark}" if np.isfinite(v) else f"{'n/a':>12s} "
        print(line + ("" if name in scored else "   (not scored)"))

    print("\nthe bar a trained model must clear, in physical units:")
    print(f"  {'channel':11s} {'best baseline':>14s} {'RMSE':>12s} {'R2':>9s}   verdict")
    print("  " + "-" * 72)
    for name, r in rows:
        if r is None or name not in scored:
            continue
        finite = {k: v for k, v in r["res"].items() if np.isfinite(v[0])}
        best_k = min(finite, key=lambda k: finite[k][0])
        rmse, r2 = finite[best_k]
        verdicts = []
        if r["cv"] < _DEGENERATE_CV:
            verdicts.append("DEGENERATE: constant, nothing to resolve")
        interp_r2 = r["res"]["interp"][1]
        if np.isfinite(interp_r2) and interp_r2 > _SOLVED:
            verdicts.append(f"TEMPORALLY TRIVIAL: linear interpolation R2 = {interp_r2:.4f}")
        lag_r2 = r["res"]["ridge lagged"][1]
        if np.isfinite(lag_r2) and lag_r2 > _SOLVED:
            verdicts.append(f"CIRCULAR: lagged ridge R2 = {lag_r2:.4f}, an algebraic sibling")
        shown = f"{r2:9.4f}" if r["cv"] >= _DEGENERATE_CV else f"{'n/a':>9s}"
        print(
            f"  {name:11s} {best_k:>14s} {rmse * span[name]:12.4g} {shown}   "
            + ("; ".join(verdicts) if verdicts else "usable")
        )

    trivial = [
        n
        for n, r in rows
        if r is not None
        and n in scored
        and np.isfinite(r["res"]["interp"][1])
        and r["res"]["interp"][1] > _SOLVED
    ]
    circular = [
        n
        for n, r in rows
        if r is not None
        and n in scored
        and np.isfinite(r["res"]["ridge lagged"][1])
        and r["res"]["ridge lagged"][1] > _SOLVED
    ]
    print()
    if trivial:
        print(
            f"  WARNING  linear interpolation explains R2 > {_SOLVED} of {trivial} at this gap\n"
            "           length. The regime is temporally trivial there: lengthen block_len,\n"
            "           or use missing_pattern=channel / loco."
        )
    if circular:
        print(
            f"  WARNING  a lagged cross-channel ridge explains R2 > {_SOLVED} of {circular}.\n"
            "           Those channels are algebraic functions of their siblings, so the\n"
            "           ontology claim is unfalsifiable there. Drop them from scored_channels."
        )
    if not trivial and not circular:
        print("  No channel is solved by a classical baseline. Every scored row is usable.")
    print(
        "\n  A model that does not beat the best baseline on a channel has learned nothing\n"
        "  about it, whatever its own R2 says; strike that row from the comparison."
    )

    if args.out:
        # The printed table carries free-text verdicts, so it is not something another
        # script should be parsing. Emit the numbers directly instead.
        payload = {
            "experiment": args.experiment,
            "pattern": str(dm.hparams.missing_pattern),
            "missing_rate": float(dm.hparams.missing_rate),
            "block_len": int(dm.hparams.block_len),
            "n_train_windows": len(y_tr),
            "n_test_windows": len(y_te),
            "scored": sorted(scored),
            "channels": {},
        }
        for name, r in rows:
            if r is None:
                continue
            finite = {k: v for k, v in r["res"].items() if np.isfinite(v[0])}
            best_k = min(finite, key=lambda k: finite[k][0])
            payload["channels"][name] = {
                "sd": r["sd"],
                "n_hidden": r["n"],
                "span": span[name],
                "best_baseline": best_k,
                "best_rmse_physical": finite[best_k][0] * span[name],
                "best_r2": finite[best_k][1],
                "trivial": bool(
                    np.isfinite(r["res"]["interp"][1]) and r["res"]["interp"][1] > _SOLVED
                ),
                "circular": bool(
                    np.isfinite(r["res"]["ridge lagged"][1])
                    and r["res"]["ridge lagged"][1] > _SOLVED
                ),
                "rmse_normalised": {k: v[0] for k, v in r["res"].items()},
                "r2": {k: v[1] for k, v in r["res"].items()},
            }
        out_path = ROOT / args.out
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\n  wrote {out_path}")


if __name__ == "__main__":
    main()
