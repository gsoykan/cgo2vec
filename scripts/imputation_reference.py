"""Reference numbers for the tuned imputation runs: RRMSE denominators and interpolation.

The imputation module logs RMSE, NRMSE and the spread per channel on the hidden test
entries, but not the mean absolute truth that RRMSE divides by. This script supplies it,
and the linear-interpolation bar on the same entries, so the slide tables can show
imputation in RRMSE next to a no-learning reference.

For each seed of ``tuned_rq1_imputation`` it loads that run's saved data config (the
masks are seeded from ``(seed, index)``, so the test dataloader reproduces them exactly),
and per scored channel it accumulates over the hidden test entries, in physical units:

- ``mean_abs``: the mean absolute truth, the RRMSE denominator of
  :func:`src.models.metrics.rrmse_per_target`;
- ``sd``: the spread of the truth, which must equal the run's logged ``sd_<channel>``
  (checked, so a mask mismatch fails loudly);
- ``rmse_interp``: two-sided linear interpolation per window
  (:func:`imputation_baselines.fill_interp`). Interpolation is undefined where a channel
  is hidden for the whole window; those entries are left out of its score and counted in
  ``interp_undefined``.

Run::

    uv run python scripts/imputation_reference.py
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rootutils
from hydra.utils import instantiate
from omegaconf import OmegaConf

ROOT = rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)
sys.path.insert(0, str(ROOT / "scripts"))
from imputation_baselines import fill_interp  # noqa: E402

RUN = "logs/grid/tuned_rq1_imputation/imputation/patchtst/naive/none/none/all/full/s{seed}"
OUT = ROOT / "docs/results/rq-2026-10-23/imputation_reference.csv"


def reference(seed: int) -> list[dict]:
    """Score the truth statistics and interpolation on one seed's hidden test entries.

    :param seed: Training seed of the tuned imputation run whose masks are reproduced.
    :return: One row per scored channel.
    """
    run = ROOT / RUN.format(seed=seed)
    cfg = OmegaConf.load(run / ".hydra/config.yaml")
    cfg.paths.root_dir = str(ROOT)
    cfg.paths.data_dir = str(ROOT / "data")
    cfg.data.num_workers = 0
    cfg.data.persistent_workers = False
    cfg.data.pin_memory = False
    dm = instantiate(cfg.data)
    dm.setup()

    names = list(dm.channel_names[: dm.n_channels])
    scored = list(dm.scored_channels)
    idx = [names.index(c) for c in scored]
    norm = dm.normalizer
    lo = np.array([norm.lo[norm.channels.index(c)] for c in scored], dtype=np.float64)
    span = np.array([norm.span[norm.channels.index(c)] for c in scored], dtype=np.float64)

    k = len(scored)
    n, s_abs, s1, s2, sse, undefined = (np.zeros(k) for _ in range(6))
    for batch in dm.test_dataloader():
        y = batch["y"].numpy()[:, idx, :].astype(np.float64)
        observed = batch["mask"].numpy()[:, idx, :].astype(bool)
        filled = np.stack(
            [fill_interp(np.where(observed[i], y[i], 0.0), observed[i]) for i in range(len(y))]
        )
        truth = y * span[None, :, None] + lo[None, :, None]
        interp = filled * span[None, :, None] + lo[None, :, None]
        hidden = ~observed
        ok = hidden & np.isfinite(interp)
        n += hidden.sum(axis=(0, 2))
        s_abs += np.where(hidden, np.abs(truth), 0.0).sum(axis=(0, 2))
        s1 += np.where(hidden, truth, 0.0).sum(axis=(0, 2))
        s2 += np.where(hidden, truth**2, 0.0).sum(axis=(0, 2))
        sse += np.where(ok, (interp - truth) ** 2, 0.0).sum(axis=(0, 2))
        undefined += (hidden & ~ok).sum(axis=(0, 2))

    mean = s1 / n
    sd = np.sqrt(np.maximum(s2 / n - mean**2, 0.0))
    logged = pd.read_csv(next((run / "csv").glob("version_*/metrics.csv")))
    rows = []
    for j, c in enumerate(scored):
        sd_logged = logged[f"test/phys/sd_{c}"].dropna().iloc[-1]
        if not np.isclose(sd[j], sd_logged, rtol=1e-4):
            raise SystemExit(
                f"seed {seed} {c}: sd {sd[j]:.6g} != logged {sd_logged:.6g}; masks differ"
            )
        rmse_interp = float(np.sqrt(sse[j] / (n[j] - undefined[j])))
        rows.append(
            {
                "seed": seed,
                "channel": c,
                "n_hidden": int(n[j]),
                "interp_undefined": int(undefined[j]),
                "mean_abs": s_abs[j] / n[j],
                "sd": sd[j],
                "rmse_interp": rmse_interp,
                "nrmse_interp": rmse_interp / sd[j],
                "rrmse_interp": 100.0 * rmse_interp / (s_abs[j] / n[j]),
            }
        )
    return rows


def main() -> None:
    """Write the per-seed, per-channel reference table."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    table = pd.DataFrame([row for s in args.seeds for row in reference(s)])
    table.to_csv(args.out, index=False)
    print(
        table.groupby("channel")[["mean_abs", "sd", "rrmse_interp", "nrmse_interp"]]
        .mean()
        .round(3)
    )
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
