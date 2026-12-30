# The yield task: diagnosis and protocol (2026-10-23)

The yield task predicts the mean fruit harvest rate `mcFruitHar` over the next 7 days from
the last 7 days (hourly, 15 sites). In the fast pass it gave RRMSE of 48 to 91 % with
confidence intervals of 20 points, and R2 of minus millions. This note records why, what
changed, and how the task is run and read now. The RQ grid preset is `tuned_rq1_yield`
(`scripts/grid.py`), the report `scripts/yield_report.py`.

## 1. Diagnosis

1. **The models never saw the past harvest.** `YieldDataset` kept the target channel out
   of the inputs (a deliberate "estimate the harvest from the crop state" framing). The
   standard yield-forecasting setup gives the model the past harvest, and it is the
   dominant predictor. Without it the fast-pass models could not reproduce persistence:
   last week's mean gives 23 % RRMSE on the 15-site test windows (19 % on the continuing
   sites); the models gave 48 to 91 %, the level of a constant equal to the training mean
   (88 %).
2. **At seven sites the simulated crop declines or dies in summer.** Where the daily mean
   air temperature exceeds about 28 degC (the reference control setting has no cooling),
   net canopy assimilation turns negative, the LAI falls from 2.6 to below 1.8, and the
   harvest stops. The chronological test window (late July to September) then has zero
   harvest at bei, che, sha, ven, almost zero at tok, and a decline at uru and win, while
   the other eight sites harvest at about 0.21 mg m-2 s-1. The pooled test target is
   bimodal and the collapse never occurs in a training window.

   | site | days 60-120 | 120-180 | 180-240 | 240-300 | 300-350 | late / plateau | min LAI after day 200 | max daily tAir |
   |---|---|---|---|---|---|---|---|---|
   | kir | 0.13 | 0.16 | 0.20 | 0.25 | 0.23 | 1.42 | 2.55 | 23.6 |
   | ark | 0.13 | 0.17 | 0.20 | 0.23 | 0.22 | 1.32 | 2.53 | 25.3 |
   | stp | 0.13 | 0.17 | 0.22 | 0.22 | 0.21 | 1.22 | 2.51 | 25.0 |
   | anc | 0.14 | 0.19 | 0.22 | 0.23 | 0.22 | 1.21 | 2.56 | 24.7 |
   | cal | 0.18 | 0.19 | 0.23 | 0.24 | 0.23 | 1.14 | 2.54 | 26.0 |
   | mos | 0.15 | 0.19 | 0.22 | 0.19 | 0.20 | 1.10 | 2.27 | 26.8 |
   | sam | 0.15 | 0.18 | 0.21 | 0.19 | 0.20 | 1.10 | 2.41 | 26.9 |
   | ams | 0.16 | 0.20 | 0.22 | 0.21 | 0.21 | 1.09 | 2.49 | 26.7 |
   | uru | 0.18 | 0.19 | 0.22 | 0.11 | 0.13 | 0.68 | 1.77 | 30.8 |
   | win | 0.19 | 0.19 | 0.22 | 0.10 | 0.07 | 0.33 | 1.33 | 28.1 |
   | tok | 0.20 | 0.20 | 0.22 | 0.14 | 0.00 | 0.02 | 0.82 | 29.6 |
   | bei, che, sha, ven | 0.17-0.20 | 0.19-0.20 | 0.18-0.22 | 0.03-0.09 | 0.00 | 0.00 | 0.1-0.4 | 29.7-33.3 |

   (daily mean harvest rate in mg m-2 s-1; "plateau" is days 60 to 240)
3. **At the healthy sites the late season is a plateau.** The weekly mean stays within
   0.02 of 0.21 for the last two months, so the chronological test window has almost no
   variance to explain. A tuned run on three healthy sites (iTransformer, 2026-10-22)
   reached 8.0 % RRMSE, the same as a constant equal to the test mean, with a pooled R2 of
   about 0: that is the ceiling of the task on that window, not a model failure.
4. **The logged R2 was an artefact.** `test/r2/<target>` averages per-batch R2 values;
   with one scalar target per window a batch of near-identical targets has no variance
   and its R2 explodes (minus millions). The pooled `test/phys/r2_<target>` replaces it.

## 2. Decisions

- The target stays the weekly mean rate (equal to the weekly cumulative harvest up to a
  constant: kg fresh weight per m2 = mean x 604 800 s x 1.67e-5).
- **The past harvest is an input**: channel set `gt_base_crop_harvest` (28 channels,
  `mcFruitHar` at index 11). `gt_base_crop` (27, no harvest) remains as the crop-state-only
  ablation.
- No known-future-weather input (a model-side change, skipped for now).
- **Only the eight healthy sites** (ams, anc, ark, cal, kir, mos, sam, stp) are in the
  yield task. The criterion is the climate and the crop's survival (daily mean tAir at or
  below 27 degC, LAI above 2.2 all season), not the target's behaviour. The seven other
  seasons are the reference control setting failing in hot climates.
- **Evaluation by held-out site**, not by time: a test season then has its ramp-up (days
  31 to 60), its rising plateau and its end, with the other seven sites in training. Four
  climates are held out in turn: ams (maritime), kir (subarctic), cal (dry continental),
  sam (continental); the validation site is the next healthy site in the data config's
  order.
- **Persistence and skill in every table**: `rrmse_persistence` is last week's mean as
  the forecast; `skill = 1 - RMSE_model / RMSE_persistence` (1 perfect, 0 no better than
  persistence, negative worse).
- **R2 pooled over the split** for every task (`test/phys/r2_<target>`).
- **Metrics per crop stage**, with the stage defined by days since planting:
  establishment (window start before day 60), production (60 to 240), late season
  (after 240). The stage table shows where a model's skill is, and where every forecast
  including persistence sits at the floor.

## 3. Protocol

`tuned_rq1_yield`: the six forecast backbones (iTransformer, TimeXer, PatchTST, DLinear,
GRU, Linear), the six RQ1 cells (naive, random, shuffled, CGO-RDF2Vec, CGO-OWL2Vec*,
CGO-both, every conditioned one under the final prior design), 4 held-out sites, 5 seeds:
720 runs. Each run: the optimized yield experiment
(`configs/experiment/optimized/yield_<model>_<arm>.yaml`, the forecast protocol and
backbone settings carried over; yield was not tuned on its own), hourly, 1-week lookback
and horizon, stride 1, 50 epochs with patience 15, bf16, best-`val/loss` checkpoint.

```
uv run python scripts/run_grid.py --preset tuned_rq1_yield --jobs 4   # four runs at a time
uv run python scripts/collect_grid.py --prefix tuned_rq1_yield
uv run python scripts/yield_report.py --prefix tuned_rq1_yield
```

Every yield run writes `test_windows.csv` into its run directory: one row per test window
with the series index, the window start, and the physical truth, prediction and
persistence. `yield_report.py` reads these for the per-site and per-stage tables; the
collector reads the epoch-level metrics.

## 4. Reading the result

The question is RQ1's: does the ontology's content help beyond a channel identity? As in
the forecast rows, read the backbones by how they handle the prior: iTransformer and
TimeXer can use the content (channels interact); PatchTST and DLinear can use the identity
only; GRU and Linear can absorb the prior, so their six cells must coincide. The three
contrasts are random - naive (identity), CGO - shuffled (content) and the spread of the
controls (noise), paired by seed and held-out site. A model earns its place only with a
skill above zero; a cell's content effect is read on iTransformer and TimeXer.

The fast-pass yield rows (chronological, 15 sites, no past harvest) are superseded by this
protocol and should not be quoted.
