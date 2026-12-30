# RQ results, tuned presets (2026-10-23)

Six cells per backbone (naive, random, shuffled, CGO-RDF2Vec, CGO-OWL2Vec*, CGO-both; every conditioned cell under the all-together prior design), the optimized protocol, five seeds. Run on a GPU cluster on 2026-10-23: 1 438 runs, none failed, about 110 GPU hours. CSVs in `docs/results/rq-2026-10-23/`, figures in `docs/figures/rq/`. Every ± in the cell tables is a 95 % t interval of the mean over the seeds (over 4 held-out sites x 5 seeds for yield); the CSVs carry the sd as well. Contrasts are paired by seed (and held-out site where there is one): negative = the first cell better, in % of the second cell's mean, with a 95 % t interval.

## RQ1 forecast: 15 sites pooled, chronological (`tuned_rq1`, 180 runs)

Test RRMSE in % per target and the mean of the three, mean ± 95 % interval over 5 seeds. Backbones by prior handling: A iTransformer, TimeXer (cross-channel); B PatchTST, DLinear (identity only); C GRU, Linear (absorbable controls).

| model | target | naive | random | shuffled | CGO-RDF2Vec | CGO-OWL2Vec* | CGO-both |
|---|---|---|---|---|---|---|---|
| iTransformer | tAir | 6.42 ± 0.10 | 6.31 ± 0.39 | 6.20 ± 0.07 | 6.25 ± 0.38 | 6.20 ± 0.04 | 6.19 ± 0.25 |
| iTransformer | vpAir | 10.65 ± 0.21 | 10.29 ± 0.26 | 10.34 ± 0.06 | 10.28 ± 0.20 | 10.28 ± 0.24 | 10.29 ± 0.12 |
| iTransformer | co2Air | 17.01 ± 0.40 | 16.02 ± 0.34 | 16.07 ± 0.20 | 15.88 ± 0.24 | 15.94 ± 0.38 | 16.01 ± 0.29 |
| iTransformer | mean of 3 | 11.36 ± 0.18 | 10.87 ± 0.32 | 10.87 ± 0.07 | 10.80 ± 0.21 | 10.81 ± 0.20 | 10.83 ± 0.18 |
| TimeXer | tAir | 6.12 ± 0.20 | 6.03 ± 0.12 | 6.01 ± 0.05 | 5.98 ± 0.21 | 6.06 ± 0.36 | 6.02 ± 0.24 |
| TimeXer | vpAir | 10.18 ± 0.12 | 10.08 ± 0.12 | 10.07 ± 0.09 | 10.07 ± 0.15 | 10.06 ± 0.16 | 10.06 ± 0.11 |
| TimeXer | co2Air | 16.29 ± 0.23 | 15.55 ± 0.16 | 15.69 ± 0.32 | 15.61 ± 0.15 | 15.60 ± 0.21 | 15.56 ± 0.24 |
| TimeXer | mean of 3 | 10.86 ± 0.14 | 10.55 ± 0.10 | 10.59 ± 0.13 | 10.55 ± 0.15 | 10.57 ± 0.16 | 10.55 ± 0.16 |
| PatchTST | tAir | 6.77 ± 0.16 | 6.30 ± 0.08 | 6.23 ± 0.04 | 6.36 ± 0.21 | 6.41 ± 0.17 | 6.31 ± 0.07 |
| PatchTST | vpAir | 10.76 ± 0.04 | 10.61 ± 0.10 | 10.59 ± 0.05 | 10.64 ± 0.07 | 10.66 ± 0.08 | 10.60 ± 0.08 |
| PatchTST | co2Air | 18.68 ± 0.20 | 18.20 ± 0.16 | 18.15 ± 0.22 | 18.22 ± 0.17 | 18.20 ± 0.08 | 18.39 ± 0.17 |
| PatchTST | mean of 3 | 12.07 ± 0.07 | 11.70 ± 0.09 | 11.66 ± 0.08 | 11.74 ± 0.12 | 11.76 ± 0.07 | 11.76 ± 0.06 |
| DLinear | tAir | 8.19 ± 0.02 | 8.89 ± 0.21 | 8.77 ± 0.29 | 8.88 ± 0.23 | 8.82 ± 0.21 | 8.89 ± 0.23 |
| DLinear | vpAir | 12.44 ± 0.01 | 12.68 ± 0.17 | 12.64 ± 0.17 | 12.68 ± 0.17 | 12.67 ± 0.17 | 12.68 ± 0.17 |
| DLinear | co2Air | 19.83 ± 0.01 | 20.63 ± 1.09 | 20.61 ± 1.10 | 20.63 ± 1.10 | 20.65 ± 1.14 | 20.62 ± 1.10 |
| DLinear | mean of 3 | 13.49 ± 0.01 | 14.07 ± 0.35 | 14.01 ± 0.34 | 14.06 ± 0.35 | 14.05 ± 0.35 | 14.06 ± 0.34 |
| GRU | tAir | 7.05 ± 0.66 | 7.23 ± 0.42 | 6.74 ± 0.56 | 6.80 ± 0.50 | 6.91 ± 0.56 | 6.92 ± 0.32 |
| GRU | vpAir | 12.07 ± 1.59 | 12.17 ± 0.43 | 12.34 ± 0.91 | 12.33 ± 0.91 | 11.83 ± 0.99 | 11.73 ± 2.05 |
| GRU | co2Air | 14.29 ± 0.57 | 14.41 ± 0.56 | 14.26 ± 0.53 | 14.43 ± 0.41 | 14.38 ± 0.44 | 14.36 ± 0.39 |
| GRU | mean of 3 | 11.14 ± 0.49 | 11.27 ± 0.24 | 11.12 ± 0.37 | 11.19 ± 0.30 | 11.04 ± 0.44 | 11.00 ± 0.67 |
| Linear | tAir | 5.83 ± 0.14 | 5.96 ± 0.13 | 5.94 ± 0.11 | 6.01 ± 0.25 | 5.89 ± 0.08 | 5.90 ± 0.09 |
| Linear | vpAir | 12.13 ± 0.10 | 12.16 ± 0.18 | 12.17 ± 0.19 | 12.23 ± 0.29 | 12.21 ± 0.19 | 12.07 ± 0.07 |
| Linear | co2Air | 16.99 ± 0.07 | 17.04 ± 0.15 | 17.02 ± 0.08 | 17.18 ± 0.25 | 17.03 ± 0.13 | 17.03 ± 0.07 |
| Linear | mean of 3 | 11.65 ± 0.06 | 11.72 ± 0.12 | 11.71 ± 0.09 | 11.81 ± 0.22 | 11.71 ± 0.11 | 11.67 ± 0.04 |

![](figures/rq/rq1_forecast_targets.png)

![](figures/rq/rq1_forecast_cells.png)

Contrasts per target, and the mean of the three per-target relative changes of each pair:

| model | contrast | pairs | tAir (% ± CI95) | vpAir (% ± CI95) | co2Air (% ± CI95) | mean of 3 (% ± CI95) | p (t), mean of 3 | wins, mean of 3 |
|---|---|---|---|---|---|---|---|---|
| DLinear | identity: random - naive | 5 | +8.6 ± 2.7 | +1.9 ± 1.3 | +4.1 ± 5.4 | +4.9 ± 1.6 | 0.001 | 0/5 |
| DLinear | content: CGO-RDF2Vec - shuffled | 5 | +1.3 ± 2.7 | +0.3 ± 0.5 | +0.1 ± 0.2 | +0.6 ± 1.0 | 0.191 | 2/5 |
| DLinear | CGO-RDF2Vec - random | 5 | -0.2 ± 0.5 | -0.0 ± 0.1 | -0.0 ± 0.1 | -0.1 ± 0.2 | 0.390 | 4/5 |
| GRU | identity: random - naive | 5 | +2.8 ± 6.0 | +1.8 ± 15.4 | +0.9 ± 5.1 | +1.8 ± 6.1 | 0.452 | 2/5 |
| GRU | content: CGO-RDF2Vec - shuffled | 5 | +1.0 ± 2.3 | -0.0 ± 6.9 | +1.2 ± 1.7 | +0.7 ± 2.6 | 0.486 | 3/5 |
| GRU | CGO-RDF2Vec - random | 5 | -5.8 ± 6.1 | +1.5 ± 10.6 | +0.2 ± 1.7 | -1.4 ± 3.0 | 0.271 | 4/5 |
| iTransformer | identity: random - naive | 5 | -1.6 ± 5.4 | -3.4 ± 2.6 | -5.8 ± 3.8 | -3.6 ± 3.7 | 0.053 | 5/5 |
| iTransformer | content: CGO-RDF2Vec - shuffled | 5 | +0.7 ± 5.6 | -0.6 ± 1.9 | -1.2 ± 2.1 | -0.3 ± 2.2 | 0.694 | 3/5 |
| iTransformer | CGO-RDF2Vec - random | 5 | -0.9 ± 8.7 | -0.1 ± 2.8 | -0.8 ± 3.4 | -0.6 ± 4.6 | 0.740 | 3/5 |
| Linear | identity: random - naive | 5 | +2.2 ± 3.8 | +0.2 ± 2.2 | +0.3 ± 0.8 | +0.9 ± 1.7 | 0.203 | 1/5 |
| Linear | content: CGO-RDF2Vec - shuffled | 5 | +1.2 ± 4.1 | +0.6 ± 3.1 | +0.9 ± 1.4 | +0.9 ± 2.7 | 0.408 | 2/5 |
| Linear | CGO-RDF2Vec - random | 5 | +0.8 ± 5.1 | +0.6 ± 2.3 | +0.8 ± 1.7 | +0.7 ± 2.8 | 0.514 | 2/5 |
| PatchTST | identity: random - naive | 5 | -7.0 ± 3.0 | -1.4 ± 0.9 | -2.6 ± 1.0 | -3.6 ± 1.1 | 0.001 | 5/5 |
| PatchTST | content: CGO-RDF2Vec - shuffled | 5 | +2.1 ± 3.1 | +0.5 ± 0.8 | +0.4 ± 1.3 | +1.0 ± 1.4 | 0.110 | 1/5 |
| PatchTST | CGO-RDF2Vec - random | 5 | +1.0 ± 2.7 | +0.2 ± 1.2 | +0.1 ± 0.9 | +0.5 ± 0.9 | 0.220 | 1/5 |
| TimeXer | identity: random - naive | 5 | -1.4 ± 3.7 | -1.0 ± 1.1 | -4.6 ± 1.3 | -2.3 ± 1.0 | 0.004 | 5/5 |
| TimeXer | content: CGO-RDF2Vec - shuffled | 5 | -0.6 ± 2.6 | +0.0 ± 1.1 | -0.5 ± 1.7 | -0.3 ± 1.0 | 0.387 | 3/5 |
| TimeXer | CGO-RDF2Vec - random | 5 | -0.9 ± 3.2 | -0.1 ± 1.1 | +0.4 ± 0.5 | -0.2 ± 0.9 | 0.599 | 2/5 |

## RQ1 imputation: 20 % missing, 15 sites pooled (`tuned_rq1_imputation`, 90 runs)

Scored NRMSE, mean ± 95 % interval over 5 seeds. Three backbones only: the repo has no TimeXer or GRU imputer and the Linear imputer has no conditioner, so imputation has no absorbable control row yet (open item, 2026-10-23).

| model | naive | random | shuffled | CGO-RDF2Vec | CGO-OWL2Vec* | CGO-both |
|---|---|---|---|---|---|---|
| DLinear | 1.697 ± 0.011 | 1.353 ± 0.018 | 1.369 ± 0.048 | 1.365 ± 0.054 | 1.368 ± 0.051 | 1.351 ± 0.023 |
| iTransformer | 0.870 ± 0.022 | 0.871 ± 0.025 | 0.858 ± 0.045 | 0.865 ± 0.022 | 0.882 ± 0.087 | 0.851 ± 0.037 |
| PatchTST | 0.642 ± 0.010 | 0.593 ± 0.009 | 0.590 ± 0.005 | 0.591 ± 0.004 | 0.590 ± 0.007 | 0.592 ± 0.003 |

![](figures/rq/rq1_imputation_cells.png)

| model | contrast | pairs | % of reference | CI95 ± | p (t) | p (Wilcoxon) | wins |
|---|---|---|---|---|---|---|---|
| DLinear | identity: random - naive | 5 | -20.3 | 1.2 | 0.000 | 0.062 | 5/5 |
| DLinear | content: CGO-RDF2Vec - shuffled | 5 | -0.3 | 0.6 | 0.266 | 0.312 | 4/5 |
| DLinear | CGO-RDF2Vec - random | 5 | +0.9 | 2.8 | 0.430 | 0.438 | 1/5 |
| iTransformer | identity: random - naive | 5 | +0.2 | 4.2 | 0.913 | 0.625 | 4/5 |
| iTransformer | content: CGO-RDF2Vec - shuffled | 5 | +0.9 | 3.3 | 0.472 | 0.438 | 1/5 |
| iTransformer | CGO-RDF2Vec - random | 5 | -0.7 | 3.2 | 0.591 | 0.812 | 2/5 |
| PatchTST | identity: random - naive | 5 | -7.6 | 2.3 | 0.001 | 0.062 | 5/5 |
| PatchTST | content: CGO-RDF2Vec - shuffled | 5 | +0.2 | 0.9 | 0.610 | 0.812 | 2/5 |
| PatchTST | CGO-RDF2Vec - random | 5 | -0.4 | 1.0 | 0.378 | 0.312 | 3/5 |

![](figures/rq/rq1_contrasts.png)

## RQ2 transfer to an unseen site (`tuned_rq2`, 250 runs)

Test RRMSE on the held-out site per target and combined, mean ± 95 % interval over 5 seeds.

| key | target | naive | random | shuffled | CGO-RDF2Vec | CGO-OWL2Vec* |
|---|---|---|---|---|---|---|
| iTransformer, ams | tAir | 5.16 ± 0.07 | 4.82 ± 0.07 | 4.85 ± 0.03 | 4.83 ± 0.04 | 4.81 ± 0.03 |
| iTransformer, ams | vpAir | 7.52 ± 0.05 | 7.04 ± 0.10 | 7.09 ± 0.09 | 7.05 ± 0.04 | 7.05 ± 0.06 |
| iTransformer, ams | co2Air | 10.71 ± 0.13 | 9.95 ± 0.22 | 10.03 ± 0.14 | 9.95 ± 0.03 | 9.90 ± 0.08 |
| iTransformer, ams | mean of 3 | 7.80 ± 0.06 | 7.27 ± 0.12 | 7.32 ± 0.05 | 7.28 ± 0.03 | 7.25 ± 0.04 |
| iTransformer, kir | tAir | 6.54 ± 0.18 | 5.72 ± 0.23 | 5.62 ± 0.14 | 5.67 ± 0.14 | 5.76 ± 0.19 |
| iTransformer, kir | vpAir | 8.40 ± 0.09 | 7.59 ± 0.17 | 7.58 ± 0.17 | 7.63 ± 0.16 | 7.72 ± 0.23 |
| iTransformer, kir | co2Air | 6.50 ± 0.27 | 5.81 ± 0.12 | 5.74 ± 0.11 | 5.87 ± 0.11 | 5.80 ± 0.11 |
| iTransformer, kir | mean of 3 | 7.15 ± 0.10 | 6.37 ± 0.16 | 6.31 ± 0.13 | 6.39 ± 0.10 | 6.43 ± 0.11 |
| iTransformer, sha | tAir | 5.63 ± 0.03 | 5.27 ± 0.05 | 5.36 ± 0.09 | 5.36 ± 0.07 | 5.25 ± 0.06 |
| iTransformer, sha | vpAir | 8.53 ± 0.06 | 7.92 ± 0.14 | 7.99 ± 0.12 | 7.94 ± 0.13 | 7.90 ± 0.06 |
| iTransformer, sha | co2Air | 14.43 ± 0.18 | 13.95 ± 0.31 | 13.80 ± 0.17 | 13.68 ± 0.21 | 13.75 ± 0.37 |
| iTransformer, sha | mean of 3 | 9.53 ± 0.05 | 9.05 ± 0.15 | 9.05 ± 0.09 | 9.00 ± 0.10 | 8.97 ± 0.13 |
| iTransformer, uru | tAir | 7.41 ± 0.16 | 6.96 ± 0.38 | 6.96 ± 0.19 | 7.05 ± 0.14 | 6.94 ± 0.22 |
| iTransformer, uru | vpAir | 14.16 ± 0.19 | 13.23 ± 0.59 | 13.42 ± 0.26 | 13.21 ± 0.20 | 13.49 ± 0.43 |
| iTransformer, uru | co2Air | 11.14 ± 0.24 | 10.61 ± 0.41 | 10.75 ± 0.19 | 10.69 ± 0.26 | 10.57 ± 0.40 |
| iTransformer, uru | mean of 3 | 10.91 ± 0.16 | 10.27 ± 0.44 | 10.38 ± 0.16 | 10.32 ± 0.13 | 10.33 ± 0.35 |
| iTransformer, ven | tAir | 5.09 ± 0.05 | 4.81 ± 0.05 | 4.81 ± 0.07 | 4.78 ± 0.05 | 4.79 ± 0.08 |
| iTransformer, ven | vpAir | 8.37 ± 0.09 | 8.00 ± 0.11 | 8.01 ± 0.05 | 7.93 ± 0.09 | 7.98 ± 0.09 |
| iTransformer, ven | co2Air | 10.45 ± 0.09 | 9.77 ± 0.17 | 9.80 ± 0.18 | 9.85 ± 0.14 | 9.77 ± 0.11 |
| iTransformer, ven | mean of 3 | 7.97 ± 0.04 | 7.53 ± 0.08 | 7.54 ± 0.09 | 7.52 ± 0.05 | 7.52 ± 0.07 |
| TimeXer, ams | tAir | 5.12 ± 0.02 | 4.92 ± 0.08 | 4.88 ± 0.06 | 4.87 ± 0.08 | 4.92 ± 0.05 |
| TimeXer, ams | vpAir | 7.55 ± 0.06 | 7.19 ± 0.08 | 7.25 ± 0.08 | 7.22 ± 0.05 | 7.19 ± 0.06 |
| TimeXer, ams | co2Air | 10.72 ± 0.13 | 10.18 ± 0.14 | 10.23 ± 0.11 | 10.15 ± 0.15 | 10.21 ± 0.17 |
| TimeXer, ams | mean of 3 | 7.80 ± 0.06 | 7.43 ± 0.08 | 7.45 ± 0.07 | 7.41 ± 0.08 | 7.44 ± 0.08 |
| TimeXer, kir | tAir | 5.56 ± 0.10 | 5.31 ± 0.10 | 5.30 ± 0.04 | 5.31 ± 0.08 | 5.34 ± 0.04 |
| TimeXer, kir | vpAir | 7.71 ± 0.12 | 7.33 ± 0.13 | 7.23 ± 0.06 | 7.30 ± 0.18 | 7.35 ± 0.06 |
| TimeXer, kir | co2Air | 6.09 ± 0.32 | 5.79 ± 0.37 | 5.60 ± 0.19 | 5.65 ± 0.18 | 5.63 ± 0.10 |
| TimeXer, kir | mean of 3 | 6.45 ± 0.06 | 6.15 ± 0.18 | 6.04 ± 0.06 | 6.09 ± 0.13 | 6.11 ± 0.06 |
| TimeXer, sha | tAir | 5.52 ± 0.08 | 5.26 ± 0.04 | 5.28 ± 0.06 | 5.31 ± 0.14 | 5.27 ± 0.07 |
| TimeXer, sha | vpAir | 8.45 ± 0.14 | 7.97 ± 0.06 | 8.03 ± 0.10 | 8.00 ± 0.12 | 7.97 ± 0.04 |
| TimeXer, sha | co2Air | 14.87 ± 0.36 | 14.01 ± 0.27 | 14.09 ± 0.15 | 14.01 ± 0.12 | 14.04 ± 0.26 |
| TimeXer, sha | mean of 3 | 9.62 ± 0.16 | 9.08 ± 0.11 | 9.13 ± 0.09 | 9.11 ± 0.12 | 9.09 ± 0.07 |
| TimeXer, uru | tAir | 7.15 ± 0.15 | 6.84 ± 0.24 | 6.93 ± 0.11 | 6.87 ± 0.26 | 6.84 ± 0.20 |
| TimeXer, uru | vpAir | 13.44 ± 0.19 | 13.21 ± 0.20 | 13.28 ± 0.23 | 13.11 ± 0.18 | 13.11 ± 0.23 |
| TimeXer, uru | co2Air | 10.85 ± 0.17 | 10.52 ± 0.34 | 10.37 ± 0.16 | 10.51 ± 0.23 | 10.43 ± 0.31 |
| TimeXer, uru | mean of 3 | 10.48 ± 0.12 | 10.19 ± 0.23 | 10.19 ± 0.07 | 10.16 ± 0.20 | 10.13 ± 0.19 |
| TimeXer, ven | tAir | 5.13 ± 0.16 | 4.79 ± 0.06 | 4.78 ± 0.08 | 4.83 ± 0.11 | 4.79 ± 0.12 |
| TimeXer, ven | vpAir | 8.32 ± 0.14 | 7.97 ± 0.15 | 7.98 ± 0.12 | 7.98 ± 0.14 | 8.00 ± 0.17 |
| TimeXer, ven | co2Air | 10.58 ± 0.09 | 10.02 ± 0.12 | 9.98 ± 0.08 | 10.02 ± 0.14 | 10.05 ± 0.11 |
| TimeXer, ven | mean of 3 | 8.01 ± 0.09 | 7.59 ± 0.08 | 7.58 ± 0.07 | 7.61 ± 0.08 | 7.62 ± 0.12 |

![](figures/rq/rq2_sites.png)

Pooled over the five held-out sites: mean ± 95 % interval over 25 runs (5 sites x 5 seeds).

| model | target | naive | random | shuffled | CGO-RDF2Vec | CGO-OWL2Vec* |
|---|---|---|---|---|---|---|
| iTransformer | tAir | 5.97 ± 0.38 | 5.52 ± 0.34 | 5.52 ± 0.33 | 5.54 ± 0.35 | 5.51 ± 0.34 |
| iTransformer | vpAir | 9.40 ± 1.02 | 8.75 ± 0.96 | 8.81 ± 0.98 | 8.75 ± 0.95 | 8.83 ± 0.99 |
| iTransformer | co2Air | 10.65 ± 1.06 | 10.02 ± 1.09 | 10.02 ± 1.09 | 10.01 ± 1.05 | 9.96 ± 1.07 |
| iTransformer | mean of 3 | 8.67 ± 0.58 | 8.10 ± 0.59 | 8.12 ± 0.60 | 8.10 ± 0.59 | 8.10 ± 0.59 |
| TimeXer | tAir | 5.70 ± 0.32 | 5.43 ± 0.31 | 5.43 ± 0.33 | 5.44 ± 0.32 | 5.43 ± 0.31 |
| TimeXer | vpAir | 9.09 ± 0.93 | 8.74 ± 0.95 | 8.75 ± 0.97 | 8.72 ± 0.94 | 8.72 ± 0.93 |
| TimeXer | co2Air | 10.62 ± 1.17 | 10.11 ± 1.10 | 10.05 ± 1.14 | 10.07 ± 1.12 | 10.07 ± 1.13 |
| TimeXer | mean of 3 | 8.47 ± 0.60 | 8.09 ± 0.59 | 8.08 ± 0.61 | 8.08 ± 0.60 | 8.08 ± 0.59 |

![](figures/rq/rq2_pooled.png)

![](figures/rq/rq2_pooled_mean.png)

Contrasts pooled over the five sites (25 pairs, paired by site and seed):

| model | contrast | pairs | tAir (% ± CI95) | vpAir (% ± CI95) | co2Air (% ± CI95) | mean of 3 (% ± CI95) | p (t), mean of 3 | wins, mean of 3 |
|---|---|---|---|---|---|---|---|---|
| iTransformer | identity: random - naive | 25 | -7.4 ± 1.5 | -6.8 ± 1.1 | -6.4 ± 1.4 | -6.9 ± 1.2 | 0.000 | 24/25 |
| iTransformer | content: CGO-RDF2Vec - shuffled | 25 | +0.2 ± 0.8 | -0.5 ± 0.7 | +0.1 ± 0.8 | -0.1 ± 0.6 | 0.815 | 13/25 |
| iTransformer | CGO-RDF2Vec - random | 25 | +0.4 ± 1.1 | +0.0 ± 0.8 | +0.2 ± 0.9 | +0.2 ± 0.7 | 0.606 | 9/25 |
| TimeXer | identity: random - naive | 25 | -4.8 ± 0.9 | -4.2 ± 0.8 | -4.8 ± 1.3 | -4.6 ± 0.8 | 0.000 | 24/25 |
| TimeXer | content: CGO-RDF2Vec - shuffled | 25 | +0.2 ± 0.8 | -0.2 ± 0.6 | +0.3 ± 0.9 | +0.1 ± 0.5 | 0.777 | 14/25 |
| TimeXer | CGO-RDF2Vec - random | 25 | +0.2 ± 0.7 | -0.1 ± 0.4 | -0.5 ± 0.8 | -0.1 ± 0.4 | 0.479 | 12/25 |

## RQ3 data scarcity (`tuned_rq3`, 200 runs; the 100 % point is `tuned_rq1`)

Test RRMSE per target and combined, 15 sites pooled, the most recent fraction of the training history kept.

| key | target | naive | random | shuffled | CGO-RDF2Vec | CGO-OWL2Vec* |
|---|---|---|---|---|---|---|
| iTransformer, 2 % | tAir | 7.49 ± 0.07 | 7.33 ± 0.15 | 7.35 ± 0.16 | 7.36 ± 0.11 | 7.42 ± 0.14 |
| iTransformer, 2 % | vpAir | 11.39 ± 0.14 | 11.26 ± 0.16 | 11.24 ± 0.08 | 11.28 ± 0.04 | 11.34 ± 0.12 |
| iTransformer, 2 % | co2Air | 18.17 ± 0.35 | 17.91 ± 0.22 | 17.90 ± 0.36 | 17.89 ± 0.10 | 17.93 ± 0.12 |
| iTransformer, 2 % | mean of 3 | 12.35 ± 0.10 | 12.16 ± 0.12 | 12.16 ± 0.13 | 12.18 ± 0.06 | 12.23 ± 0.11 |
| iTransformer, 5 % | tAir | 6.86 ± 0.12 | 6.77 ± 0.13 | 6.55 ± 0.26 | 6.61 ± 0.29 | 6.56 ± 0.21 |
| iTransformer, 5 % | vpAir | 11.00 ± 0.09 | 10.77 ± 0.05 | 10.73 ± 0.10 | 10.74 ± 0.12 | 10.73 ± 0.08 |
| iTransformer, 5 % | co2Air | 17.62 ± 0.15 | 17.38 ± 0.26 | 17.32 ± 0.17 | 17.26 ± 0.15 | 17.28 ± 0.24 |
| iTransformer, 5 % | mean of 3 | 11.83 ± 0.04 | 11.64 ± 0.08 | 11.53 ± 0.08 | 11.54 ± 0.11 | 11.52 ± 0.05 |
| iTransformer, 10 % | tAir | 6.77 ± 0.19 | 6.29 ± 0.21 | 6.33 ± 0.11 | 6.23 ± 0.13 | 6.19 ± 0.02 |
| iTransformer, 10 % | vpAir | 10.78 ± 0.11 | 10.55 ± 0.11 | 10.51 ± 0.09 | 10.49 ± 0.12 | 10.48 ± 0.14 |
| iTransformer, 10 % | co2Air | 17.20 ± 0.15 | 16.66 ± 0.16 | 16.38 ± 0.14 | 16.30 ± 0.22 | 16.51 ± 0.25 |
| iTransformer, 10 % | mean of 3 | 11.58 ± 0.08 | 11.16 ± 0.13 | 11.07 ± 0.09 | 11.01 ± 0.10 | 11.06 ± 0.11 |
| iTransformer, 33 % | tAir | 6.93 ± 0.28 | 6.20 ± 0.18 | 6.18 ± 0.10 | 6.20 ± 0.19 | 6.06 ± 0.15 |
| iTransformer, 33 % | vpAir | 10.83 ± 0.21 | 10.29 ± 0.16 | 10.31 ± 0.20 | 10.31 ± 0.04 | 10.31 ± 0.11 |
| iTransformer, 33 % | co2Air | 16.67 ± 0.28 | 16.03 ± 0.15 | 15.98 ± 0.37 | 16.02 ± 0.27 | 16.12 ± 0.29 |
| iTransformer, 33 % | mean of 3 | 11.48 ± 0.17 | 10.84 ± 0.16 | 10.82 ± 0.19 | 10.84 ± 0.12 | 10.83 ± 0.13 |
| iTransformer, 100 % | tAir | 6.42 ± 0.10 | 6.31 ± 0.39 | 6.20 ± 0.07 | 6.25 ± 0.38 | 6.20 ± 0.04 |
| iTransformer, 100 % | vpAir | 10.65 ± 0.21 | 10.29 ± 0.26 | 10.34 ± 0.06 | 10.28 ± 0.20 | 10.28 ± 0.24 |
| iTransformer, 100 % | co2Air | 17.01 ± 0.40 | 16.02 ± 0.34 | 16.07 ± 0.20 | 15.88 ± 0.24 | 15.94 ± 0.38 |
| iTransformer, 100 % | mean of 3 | 11.36 ± 0.18 | 10.87 ± 0.32 | 10.87 ± 0.07 | 10.80 ± 0.21 | 10.81 ± 0.20 |
| TimeXer, 2 % | tAir | 6.81 ± 0.12 | 6.81 ± 0.12 | 6.77 ± 0.07 | 6.80 ± 0.13 | 6.78 ± 0.06 |
| TimeXer, 2 % | vpAir | 10.88 ± 0.05 | 10.88 ± 0.05 | 10.89 ± 0.05 | 10.88 ± 0.05 | 10.88 ± 0.05 |
| TimeXer, 2 % | co2Air | 17.20 ± 0.09 | 17.20 ± 0.10 | 17.18 ± 0.15 | 17.21 ± 0.11 | 17.18 ± 0.14 |
| TimeXer, 2 % | mean of 3 | 11.63 ± 0.03 | 11.63 ± 0.03 | 11.61 ± 0.05 | 11.63 ± 0.03 | 11.61 ± 0.05 |
| TimeXer, 5 % | tAir | 6.38 ± 0.16 | 6.36 ± 0.18 | 6.36 ± 0.18 | 6.36 ± 0.17 | 6.37 ± 0.17 |
| TimeXer, 5 % | vpAir | 10.65 ± 0.05 | 10.64 ± 0.06 | 10.63 ± 0.05 | 10.63 ± 0.05 | 10.64 ± 0.05 |
| TimeXer, 5 % | co2Air | 17.05 ± 0.29 | 17.09 ± 0.27 | 17.10 ± 0.27 | 17.10 ± 0.28 | 17.12 ± 0.31 |
| TimeXer, 5 % | mean of 3 | 11.36 ± 0.06 | 11.36 ± 0.05 | 11.36 ± 0.05 | 11.37 ± 0.05 | 11.37 ± 0.06 |
| TimeXer, 10 % | tAir | 6.19 ± 0.11 | 6.15 ± 0.11 | 6.14 ± 0.12 | 6.15 ± 0.12 | 6.15 ± 0.13 |
| TimeXer, 10 % | vpAir | 10.38 ± 0.11 | 10.38 ± 0.10 | 10.38 ± 0.09 | 10.39 ± 0.10 | 10.39 ± 0.11 |
| TimeXer, 10 % | co2Air | 16.61 ± 0.09 | 16.59 ± 0.15 | 16.61 ± 0.13 | 16.62 ± 0.15 | 16.63 ± 0.11 |
| TimeXer, 10 % | mean of 3 | 11.06 ± 0.08 | 11.04 ± 0.08 | 11.04 ± 0.09 | 11.05 ± 0.07 | 11.05 ± 0.08 |
| TimeXer, 33 % | tAir | 6.43 ± 0.23 | 6.51 ± 0.50 | 6.48 ± 0.43 | 6.46 ± 0.40 | 6.43 ± 0.35 |
| TimeXer, 33 % | vpAir | 10.50 ± 0.25 | 10.48 ± 0.28 | 10.48 ± 0.24 | 10.48 ± 0.27 | 10.48 ± 0.24 |
| TimeXer, 33 % | co2Air | 16.51 ± 0.26 | 16.29 ± 0.39 | 16.28 ± 0.34 | 16.28 ± 0.38 | 16.31 ± 0.42 |
| TimeXer, 33 % | mean of 3 | 11.14 ± 0.17 | 11.09 ± 0.22 | 11.08 ± 0.18 | 11.07 ± 0.19 | 11.07 ± 0.20 |
| TimeXer, 100 % | tAir | 6.12 ± 0.20 | 6.03 ± 0.12 | 6.01 ± 0.05 | 5.98 ± 0.21 | 6.06 ± 0.36 |
| TimeXer, 100 % | vpAir | 10.18 ± 0.12 | 10.08 ± 0.12 | 10.07 ± 0.09 | 10.07 ± 0.15 | 10.06 ± 0.16 |
| TimeXer, 100 % | co2Air | 16.29 ± 0.23 | 15.55 ± 0.16 | 15.69 ± 0.32 | 15.61 ± 0.15 | 15.60 ± 0.21 |
| TimeXer, 100 % | mean of 3 | 10.86 ± 0.14 | 10.55 ± 0.10 | 10.59 ± 0.13 | 10.55 ± 0.15 | 10.57 ± 0.16 |

![](figures/rq/rq3_history.png)

![](figures/rq/rq3_history_mean.png)

| model | history | contrast | pairs | tAir (% ± CI95) | vpAir (% ± CI95) | co2Air (% ± CI95) | mean of 3 (% ± CI95) | p (t), mean of 3 | wins, mean of 3 |
|---|---|---|---|---|---|---|---|---|---|
| iTransformer | 2 % | identity: random - naive | 5 | -2.2 ± 1.8 | -1.2 ± 1.2 | -1.4 ± 1.0 | -1.6 ± 0.9 | 0.009 | 5/5 |
| iTransformer | 2 % | content: CGO-RDF2Vec - shuffled | 5 | +0.1 ± 2.2 | +0.4 ± 0.7 | -0.1 ± 2.1 | +0.2 ± 0.9 | 0.640 | 2/5 |
| iTransformer | 2 % | CGO-RDF2Vec - random | 5 | +0.4 ± 2.8 | +0.2 ± 1.3 | -0.1 ± 1.3 | +0.2 ± 1.0 | 0.628 | 2/5 |
| iTransformer | 5 % | identity: random - naive | 5 | -1.3 ± 2.0 | -2.1 ± 1.1 | -1.3 ± 1.2 | -1.6 ± 0.8 | 0.005 | 5/5 |
| iTransformer | 5 % | content: CGO-RDF2Vec - shuffled | 5 | +0.8 ± 4.6 | +0.1 ± 0.6 | -0.4 ± 1.4 | +0.2 ± 1.5 | 0.727 | 3/5 |
| iTransformer | 5 % | CGO-RDF2Vec - random | 5 | -2.4 ± 5.3 | -0.2 ± 0.8 | -0.7 ± 1.9 | -1.1 ± 1.8 | 0.162 | 4/5 |
| iTransformer | 10 % | identity: random - naive | 5 | -7.1 ± 2.2 | -2.1 ± 1.0 | -3.2 ± 1.3 | -4.1 ± 0.6 | 0.000 | 5/5 |
| iTransformer | 10 % | content: CGO-RDF2Vec - shuffled | 5 | -1.5 ± 2.7 | -0.2 ± 1.7 | -0.5 ± 1.5 | -0.7 ± 1.2 | 0.177 | 3/5 |
| iTransformer | 10 % | CGO-RDF2Vec - random | 5 | -0.8 ± 4.3 | -0.6 ± 2.1 | -2.1 ± 1.4 | -1.2 ± 2.1 | 0.203 | 3/5 |
| iTransformer | 33 % | identity: random - naive | 5 | -10.5 ± 5.4 | -5.0 ± 1.7 | -3.8 ± 1.4 | -6.4 ± 2.2 | 0.001 | 5/5 |
| iTransformer | 33 % | content: CGO-RDF2Vec - shuffled | 5 | +0.4 ± 3.9 | +0.0 ± 1.6 | +0.3 ± 1.4 | +0.2 ± 2.2 | 0.798 | 2/5 |
| iTransformer | 33 % | CGO-RDF2Vec - random | 5 | +0.1 ± 4.3 | +0.3 ± 1.5 | -0.1 ± 1.5 | +0.1 ± 2.0 | 0.898 | 1/5 |
| TimeXer | 2 % | identity: random - naive | 5 | -0.0 ± 0.0 | +0.0 ± 0.0 | -0.0 ± 0.0 | -0.0 ± 0.0 | 0.123 | 4/5 |
| TimeXer | 2 % | content: CGO-RDF2Vec - shuffled | 5 | +0.5 ± 1.3 | -0.1 ± 0.2 | +0.1 ± 0.3 | +0.2 ± 0.5 | 0.309 | 0/5 |
| TimeXer | 2 % | CGO-RDF2Vec - random | 5 | -0.1 ± 0.3 | +0.0 ± 0.1 | +0.0 ± 0.1 | -0.0 ± 0.0 | 0.548 | 3/5 |
| TimeXer | 5 % | identity: random - naive | 5 | -0.4 ± 0.7 | -0.1 ± 0.3 | +0.2 ± 1.2 | -0.1 ± 0.2 | 0.271 | 4/5 |
| TimeXer | 5 % | content: CGO-RDF2Vec - shuffled | 5 | +0.0 ± 0.1 | +0.0 ± 0.1 | +0.0 ± 0.2 | +0.0 ± 0.1 | 0.540 | 3/5 |
| TimeXer | 5 % | CGO-RDF2Vec - random | 5 | +0.0 ± 0.1 | -0.0 ± 0.1 | +0.1 ± 0.2 | +0.0 ± 0.1 | 0.387 | 2/5 |
| TimeXer | 10 % | identity: random - naive | 5 | -0.6 ± 1.7 | +0.0 ± 0.2 | -0.1 ± 0.7 | -0.2 ± 0.5 | 0.268 | 4/5 |
| TimeXer | 10 % | content: CGO-RDF2Vec - shuffled | 5 | +0.2 ± 0.3 | +0.1 ± 0.2 | +0.0 ± 0.4 | +0.1 ± 0.2 | 0.166 | 1/5 |
| TimeXer | 10 % | CGO-RDF2Vec - random | 5 | +0.1 ± 0.2 | +0.0 ± 0.1 | +0.2 ± 0.2 | +0.1 ± 0.1 | 0.065 | 0/5 |
| TimeXer | 33 % | identity: random - naive | 5 | +1.2 ± 5.3 | -0.2 ± 1.5 | -1.3 ± 0.9 | -0.1 ± 1.9 | 0.886 | 3/5 |
| TimeXer | 33 % | content: CGO-RDF2Vec - shuffled | 5 | -0.2 ± 1.0 | +0.0 ± 0.5 | -0.0 ± 0.6 | -0.1 ± 0.4 | 0.663 | 3/5 |
| TimeXer | 33 % | CGO-RDF2Vec - random | 5 | -0.7 ± 1.5 | +0.0 ± 0.3 | -0.1 ± 0.1 | -0.2 ± 0.5 | 0.282 | 4/5 |
| iTransformer | 100 % | identity: random - naive | 5 | -1.6 ± 5.4 | -3.4 ± 2.6 | -5.8 ± 3.8 | -3.6 ± 3.7 | 0.053 | 5/5 |
| iTransformer | 100 % | content: CGO-RDF2Vec - shuffled | 5 | +0.7 ± 5.6 | -0.6 ± 1.9 | -1.2 ± 2.1 | -0.3 ± 2.2 | 0.694 | 3/5 |
| iTransformer | 100 % | CGO-RDF2Vec - random | 5 | -0.9 ± 8.7 | -0.1 ± 2.8 | -0.8 ± 3.4 | -0.6 ± 4.6 | 0.740 | 3/5 |
| TimeXer | 100 % | identity: random - naive | 5 | -1.4 ± 3.7 | -1.0 ± 1.1 | -4.6 ± 1.3 | -2.3 ± 1.0 | 0.004 | 5/5 |
| TimeXer | 100 % | content: CGO-RDF2Vec - shuffled | 5 | -0.6 ± 2.6 | +0.0 ± 1.1 | -0.5 ± 1.7 | -0.3 ± 1.0 | 0.387 | 3/5 |
| TimeXer | 100 % | CGO-RDF2Vec - random | 5 | -0.9 ± 3.2 | -0.1 ± 1.1 | +0.4 ± 0.5 | -0.2 ± 0.9 | 0.599 | 2/5 |

## RQ1 yield: 8 healthy sites, held out in turn (`tuned_rq1_yield`, 720 runs)

RRMSE of the weekly harvest in %, skill over persistence (1 - RMSE / RMSE_persistence), mean ± 95 % interval over 4 held-out sites x 5 seeds; persistence RRMSE 15.3 %.

| model | naive | random | shuffled | CGO-RDF2Vec | CGO-OWL2Vec* | CGO-both |
|---|---|---|---|---|---|---|
| iTransformer | 14.13 ± 2.92 | 13.10 ± 2.29 | 13.10 ± 2.45 | 13.56 ± 2.71 | 13.27 ± 2.46 | 13.43 ± 2.59 |
| TimeXer | 12.81 ± 0.89 | 13.14 ± 1.17 | 13.13 ± 1.23 | 12.51 ± 0.82 | 12.86 ± 1.19 | 12.82 ± 1.13 |
| PatchTST | 13.06 ± 0.95 | 12.86 ± 0.88 | 13.13 ± 1.05 | 12.86 ± 0.89 | 13.14 ± 1.14 | 12.91 ± 0.94 |
| DLinear | 11.16 ± 0.76 | 11.24 ± 0.77 | 11.02 ± 0.80 | 11.20 ± 0.78 | 11.08 ± 0.79 | 11.08 ± 0.79 |
| GRU | 12.10 ± 2.06 | 13.45 ± 4.47 | 11.33 ± 1.38 | 12.64 ± 2.78 | 11.50 ± 1.49 | 11.34 ± 1.43 |
| Linear | 11.84 ± 0.72 | 11.68 ± 0.73 | 11.64 ± 0.74 | 11.71 ± 0.70 | 11.62 ± 0.76 | 11.56 ± 0.71 |

Skill, mean ± 95 % interval:

| model | naive | random | shuffled | CGO-RDF2Vec | CGO-OWL2Vec* | CGO-both |
|---|---|---|---|---|---|---|
| iTransformer | 0.06 ± 0.20 | 0.13 ± 0.15 | 0.14 ± 0.16 | 0.10 ± 0.18 | 0.12 ± 0.17 | 0.11 ± 0.17 |
| TimeXer | 0.14 ± 0.08 | 0.11 ± 0.12 | 0.11 ± 0.12 | 0.16 ± 0.08 | 0.13 ± 0.12 | 0.13 ± 0.12 |
| PatchTST | 0.13 ± 0.08 | 0.14 ± 0.08 | 0.12 ± 0.09 | 0.14 ± 0.08 | 0.12 ± 0.09 | 0.14 ± 0.08 |
| DLinear | 0.26 ± 0.04 | 0.25 ± 0.04 | 0.27 ± 0.04 | 0.26 ± 0.04 | 0.26 ± 0.05 | 0.26 ± 0.04 |
| GRU | 0.20 ± 0.14 | 0.10 ± 0.31 | 0.25 ± 0.08 | 0.16 ± 0.19 | 0.24 ± 0.10 | 0.25 ± 0.09 |
| Linear | 0.21 ± 0.06 | 0.22 ± 0.06 | 0.22 ± 0.07 | 0.22 ± 0.06 | 0.22 ± 0.06 | 0.23 ± 0.06 |

![](figures/rq/yield_skill.png)

![](figures/rq/yield_sites.png)

| model | contrast | pairs | % of reference | CI95 ± | p (t) | p (Wilcoxon) | wins |
|---|---|---|---|---|---|---|---|
| DLinear | identity: random - naive | 20 | +0.8 | 2.4 | 0.496 | 0.475 | 9/20 |
| DLinear | content: CGO-RDF2Vec - shuffled | 20 | +1.8 | 2.7 | 0.172 | 0.070 | 6/20 |
| DLinear | CGO-RDF2Vec - random | 20 | -0.3 | 1.9 | 0.747 | 0.701 | 10/20 |
| GRU | identity: random - naive | 20 | +17.2 | 43.9 | 0.422 | 0.596 | 11/20 |
| GRU | content: CGO-RDF2Vec - shuffled | 20 | +13.2 | 24.9 | 0.281 | 0.546 | 10/20 |
| GRU | CGO-RDF2Vec - random | 20 | -0.9 | 5.0 | 0.700 | 0.409 | 12/20 |
| iTransformer | identity: random - naive | 20 | -4.5 | 4.8 | 0.065 | 0.058 | 15/20 |
| iTransformer | content: CGO-RDF2Vec - shuffled | 20 | +3.3 | 3.8 | 0.081 | 0.202 | 7/20 |
| iTransformer | CGO-RDF2Vec - random | 20 | +2.6 | 5.6 | 0.354 | 0.596 | 8/20 |
| Linear | identity: random - naive | 20 | -0.9 | 4.6 | 0.693 | 0.261 | 7/20 |
| Linear | content: CGO-RDF2Vec - shuffled | 20 | +1.2 | 4.9 | 0.615 | 0.869 | 10/20 |
| Linear | CGO-RDF2Vec - random | 20 | +1.1 | 6.2 | 0.721 | 0.452 | 12/20 |
| PatchTST | identity: random - naive | 20 | -1.2 | 2.6 | 0.336 | 0.522 | 11/20 |
| PatchTST | content: CGO-RDF2Vec - shuffled | 20 | -1.6 | 2.8 | 0.253 | 0.154 | 13/20 |
| PatchTST | CGO-RDF2Vec - random | 20 | -0.0 | 0.9 | 0.991 | 0.452 | 11/20 |
| TimeXer | identity: random - naive | 20 | +2.5 | 4.5 | 0.269 | 0.927 | 12/20 |
| TimeXer | content: CGO-RDF2Vec - shuffled | 20 | -3.6 | 3.6 | 0.049 | 0.048 | 14/20 |
| TimeXer | CGO-RDF2Vec - random | 20 | -3.9 | 3.4 | 0.027 | 0.044 | 13/20 |

Per crop stage (naive cell; establishment before day 60, production 60 to 240, late season after):

| backbone | stage | RRMSE | persistence RRMSE | skill |
|---|---|---|---|---|
| iTransformer | establishment | 27.0 | 54.2 | +0.50 |
| iTransformer | production | 10.9 | 8.4 | -0.31 |
| iTransformer | late season | 15.0 | 13.1 | -0.32 |
| TimeXer | establishment | 27.0 | 54.2 | +0.50 |
| TimeXer | production | 10.2 | 8.4 | -0.21 |
| TimeXer | late season | 12.9 | 13.1 | -0.11 |
| PatchTST | establishment | 28.6 | 54.2 | +0.47 |
| PatchTST | production | 10.1 | 8.4 | -0.21 |
| PatchTST | late season | 13.1 | 13.1 | -0.14 |
| DLinear | establishment | 21.6 | 54.2 | +0.60 |
| DLinear | production | 9.0 | 8.4 | -0.07 |
| DLinear | late season | 11.4 | 13.1 | +0.07 |
| GRU | establishment | 15.8 | 54.2 | +0.71 |
| GRU | production | 8.1 | 8.4 | +0.03 |
| GRU | late season | 14.8 | 13.1 | -0.30 |
| Linear | establishment | 23.2 | 54.2 | +0.57 |
| Linear | production | 9.4 | 8.4 | -0.12 |
| Linear | late season | 12.4 | 13.1 | -0.05 |
