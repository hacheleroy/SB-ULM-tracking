# Posterior benchmarks for ULM tracking

## Crowded scenes

The whole-slot update passed all three scene checks and both pooled criteria. The comparison is restricted to three synthetic development scenes. WP8 stays closed. The frozen protocol required all three scene checks plus at least 10 of 12 TV wins and 10 of 12 simultaneous mode successes. The observed counts were **12/12** and **12/12**.

![Paired TV and distributions of total active bubble-frames](../results/wp11aq_comparison.png)

| Scene | Median TV, control | Median TV, whole slot | Reduction | TV wins | Mode checks | CPU ratio | Decision |
|---|---:|---:|---:|---:|---:|---:|---|
| 18 detections | 0.12311 | 0.06937 | 43.7% | 4/4 | 4/4 | 0.908 | Pass |
| 19 detections A | 0.15770 | 0.08376 | 46.9% | 4/4 | 4/4 | 1.176 | Pass |
| 19 detections B | 0.18852 | 0.08221 | 56.4% | 4/4 | 4/4 | 0.969 | Pass |

Red squares and green circles are paired by seed. The dotted 0.12 threshold applies to the per-scene candidate median. The bottom row shows one marginal averaged over four seeds per arm. TV uses each run's **three-dimensional joint** over total active bubble-frames and clutter counts at frames six and eight. It cannot certify every association probability or continuous path. Mode checks simultaneously bound the band-by-sixth TV, maximum alive-band error and absolute errors in the probability of one clutter detection at frames six and eight. The [official report](../results/wp11aq_bound_cohort_comparison.md) includes every gate and the detailed costs.

The numerical references were checked independently for the four-slot summation under a shared one-slot likelihood. The comparison does not validate the likelihood itself. Both arms use 2,048 particles. The candidate introduces an exact whole-slot conditional update within the paired-slot mechanism at inverse temperature ≥ 0.65, with fraction 0.20. No seed, threshold or observation was changed during this replication.

### Execution and cost

- Source protocol at `12bf9dec`, 16 checkpoints from `1de7ea61`, Linux launcher from `dd096759`. Input hashes and the saved checkpoint sequence validated before resuming.
- The eight remaining jobs (seeds 1820–1823, control then candidate) ran sequentially with Python 3.12.16, NumPy 2.3.5 and SciPy 1.17.0. Four BLAS/OpenMP thread variables were fixed to one. The 750 s process CPU cap applied per job. The same hardware across the two sessions cannot be verified. No pair straddled sessions. Compare ratios within scenes and avoid comparing absolute times across sessions.
- All 24 runs used 105.4 CPU minutes in total, of which 17.4 were used for the last eight. The longest single job used 416.8 s.
- The largest within-pair CPU ratio was 1.264 (limit 1.50). The limit on the ratio of scene medians was 1.25. The full [machine-readable aggregate](../results/wp11aq_bound_cohort_comparison.json) retains stage counts, evidence errors, per-run metrics and checkpoint digests. The evidence error is diagnostic and has no separate pass criterion here.

## Two-bubble crossing

![Hungarian assignment, exact modes, SMC convergence and archived bridge results](../results/tracking_modes.png)

Panels A–E use the same nine-frame synthetic observation at 1 kHz (simulation seed 0, speed 6.84 mm/s, zero central separation, localization SD 5 µm). Markers show detections with their assigned colors. In A, Hungarian matching chooses the most probable Matérn assignment. B and C show the conditional mean of each track for the two leading modes. Their assignments differ at frame five. Enumeration fixes global labels and yields 256 possible paths. The two leading masses are 40.66% and 25.41%. The corresponding SMC proportions are 40.87% and 25.66% at 8,192 particles with seed 31.

| Particles | 256 | 1,024 | 4,096 | 8,192 |
|---|---:|---:|---:|---:|
| Median TV across seeds 31–38 | 0.0554 | 0.0281 | 0.0139 | 0.0091 |

These 32 additional SMC runs measure Monte Carlo variability on one fixed observation. They are separate from the 24 crowded runs. See the [256 association masses and trial-level results](../results/tracking_modes.json) and the [earlier multi-scene calibration](smc_matern_calibration.md).

Panel F uses the [archived bridge comparison](tsbm_wp2_integration.md), with the ambiguous observation from A–E and a separate easy observation. The bridge has a Brownian prior and fixed endpoint marginals. The script re-enumerates the ambiguous Brownian target and checks its leading canonical mass against the archive. The best ambiguous checkpoint covers all credible modes but puts 41.01% on the leading mode versus 49.16% for that target. Canonical TV is 0.201 and 0.878 for the two best checkpoints versus 0.021 and 0.001 for the 95th percentiles from exact draws. No bridge model was trained here. Different priors prevent a direct sampler ranking.

## Reproduction

From an installed checkout with the core dependencies:

```bash
python scripts/run_wp11aq.py --check
python scripts/run_wp11aq.py
python experiments/plot_tracking.py
```

With the 24 tracked checkpoints in place, the launcher revalidates the inputs and regenerates the official report without sampling. Exit code 2 on the aggregate indicates a failed scientific gate. The plotting command reruns the small crossing benchmark and checks every crowded TV from the reference and raw checkpoint arrays. Use `--crowded-only` or `--crossing-only` to select one figure. See the [launcher instructions](wp11aq_bound_cohort_comparison.md) for running from a fresh copy without checkpoints.

A meaningful next test would compare a learned proposal and explicit SMC on exactly the same observations, motion law and endpoint constraints. Keep the current cohort for development and define new observations before claiming generalization.
