# SB-ULM tracking

**When two microbubbles cross, how can we tell which is which?**

Ultrasound localization microscopy (ULM) maps tiny blood vessels by following microbubbles through a sequence of ultrasound images. Each frame gives us an estimate of where the bubbles are. It doesn't tell us which dot belongs to which bubble.

This project assigns a probability to each way of connecting the dots. That helps us see when the same observations support more than one explanation.

[Lookahead benchmark](#which-crossings-deserve-a-second-frame) · [Run the short demo](demo.ipynb)

## Can we recover more complete identities at the same output count?

**Yes, in a controlled comparison on the two synthetic ULTRA-SR movies.** The expanded model recovers 918 versus 861 exact continuations at 2.84 MHz and 3,900 versus 3,461 at 7.24 MHz. Both methods output the same number of nonempty tracks in each window. This advantage coexists with weaker final-frame association on the dense movie. The choice of decision rule matters.

[Window-level results](results/long_bridge/corridor_test.json) · [Paired intervals](results/long_bridge/path_report.json) · [Training and decoding](src/sbulm/path_decisions.py) · [Tests](tests/test_path_kernel.py)

### What qualifies as a complete identity?

We reuse the [previous tracking protocol](#can-a-learned-bridge-improve-physical-tracking) on [ULTRA-SR Synthetic Data v1.0.0](https://doi.org/10.5281/zenodo.7271766) (Lerendegui et al., CC BY 4.0). Each of 41 disjoint windows per movie supplies every detected anchor at offset 3. A continuation specifies one detected peak or a miss at **each** offset 4–11. Simulator identities matched to detections give the reference. An active reference has at least one subsequent matched detection. An exact hit requires the correct anchor, all its observed destinations and the entire miss pattern. This is an eight-frame continuation conditional on detections. It does not establish a bubble's lifetime.

- **Link F1** pools positive anchor-to-detection links across all eight horizons. Endpoint F1 uses only the last horizon.
- **Exact F1** is twice the number of exactly correct nonempty continuations divided by the sum of predicted and reference nonempty counts. Correctly predicting an entirely empty path gives no true positive.
- **Path Brier** scores the probability distribution over whole continuations per anchor, including the empty path. A missing reference class has probability zero. Lower is better.

Train on the first 30 windows of one movie, skip one, select on the last ten and evaluate all 41 windows of the other movie. Reverse the roles. The front end retains its earlier domain-specific demonstration calibration. This is exploratory transfer on two repeatedly studied magnitude simulations. Frequency, density and acquisition settings vary together. Each 95% interval below uses 10,000 paired circular bootstrap draws of five-window blocks within a movie. They do not measure variability between independent acquisitions.

### 1. Can the model tell when to exchange two identities?

For each of eight cuts, interpolate physical fragments across the cut. Consider pairs of continuations within eight matching radii at the midpoint. A [symmetric classifier](src/sbulm/crossing_pairs.py) compares velocity, acceleration proxies, gaps and intensity before and after a suffix swap. The binary training target is the sign of the change in correct links, weighted by the absolute change. Select a checkpoint and threshold by source validation gain, including abstention. Greedily accept disjoint pairs.

![Disjoint suffix swaps and correct links gained or lost. The vertical axes are logarithmic above one.](results/long_bridge/crossing_pairs.png)

At 2.84 MHz the policy selects 17 exchanges, gaining 26 correct links and losing 12. Link F1 changes by +0.10 points [−0.08, 0.28]. On transfer to 7.24 MHz the source selected abstention. Using the true gains to rank the same exchanges gives a net 4,002 additional correct links there. That diagnostic uses labels and is a feasible greedy example, not a deployable policy or an optimal upper bound.

### 2. Does a trajectory loss help beyond frame supervision?

The [discrete path model](src/sbulm/path_kernel.py) starts from the previous physical and arc candidates, adds all physical truncations and the individual suffix alternatives from the crossing search, then removes duplicate continuations. It uses all eligible crossings regardless of the hard policy above. The path network scores 47 observational features, including the pattern of missing detections, displacements and intensity changes.

Train with a per-anchor softmax. Compare endpoint Brier alone, mean Brier across the eight horizons, and a mixture of 75% mean frame Brier and 25% exact path Brier. At inference take the product of path weights conditioned on exclusive use of all detections. Average the full conditional probabilities from four 32-sweep Gibbs runs starting empty. Training precedes exclusion. Finite-chain estimates and greedy decisions are approximations.

![Brier score for complete continuations, link F1 under the source-selected link cost, and exact F1 at the physical output count.](results/long_bridge/path_decisions.png)

Adding the path term reduces path Brier by 0.0195 [0.0160, 0.0223] and 0.0155 [0.0145, 0.0165] relative to frame supervision. The benefit concerns probabilities. With the physical output count the frame-only model actually recovers 909 / 3,810 exact paths versus 905 / 3,756 for the mixed objective before expanding support. The endpoint-only control is unstable on the second movie, with 9.36% pooled link F1. Its training loss cannot distinguish different interiors leading to the same endpoint.

**Decoding audit.** In all cases select feasible paths greedily under detection exclusion. The default rule sums the marginal probability of each positive link minus a source-selected cost per link. The mixed objective gives 73.16% / 50.69% link F1 versus 70.51% / 43.77% for physical tracking. Yet the number of exact hits drops to 836 / 2,956. Selecting by whole-path probability with a source-validated cost per continuation raises exact F1 to 40.21% / 29.94% while retaining just 1,684 / 4,189 nonempty paths. The additional matched-count diagnostic ranks positive paths by their posterior mass and stops at the number produced by the physical tracker in each window. No target identity enters that stopping rule.

### 3. Recovering missing candidates in dense scenes

For each anchor examine the 48 nearest endpoints and exclude endpoints already in the path bank. A [learned ranker](src/sbulm/corridor_rank.py) uses displacement, rank, intensity and nearest-peak evidence along seven intervening positions on a straight line. Train on positives and a subsample of negatives. Select by source validation hits among four additions. Compare with the four nearest previously unsupported endpoints. Both methods add the same number of endpoints, with direct-gap, physical-prefix and interpolated variants. Keep the mixed path network and the link cost frozen.

![Endpoint coverage, link F1 under the original decision cost, and exact F1 at equal output count. Dashed lines in C show physical tracking.](results/long_bridge/corridor_test.png)

| Target | Before additions | Four nearest | Four learned | Extra true endpoints, learned |
|---|---:|---:|---:|---:|
| 2.84 MHz | 86.72% | 91.42% | 97.14% | 142 |
| 7.24 MHz | 51.41% | 53.47% | 64.52% | 1,437 |

At the original link cost, the learned additions change link F1 by +0.68 and −0.29 points relative to the unexpanded bank. The dense movie gains coverage despite this small decline. The decision rule below controls how many tracks are returned. It does not equalise runtime, duration or the total number of links.

| Equal nonempty count per window | Physical 2.84 | Expanded 2.84 | Physical 7.24 | Expanded 7.24 |
|---|---:|---:|---:|---:|
| Tracks returned | 2,789 | 2,789 | 22,366 | 22,366 |
| Exact hits | 861 | 918 | 3,461 | 3,900 |
| Exact hits with ≥4 observed targets | 784 | 846 | 3,273 | 3,676 |
| Exact F1 (%) | 33.87 | 36.11 | 18.13 | 20.43 |
| Link F1 (%) | 70.51 | 72.51 | 43.77 | 51.43 |
| Endpoint F1 (%) | 65.40 | 64.57 | 42.04 | 39.63 |

The exact F1 differences are +2.24 [1.54, 2.98] and +2.30 [2.11, 2.50] points. The corresponding endpoint differences are −0.83 [−2.02, 0.41] and −2.41 [−3.02, −1.78]. On the denser movie even the nearest-48 search pool misses 3,397 true endpoints. Testing longer-range proposals and reporting performance by last visible frame would help separate improved short continuations from reliable long-range identity.

### Reproduce the identity experiments

Use the Linux CPU environment and extracted data described below. The first command builds the original cache and can be skipped if it exists. The reports use the saved window records. Intermediate arrays remain outside the checkout.

```bash
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest discover -s tests -p test_path_kernel.py
python -m sbulm.hybrid_support ../ultra ../hybrid
python -m sbulm.crossing_pairs ../hybrid
python -m sbulm.path_kernel ../hybrid
python -m sbulm.path_decisions ../hybrid
python -m sbulm.corridor_rank ../hybrid
python -m sbulm.corridor_test ../hybrid
python -m sbulm.path_report
python -m sbulm.path_panels
```

## Can a learned bridge improve physical tracking?

**The hybrid tracker improves endpoint F1 on both ULTRA-SR movies.** Keeping the physical tracks in the candidate set makes most of this experiment possible. Joint sampling improves the probabilities over independent scoring, but its extra cost does not buy a higher F1. On the denser second movie, the gain over physical tracking comes with fewer correct links overall.

[Summary and paired intervals](results/long_bridge/splice_summary.json) · [Candidate counts](results/long_bridge/hybrid_support.json) · [Correction audit](results/long_bridge/splice_audit.json) · [Tests](tests/test_splice_bank.py)

### 1. Give the model a chance to recover the right endpoint

We use the two 500-frame magnitude movies in [ULTRA-SR Synthetic Data v1.0.0](https://doi.org/10.5281/zenodo.7271766) (Lerendegui et al., CC BY 4.0). Each movie supplies 41 consecutive non-overlapping 12-frame windows. We query the identity of every detection at offset 3 at offset 11. The final eight unused frames are excluded. One-to-one matching to simulator positions within the matching radius r supplies identity labels. The target is a matching detection after eight frames, with an explicit no-link outcome. False anchors remain in the denominator. This evaluates association conditional on detection. A no-link label does not establish physical disappearance.

The [candidate generator](src/sbulm/hybrid_support.py) starts from the previous arc bank, retains every positive endpoint returned by constant-velocity tracking and gap stitching, then extrapolates fragments in both directions. We use the last two available points in each direction, falling back to constant position for a singleton. We add up to six neighbours within 4r per direction. No simulator identity is needed to generate proposals.

| Target movie | Anchors | True links | Arc bank | With physical links | With extrapolation | Final F1 ceiling |
|---|---:|---:|---:|---:|---:|---:|
| 2.84 MHz | 3,510 | 1,363 | 541 (39.69%) | 1,062 (77.92%) | 1,170 (85.84%) | 92.38% |
| 7.24 MHz | 30,320 | 10,961 | 1,403 (12.80%) | 4,427 (40.39%) | 5,458 (49.79%) | 66.48% |

For C covered true endpoints out of T, an oracle that selects only these links scores 2C/(T+C). The old ceilings of 56.83% and 22.69% were below physical tracking. The expanded bank still misses about half the positives on movie 2.

![Endpoint coverage, number of candidates and oracle F1. Dashed lines show the physical tracker.](results/long_bridge/hybrid_support.png)

### 2. Sample coherent paths and audit the changes

For each candidate the [path bank](src/sbulm/splice_bank.py) joins the physical prefix of the anchor to the backward suffix of the endpoint at eight possible cuts, or leaves the interior empty. Two private no-link options allow an empty continuation or a retained prefix. Each endpoint has a uniform base measure over its latent options, including coincident paths. A small [neural scorer](src/sbulm/splice_fit.py) uses geometry, changes in velocity, gaps, intensity and agreement with physical tracking. Its training loss combines endpoint log loss and Brier score with an auxiliary interior log loss weighted by 0.3.

The joint law multiplies the path weights subject to exclusive use of every positive detection at **every frame**. Starting from empty continuations, a [Gibbs sweep](src/sbulm/splice_gibbs.cpp) visits the anchors in random order. Each update samples a complete path among those still available and adds its conditional endpoint probabilities to the marginal estimate. The empty option permits removal of conflicts. These conditional updates preserve the finite model distribution. Finite runs can retain initialisation bias. The bridge operates on discrete fragments.

A separate diagnostic pools four 64-sweep runs. Keeping only physical links at decoding gives 66.71% / 47.24% F1. Allowing new links raises this to 67.43% / 49.33%. The paired differences in points are +0.71 [−0.21, 1.62] and +2.08 [1.88, 2.28]. Of 99 / 229 newly correct links, 94 / 201 follow a previous stop and just 5 / 28 replace a wrong positive identity. At offsets 4–10 the raw sampled paths score 70.88% / 41.75% F1 against 71.08% / 43.96% for physical tracking. Marginal endpoint decisions need not form a jointly feasible interior path.

![Reject-only decoding, correct links after stops or identity changes, and interior F1 of complete draws.](results/long_bridge/splice_audit.png)

### 3. Transfer learned probabilities between frequencies

Train on windows 1–30 of one movie, skip window 31, validate on 32–41, then evaluate on all 41 windows of the other movie. Reverse the roles for the second fold. [Direct tuning](src/sbulm/splice_tune.py) searches four weights on the network score, link indicator, physical agreement and visible fraction over five rounds using the marginal Brier score after 16 sweeps. Source validation keeps the original weights when training on movie 1. One-to-one endpoint decoding maximises the sum of selected probabilities minus a cost per link. Validation selects that cost on the source (0.350 for target 1, 0.375 for target 2). We use the same cut across probabilistic methods in each fold.

| 8 ms sampling budget | Brier ↓ 2.84 | Brier ↓ 7.24 | F1 (%) ↑ 2.84 | F1 (%) ↑ 7.24 |
|---|---:|---:|---:|---:|
| Physical, one-hot | 0.53219 | 0.64367 | 65.40 | 42.04 |
| Empirical joint law | 0.39753 | 0.51710 | 65.40 | 42.04 |
| Independent tuned scores | 0.38500 | 0.46346 | 67.32 | 49.73 |
| Learned joint bridge | 0.37930 | 0.45880 | 67.73 | 49.25 |
| Brier-tuned joint bridge | 0.37604 | 0.45880 | 67.29 | 49.25 |

The empirical control estimates the frequencies of no link, physical link and alternatives on the source, spreading alternative mass uniformly. The independent control normalises the tuned weights per anchor and retains the same final one-to-one decoder. Compared with this control the tuned joint law changes Brier by −0.00896 [−0.01226, −0.00589] and −0.00467 [−0.00588, −0.00347]. Its F1 changes by −0.03 and −0.48 points. Compared with physical tracking the F1 changes are +1.88 [0.96, 2.76] and +7.22 [6.82, 7.63] points. At 7.24 MHz precision rises from 50.20% to 87.26% while recall falls from 36.16% to 34.31%.

![Probabilistic and hard endpoint scores at 8 ms with precision and recall by target.](results/long_bridge/splice_timing.png)

**Scope of the comparison.** Four randomised runs use 2 or 8 ms of thread CPU time per window for compiled sampling and marginal accumulation, retaining completed sweeps. The deterministic and independent controls require no sampler. Detection, stitching, feature preparation, scoring and final decoding are outside the budget. At 2 ms the tuned Brier scores are 0.37626 / 0.45959. [Movie 1](results/long_bridge/splice_from_2.json) and [movie 2](results/long_bridge/splice_from_1.json) include a fixed 16-sweep control. Timing varies by host. Intervals use 10,000 paired circular bootstrap replicates with blocks of five windows within each movie. Both synthetic movies have been studied before and use a frozen front end calibrated with domain-specific demonstrations. Transfer concerns the new learned weights. These movies cannot isolate a frequency effect or establish generalisation to native IQ.

### Reproduce the three experiments

Use Linux with FFmpeg, g++ and the project dependencies. Place the extracted synthetic data under `../ultra/challenge_data/` and keep the intermediate cache outside the repository.

```bash
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest discover -s tests -p test_splice_bank.py
python -m sbulm.hybrid_support ../ultra ../hybrid
python -m sbulm.splice_bank ../hybrid
python -m sbulm.splice_fit ../hybrid
python -m sbulm.splice_tune ../hybrid
python -m sbulm.splice_study ../hybrid
python -m sbulm.splice_audit ../hybrid
python -m sbulm.splice_figures
```

## How far does the motion model transfer?

On controlled injections, fitting motion and detection together improves endpoint F1. On the two synthetic ULTRA-SR movies, the original physical tracker is substantially stronger. The transferred generator has a measurable limitation. Only **541 of 1,363** and **1,403 of 10,961** correct endpoint links are present in its local candidate lists. Even perfect ranking within those lists cannot catch the physical tracker.

### 1. A continuous distribution of turn rates

![F1 by motion type and the estimated probability of turning](results/long_bridge/rate_prior.png)

**Setup.** Superpose 32 or 48 persistent trajectories on measured ULMShare IQ. Give each trajectory a noisy starting location at snapshot 3. Use the full 12-snapshot clip at stride four to estimate identity at snapshot 11. Match peaks to injected positions within 1.35 pixels by one-to-one assignment. Keep the 21-pixel centre square and the two-state brightness fluctuations of the earlier [motion study](#3-density-and-turning-motion-outside-training).

Fit on mice 10–11 (2,560 seeds) and select checkpoints on mouse 12 (640). Each training trajectory independently moves straight with probability 0.5 or has a signed angular rate drawn uniformly over ±0.20 rad per snapshot. Test on nine recordings from eight different mice using tiles 8–11. Compare straight motion, alternating turns at ±0.16 rad per snapshot, and randomly mixed motion. Within each population and tile, the three cases share central positions, initial random draws, background, illumination and jitter. Each cell has 36 scenes, for 216 scenes in all.

**Distribution.** The conditional prior has a point mass at zero and seven normalized triangular densities with knots from −0.21 to +0.21 rad per snapshot, 0.07 apart. An MLP trained by angular-rate log likelihood uses summaries of the frozen IQ decoder along arcs and the number of nearby seeds. Its weights depend on the whole observed clip. This is a conditional mixture of trajectory experts. For association, approximate the continuous part by trapezoidal quadrature at the knots. Normalize 33 velocity probabilities within each rate. The fixed mixture puts half its mass at zero and half in a uniform density. All methods use the same velocity grid.

| Motion and population | Straight model | Fixed mixture | Adaptive mixture | Joint fit below |
|---|---:|---:|---:|---:|
| Straight, 32 | 17.15% | 13.80% | 15.05% | 17.29% |
| Turning, 32 | 8.27% | 8.51% | 9.80% | 11.43% |
| Mixed, 32 | 14.25% | 12.17% | 13.45% | 15.81% |
| Straight, 48 | 10.25% | 8.38% | 9.05% | 10.32% |
| Turning, 48 | 5.61% | 5.97% | 6.53% | 7.54% |
| Mixed, 48 | 8.03% | 6.97% | 7.62% | 8.63% |

The table gives scene means of expected-count endpoint F1. Adaptation beats the fixed mixture in every cell but still loses to straight motion on mixed scenes. The binary Brier score for turning versus straight is 0.2480 at 32 and 0.2515 at 48 on mixed scenes. A constant probability of one half scores 0.25. The model has yet to demonstrate reliable recognition of individual turns.

[Density and simulation](src/sbulm/rate_prior.py) · [Prior weights](results/long_bridge/rate_prior.json) · [Measurements](results/long_bridge/rate_study.json)

### 2. Fitting motion and detection under exclusion

![Ablations on mixed injections. Dashed lines show matched counts](results/long_bridge/crowd_fit.png)

Adjust the motion log weights and the eight detection logits with eight trainable coefficients using local crowding, path scores and spatial coverage. Training uses a conditional likelihood per trajectory. With the other reference trajectories fixed, for each velocity multiply its mass by the product over frames of one minus the mass blocked by other identities. Sum over velocities for the normalizer. The numerator sums the likelihood of the labelled path over velocities, flooring off-support label probabilities at 10⁻⁹ for training. This is a smoothed pseudolikelihood objective. The separate fit drops blocking during training. Both fits apply exclusion at inference with no reference information. The peak detector itself stays fixed.

Use two whole-path Gibbs chains of 64 sweeps with the first 16 discarded. Integrate conditional endpoint probabilities. The sampler uses exact conditional steps for the discretized model. Short chains can retain bias. Expected-count F1 is twice the sum of the probabilities assigned to true positive links divided by expected plus observed positive counts. Multiclass Brier includes the miss class.

| Mixed scenes | F1, 32 | F1, 48 | Brier, 32 | Brier, 48 |
|---|---:|---:|---:|---:|
| Adaptive before fitting | 13.45% | 7.62% | 0.4578 | 0.4132 |
| Separate fit | 11.19% | 6.05% | 0.4565 | 0.4133 |
| Motion correction alone | 15.81% | 8.72% | 0.4541 | 0.4137 |
| Detection correction alone | 13.46% | 7.39% | 0.4571 | 0.4196 |
| Both corrections | 15.81% | 8.63% | 0.4533 | 0.4193 |

Relative to the adaptive model, paired F1 gains for the joint fit are 2.60 points at 32 (95% interval 1.64 to 3.71) and 1.04 at 48 (0.56 to 1.53). Paired contrasts weight mice equally, grouping both recordings from mouse 15, with 10,000 bootstrap draws. Intervals describe variation across these backgrounds. No adjustment is made for multiple comparisons.

**Which part helps?** Switch off one set of fitted coefficients at a time without refitting. Motion accounts for nearly all of the F1 gain. At 48, detection adjustment increases mean predicted count from 11.56 to 13.96 for 11.92 matched endpoints. It raises recall from 8.46% to 9.16% while worsening mean Brier. The joint fit should not be interpreted as a general calibration improvement.

[Objective](src/sbulm/crowd_fit.py) · [Coefficients](results/long_bridge/crowd_fit.json) · [Joint and independent scores](results/long_bridge/crowd_study.json) · [Ablations](results/long_bridge/crowd_parts.json)

### 3. ULTRA-SR identities and a native IQ control

![Soft and decoded endpoint F1 on ULTRA-SR and held-out peak proximity in ULMShare](results/long_bridge/rate_transfer.png)

**ULTRA-SR.** Use 41 disjoint windows of 12 frames per 500-frame synthetic challenge movie, discarding the last eight frames. Match detections at offsets 3 and 11 to the supplied identities. All detected anchors enter scoring, including false positives. The generator receives magnitude images with phase channels zeroed, detector-standardized amplitudes and distances in half-matching-radius units. Reuse the published demo-tuned detector and the existing physical stitching parameters. The generator weights are frozen. The challenge movies have informed earlier development. Independent simulator IDs do not make this a blind challenge submission.

| Endpoint identity at lag 8 | 2.84 MHz | 7.24 MHz |
|---|---:|---:|
| Anchors / true links | 3,510 / 1,363 | 30,320 / 10,961 |
| Straight, soft F1 | 26.58% | 9.59% |
| Adaptive, soft F1 | 25.83% | 9.08% |
| Joint, soft F1 | 29.10% | 9.20% |
| Straight, hard F1 | 27.03% | 11.84% |
| Adaptive, hard F1 | 26.43% | 11.78% |
| Joint, hard F1 | 32.34% | 12.89% |
| Distance assignment, hard F1 | 30.53% | 5.49% |
| Physical stitching, hard F1 | **65.40%** | **42.04%** |

Pool counts over windows. Hard generator decisions maximize summed endpoint class probability with exclusive positive peaks and private misses. The distance control assigns endpoints with a miss cost of four matching radii. The physical tracker links adjacent detections using velocity and stitches gaps. Its demo calibration gives it domain information absent from the transferred generator. These scores use different windows and denominators from earlier long-horizon tables.

**An upper bound on the current model.** Count each matched endpoint that appears among the three nearest peaks within 2.5 model units of any terminal hypothesis. Even allowing incompatible paths, at most C correct links can be output if C of T true links are available. Predicting only those C gives an upper bound of 2C/(T+C). The resulting limits are 56.83% and 22.69%. Physical stitching already exceeds both. Of the 947 and 3,963 correct physical links, respectively 521 and 3,024 are missing from the generator's support. The next experiment should include physically propagated proposals and measure this coverage before fitting a new ranking rule.

**Native ULMShare.** Use no injected signal. Fit clutter and scales on frames 0–47. From 12 observations at frames 48–81 (stride three), extrapolate sampled motion to frame 84 without observing it. Enroll interior peaks at the fourth snapshot. Across 117 nonempty tiles, 1,586 seeds and eight mice, measure predicted mass within 1.35 pixels of any held-out peak. Average seeds within mice, then mice equally. The joint model scores 34.86%, time shuffling with fixed enrollment 35.50% and stationary extrapolation 36.27%. The joint minus shuffled contrast is −0.64 points (−1.81 to +0.53). This proximity test has no identity labels. It provides no evidence of useful temporal transfer.

[ULTRA-SR windows](results/long_bridge/rate_ultra.json) · [Physical baseline and coverage](results/long_bridge/rate_physical.json) · [Native forecasts](results/long_bridge/rate_native.json) · [Summary and uncertainty](results/long_bridge/rate_summary.json)

### Reproduce the transfer experiments

Use the existing CPU and experimental dependencies, FFmpeg and g++ with C++17. Place the extracted ULTRA-SR archives under ../ultra so that challenge_data contains simu1 and simu2. Existing detector settings and stitching weights are included in the repository. Skip fitting commands to use the archived models. Only the final command is needed to rebuild the figures from archived measurements.

```bash
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest discover -s tests -p test_rate_transfer.py
python -m sbulm.rate_prior ../mouse-cache
python -m sbulm.rate_study ../mouse-cache 1
python -m sbulm.crowd_fit ../mouse-cache
python -m sbulm.rate_study ../mouse-cache 2
python -m sbulm.rate_study ../mouse-cache 3
python -m sbulm.rate_transfer ../ultra
python -m sbulm.rate_physical ../ultra
python -m sbulm.rate_native ../mouse-cache
python -m sbulm.rate_figures
```

Derived analyses of [Lerendegui et al., ULTRA-SR Synthetic Data, v1.0.0](https://doi.org/10.5281/zenodo.7271766) and [Rauby et al., ULMShare](https://doi.org/10.1038/s41597-026-08523-2) via [Open-H-RF](https://huggingface.co/datasets/nvidia/Open-H-RF/tree/main/ulmshare), CC BY 4.0. No raw movies or IQ are redistributed.

## What improves the final identity probabilities?

On controlled ULMShare injections, updating conflicting paths in pairs reduces sampling error at a fixed CPU budget. A second experiment changes the path distribution itself. At 32 bubbles its expected-count endpoint F1 increases from 14.03% to 20.72%. The hardest test is motion outside the training distribution.

### 1. Local collective Gibbs on the archived path bank

![Endpoint errors for four Gibbs kernels under two time limits and a fixed number of sweeps](results/long_bridge/local_pairs.png)

**Same target.** Start from the [archived finite path laws](results/long_bridge/frontier_study.json), with eight path indices per bubble and a uniform law over collision-free index tuples. A zero destination can be shared. Use the original exact marginals only as training or evaluation targets. For each interacting pair count forbidden index pairs C, the largest number P of choices blocked by a single choice in either direction and the sum D of the two graph degrees. Greedily match disjoint pairs in descending order of positive scores

    C + a P + b (D − 2) − c.

Learn (a, b, c) by five rounds of cross-entropy search using 1 ms runs, averaging squared probability error across all snapshots and the endpoint with equal weights. Fit on mice 10–11 and select on mouse 12. The [recorded fit](results/long_bridge/local_pairs.json) chose (−0.097, −0.266, 5.977). The greedy control uses C alone. Both use only the fixed conflict graph, independent of the current sampled configuration.

**Exact conditional update.** With the rest fixed, count allowed partners for each feasible first path. Draw a row proportional to its count and a uniform allowed partner. Each feasible pair has probability 1 divided by the total count. Accumulate both normalized row and column counts during the visit. Unpaired bubbles use single-site Gibbs. Randomize block order each sweep. Each conditional update leaves the target invariant and the all-miss option connects the state space. This argument concerns the kernel. Short, timed estimates can still have bias.

| Mean endpoint squared probability error × 10⁶ | 16 at 1 ms | 16 at 4 ms | 32 at 1 ms | 32 at 4 ms |
|---|---:|---:|---:|---:|
| Previous single-site Gibbs | 42.64 | 9.05 | 152.64 | 36.59 |
| Single-site, integrate during visit | 41.32 | 10.66 | 142.80 | 34.85 |
| Greedy pairs | 18.16 | 4.40 | 80.94 | 19.57 |
| Learned pairs | 16.29 | 4.28 | 82.38 | 19.83 |

Compare eight randomized repeats on 36 held-out scenes per size. Charge graph setup, block selection, simulation and integration to the thread CPU clock, excluding common path construction and compilation. Count only complete sweeps. At 32 bubbles and 4 ms, learned selection uses 6.61 pairs per scene versus 11.97 greedy. Its endpoint error falls on all eight mice relative to the original Gibbs implementation. The paired difference in millionths is −14.89 (95% interval −20.69 to −9.93) versus original Gibbs and +0.74 (−1.08 to +2.69) versus greedy pairs. At 512 sweeps greedy pairs also have the lower mean error, 83.37 versus 94.17. Pair conditioning and integration help. The data do not establish an advantage for learning the matching rule.

[Kernel](src/sbulm/local_pairs.cpp) · [Optimizer and benchmark](src/sbulm/local_pairs.py) · [All contrasts](results/long_bridge/expanded_summary.json)

### 2. Generating trajectories for omitted identities

![Endpoint F1, multiclass Brier score and correct probability on omitted identities](results/long_bridge/expanded_study.png)

**Changed target.** Recreate the same 72 test scenes, noisy enrollment and peak matching. Train on 64 separate 16- or 32-bubble scenes from mice 10–11 (1,536 seeds), select by unweighted loss on 16 scenes from mouse 12 (384 seeds). Use eight future snapshots up to 32 native frames after enrollment. This is offline association using the entire IQ window. Injection identities are defined by one-to-one distance matching within 1.35 pixels. No native trajectories are labelled.

A shared MLP scores each candidate velocity and emits eight detection logits. It sees nearest-peak distance, magnitude and relative phase, bilinearly sampled complex IQ magnitude and normalized lag-one complex products along the tube. A single velocity is shared across all eight steps. Each step chooses a miss or one of the three nearest peaks within 2.5 pixels with the existing spatial kernel. The new grid has 32 directions at two speeds plus a stationary atom. A control subsamples 16 directions per speed from the same trained network.

Minimize the negative log likelihood of the eight labels divided by eight plus endpoint negative log likelihood, integrating out velocity in each term. Use a 10⁻⁷ spatial floor for training. In the weighted run, double the endpoint term for positive training matches missing from that seed's original eight sampled paths. This emphasizes difficult positives and changes the training objective. The omission flag and injection labels are never network inputs.

Apply the [whole-path Gibbs correction](src/sbulm/refresh_paths.py) to the new law. For a candidate velocity, multiply its weight by the product of unoccupied class masses including misses, then sample the velocity and a feasible path conditionally. This targets the product of the learned path distributions conditioned on exclusion. Use two chains of 64 sweeps discarding 16 each, and integrate endpoint probabilities. Finite-chain convergence is unproven. The independent control can assign one peak to multiple bubbles.

| 32 bubbles | Endpoint F1 ↑ | Brier ↓ | Mean correct mass on 189 omitted links ↑ | Correct marginal modes among 189 |
|---|---:|---:|---:|---:|
| Frozen decoder, 33 velocities | 14.03% | 0.5430 | 3.61% | 0 |
| New network, 33 at inference | 19.04% | 0.4697 | 9.19% | 6 |
| New network, 65 | 20.00% | 0.4521 | 10.29% | 6 |
| Weighted training, 65 | 20.72% | 0.4465 | 11.93% | 9 |
| Weighted, independent | 22.42% | 0.4501 | 15.21% | 18 |

The 189 links are the 390 matched endpoints minus 201 present in the finite bank. The previous full decoder already covers them individually. The gain here concerns their probability. The frozen baseline uses fresh Gibbs seeds, explaining a small difference from the older 0.5421 Brier result. Marginal modes include the miss class and are scored per seed. They need not form one feasible assignment.

F1 uses twice the total correct positive probability divided by predicted plus observed positive counts. Brier sums squared class errors including misses and averages over seeds. At 32 bubbles the weighted model gains 7.25 F1 points (95% interval 4.71 to 9.67) relative to the frozen decoder and 0.72 (0.45 to 1.03) relative to unweighted training. At 16 bubbles F1 increases from 21.92% to 31.51% relative to the frozen decoder. Compared with independent predictions at 32, enforcing exclusion reduces F1 by 1.84 points and the Brier change is inconclusive. These results motivate studying missed detections under crowding.

[Training and simulator](src/sbulm/expanded_generator.py) · [Unweighted weights](results/long_bridge/expanded_net0.json) · [Weighted weights](results/long_bridge/expanded_net1.json) · [Per-scene scores](results/long_bridge/expanded_study.json)

### 3. Density and turning motion outside training

![Straight and curved injections with 32 or 48 bubbles and two equal-size geometry controls](results/long_bridge/turn_control.png)

Hold the weighted network fixed. Use four different tiles (4–7) from each of the nine test recordings. Inject 32 or 48 bubbles over the same 21-pixel square. For each density and seed, reuse the background, central positions, velocities at snapshot 6, brightness process, phase and jitter when changing straight motion to constant turning at ±0.16 rad per snapshot. Alternate signs by bubble. Each cell has 36 scenes. Populations use separate draws. These are new scenes from the same eight test mice.

**Exploratory geometry control.** After observing the loss under turning motion, evaluate two banks with 193 motion hypotheses each. One uses 96 directions at two speeds. The other uses 32 directions at two speeds with three angular rates (0 and ±0.12 rad per snapshot), anchored at enrollment. Both include one stationary atom. All bubbles see the same options, without the injected rate or sign as input. The cost is matched by hypothesis count only. The comparison also changes angular resolution and prior mass.

| Density and motion | Frozen 33 | Weighted 65 | 193 straight | 193 including arcs |
|---|---:|---:|---:|---:|
| 32, straight | 13.48% | 18.32% | 18.50% | 14.11% |
| 32, turning | 6.89% | 8.24% | 8.32% | 12.81% |
| 48, straight | 8.99% | 10.48% | 10.47% | 8.70% |
| 48, turning | 4.70% | 5.39% | 5.48% | 7.68% |

Switching from 193 straight hypotheses to the mixed bank raises endpoint F1 on turns by 5.02 points at 32 bubbles (3.29 to 6.59) and 2.39 at 48 (1.54 to 3.28). On straight motion it costs 4.81 and 1.96 points, respectively. At 48 on turns only one of 299 omitted matches becomes the top class with arcs. The two most important limitations are low absolute recovery and the lack of an independently validated way to select curvature. A natural next test is to infer turn probabilities per trajectory and freeze the choice before opening new recordings.

**Uncertainty and scope.** Tables average scenes except for pooled counts and probabilities on omitted links. Contrasts average paired differences within each mouse, counting both recordings of mouse 15 together, then weight the eight mice equally. Intervals are 95% percentile intervals from 10,000 mouse bootstrap draws. They describe variability across these backgrounds, with no adjustment for multiple comparisons or retraining. These are controlled persistent injections with known noisy enrollment. Physical survival and native identity tracking remain untested here.

[Shift measurements](results/long_bridge/expanded_shift.json) · [Geometry control](results/long_bridge/turn_control.json) · [Code](src/sbulm/turn_control.py)

### Reproduce the three studies

From a checkout with the CPU and experimental dependencies, use Linux and g++ with C++17 for the timing study. The first benchmark needs only the archived reference file. The generation experiments require the ULMShare IQ cache and the earlier decoder. The training command refreshes both saved networks. Skip it to evaluate the archived weights. Timing and fitted timing coefficients depend on the host. The last command regenerates summaries and figures from archived measurements.

```bash
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest discover -s tests -p test_expanded_paths.py
python -m sbulm.local_pairs
python -m sbulm.expanded_generator ../mouse-cache
python -m sbulm.expanded_study ../mouse-cache
python -m sbulm.expanded_study ../mouse-cache --shift
python -m sbulm.turn_control ../mouse-cache
python -m sbulm.expanded_figures
```

Derived injections use [Rauby et al., ULMShare](https://doi.org/10.1038/s41597-026-08523-2) via [Open-H-RF](https://huggingface.co/datasets/nvidia/Open-H-RF/tree/main/ulmshare), CC BY 4.0. No raw IQ is redistributed.

## Can we follow 32 bubbles with local conflicts?

Two separate questions matter. Can a sampler reproduce the probabilities of a given set of paths? Does that set contain enough of the correct links? On 32-bubble injections, learning the proposal roughly halves marginal error relative to adaptive pairwise selection at 4 ms. Gibbs is still faster per useful update in this benchmark. Only 201 of 390 matched endpoints occur among the proposed paths.

### 1. A sparse reference for 16 and 32 bubbles

![Exact inference completion, frontier sizes and F1 for the three path models](results/long_bridge/frontier_study.png)

**Wide-field injections.** Use 36 test scenes per population across nine ULMShare recordings (mice 13–20, two recordings for mouse 15). In each 50 × 50 patch superpose the measured point response of every injected source with subpixel interpolation and complex gain. Sources move at 0.7–1.15 pixels per snapshot plus jitter. They persist through the sequence but fluctuate between bright and faint states. Sample 12 snapshots from frames 48–92 at stride four. Use squares of side 30 or 21 pixels for the distribution of nominal centres. The tighter condition induces more conflicts.

Provide one noisy seed per injected bubble at snapshot 3 (0.28 pixel standard deviation) and predict eight future associations, up to 32 native frames later. Detect all local peaks above four times the local scale, removing the previous global cap of twelve. Endpoint labels come from one-to-one matching within 1.35 pixels. This tests association with known enrollment. No native bubble identities, births or deaths are inferred here.

**Two explicit restrictions.** Reuse the trained [33-velocity IQ decoder](results/long_bridge/path_decoder.json) at zero continuation offset on the wider field. For each velocity and time, retain up to three peaks within 2.5 pixels. Transfer excluded Gaussian mass to misses (about 1.7 percentage points per time at 32 bubbles). Then draw seven complete paths per seed and add an all-miss option. Equal weights apply to the eight indices, including duplicate paths. This empirical law differs from both the full decoder and the earlier smaller-field experiments. A joint state chooses one path per seed and forbids sharing a positive peak at any time.

**Exact calculation on this finite set.** Two partial assignments can be merged whenever they forbid the same choices for the remaining seeds. Store one bit mask per remaining seed and add the probability masses of identical states. A reverse pass gives all path marginals. Process seeds greedily to minimize the number of affected future seeds. This changes the runtime without cutting any edge of the finite conflict graph. The worst case is still exponential.

| Test scenes per size | 16 bubbles | 32 bubbles |
|---|---:|---:|
| Random order, within 4,000 states per step | 34/36 | 1/36 |
| Conflict order, within 4,000 | 36/36 | 31/36 |
| Conflict order, within 30,000 | 36/36 | 36/36 |
| Stress test, 12 fresh choices, within 4,000 | 35/36 | 12/36 |
| Median peak states for eight choices | 14.5 | 808 |
| Median Python contraction time, CPU ms | 0.67 | 19.40 |
| Matched endpoint present in bank | 144/226 | 201/390 |

The last column spans very different regimes. Median peak states grow from 196 to 1,782 between the wider and denser settings. The code also contracts each snapshot for one draw of the full velocity vector. This conditions on velocities. Exact integration over all 33³² velocity vectors is outside the benchmark.

**Does greater support help?** As a separate control, redraw each seed's whole path from the local decoder given the others. Multiply each of 33 velocity masses by its available class mass at every time, normalize and integrate endpoint classes. Use two Gibbs chains, 64 sweeps each with 16 discarded. There is no mandatory all-miss atom in this law. This comparison changes both the support and its weighting. It is separate from the timed comparisons below.

| Endpoint result, 32 bubbles | Expected-count F1 ↑ | Identity Brier ↓ |
|---|---:|---:|
| Independent finite choices, conflicts possible | 14.65% | 0.5871 |
| Exact exclusive finite law | 13.00% | 0.5699 |
| Regenerated exclusive paths | 14.03% | 0.5421 |

All 390 matched endpoints occur within the expanded local candidate lists. Individual availability does not guarantee that every correct path can be recovered together. The paired change in Brier relative to the exclusive bank is −0.0306 (95% mouse bootstrap interval −0.0495 to −0.0110). F1 changes by +1.19 points (−0.11 to +2.64). Tables average scenes, while paired contrasts give each of eight mice equal weight. At 16 bubbles, regenerating paths changes F1 from 20.09% to 22.04%.

[Exact references, candidate indices and coverage](results/long_bridge/frontier_study.json) · [Regeneration control](results/long_bridge/refresh_paths.json) · [Frontier algorithm](src/sbulm/frontier.py)

### 2. Learn the proposal under a CPU budget

![Squared endpoint error at 1 ms, 4 ms and 512 updates](results/long_bridge/timed_moves.png)

Generate one joint configuration by visiting seeds in the conflict order. Remove occupied alternatives before drawing each path. Suppose a future seed has k choices still available and a proposed path blocks c of them. Set f = c/k. Sum the following term over future seeds to obtain a logit and clip the sum to [−20, 20].

    log(1 − f) × [θ₀ + θ₁ f + θ₂ (1 − k/8)]

The all-miss path always remains available. A static baseline counts all eight future choices before any previous exclusions. The adaptive pair baseline updates the free choices with coefficients (1, 0, 0). Both baselines operate on complete path conflicts here. The earlier velocity-pool benchmark has a different target. Since the new target is uniform over compatible path-index vectors, independent Metropolis–Hastings accepts with probability min(1, q(old)/q(new)). Compute q as the product of normalized sequential probabilities. Retain the previous state on rejection. This preserves the specified law at stationarity.

**Optimization.** Use the cross-entropy method to fit the three proposal coefficients on 24 scenes from mice 10–11. Minimize the average of the eight-time marginal error and the final-time error at 1 ms. Each error sums squared probability differences over peak classes including misses, then averages over seeds. Use the exact finite reference. Select one of five checkpoints on 12 scenes from mouse 12. Endpoint ground truth is absent from the optimization. The fitted coefficients are approximately (0.991, −0.485, 0.422).

**Held-out evaluation.** For each scene use eight repetitions with randomized method order. Compare full independent MH updates with random-order Gibbs sweeps over the same finite states. Average one-site conditional probabilities for all methods, including rejected states. Start MH from its first proposal and Gibbs from misses. Use the same thread CPU deadline for each method, counting only complete updates before it. The clock includes policy setup, sampling and conditional averaging. Detection, path construction, shared conflict ordering, compilation and final scoring are excluded. The separate 512-update control uses fresh seeds and the frozen coefficients. A sweep and a joint proposal have different costs.

| 32 bubbles, mean squared endpoint error × 10⁶ ↓ | 1 ms | 4 ms | 512 updates |
|---|---:|---:|---:|
| Adaptive pairs + MH | 606 | 160 | 292 |
| Learned proposal + MH | 324 | 80 | 136 |
| Random-order Gibbs | 135 | 34 | 170 |

At 4 ms the learned proposal lowers error relative to adaptive pairs in all eight mice (mouse-weighted change −80.5 × 10⁻⁶, paired 95% bootstrap interval −162.8 to −25.4 × 10⁻⁶). At 16 bubbles the corresponding interval includes zero. At 32 bubbles Gibbs completes about 2,322 sweeps versus 940 learned proposals in 4 ms. Gibbs wins at matched time. The numerical ranking reverses at fixed update count, where the difference is uncertain. These scores measure agreement with the finite reference, independently of the physical identity scores above.

[Timed runs and learned coefficients](results/long_bridge/timed_moves.json) · [Fixed-update control](results/long_bridge/fixed_moves.json) · [Summaries and paired intervals](results/long_bridge/frontier_summary.json)

### Reproduce the two scale studies

Use the CPU setup, h5py and hdf5plugin for the wide-field injections. The timing kernel requires Linux thread CPU clocks and a C++17 compiler. Its training and throughput vary with the host. The archived references suffice to run the timed study. The fixed-update command reuses the coefficients in the current timed results. The final command rebuilds both figures from the archived measurements alone.

```bash
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest discover -s tests -p test_frontier.py
python -m sbulm.frontier_study ../mouse-cache
python -m sbulm.timed_moves
python -m sbulm.timed_moves --fixed
python -m sbulm.refresh_paths ../mouse-cache
python -m sbulm.frontier_figures
```

Derived injections and measurements use [Rauby et al., ULMShare](https://doi.org/10.1038/s41597-026-08523-2) via [Open-H-RF](https://huggingface.co/datasets/nvidia/Open-H-RF/tree/main/ulmshare), CC BY 4.0. No raw IQ is included.

## Which parts of a larger bridge need learning?

At eight starting detections, a simple pairwise calculation selects proposals about as well as our learned approximation and costs less. Direct calibration training improves some probability scores on injected trajectories, with a small loss in endpoint F1 for IQ. A pulsed row-column simulation separates motion between the two events from loss of coherence.

### 1. Correcting multi-trajectory proposals

![Acceptance and CPU time in the 33-velocity model and error in the two-velocity check](results/long_bridge/collective_check.png)

Start from the [two-path model](#1-exact-bridge-for-two-competing-paths). Given one velocity per anchor, each snapshot has categorical weights over peaks and a shared miss class. Compute its probability of being collision-free by dynamic programming. When adding a peak, leave it unused or assign it to one previously unassigned anchor. Track subsets of anchors and multiply in miss probabilities for those still unassigned at the end. This costs O(peaks × n × 2ⁿ) per frame. Reverse the recursion to sample compatible paths or obtain all endpoint marginals. Fixed endpoints are supported by zeroing incompatible weights without renormalizing. They are left free in the benchmark.

**Correction.** Draw K independent velocity vectors from the decoder. Select index j with probability proportional to a positive estimate A of the joint normalizer Z, the product of the snapshot probabilities. The independent Metropolis–Hastings weight on this augmented state is

    W = Z(v_j) × mean(A(v_1), …, A(v_K)) / A(v_j).

Use the ratio of successive weights, retaining the previous state on rejection. Multiplying proposal mass by W cancels the selection probability, leaving the product of the K decoder laws times Z(v_j)/K. The selected marginal therefore has the desired invariant distribution. Finite runs can still be biased. A pool of one recovers direct MH.

The pairwise method multiplies pair compatibility probabilities and caches tables over velocity pairs. The learned alternative fits ridge regression to exact log normalizers on mice 10–11 using eight permutation-invariant features including pair and triple overlaps. Both use K = 12. Per group we evaluate 128 proposals, discard eight states and integrate endpoint choices. Use the busiest of the first four snapshots, its n strongest peaks and eight future snapshots. Each size uses four eligible scenes in each of nine ULMShare recordings. These are detected anchors, potentially including clutter. The 36 groups per size are not independent animals.

| Eight anchors | Acceptance, 33 velocities | CPU ms per chain | Squared error, two velocities |
|---|---:|---:|---:|
| Direct MH | 53.9% | 56.6 | 0.01322 |
| Pairwise selection + MH | 82.0% | 58.7 | 0.00368 |
| Learned selection + MH | 81.6% | 85.8 | 0.00378 |

For the exact error check only, keep the highest-weight velocity and a competitor maximizing decoder weight times squared distance between class distributions. Give each probability one half and enumerate all 2ⁿ combinations. Report the sum of squared endpoint probability errors at lag 32 averaged over seeds and groups. The full model uses 33 velocities per anchor. Its timing includes proposal selection, exact compatibility, MH and endpoint integration after decoding. The methods use the same number of exact evaluations, with different CPU times. The current learned implementation recomputes higher-order features. The small difference between pool errors is descriptive.

[Sampler](src/sbulm/collective_law.py) · [Per-group measurements and learned coefficients](results/long_bridge/collective_check.json)

### 2. Training the distribution for calibration

![Training with known competitors, assessed with hidden associations at inference](results/long_bridge/path_calibration.png)

Start from the [lifetime networks](results/long_bridge/lifetime_weights.json). During conditional training, remove peaks occupied by other labelled trajectories, then integrate velocity and duration under the resulting exclusive conditional. Compare six epochs of conditional path likelihood with a loss combining multiclass Brier, twice the squared return calibration residual averaged over five soft bins, and 0.04 times path negative log likelihood. Horizon weights rise linearly from one to three. Stop gradients through bin membership. Select checkpoints with the same validation score for both objectives. An exploratory control repeats both fits without reserving competitors during training and validation.

At inference, all variants use the previous 12-sweep Gibbs procedure with no reference associations. Use the same mice 10–11 for fitting, 12 for selection and 13–20 for evaluation. The 576 scenes contain 17,228 anchors on nine measured backgrounds with **injected** identities. Compute expected-count F1, multiclass identity Brier and return expected calibration error (ECE, ten fixed bins) by recording, then average by mouse. ECE is an absolute probability gap, distinct from the identity score.

| Training at lag 32 | Predicted return | F1 ↑ | Identity Brier ↓ | Return ECE ↓ |
|---|---:|---:|---:|---:|
| Magnitude, likelihood | 16.88% | 14.78% | 0.2156 | 6.27% |
| Magnitude, calibrated loss | 17.74% | 14.76% | 0.2136 | 6.52% |
| IQ, likelihood | 18.71% | 15.32% | 0.2323 | 8.46% |
| IQ, calibrated loss | 17.13% | 14.67% | 0.2227 | 7.77% |
| No reserved competitors, magnitude, likelihood | 14.14% | 13.36% | 0.2104 | 6.43% |
| No reserved competitors, magnitude, calibrated loss | 14.89% | 13.26% | 0.2086 | 6.38% |
| No reserved competitors, IQ, likelihood | 15.97% | 14.15% | 0.2257 | 8.18% |
| No reserved competitors, IQ, calibrated loss | 15.06% | 13.88% | 0.2192 | 7.77% |

The actual return rate is 12.78%. For conditional IQ training the paired change in Brier is −0.0096 (mouse bootstrap 95% interval −0.0216 to +0.0004) and F1 falls 0.66 points. For magnitude without reserved competitors the Brier change is −0.00186 (−0.00320 to −0.00072). Neither experiment establishes a clear reduction in return ECE. The earlier spatially adjusted magnitude result (0.1957 Brier) remains better with access to extra calibration injections on the target acquisition. Repeated development on this split limits generalization claims.

[Conditional weights](results/long_bridge/calibration_weights.json) · [Measurements](results/long_bridge/path_calibration.json) · [Control weights](results/long_bridge/free_weights.json) · [Control measurements](results/long_bridge/free_training.json) · [Paired contrasts](results/long_bridge/collective_summary.json)

### 3. Pulsed RCA with motion between transmissions

![One simulated echo and the routing Brier for two assumed coherence times](results/long_bridge/rca_pulse.png)

Simulate the [planned pairs](docs/rca_protocol.md) with finite row and column apertures. A 32 + 32 array has 0.5 mm pitch, 90% active strip width and a 2 mm taper at each end of its 16 mm lines. Integrate the scalar Fresnel kernel over both axes, focus the transmit dimension at 78 mm and retain each orthogonal receive channel. Use cascaded Gaussian transmit and receive responses with 60% combined half-amplitude bandwidth at 2.03125 MHz. The 41 frequency bins span ±1 MHz and give a 20 µs complex baseband window. Panel A shows the channel norm of one noiseless response at 40 mm/s with a 1 ms delay. Doubling quadrature density changes this example's response tensor by 0.013% in relative norm.

Two sources cross or reverse at 25 mm/s lateral speed, with 1.2 or 2.4 mm elevation separation. Both share axial velocity 0, 15 or 40 mm/s. Simulate both firing orders and six delays over 13 pairs spaced 20 ms apart. Within each pair, source gains have correlation exp(−delay / τ). They are independent between pairs. The assumed τ values of 1 and 8 ms are sensitivity scenarios. The earlier matrix data do not determine the single-bubble RCA coherence time.

Integrate circular Gaussian gains analytically under each routing hypothesis with equal priors. The channel noise has unit variance and gain variance is five for unit-norm on-axis steering. Generate common projected noise for all likelihoods using their joint Gram matrix. There are 144 settings and 256 balanced trials per setting, totalling 36,864 simulations. Motion known uses the true velocity, pulse and coherence. The frozen model retains motion between pairs while ignoring it inside each pair.

| At 4 ms | Correct routing, motion known | Brier, motion known | Frozen | Axial error +5 mm/s inside pair | Assumed perfect coherence |
|---|---:|---:|---:|---:|---:|
| τ = 1 ms | 51.5% | 0.2498 | 0.2499 | 0.2498 | 0.3707 |
| τ = 8 ms | 78.2% | 0.1461 | 0.2944 | 0.1528 | 0.1549 |

At short coherence time and 4 ms delay, a probability of one half is competitive. With long memory, compensating motion matters more. Keep the short-delay arm and the 4 ms control in the planned study. The known trajectories and matched propagation assumptions give an oracle comparison. Hardware responses, true bubble dynamics, clutter, multiple scattering and independent optical labels remain unvalidated. For finite line-element and edge-wave context see [Rasmussen et al., IEEE TUFFC 62, 947–958 (2015)](https://doi.org/10.1109/TUFFC.2014.006531).

[Simulator](src/sbulm/rca_pulse.py) · [Results and example complex return](results/long_bridge/rca_pulse.json)

### Reproduce the multi-anchor studies

Use the CPU setup with h5py and hdf5plugin for the [Rauby et al. ULMShare](https://doi.org/10.1038/s41597-026-08523-2) recordings via [Open-H-RF](https://huggingface.co/datasets/nvidia/Open-H-RF/tree/main/ulmshare), CC BY 4.0. The first two studies use derived injections on those backgrounds. The RCA experiment is fully simulated. The final command rebuilds the plots from archived results.

```bash
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest discover -s tests -p test_collective_pulse.py
python -m sbulm.collective_check ../mouse-cache
python -m sbulm.path_calibration ../mouse-cache
python -m sbulm.path_calibration ../mouse-cache --free
python -m sbulm.rca_pulse
python -m sbulm.collective_figures
```

## What changes when we enforce exclusivity before sampling?

In 576 controlled scenes, integrating the remaining detection choices cuts the error of estimated identity probabilities by a factor of 12 relative to repairing sampled conflicts. That result measures agreement with an exact, two-anchor model. For tracking performance against injected labels, learning a lifetime distribution helps. Adding phase has a less consistent effect.

### 1. Exact bridge for two competing paths

![Endpoint error against the exact two-source posterior at several sampling budgets](results/long_bridge/paired_paths.png)

Use the archived IQ [path decoder](results/long_bridge/path_decoder.json) at zero offset. For each scene choose the pair of detections with the largest predicted number of future collisions among pairs starting in the same one of the first four snapshots. Each path has one of 33 velocities. A missing observation is class zero. Two tracks can miss together but cannot use the same positive class.

For given velocities, let p and q be their predicted class probabilities at one time. The probability of a valid assignment is Z = 1 − Σⱼ₊ pⱼqⱼ, summing only over positive classes. Multiply the velocity probabilities by the product of Z over all future snapshots, then normalize over 33² velocity pairs. At a pinned endpoint use the probability of the specified valid pair in place of Z. Draw both paths from their joint distribution conditional on compatibility. This is exact conditioning for the specified discrete model. The experiment leaves endpoints free to test their probabilities. Enumeration tests also check fixed endpoints.

| Squared error of the endpoint distribution, lag 32 | 8 draws | 32 | 128 | 256 |
|---|---:|---:|---:|---:|
| Discard one random claimant on conflict | 0.06958 | 0.02451 | 0.01396 | 0.01209 |
| Draw compatible paths | 0.05584 | 0.01382 | 0.00356 | 0.00182 |
| Also integrate endpoint choices | 0.03138 | 0.00749 | 0.00189 | 0.00100 |

Errors sum over endpoint classes and average over the two anchors. The last line uses the conditional marginal for each sampled velocity pair (Rao–Blackwellization). Direct summation gives the reference. Draw counts are matched, wall times differ. This experiment conditions a conditional path model on an event, without fitting prescribed Schrödinger endpoint marginals. [Per-recording results](results/long_bridge/paired_paths.json)

### 2. Joint lifetime and phase on eight-bubble injections

![Long-range F1, identity Brier and recording-specific calibration effects](results/long_bridge/exclusive_lifetime.png)

Use the same ULMShare backgrounds, injections, label assignment and animal split as the [previous generator](#can-relative-phase-rescue-complete-trajectories). Each of the first four snapshots defines a separate group of starting detections. Predict eight future snapshots for every anchor in that group. This yields 17,228 test anchors across nine recordings, with 576 scenes and eight mice. Average the two recordings of mouse 15 first. Each group shares a coherent multi-trajectory sample. Different starting snapshots do not share one global cover, so these numbers should be compared within this table.

A neural network predicts a velocity mixture, a distribution over 0–8 future live snapshots, and detection probabilities conditional on being alive. The last lifetime bin includes right censoring. Unmatched seeds have zero reference lifetime. The IQ variant also learns a phase slope per velocity and a concentration per future time for a circular destination likelihood. Train with known injected lifetimes and detections, marginalizing velocity. Choose checkpoints by validation likelihood on mouse 12 separately for each model. Only peak observations enter inference.

Condition the product of these path laws on exclusive use of future peaks. To update an anchor, free its old path, multiply each velocity and lifetime weight by the product of available probabilities up to that lifetime, then redraw the whole path including misses. This Gibbs update preserves the specified law. Use 12 sweeps from all misses, discard four and integrate conditional endpoint probabilities over the remaining sweeps. A second IQ chain gives 0.2251 versus 0.2242 Brier at lag 32. Finite runs need not have mixed.

| Lag 32, mean across mice | Return probability | Endpoint F1 ↑ | Identity Brier ↓ |
|---|---:|---:|---:|
| Detection model without a lifetime | 12.60% | 11.86% | 0.2103 |
| Lifetime and magnitude | 13.31% | 13.48% | 0.2091 |
| Lifetime and IQ | 14.17% | 13.53% | 0.2242 |
| IQ with prefix adjustment | 21.32% | 14.38% | 0.2386 |
| Magnitude with spatial adjustment | 11.09% | 13.31% | 0.1957 |
| IQ with spatial adjustment | 11.87% | 13.74% | 0.1980 |

The observed return rate is 12.78%. F1 uses expected link counts. Lifetime improves F1 by 1.63 points over the detection control (paired mouse bootstrap 95% interval 0.84 to 2.22 points, 10,000 resamples). Its Brier change is inconclusive. Adding phase increases Brier by 0.0151 (0.0039 to 0.0307) before adjustment. The IQ model without exclusivity scores 14.50% F1 and 0.2337 Brier. Thus greater sampling fidelity does not guarantee a better decision metric.

**Exploratory recalibration.** After seeing failures, generate 64 fresh labelled injections per recording. Adjust only the log weight of zero remaining lifetime within [−8, 8] by minimizing free-path Brier over all future times. In the temporal control use frames 0–47, which also set the clutter estimate. For spatial cross-fitting use the test time window but calibrate each half of the 8 × 8 tile grid on injections in the opposite half. Global preprocessing remains shared. Neither approach uses test identities. Both use simulated labels and the same injection prior. The latter is a within-recording experiment. For IQ the mean Brier change is −0.0262 (−0.0618 to +0.0016), concentrated in mice 15 and 19. Several fitted offsets hit the upper bound. Independent confirmation is needed.

[Weights](results/long_bridge/lifetime_weights.json) · [All models](results/long_bridge/exclusive_lifetime.json) · [Prefix](results/long_bridge/prefix_lifetime.json) · [Spatial](results/long_bridge/spatial_lifetime.json) · [Paired estimates](results/long_bridge/exclusive_summary.json)

### 3. Choose delays for a paired row-column acquisition

![Measured coherence, phase transfer and differences between phantom tubes](results/long_bridge/rca_delays.png)

Use two disjoint, spatially stratified groups of 128 virtual receivers on the Resolve Stroke matrix phantom. Focus on each of 96 tube stations and subtract the temporal mean within each 144-frame window. Compute the normalized complex inner product of the first group with the delayed second group. Check 250 µs spacing within each window and never cross the four-second acquisition gaps. Estimate phase per lag and station on windows starting at 4,000, 8,000 and 12,000. Test on 16,000 and 18,000. Controls use pre-bolus windows and deliberately mismatched contrast windows.

| Delay | Median magnitude | Median real part | After phase correction | Unpaired magnitude |
|---|---:|---:|---:|---:|
| 0.25 ms | 0.857 | 0.736 | 0.853 | 0.165 |
| 0.50 ms | 0.800 | 0.283 | 0.788 | 0.170 |
| 1 ms | 0.549 | −0.039 | 0.500 | 0.147 |
| 4 ms | 0.163 | −0.018 | 0.014 | 0.172 |

At 0.5 ms the two tube medians for magnitude are 0.870 and 0.356. Phase transfer can recover a rotating coherent component, but fails at long delays. The stations are dependent and the two views share the same transmit geometry. These ensemble measurements motivate a test on actual RCA hardware with independent optical identities. They do not identify a single-bubble correlation parameter.

[Phantom measurements](results/long_bridge/rca_delays.json) · [Proposed protocol](docs/rca_protocol.md) · [Randomized timing table](results/long_bridge/rca_pairs.csv)

### Reproduce the path and delay studies

Use the CPU setup, h5py and hdf5plugin. Keep the two caches separate. The first experiment reuses the frozen previous weights. The delay analysis reuses the archived tube centres. The last command needs only the archived results.

```bash
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest discover -s tests -p test_exclusive_paths.py
python -m sbulm.paired_paths ../mouse-cache
python -m sbulm.lifetime_phase ../mouse-cache
python -m sbulm.exclusive_lifetime ../mouse-cache
python -m sbulm.prefix_lifetime ../mouse-cache
python -m sbulm.spatial_lifetime ../mouse-cache
python -m sbulm.rca_delays ../flow-cache
python -m sbulm.exclusive_figures
```

Derived measurements and controlled injections use CC BY 4.0 data from [Rauby et al., ULMShare](https://doi.org/10.1038/s41597-026-08523-2) via [Open-H-RF](https://huggingface.co/datasets/nvidia/Open-H-RF/tree/main/ulmshare) and [Waelbroeck, Ferlay, Chavignon, Reberol and Hingot, Resolve Stroke](https://huggingface.co/datasets/nvidia/Open-H-RF/tree/main/resolvestroke/phantom_flow).

## Can relative phase rescue complete trajectories?

The answer depends on what we measure. At a controlled crossing, simultaneous views help disambiguate two paths. With a single IQ movie, generating whole tracks improves long-range identity F1 on injected bubbles, but the return probabilities are still poorly calibrated. The unlabelled matrix acquisition provides a separate test of acoustic prediction.

### 1. Joint inference of identity and elevation

![Routing accuracy, elevation error and simultaneous coverage at controlled crossings](results/long_bridge/elevation_paths.png)

Two known sources either cross or turn back at the centre of 13 frames. The unordered lateral coordinates are identical in both cases. Each source has 15 possible linear elevation paths (five intercepts and three slopes). Give all 450 joint hypotheses equal mass. At each time sum the two complex steering vectors weighted by independent circular Gaussian amplitudes of variance 10. Integrate out the amplitudes. For the steering matrix H and whitened observation z, the resulting log score sums −log det C − z* C⁻¹ z over frames with C = I + 10 HH*. This small model assumes known source count and lateral alternatives.

Compare three ways of grouping the 256 virtual receivers at **eight complex outputs** each. Fit at 78 mm. In the curved case add off-grid intercepts, quadratic bends and lateral jitter to the simulated tracks. In the replay add these controlled fields to focused pre-bolus data from two tubes at 96 stations, with nine sequences per station. A separate pre-bolus window sets the scales. Stations share samples.

| Correct routing | Eight azimuth strips | Eight elevation strips | 2 × 4 grid |
|---|---:|---:|---:|
| [On grid](results/long_bridge/elevation_paths.json), 1,024 scenes | 62.40% | 53.52% | 92.09% |
| Curved, 1,024 scenes | 62.30% | 53.32% | 86.82% |
| [Measured background](results/long_bridge/measured_crossings.json), 864 scenes | 58.45% | 48.38% | 84.38% |

Mean absolute elevation error with the grid rises from 0.094 to 0.317 and 0.351 mm. With curvature the nominal 90% pointwise posterior interval covers just 22.61% of elevations at the crossing. For a different target, calibrate a simultaneous band on 512 separate curved scenes using the maximum absolute error over both tracks and all frames divided by the square root of posterior variance plus (0.3 mm)². The split conformal multiplier is 2.534. Both paths stay inside in 91.50% of curved scenes (mean full width 2.11 mm) and 88.08% of replays. A 0.5 rad standard deviation in subaperture phase reduces coverage to 72.95%. Eight noisy reference observations recover 86.13%. Calibration does not extend automatically to a new phase regime.

### 2. Generate a path from every available anchor

![Long-range identity F1, calibration and continuation controls](results/long_bridge/path_decoder.png)

Use the [repeated revision benchmark](#repeated-revisions-with-a-survival-and-observation-model) below, including its detections and labels. This is a separate single-view experiment. Inject eight bubbles on experimental ULMShare backgrounds, observe 12 snapshots four frames apart and assign reference labels one-to-one within 1.35 pixels. Train on 256 scenes from mice 10–11 and select on 128 from mouse 12. Evaluate 576 scenes on nine recordings from mice 13–20. Average the two recordings of mouse 15 before averaging mice.

At each anchor score 33 velocities (stationary or 16 directions at two speeds). A shared network sees support and distances along the line, relative time and optionally magnitude and relative phase. Optimize likelihood of the whole labelled path, summing over the shared velocity. Randomize anchor priority by predicted length and Gumbel noise. Sample a velocity, then detections or misses on both sides, excluding occupied peaks. The 48 sampled covers per test scene define an empirical proposal distribution. There is no exact posterior correction. The earlier revision budget differs.

Select a continuation logit offset on validation data with the earlier identity and return Brier losses plus the horizon-weighted mean return penalty. A pilot reached the lower boundary of −1, so the final grid spans −4 to +3. The choices were −4 for positions and −3 for both acoustic models.

| Lag of 32 native frames | Endpoint F1 ↑ | Strict F1 ↑ | Identity Brier ↓ |
|---|---:|---:|---:|
| Earlier successive revisions | 2.93% | — | 0.24028 |
| Positions | 4.85% | 4.38% | 0.23953 |
| Positions and magnitude | 8.06% | 6.25% | 0.22809 |
| Positions and complex IQ | 9.31% | 7.37% | 0.23016 |

Strict scoring also requires correct labels at every visited intermediate detection. Skipped frames incur no extra penalty. IQ improves endpoint F1 over revisions on all eight mice, by 6.38 percentage points on average (paired 95% bootstrap interval 3.67 to 8.63, 10,000 resamples). Adding phase to magnitude gains 1.25 points (0.48 to 1.98), with slightly worse Brier. The Brier change versus revisions is −0.01012 (−0.02530 to +0.00825). The IQ model predicts 7.14% returns against 12.78% observed. In an exploratory replay, offset −1 yields 16.82% endpoint F1 but predicts 17.05% returns. These repeatedly used splits provide development evidence. Native bubble identities remain unknown.

[Weights and validation](results/long_bridge/path_decoder.json) · [Offset controls](results/long_bridge/path_controls.json) · [Mouse-level comparisons](results/long_bridge/acoustic_path_summary.json)

### 3. Can we isolate an individual bubble with a matrix probe?

![Held-out receiver prediction, isolation controls and ideal row-column simulations](results/long_bridge/matrix_events.png)

From the Resolve Stroke flow phantom use seven 144-frame windows at 4 kHz (starts 0, 2000, 4000, 8000, 12000, 16000, 18000). Select local maxima and fit on 128 virtual receivers. Predict the other 128 over 16-frame packets. Compare a planar source, a free elevation and a drifting point on a 0.6 mm grid with free complex amplitude per echo. Across 211 post-bolus candidates mean normalized errors are 0.803, 0.798 and 0.792. The 141 pre-bolus controls give about 1.01. These are dependent measurements in one clip.

**Zero of 211** meet all four isolation requirements (+10 dB over baseline, dominant singular energy at least 80%, explained energy at least 25%, secondary residual projection at most 20% of the fit). Dominant energy peaks at 72.3%. With a controlled +6 dB injection into measured pre-bolus channels, 87/96 singles pass, as do 56/96 coherent pairs 1.2 mm apart and 0/96 separated pairs 2.4 mm apart with different phase slopes. Passing the screen cannot certify a single bubble. [Event and control data](results/long_bridge/matrix_events.json)

In a separate [ideal row-column simulation](results/long_bridge/rca_pair.json), pair two orthogonal events on a 32 + 32 line array with 0.5 mm pitch and four groups per view. With zero inter-event amplitude correlation the covariance is block diagonal. Each block sees only an unordered projection, so exchanging the links has no effect on likelihood. Accuracy is 50%, rising to 66.50% at correlation 0.5 and 83.11% at 1. Assuming perfect coherence at zero correlation raises Brier from 0.250 to 0.355. The ideal line model omits edge and lens effects. A useful physical test would vary inter-event delay on a dilute phantom with independently measured 3D paths and a phase reference.

### Reproduce the three studies

Use the CPU setup below with h5py and hdf5plugin. Keep the external caches separate. The final command rebuilds figures from archived results, including the earlier revision benchmark.

```bash
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest discover -s tests -p test_acoustic_paths.py
python -m sbulm.elevation_paths ../flow-cache
python -m sbulm.path_decoder ../mouse-cache
python -m sbulm.path_controls ../mouse-cache
python -m sbulm.matrix_events ../flow-cache
python -m sbulm.measured_crossings ../flow-cache
python -m sbulm.rca_pair ../flow-cache
python -m sbulm.acoustic_path_figures
```

Derived measurements, injections and figures use CC BY 4.0 data from [Rauby et al., ULMShare](https://doi.org/10.1038/s41597-026-08523-2) via [Open-H-RF](https://huggingface.co/datasets/nvidia/Open-H-RF/tree/main/ulmshare) and [Waelbroeck, Ferlay, Chavignon, Reberol and Hingot, Resolve Stroke](https://huggingface.co/datasets/nvidia/Open-H-RF/tree/main/resolvestroke/phantom_flow). No raw acquisitions are included.

## How often should a track survive a missed echo?

**The expected number of returns is much easier to recover than the correct identities.** We test this distinction with archived ULTRA-SR counts, controlled trajectories on measured ULMShare IQ and a new experiment on a matrix probe. The last experiment measures the effect of steering the receive focus away from a known tube axis. It gives an acoustic control for future tracking work.

### Separate physical overlap and joint detection

![Held-out match rates and absolute errors by movie](results/long_bridge/retention_law.png)

Reuse the per-block reference counts in [path_objective.json](results/long_bridge/path_objective.json) and [exchange_bridge.json](results/long_bridge/exchange_bridge.json). For each of the four contiguous blocks per synthetic movie, learn on the other three. Use the same horizons (1, 8, 32 and 64) in training and evaluation. The films have informed development. Adjacent blocks can share identities.

Model the expected number of labels common to both frames as a mixture of two exponential decays. The amplitudes absorb the population at enrollment. Given a common reference identity, model the chance of detecting it at both endpoints by a floor plus a decaying excess. Multiply these two curves and divide by the training density of source detections. The resulting probability refers to any observed counterpart for a randomly chosen detection, including false positives. This fit to aggregate moments cannot distinguish destruction from leaving the reference volume or recover an individual hidden history.

| Lag 32 | 2.84 MHz | 7.24 MHz |
|---|---:|---:|
| Observed match rate | 22.02% | 18.37% |
| Earlier bridge forecast | 7.34% | 6.07% |
| Separate overlap and detection | 21.57% | 18.38% |
| Trained only on the other movie | 18.38% | 21.53% |
| Mean absolute block error, earlier bridge | 14.68 points | 12.27 points |
| Single decay fitted to matches | 1.94 points | 1.71 points |
| Two decays with constant joint detection | 2.46 points | 1.55 points |
| Two decays with lag-dependent detection | 1.29 points | 1.30 points |

Only 24.76% and 58.80% of the reference pairs at lag 32 have detections at both ends. Rates in the table pool sources, while absolute errors give the four blocks equal weight. Unlike the earlier demonstration-only bridge, the new rate model has access to labelled blocks at the target horizons. The two refitted controls give a fairer comparison. This calculation leaves the old assignments unchanged.

### Repeated revisions with a survival and observation model

![Endpoint accuracy and paired changes in multiclass Brier on injections](results/long_bridge/latent_revisions.png)

**Controlled task.** Superpose eight moving complex point responses with random births, lifetimes and bright/faint states on a measured 25 × 25 IQ patch. Estimate clutter, scales and the point response from a separate 48-frame prefix per recording. Sample 12 snapshots at four-frame spacing in the second half. Retain up to 12 local peaks per snapshot above four times the local scale. Assign reference labels one-to-one within 1.35 pixels for supervision and evaluation. Background peaks and overlaps make these labels imperfect. All native echoes remain unlabelled.

**Generator.** Estimate transitions among live but missed, detected and permanently gone from 256 injection scenes on mice 10 and 11. After a detection, the fitted probability of a live miss is 0.371 and that of physical loss is 0.060 per snapshot. Sum over successive missed states to obtain first-return masses. Add their log to a logistic edge score learned from displacement, amplitude, phase and time lag. Sample whole path covers by Gumbel perturbations and partial bipartite assignment over gaps up to six snapshots. All accepted edges point forward. Each detection has at most one predecessor and successor. Conditioning on an anchor pair renormalizes the weights of draws linking the anchors, with an explicit error for zero support.

**Calibration.** Build 24 coupled draws per setting with different continuation biases and noise scales. A single mixture weight vector applies to the whole cover at all horizons. Fit on 128 scenes on mouse 12 with the sum of multiclass identity Brier and binary return Brier. The calibrated version adds 100 times the squared difference between predicted and observed mean match rates, weighted by (horizon / 32)². A restricted generator permits one changed successor per path relative to the adjacent assignment, counting extensions as changes. Fit its mixture separately and also evaluate the same weights after imposing the cap. Evaluation uses unconditioned draws. The finite ensemble defines the distribution scored here.

| 32-frame result, 576 scenes on nine recordings | Identity Brier ↓ | Predicted return | Endpoint F1 |
|---|---:|---:|---:|
| One change, refitted | 0.25868 | 0.98% | 0.14% |
| One change, same weights as full model | 0.25655 | 0.49% | 0.09% |
| Multiple changes, Brier losses only | 0.24642 | 3.76% | 1.97% |
| Multiple changes with rate penalty | 0.24028 | 5.97% | 2.93% |

Average both recordings of mouse 15 first, then give each of eight mice equal weight. The observed rate is 12.78%. Endpoint F1 uses expected sampled counts conditional on detections. The reduction in Brier over the refitted cap is positive on six mice, averaging 0.0184 (exploratory paired 95% mouse bootstrap interval 0.0092 to 0.0262). The penalty improves long-range Brier but worsens four-frame Brier from 0.26838 to 0.27197. These are development results, with the penalty and comparisons explored during the study.

In the calibrated ensemble, 91.5% of predicted connections at 32 frames use multiple changes including extensions, averaging percentages across mice. Restricting to paths that actually replace at least two existing successors yields just 0.33 correct endpoints for 32.63 predicted in expectation across all recordings. **Repeated reassignment remains unreliable.** These injections provide different supervision and denominators from ULTRA-SR.

### Test elevation on measured matrix channels

![Direction of imposed offsets, discrimination with controlled apertures and the contribution of phase](results/long_bridge/matrix_offset.png)

Use the [Resolve Stroke flow phantom](https://github.com/open-h/Open-H-RF/tree/main/datasets/resolvestroke/phantom_flow) with microbubbles in two tubes (4 and 2 mm), a 32 × 32 matrix and 256 virtual receive channels. Estimate each tube axis from the supplied mask. At 48 positions along each axis, move the **receive focus** in either direction along an elevation arc preserving slant range and lateral position. Remove the temporal mean over 144 frames, undo time-gain compensation and beamform the complex data on two equal receive groups. Compare elevation halves with azimuth halves and alternating rows.

The imaginary part of the cross-product gives the direction of the offset over 144 frames. For offset detection, use nine packets of 16 frames. The complex score is summed squared difference of the two outputs divided by summed energy. It is invariant to common complex gain within the packet. The phase control uses one minus the cosine of the cross-product phase. The magnitude control replaces both signals with their absolute values in the complex score.

| Imposed arc offset | Direction accuracy | Complex AUC | Phase AUC | Magnitude AUC |
|---|---:|---:|---:|---:|
| 0.6 mm | 92.2% | 0.606 | 0.667 | 0.503 |
| 1.2 mm | 99.5% | 0.762 | 0.822 | 0.513 |
| 2.4 mm | 100% | 0.953 | 0.961 | 0.547 |
| 3.6 mm | 100% | 0.995 | 0.992 | 0.594 |

Use frames starting at index 16,000 for per-tube 95th percentile thresholds on centred packets, then test at 18,000 in the same clip. Average metrics across the two tubes. At 2.4 mm the complex score detects 77.4% of offsets with 5.4% false alarms. Its AUC falls to 0.528 for an azimuth split and 0.488 before bolus arrival (index 0, elevation split). Nearby stations and windows share data. This validates sensitivity to a controlled focusing error in a flowing scatterer ensemble. A natural out-of-plane exit of an individual bubble remains unlabelled. A decisive follow-up would translate a target in elevation with calibrated position while independently varying echo strength.

### Reproduce these experiments

Use the CPU setup below plus h5py and hdf5plugin. Run from the repository root. The first and last analysis commands use the archived numerical results. Keep the two external cache directories separate. The acquisition commands fetch only required data ranges.

```bash
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest discover -s tests -p test_retention_study.py
python -m sbulm.retention_law
python -m sbulm.latent_revisions ../mouse-cache
python -m sbulm.matrix_offset ../flow-cache
python -m sbulm.retention_figures
```

Derived analyses of [ULTRA-SR Synthetic Data, Lerendegui et al.](https://doi.org/10.5281/zenodo.7271766), [ULMShare, Rauby et al.](https://doi.org/10.1038/s41597-026-08523-2) and [Resolve Stroke, Waelbroeck, Ferlay, Chavignon, Reberol and Hingot](https://huggingface.co/datasets/nvidia/Open-H-RF/tree/main/resolvestroke/phantom_flow), CC BY 4.0. The last two use Open-H-RF channel data. No raw recordings are redistributed.

[Retention fits](results/long_bridge/retention_law.json) · [Generator and per-recording results](results/long_bridge/latent_revisions.json) · [Phantom controls](results/long_bridge/matrix_offset.json) · [Paired contrasts and transfer](results/long_bridge/retention_summary.json)

## Do additional associations improve long-range tracking?

**New links help on one synthetic movie. Most of the improvement in probabilistic tracking comes from extending stopped tracks.** A second experiment checks which acoustic views can distinguish a fading echo from a bubble leaving the image plane. All previous benchmarks remain below.

### Train associations through the probability of keeping an identity

![Identity F1 versus horizon and sensitivity to the link cost](results/long_bridge/path_objective.png)

Use the same two 500-frame synthetic ULTRA-SR movies, detector and four consecutive blocks (128, 128, 128 and 116 frames). Both movies have informed development. Fit on the corresponding 20-frame demonstration. At twice the original link budget, keep the physical and revised links and fill remaining slots with the learned ranking. Both objectives use a shared 23–24–1 network with SiLU activation, forward and reverse softmaxes with a stop option and cross-entropy for the next detected match.

The joint objective also backpropagates through skipped frames. Start with R(0) = 1 at every detection. For horizon h, sum each outgoing transition probability times the destination's R(h − lag), ignoring overshoots. Repeat with transitions between different or unlabelled identities masked out, giving clean mass C during training. With Y indicating a detection of the source identity at h, add mean squared error of R against Y and subtract 2 sum(C) / (sum(R) + sum(Y)) at 4, 8 and 16 frames in both directions. The training recursion relaxes exclusivity. Decoding enforces a partial one-to-one assignment with score equal to the geometric mean of the directional probabilities minus a link cost.

| Endpoint identity F1 at 32 frames | 2.84 MHz | 7.24 MHz |
|---|---:|---:|
| Earlier global revision | 13.15% | 33.90% |
| Earlier adaptive selection | 16.47% | 29.67% |
| Local, demo cost | 15.37% | 30.72% |
| Joint, demo cost, original links only | 13.18% | 30.78% |
| Joint, demo cost, expanded links | 15.85% | 30.80% |
| Joint, local model's cost | 13.66% | 32.62% |
| Local, zero cost | 19.35% | 30.92% |
| Joint, zero cost | 18.49% | 32.50% |

Select costs by mean demonstration F1 at 4, 8 and 16 frames (local 0.05 and 0.15, joint 0.025 and 0.30). The joint ranking includes 23,627/27,008 and 119,415/189,389 next matches. Of 1,243 and 187 newly accepted links, only 399 and 26 recover that next match. Expanding the graph at fixed joint scores and cost buys 2.66 points on the first movie and 0.02 on the second. Changing the cost can reverse the comparison between objectives. In the exploratory zero-cost control on the first movie, requiring every visited identity to be correct gives 7.21% local and 8.14% joint. Endpoint F1 alone can hide intervening mistakes.

### Sample extensions and successor changes with latent persistence

![Multiclass Brier reduction over cuts alone by horizon and by block](results/long_bridge/exchange_bridge.png)

Start from the previous adaptive tracks and their learned probability of staying intact. Otherwise draw independent cuts conditional on the track state. Between free tails and heads of distinct original tracks, sample exponential clocks with rates given by the joint model above. Accept only the earliest incident edge at both fragments before a time limit selected on the demo (1 and 16). Each fragment joins at most one other fragment, so each new path crosses between original tracks at most once. Two cut tracks can exchange tails. The conditional sampler can reject draws that fail a requested anchor connection. The evaluation uses unrestricted draws.

This construction preserves every connectivity event within each original track, draw by draw. It preserves the earlier pair probabilities **including their errors**. It cannot reconnect two fragments of the same original track. Evaluate every source detection with a class per destination detection plus a no-match class. For two independent draws D and D′ and reference Y, the expected multiclass Brier is 1 + P(D = D′) − 2 P(D = Y). Pair independent draws within each of three runs of 32 draws per block. This score has a different population and scale from the earlier binary pair score.

| Lower is better, 32 frames | 2.84 MHz | 7.24 MHz |
|---|---:|---:|
| Cuts only | 0.31562 | 0.26385 |
| Keep extensions only after the same draw | 0.31455 | 0.25171 |
| Extensions and successor changes | 0.31447 | 0.25132 |

The full model improves over cuts in every block at 32 frames. On the second movie 97% of that reduction survives deleting successor changes. At one frame the score deteriorates from 0.59477 to 0.61368 there. At 32 frames the probability of any match averages 7.35% and 6.07%, versus observed 22.02% and 18.37%. **The model still stops too often.** The blocks are dependent and Monte Carlo repetitions measure sampling variability alone.

### Which acoustic views identify an out-of-plane exit?

![Native redetection by mouse, simulated exit discrimination and phase calibration](results/long_bridge/elevation_design.png)

**Native azimuth views.** Beamform 0°, ±1° and ±5° separately for 96 frames in each of 12 ULMShare recordings. The central three average to the archived IQ within 6.22 × 10⁻⁸ relative L2 error. Fit clutter modes and scales on the first 48 frames. In the remainder, take local peaks at least four times the tile reference scale and require a miss within one pixel in the next frame. Logistic models use five frames through the miss to predict a threshold crossing there in the following four frames. Add cross-view coherence and dispersion to the compounded magnitude and temporal coherence features.

Train on mice 10–12 and evaluate nine recordings from mice 13–20. There are 7,017 returns among 12,385 misses. Average mouse 15's two recordings first. Equal-mouse Brier is 0.19559 for the compound, 0.19495 with three separate views and 0.19448 with five (0.19548 after shuffling outer features within recording). The paired five-minus-compound contrast is −0.00111, with an exploratory 95% interval [−0.00623, +0.00354] over 10,000 mouse resamples. Equal event weighting reverses the sign (0.20871 to 0.21141). The linear probe has no elevation baseline. Redetection gives neither identity nor cause of disappearance.

**Simulated elevation views.** With an unknown common complex amplitude in every frame, only the direction of the two-channel response h identifies elevation z. Take h± = exp(−(z ∓ d)²/2 ± iβz)/√2. The ratio exp(2(d+iβ)z) is constant with a common beam, periodic with pure steering and injective with a nonzero offset d for calibrated gains and nonzero signal. In unit circular complex Gaussian noise the information after profiling amplitude A is 2|A|² times the squared norm of the derivative orthogonal to h. At z = 0 and unit amplitude this is 2 exp(−d²)(d²+β²). No view can identify a cause from complete silence alone.

Compare four frames of matched fading and signed linear motion (0.15–0.75 beam standard deviations per frame) in 4,096 paired trials. Profile amplitudes and scan 26 signed speeds. At 10 dB reference SNR, AUC is 0.500 with a common response, 0.832 with offsets ±0.65, 0.963 with ±5° elevation steering (beam standard deviation two wavelengths) and 0.959 with both. With per-channel log-gain and phase errors of standard deviations 0.15 and 0.35 rad, steering AUC drops to 0.872 and false alarms rise from 5.1% to 16.4%. Four extra on-axis reference echoes for relative phase correction restore AUC to 0.943 and reduce false alarms to 7.8%. This is an acquisition design test under a Gaussian beam model.

### Reproduce the three experiments

Extract both [ULTRA-SR Synthetic Data v1.0.0 archives, Lerendegui et al., CC BY 4.0](https://doi.org/10.5281/zenodo.7271766) under ../ultra-sr. Use the [ULMShare, Rauby et al., CC BY 4.0](https://doi.org/10.1038/s41597-026-08523-2) raw range cache via [Open-H-RF](https://huggingface.co/datasets/nvidia/Open-H-RF/tree/main/ulmshare). The CPU setup uses g++, FFmpeg, h5py and hdf5plugin. The last command alone redraws all three figures from archived results.

```bash
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest discover -s tests -p test_persistent_study.py
python -m sbulm.persistent_study ../ultra-sr
python -m sbulm.angle_return ../mouse-cache ../view-cache
python -m sbulm.elevation_design
python -m sbulm.persistent_figures
```

[Objectives and weights](results/long_bridge/path_objective.json) · [Bridge draws, aggregated by run](results/long_bridge/exchange_bridge.json) · [View geometry and fits](results/long_bridge/angle_return.json) · [Mouse contrasts](results/long_bridge/angle_contrasts.json) · [Elevation study](results/long_bridge/elevation_design.json)

## Which uncertainty belongs to the whole trajectory?

**At 32 frames, a learned persistence probability per decoded track reduces pair Brier from 0.2825 to 0.2041 on the first synthetic ULTRA-SR movie and from 0.1210 to 0.1198 on the second.** These are calibration experiments on the same chosen pairs. They do not improve the decoded F1 by construction. We also test which true links the decoder can access and which disappearance mechanisms a single complex image sequence can resolve.

### 1. Generate new associations beyond the two existing covers

![Recall as the number of allowed links increases](results/long_bridge/propose_links.png)

Let B be the number of distinct links in the union of the physical and globally revised covers in each block. For lags 1–4, retrieve up to three neighbours of the last position and two near its velocity extrapolation. Retain the union in the search pool. Fit forward and reverse categorical models with shared logits and a private null choice on the corresponding 20-frame demonstration. Score links by the geometric mean of the two conditional probabilities. The inputs describe velocity consistency, proposal agreement, displacement, competition, lag and amplitude. We report top-ranked candidates and archive eight Gumbel draws without replacement per block.

Recall counts the next detected occurrence of the same reference identity within four frames, conditional on both detections existing. The denominators are 27,008 and 189,389. Budgets count output links, excluding the cost of searching the larger pool. Both 500-frame challenge movies have informed development.

| Candidate rule | Budget | 2.84 MHz | 7.24 MHz |
|---|---:|---:|---:|
| Previous union | B | 80.98% | 59.09% |
| Learned replacement | B | 76.11% | 57.59% |
| Union plus closest | 2B | 85.74% | 60.74% |
| Union plus model trained only outside union | 2B | 86.06% | 61.14% |
| Union plus full learned ranking | 2B | **87.41%** | **62.94%** |
| Union plus full learned ranking | 4B | 95.10% | 65.71% |
| Entire search pool | Variable | 99.22% | 76.03% |

Replacing the union loses more correct links than it gains. At twice the budget the full ranking recovers 1,737 and 7,291 additional true links, compared with 1,287 and 3,115 for distance. Under the same new decoder, 32-frame identity F1 changes from 12.61% to 13.13% and from 30.38% to 30.38%. The decoder maximizes total score minus a per-link cost chosen on the demo. The earlier 16.47% and 33.90% references still exceed these scores. Coverage is only one constraint on tracking.

### 2. Fit persistence directly on multi-horizon identity outcomes

![Brier by lag and change on each temporal block](results/long_bridge/track_persistence.png)

Freeze the previous adaptive cover so that every model is scored on exactly the same endpoint pairs. With probability w for a given track, keep it intact. Otherwise retain each of its edges independently with probability p. A draw only cuts tracks, so it cannot introduce conflicts or repair an existing identity switch. For a decoded segment from a to b on track T, the probability that it remains connected is

$$
P(a\leftrightarrow b)=w_T+(1-w_T)\prod_{e\in[a,b)}p_e.
$$

Fit against equality of endpoint reference IDs. Unmatched detections count as errors. Average the Brier loss equally over lags 1, 4, 8 and 16 on the demonstration. The decoder sees the whole block. The successful variant freezes edge probabilities at the earlier restricted matching marginals and takes the previous mixture logit as its intercept. Learn a regularized logistic correction from within-block standardized track features including agreement, velocity consistency, competition and length capped at 16 links. Standardization weights each outgoing link equally. This is an offline estimate. It was explored after seeing poor transfer from jointly refitting edge and track probabilities.

| Brier at lag 32, lower is better | 2.84 MHz | 7.24 MHz |
|---|---:|---:|
| Previous sampled persistent mixture | 0.2825 | 0.1210 |
| Joint refit of edge and track weights | 0.2670 | 0.1880 |
| Frozen edges and fixed persistence | 0.2825 | 0.1210 |
| Length correction alone | 0.2637 | 0.1208 |
| Learned correction shuffled within identical lengths | 0.2155 | 0.1201 |
| Learned track correction | **0.2041** | **0.1198** |

The gain over fixed persistence occurs in each of four blocks in both movies. Blocks from a single movie are dependent. The second improvement is small. At lag 32 the mean predicted versus observed probabilities are 60.00% versus 68.36% on 3,900 pairs and 81.59% versus 85.29% on 18,182 pairs. Ten-bin calibration error drops from 0.2574 to 0.0897 and from 0.0492 to 0.0392. The same-length shuffle has slightly lower calibration error despite worse Brier. Prospective validation needs new movies.

### 3. Spatial motion, acoustic coherence and disappearance

![Four-way classification, beam-width sensitivity and native detection forecast](results/long_bridge/moving_echo.png)

**Controlled complex IQ.** Construct four paired continuations with the same measured ULMShare background and pre-event signal. The source stops abruptly, weakens coherently, weakens with randomized phase, or moves rapidly outside the central neighbourhood while remaining in the wider image. Translate an empirical point response. Evaluate 16 directions at five speeds up to 1.18 pixels per frame. Use an amplitude-weighted combination of the candidate IQ histories, together with their agreement with the initial phase trend. No true velocity enters inference.

Train on mice 10–12 and test on nine recordings from eight other mice, averaging the two recordings of mouse 15 first. Each condition uses 384 paired scenes per recording, hence 13,824 labelled continuations. These are repeated measurements on eight animal backgrounds. The full classifier reaches 57.70% accuracy versus 53.14% at a fixed site and 45.02% with spatial magnitudes alone (25% chance). The paired gain over fixed sites is 4.56 percentage points, with an exploratory 95% bootstrap interval of 2.75 to 6.22 across mice. Its accuracy falls to 41.75% with weaker signals, phase noise and spatial jitter. For coherent versus randomized weakening alone, accuracy falls from 77.98% to 50.36% under independent whole-frame phase rotations.

**Elevation.** A separate binary experiment contrasts abrupt loss with a source moving through a Gaussian elevational beam. Training at nominal width gives 80.16% accuracy at that width and 60.27% at half width. This depends on the assumed dynamics. For a separable receive gain g, a source at elevation z with scattering amplitude A gives the same field as an in-plane source with amplitude A times g(z). The paired simulation differs by less than 6e-14 in absolute IQ. A matched fade and elevation exit cannot be distinguished from this observation alone.

**Native IQ.** A separate classifier uses eight observations to forecast the next central detection on 18,290 overlapping peak histories. Brier is 0.08783 for the fixed site, 0.08618 for spatial magnitudes and 0.08622 for spatial IQ. The complex-minus-magnitude difference is +0.00004 (paired 95% interval −0.00051 to +0.00065). Three recordings have detection prevalence above 99%. Excluding them gives 0.11445 for magnitudes and 0.11450 for complex IQ. Native data provide no reference cause of disappearance.

### Reproduction

Extract both [ULTRA-SR Synthetic Data v1.0.0 archives, Lerendegui et al., CC BY 4.0](https://doi.org/10.5281/zenodo.7271766) under ../ultra-sr and reuse the [ULMShare, Rauby et al., CC BY 4.0](https://doi.org/10.1038/s41597-026-08523-2) cache via [Open-H-RF](https://huggingface.co/datasets/nvidia/Open-H-RF/tree/main/ulmshare). Use the CPU setup below with g++, FFmpeg, h5py and hdf5plugin.

```bash
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest discover -s tests -p test_trajectory_regime.py
python -m sbulm.proposal_study ../ultra-sr
python -m sbulm.moving_echo ../mouse-cache
python -m sbulm.elevational_exit ../mouse-cache
python -m sbulm.trajectory_figures
```

[Proposal counts](results/long_bridge/propose_links.json) · [Persistence parameters and reliability bins](results/long_bridge/track_persistence.json) · [IQ confusion matrices](results/long_bridge/moving_echo.json) · [Paired contrasts](results/long_bridge/moving_contrasts.json) · [Elevation controls](results/long_bridge/elevational_exit.json)

## When should we revise a physical track?

The adaptive rule improves 32-frame identity F1 over physical stitching in each block of ULTRA-SR movie one. On movie two it improves one-step F1 over the previous revision but loses 4.23 points at 32 frames. The probabilistic experiment below isolates persistence as a major limitation. A separate ULMShare test asks whether a missed detection indicates physical disappearance.

### 1. A learned decision on compatible links

![Adaptive policy versus physical and revised tracks](results/long_bridge/adaptive_policy.png)

Take the union of the physical and previously revised covers. Split each detection into an incoming and an outgoing vertex. Each side has degree at most two. The graph of conflicting links therefore consists of paths, isolated vertices and even cycles. On this support fit a conditional random field

$$
P(M\mid X)=Z(X)^{-1}\exp\left(\sum_{e\in M} \beta^\top x_e\right)
$$

over all partial matchings. Empty choices allow starts and stops. Features include proposal agreement, score margins, time gap, speed and velocity continuity in both covers. Exact sum-product on paths and conditioning on one bit per cycle give the normalizer and inclusion probabilities. Each 20-frame demonstration supplies projected next-detection targets within four frames. A missing true successor contributes no positive edge. The union contains 81.0% and 59.1% of such reference transitions on the two challenge movies. Omitted links have zero probability under this model.

Decode by maximizing the sum of marginal probabilities minus a cost per selected edge. Tune the cost separately on each demo with F1 weights 0.2, 0.3 and 0.5 at lags 1, 4 and 8. The source-only control uses an intercept and two proposal flags. Test the same 500-frame synthetic movies, with pooled reference and predicted counts over the four earlier blocks. They have informed development. No test IDs enter fitting or decoding.

| Method | 2.84 MHz F1 at 32 | At 64 | 7.24 MHz F1 at 32 | At 64 |
|---|---:|---:|---:|---:|
| Physical | 15.70% | 5.82% | 21.52% | 13.42% |
| Previous revision | 13.15% | 4.93% | **33.90%** | **29.71%** |
| Source flags only | 12.54% | 4.00% | 30.25% | 25.01% |
| Adaptive, demo cost 0.025 / 0.50 | 16.47% | **7.51%** | 29.67% | 24.57% |
| Zero cost sensitivity check | **16.72%** | 7.45% | 32.94% | 28.15% |

At 32 frames, requiring identity at every visited detection gives 6.97% and 20.12% for the adaptive rule. The earlier masked-magnitude test reached 16.45% on movie one under a different timing protocol. The 16.47% result offers little evidence of a gain over that method. Timings here are incremental CPU seconds after both proposals and their features exist. They exclude candidate construction, scoring the observations and evaluating sampled paths.

### 2. A discrete bridge between detections

![Calibration on adaptive endpoint pairs and a sampled bridge](results/long_bridge/conditional_paths.png)

Backward messages give exact conditional choices on the restricted graph. Sample 64 compatible covers per block. Given two anchors, retain the whole cover when its successor chain connects them. This is rejection sampling from the conditional discrete law. It can yield no accepted draws. At lag eight, 2,211 of 16,320 chosen pairs in movie one and 59,939 of 59,954 in movie two recur in at least two draws. Among them, zero and 348 have distinct sampled midpoint assignments, including skips. Panel C selects a pair in the first block of movie two maximizing the frequency of its second most common detected midpoint. Of 64 draws, 28 connect it, with paths split 26 to 2. The plot subtracts the endpoint chord and expresses depth in units of the matching radius. This selected illustration is not typical.

For each pair proposed by the adaptive decoder, score the fraction of draws connecting it against equality of the two reference IDs. Unmatched detections count as incorrect. The raw law fragments long paths. Add a block-level latent variable that retains the entire adaptive cover with probability w and otherwise samples the matching law. Fit w by least squares on demonstration pairs at lags 1, 4, 8 and 16 using 256 draws, weighting horizons equally. The fitted values are 0.426 and 0.721. Integrate the mixture analytically given the sampled frequencies. A simple control uses smoothed demo precision, carrying the lag-16 value forward.

| Brier on selected pairs at lag 32, lower is better | 2.84 MHz | 7.24 MHz |
|---|---:|---:|
| Certain link | 0.3164 | 0.1471 |
| Matching law | 0.6836 | 0.4426 |
| Demo precision | **0.2349** | 0.1316 |
| Persistent mixture | 0.2825 | **0.1210** |

Mean confidence versus observed precision is 42.62% versus 68.36% on movie one and 80.35% versus 85.29% on movie two. The mixture changes uncertainty on the selected pairs. It leaves their identities unchanged. These results concern a restricted path-cover distribution and do not establish calibration for unseen links.

### 3. Detection and local survival in measured IQ

![Recovery of injected survival, first-miss error and native forecasts](results/long_bridge/capture_model.png)

Estimate a three-state hidden Markov model at fixed sites. Bright and faint states share survival probability s. Conditional on survival a learned transition matrix governs visibility. Absence is absorbing in the main model. Regularized forward-backward EM learns s, visibility transitions and five-bin amplitude emissions. Injections on mice 10–11 anchor live emissions. Random sites estimate background. Compare a two-state model, an alternative allowing re-entry, and a first-order Markov predictor of observed amplitude.

Fit on frames 1–48 of each recording. Evaluate 20 subsequent frames after enrollment at frames 49 and 73. Enroll spatial maxima above four times the tile's prefix median, then use the maximum magnitude within one pixel of the initial site. The local variant replaces only the background histogram using disjoint checkerboard tiles from the entire evaluation window. This is an offline adaptation. Native detection Brier scores one-step forecasts before seeing the target. First-miss presence uses smoothing over the full sequence. Average the two recordings of mouse 15 first, then give eight mice equal weight.

| Regime | Injected survival | Fitted | True presence at first miss | Estimated with local background |
|---|---:|---:|---:|---:|
| Short | 80% | 84.64% | 47.05% | 70.97% |
| Long | 96% | 96.21% | 83.95% | 88.96% |
| Frequent fading | 96% | 96.24% | 90.38% | 93.71% |

The three conditions reuse measured backgrounds and 9,071 enrolled stationary injections per condition. In the short regime, first-miss Brier falls from 0.4194 to 0.3117 after background adaptation. A constant 50% gives 0.25. Population survival recovery does not establish individual identifiability.

Across 4,451 native site histories, detection Brier is 0.2442 with two states, 0.1393 with three, 0.1238 with local background and **0.1152 with the amplitude Markov control**. An absent source, motion outside the patch and a different bubble entering the patch cannot be distinguished reliably here. Native data provide no independent physical disappearance labels.

### Reproduce the three studies

Use the CPU environment below with g++, FFmpeg, h5py and hdf5plugin. Extract both [ULTRA-SR Synthetic Data v1.0.0 archives, Lerendegui et al., CC BY 4.0](https://doi.org/10.5281/zenodo.7271766) under ../ultra-sr. Reuse [ULMShare, Rauby et al., CC BY 4.0](https://doi.org/10.1038/s41597-026-08523-2) via [Open-H-RF](https://huggingface.co/datasets/nvidia/Open-H-RF/tree/main/ulmshare).

```bash
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest discover -s tests -p test_cover_chain.py
python -m sbulm.policy_study ../ultra-sr
python -m sbulm.bridge_example ../ultra-sr
python -m sbulm.capture_model ../mouse-cache
python -m sbulm.cover_figures
```

[Policy parameters, block counts and calibration bins](results/long_bridge/adaptive_policy.json) · [Conditional paths](results/long_bridge/bridge_example.json) · [Capture models and recording-level scores](results/long_bridge/capture_model.json)

## Can revising adjacent matches improve long-range identity?

**On the second ULTRA-SR movie, global revision raises 32-frame identity F1 from 31.60% to 33.90%.** It costs 4.2 times as much decoder CPU time. Physical stitching still wins on the first movie. Two separate experiments test what we can learn from lifetime variation and complex ultrasound data.

### 1. Generating births and disappearances

![Inferred lifetime mixture and mean span for injected sources, with an unlabelled native control](results/long_bridge/renewal_lifetimes.png)

A source has a birth frame B, a last physical frame D inside the 48-frame window and a sequence of visible three-frame fragments. The last visible fragment can end before D. Learn two empirical laws for (B,D) and a renewal table for the next gap or stop given the remaining lifetime. Forward recursion sums over unobserved end times. For each acquisition, estimate the short-lived fraction on a flat 101-point grid using a multinomial composite likelihood for the histogram of fragment starts. Predict the other spatial checkerboard half, then reverse the split. Both density replicas of a tile stay together. Use the change from the 50/50 model in log odds of a continuation versus a stop and new birth as a local score correction. This approximation does not propagate the entire lifetime posterior through the matching.

Learn on 1,536 injection scenes on ULMShare backgrounds from mice 10–11. Mouse 12 selects the common score scale, offset and renewal weight. Evaluate four or eight injected sources per tile in 1,152 scenes per condition, with 32 perturbed assignments each. Average the two recordings of mouse 15 before giving each of eight mice equal weight. Identities and lifetimes belong to injected sources.

| Short-lived probability | Inferred | True mean span (frames) | Predicted |
|---:|---:|---:|---:|
| 0% | 16.4% | 31.50 | 29.50 |
| 25% | 25.6% | 28.35 | 28.35 |
| 50% | 46.5% | 25.33 | 25.72 |
| 75% | 62.3% | 22.29 | 23.75 |
| 100% | 81.7% | 19.11 | 21.32 |

Mean absolute error for the held-out half's **mean** span falls from 3.75 to 1.72 frames. Relative to the same network with fixed mixture, the cover score falls by 0.00493, two-step Brier by 0.00594 and path-count MAE by 0.071. Conditional link log loss rises by 0.00390 nats. Better counts do not guarantee better ranking.

**Native diagnostic.** In frames 49–96, use peaks with a nearby peak in each of the next two frames. These triples can overlap, unlike injected fragments. The estimate saturates at 99.87% short. Held-out start-time log loss is 3.930 nats versus 3.971 with fixed mixture and **3.829 with uniform timing**. We cannot interpret this estimate as a native lifetime measurement.

### 2. Which adjacent links should remain fixed?

![Identity F1 versus lag on each synthetic challenge movie and paired block results](results/long_bridge/adjacent_revision.png)

Use the existing detections on both 500-frame synthetic ULTRA-SR movies. Form a sparse graph of candidate successors at lags 1–4, retaining previous physical links. Solve a neural path cover, then rescore the entire graph using clipped neural scores, agreement with physical stitching and velocity continuity from the first pass. Allow stops and enforce unique predecessors and successors. Select among 144 settings per movie using the even and odd subsequences of the 20-frame demo at lags 1, 4 and 8. The locked control forces all previous physical one-step links in the same final optimization. Challenge identities are used for scoring. These movies have been studied repeatedly.

| Endpoint F1 at 32 frames | 2.84 MHz | 7.24 MHz |
|---|---:|---:|
| Physical stitching | **15.70%** | 21.52% |
| Neural cover | 0.59% | 31.60% |
| Adjacent links locked | 14.96% | 21.41% |
| Global revision | 13.15% | **33.90%** |

Pool correct, predicted and reference pairs across blocks of 128, 128, 128 and 116 frames, including missed detections in the reference. On movie two, revision changes 78,047 of 236,606 physical one-step links and improves 32-frame F1 over the neural cover in all four blocks. At lag 64 the gain is 26.74% to 29.71%. At lag one F1 falls from 46.87% to 46.18%. Requiring all visited detections to preserve identity at lag 32 gives 20.82% to 21.45%, allowing skips. Splitting the same movie into two 250-frame blocks gives 31.33% to 33.60% at lag 32. Removing physical agreement gives 29.25% and removing velocity gives 30.63%. This is a sensitivity check on the same frames.

Median summed decoder CPU time over three runs on pre-scored graphs was 6.83 vs 14.17 ms on movie one and 219.87 vs 926.47 ms on movie two (neural vs revision, including the first solve). Detection, training and graph preparation are excluded. This is not an equal-time win.

### 3. Do complex innovations distinguish competing trajectories?

![Conditional log loss and paired differences against endpoints and shuffled evidence](results/long_bridge/contrastive_echo.png)

Fit a complex two-sided temporal predictor on the first 48 native frames. Subtract fitted visible sources from the injection scenes. At every missing instant, compare matched-filter responses along the candidate interpolant and four paths displaced by two pixels. Use magnitudes and phase projections of residuals and innovations. Fit a conditional likelihood ratio on mouse 12 relative to frozen endpoint scores, centring the correction to preserve each tail's total outgoing mass before global scaling. Score true continuations with at least two alternatives. This conditional task excludes stops and does not estimate the full field density.

| Evidence over five lifetime mixtures | Conditional log loss (nats, lower is better) |
|---|---:|
| Recalibrated endpoints | **0.37559** |
| Add innovations | 0.37698 |
| Add innovations and residual | 0.37722 |
| Shuffle both within scene and gap duration | 0.38240 |

The correction beats shuffled evidence on all eight backgrounds. Its mean difference from recalibrated endpoints is +0.00163 nats (exploratory paired 95% bootstrap interval −0.00024 to +0.00410). Refitting the whole network with these features also increases loss by 0.01081 nats relative to its endpoint counterpart. Keep the endpoint control. The two extra tests S and R switch or randomize phase. Error bars resample mice. ULTRA-SR supplies magnitude movies, so this IQ result is restricted to controlled injections.

### Reproduction and data

Use the CPU setup below with g++, FFmpeg, h5py and hdf5plugin. Extract both [ULTRA-SR Synthetic Data v1.0.0 archives, Lerendegui et al., CC BY 4.0](https://doi.org/10.5281/zenodo.7271766) under ../ultra-sr. Reuse [ULMShare, Rauby et al., CC BY 4.0](https://doi.org/10.1038/s41597-026-08523-2) via [Open-H-RF](https://huggingface.co/datasets/nvidia/Open-H-RF/tree/main/ulmshare).

```bash
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest discover -s tests -p test_renewal.py
python -m sbulm.renewal_study ../mouse-cache ../ultra-sr
```

[Per-recording results and paired contrasts](results/long_bridge/renewal_study.json) · [Learned parameters](results/long_bridge/renewal_models.json) · [Demo search, raw counts and CPU timings](results/long_bridge/adjacent_revision.json)

## Which tracking gains survive a change in bubble lifetime?

**The global assignment law estimates path counts accurately when bubble lifetimes follow the training simulator. Shortening the lifetimes exposes a strong prior.** On ULTRA-SR, adding masked magnitude evidence improves reconnection on the first movie. The second movie still favours a tracker that can revise adjacent matches.

### 1. An order-invariant distribution over exclusive track sets

![Whole-cover score, path-count error and sensitivity to shorter lifetimes](results/long_bridge/set_counts.png)

Draw independent standard Gumbels for links and stops. Return the exclusive matching that maximizes

$$
\sum_{ij\in M}(s_{ij}+\epsilon_{ij})+
\sum_{i\ \mathrm{stops}}\epsilon_i-\frac{\lambda}{2}(C-\hat C)^2,\qquad C=n-|M|.
$$

Every unmatched head starts a trajectory. The count term uses stop slots with successive costs $\lambda(j+1/2-\hat C)$ for zero-based slot index $j$. Ridge regression predicts $\hat C$ from the timing histogram, overlap and forced births and stops. For zero penalty the count comes entirely from competition between links and stops. The model learns neural edge utilities by differentiating the expected perturbed maximum minus the utility of the labelled assignment. Each stochastic gradient uses the difference between two edge indicators. This defines an implicit joint distribution via random optimization. Edge perturbations do not imply an exact Gibbs posterior.

Reindexing the given fragment graph permutes the scores and feasible solutions. With noise attached to the corresponding links and stops, none of 2,304 paired solutions changed under random permutations of vertices and edges. This check covers the geometry and IQ experts in 1,152 scenes. It concerns association conditional on an existing graph.

Train on 768 injections on mice 10–11 with 3, 4, 6, 8, 9 or 10 sources. The validation grid on mouse 12 minimizes cover score plus two-step Brier plus 0.1 times count MAE on resampled and randomized phase. It selects geometry with zero explicit count penalty. Evaluate 32 draws per scene on nine recordings, averaging mouse 15's two recordings first, then weighting eight mice equally. The earlier sequential model used fewer training counts and different features. The comparison below measures the entire pipeline change.

| Four or eight injected sources | Cover score ↓ | Two-step Brier ↓ | Count MAE ↓ |
|---|---:|---:|---:|
| Previous sequential IQ gate | .2747 | .2203 | .504 |
| Global geometry | .2591 | .2151 | .032 |
| Global geometry with count penalty 2 | .2592 | .2152 | .030 |
| Global IQ | .2554 | .2115 | .028 |
| Adaptive lifetime mixture | .2526 | .2099 | .176 |

Count MAE uses the sampled mean number of paths over the clip. Global geometry reduces the cover score on all eight backgrounds (difference −.0156, exploratory paired 95% bootstrap interval −.0231 to −.0084, 10,000 resamples). The two-step interval includes zero. On five and seven sources, absent from training, count MAE is .022 for geometry and .183 for the adaptive model.

**Lifetime stress test.** Originally, births fall in frames 1–17 and final frames in 31–48. Allow births through frame 30 and lifetimes of 10–29 frames truncated at the movie boundary. Geometry now undercounts by 1.148 paths on average. We then refit with both schedules crossed with both phase regimes, using the same mice 10–11. A logistic classifier uses timing and graph density to choose between the original geometry and mixed IQ laws for each draw. It receives no regime label at inference. The refit and gate were motivated by these test results and remain exploratory.

| Shorter lifetimes | Cover score ↓ | Count MAE ↓ |
|---|---:|---:|
| Original geometry | .3966 | 1.148 |
| Original IQ | .3693 | 1.097 |
| Mixed training with IQ | .2810 | .594 |
| Adaptive lifetime mixture | .2976 | .765 |

### 2. Does a masked complex likelihood help associations?

![Fixed likelihood weights and changes in whole-cover score after learning the weight or shuffling evidence](results/long_bridge/echo_ablation.png)

For each recording, learn a three-component circular complex Gaussian density on 48,000 masked pixels in frames 1–48. Four spatial neighbours and two temporal neighbours predict the missing IQ value. The density fit uses no tracker. During association in frames 49–96, compare the residual at a candidate midpoint before and after subtracting the predicted echo at 35% amplitude, including its spatial footprint on the conditioning ring. The two temporal neighbours stay fixed. Add the clipped conditional log density ratio directly to the link utility. This is a local composite likelihood. Candidate phase forecasts still use the earlier chain-based model, and identity training uses injections.

With resampled phase the cover score rises from .2591 to .3554 at unit weight, and to .2617 at weight .1. A shuffled ratio at .1 gives .2617. The grid favours zero weight, with .025 almost tied. In a separate refit the network sees the ratio as an additional input. Panels B and C show paired changes against a refit without this input and the same network with shuffled ratios. The latter intervals include zero in every regime. The complex likelihood has no demonstrated incremental benefit here.

### 3. Independent ULTRA-SR identities at equal CPU deadlines

![End-to-end identity F1 and Brier scores at equal CPU deadlines on the two ULTRA-SR movies](results/long_bridge/utility_ultra.png)

Use both 500-frame synthetic challenge movies with simulator identities. The two 20-frame demos supply training and thresholds. These challenge movies have informed earlier work, so they are independent of training labels but familiar to the developers. The released video used here contains magnitude only. We transfer the random-utility construction and refit its scores on the demo graphs. No complex phase is inferred from intensity.

Freeze the velocity filter's adjacent links. Candidate gaps span 2–4 frames. Estimate a 16-bin conditional histogram of masked intensities given two flanking observations on demo pixels without tracks. Score each candidate by the log ratio between the conditional and marginal probability of the interpolated midpoint intensity. This transfers a stationary-pixel density to a moving path. The degree correction replaces the demo point-decision offset with half the sum of log candidate degrees at both ends. We introduced it after seeing too many joins on the dense movie.

Timing starts from the common graph and cached acoustic features. Each method scores links, samples and decodes marginal frequencies into an exclusive assignment after every two draws. Retain the last complete result before the common process CPU deadline of 40 or 600 ms per block, respectively. Exclude preprocessing, compilation, training, evaluation and the discarded overrun. Four blocks of 128, 128, 128 and 116 frames per movie, three seeded repeats, single-threaded CPU. The ranges in the plot show repeat variability. They do not measure uncertainty across acquisitions.

| Timed sampler | F1 at 32 frames, 2.84 / 7.24 MHz (%) ↑ | Link Brier ↓ |
|---|---:|---:|
| Previous logistic utilities with perturbations | 15.82 / 21.60 | .278 / .354 |
| Ordered greedy draws | 15.57 / 21.14 | .312 / .359 |
| Global draws, same utilities | 15.72 / 21.60 | .308 / .373 |
| Global + magnitude | 16.19 / 21.61 | .260 / .361 |
| Degree correction | 15.90 / 21.29 | .262 / .075 |
| Degree correction + magnitude | 16.45 / 21.40 | .239 / .065 |
| Same, magnitude shuffled | 13.08 / 19.83 | .285 / .078 |

Identity F1 counts every reference pair within a block, including missed detections. Brier includes every tail with a candidate, with an unavailable true link mapped to stop. The corrected magnitude model expects 1,039 and 7,538 joins against 1,131 and 4,261 feasible true links. The second movie still shows substantial overprediction. At 64 frames the corrected magnitude model reaches 5.97% and 13.36%, versus 5.98% and 13.57% with degree correction alone. The two deterministic logistic references reproduce 15.70% and 21.52%. The earlier neural tracker that can revise adjacent links reaches 31.60% on the second movie under its original timing protocol. The timed greedy control uses the same refitted edge utilities as global draws, with a separately tuned readout. It is distinct from the previous mouse IQ network.

[Results, bootstrap intervals and timings](results/long_bridge/set_study.json) · [Weights](results/long_bridge/set_weights.json) · [Joint law](src/sbulm/utility_cover.py) · [IQ likelihood](src/sbulm/echo_law.py) · [ULTRA-SR](src/sbulm/magnitude_cover.py) · [Runner](src/sbulm/set_study.py)

Use the CPU environment below with g++, FFmpeg, h5py and hdf5plugin. Extract both [ULTRA-SR Synthetic Data v1.0.0 archives, Lerendegui et al., CC BY 4.0](https://doi.org/10.5281/zenodo.7271766) under ../ultra-sr. Reuse [ULMShare, Rauby et al., CC BY 4.0](https://doi.org/10.1038/s41597-026-08523-2) via [Open-H-RF](https://huggingface.co/datasets/nvidia/Open-H-RF/tree/main/ulmshare). Timed draw counts and scores depend on hardware.

```bash
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest discover -s tests -p test_utility_cover.py
python -m sbulm.set_study ../mouse-cache ../ultra-sr
```


## Do dependencies between successive links carry identity information?

**Yes, in a controlled test with identical link frequencies.** Reassembling the same links into different tracks increases the two-step Brier score from 0.2277 to 0.2311, even though the reassembled sample contains slightly more distinct solutions. All eight mouse backgrounds show this effect. Independent identities come from injected bubbles. The last experiment uses the measured complex field alone and tests acoustic prediction.

### 1. Learn a probability law over sets of tracks

![Paired cover scores, two-step identity error and diversity at fixed edge counts](results/long_bridge/sequential_covers.png)

In each 48-frame scene we observe noisy three-frame fragments in time order, with random ordering of ties. A cover assigns every fragment to one path. Each tail can stop or select a later unclaimed head across one to seven missing frames. Unclaimed fragments start paths. The model can use the entire observed movie. At decision $i$, it conditions on earlier assignments through the set of free heads and the selected predecessor. For each expert, a neural network scores each admissible link against a stop logit of zero.

$$
q(Y\mid X)=\prod_i q_i(y_i\mid y_{<i},X),\qquad
q_i(j)=\frac{\exp s_{ij}}{1+\sum_{k\in F_i}\exp s_{ik}}.
$$

Every feasible cover has a unique decision sequence in this order. Training minimizes its negative log probability using observed prefixes of injected identities. Sampling uses the generated prefix. A geometry-only transport pass supplies features about competition for each head, including the mass available to later tails. These features leave the output probabilities free. The law concerns associations on the supplied graph. It is order-dependent for tied fragments and uses a dense cubic score table.

We inject four or eight sources, asynchronous entries and exits and one to six hidden frames per gap at 35% amplitude. Phase increments are resampled from short chains in frames 1–48. Backgrounds come from frames 49–96. Train on 512 scenes from mice 10–11 and learn mixture weights on mouse 12. For each of three phase regimes, evaluate 1,152 matched scenes on nine recordings of mice 13–20. Average the two source counts, then the two recordings of mouse 15, then the eight mice. These backgrounds have informed previous trials. We added global competition after inspecting local model errors. Intervals are exploratory paired percentile bootstraps over eight mice with 10,000 resamples.

| Resampled increments, 32 draws | Cover score ↓ | Two-step Brier ↓ | Count MAE ↓ |
|---|---:|---:|---:|
| Previous IQ transport + Birkhoff | 0.3383 | 0.2855 | **0.334** |
| Sequential, local features and IQ gate | 0.3445 | 0.2824 | 1.180 |
| Sequential, global competition and motion | 0.2835 | 0.2267 | 0.484 |
| Sequential, global competition and adaptive IQ | **0.2747** | **0.2203** | 0.504 |

The kernel score estimates $1-2E K(Y,y)+E K(Y,Y')$ with independent pairs of draws. Here $K=\exp(-2d)$ and $d$ is the fraction of differing successors, including stops. The categorical Brier score uses the successor after two steps, with an absorbing stop. Both use off-diagonal pairs. Count MAE measures absolute error in the sampled mean path count. The older transport retains a counting advantage. Scores use equal draw counts. Runtime can differ.

**What changes at fixed marginals?** Preserve every edge, birth and stop multiplicity among the 32 draws. Compare a greedy integer Birkhoff decomposition and six rounds of random pairings with fair swaps of entire alternating components. Here we evaluate each finite empirical distribution exactly, including diagonal terms.

| Same empirical link frequencies | Cover score ↓ | Two-step Brier ↓ | Distinct sets / 32 |
|---|---:|---:|---:|
| Greedy decomposition | 0.28884 | 0.23655 | 8.52 |
| Component swaps | 0.28437 | 0.23113 | 20.86 |
| Direct draws | 0.28401 | 0.22772 | 20.53 |

The two-step difference versus swaps is −0.00342 (95% interval −0.00420 to −0.00251). The whole-cover difference is only −0.00037. These comparisons isolate the assembly of successive links under two specific controls. Other decompositions remain possible.

### 2. When should the tracker use phase?

![Conditional log loss under phase corruption, learned weights and paired phase gains](results/long_bridge/phase_selection.png)

Mix normalized conditional distributions at each tail. A regularized logistic gate learns by log loss on resampled and randomized training conditions on mouse 12. It sees local amplitude and uncertainty, phase increments and temporal and scene coherence. We set weights below 0.10 to zero. In the switching stress test each source alternates between resampled and random phase with independent offsets and periods of 8–16 frames per regime. The gate sees no regime labels.

| Per-fragment log loss (nats) ↓ | Resampled | Switching | Random |
|---|---:|---:|---:|
| Motion | 0.17632 | 0.17632 | 0.17632 |
| Always IQ | 0.18749 | 0.20241 | 0.21088 |
| Fixed 50% IQ | 0.17273 | 0.17928 | 0.18318 |
| Adaptive IQ | 0.16972 | 0.17568 | 0.17695 |
| Motion and amplitude | 0.18111 | 0.18071 | 0.18110 |
| Adaptive phase with amplitude retained | 0.17557 | 0.17993 | 0.18059 |

Mean IQ weight falls from 48.9% to 25.6% to 12.1%. Random phase still costs 0.00063 nats relative to motion. With amplitude retained, the learned weight on the phase expert drops from 45.6% to 20.1% to 9.0%. Under random phase this gate completely ignores phase in the link expert for 57.4% of decisions. Phase improves log loss on all eight backgrounds with resampled increments. Both corrupted regimes have paired intervals crossing zero for this phase-specific comparison. The gate requires supervised injection data.

### 3. Can measured IQ supervise a model without any tracker?

![Measured masked-field density and errors near visible peaks and across all pixels](results/long_bridge/blind_field.png)

Fit spatial clutter modes, depth scales and Fourier background covariance on frames 1–48 of each recording. Hide frame five in each non-overlapping ten-frame clip. Fit a three-component circular complex Gaussian mixture on frames 49–68, then score frames 69–88. Only the nine visible frames supply the conditional background, 20 local innovations and nine phase-aligned spatial interpolants. Each component learns a complex linear residual. A network predicts mixture weights and variances from rotation-invariant magnitudes. Training uses every interior pixel and no detections, chains, injected sources or identity labels. Future observations are available for interpolation.

| 259,200 held-out pixels | Log loss (nats) ↓ | NMSE ↓ | Peak NMSE ↓ |
|---|---:|---:|---:|
| Background | 2.6075 | 0.09017 | 0.02451 |
| Ridge | 2.6101 | **0.08821** | 0.02304 |
| One conditional Gaussian | 2.4814 | 0.08857 | 0.02288 |
| Three components | **2.4670** | 0.08845 | **0.02247** |

The two linear baselines use a constant residual variance estimated on the fit split. The mixture lowers log loss by 0.1431 nats versus ridge (95% interval 0.0841 to 0.2000). Its advantage over one conditional Gaussian remains uncertain. Peak regions contain 51,263 pixels near visible maxima in both adjacent frames. Peak NMSE improves over ridge for four mice. Acoustic predictability alone cannot establish microbubble specificity or identity recovery.

[Scores, bootstrap intervals and association weights](results/long_bridge/cover_study.json) · [Cover model](src/sbulm/cover_process.py) · [Controls](src/sbulm/cover_scores.py) · [Masked density](src/sbulm/blind_field.py) · [Runner](src/sbulm/cover_study.py)

Use the CPU setup below with h5py and hdf5plugin. The runner reads the frozen phase forecast and reference weights from gap_transfer.json and reuses [ULMShare, Rauby et al., CC BY 4.0](https://doi.org/10.1038/s41597-026-08523-2) via [Open-H-RF](https://huggingface.co/datasets/nvidia/Open-H-RF/tree/main/ulmshare).

```bash
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest discover -s tests -p test_cover_process.py
python -m sbulm.cover_study ../mouse-cache
```

## Can phase forecasts reconnect several gaps?

**Learning phase dynamics on measured echoes helps forecast the next two phases. For tracking, calibration depends on how the gaps were created.** With a calibration fit on a separate mouse, combining motion and IQ lowers Brier score from 0.1704 to 0.1602 on masked native tracks. These tracks provide a continuity check. Independent identities are available only for the controlled injections below.

### 1. Phase dynamics on measured IQ

![Measured phase agreement, circular log loss and the effect of changing the forecast on the confidence ranking](results/long_bridge/native_dynamics.png)

Extract complex coefficients along magnitude-peak chains after fitting the point response and clutter filter on frames 1–48. Fit a von Mises law to the phase relative to the last observed echo. Its two natural parameters depend on the two previous phase steps, amplitude variation and a quadratic function of forecast horizon. All available three-echo windows from 416 chains on mice 10–11 supply future targets one to seven frames ahead. The tracking experiment also evaluates a one-step extrapolation of this horizon model at lag eight.

Score the first three echoes of 3,535 chains in frames 49–96 against their next two echoes. Average both acquisitions of mouse 15 first and weight the eight test mice equally.

| Forecast | Cosine agreement ↑ | Circular log loss (nats) ↓ |
|---|---:|---:|
| Extrapolate the observed phase slope | 0.9081 | 0.5876 |
| Hold the last phase | 0.9583 | 0.1886 |
| Learn from mean phase increments | 0.9608 | 0.1479 |
| Include amplitude and separate increments | 0.9625 | 0.0989 |

**Why was the old phase indicator so effective?** Ranking by the real part of the mean unit increment gives an upper-minus-lower quartile gap of 0.185 in cosine agreement under extrapolation. Holding the last phase reduces that gap to 0.054 on exactly the same chains. Much of the separation reflects the forecast being evaluated. The learned phase advances by 0.080 radians in absolute value on average, versus 0.182 with direct extrapolation.

### 2. Transport between fragments with births and terminations

![One 48-frame movie with 46 observed fragments and two sampled covers of the same data](results/long_bridge/open_transport.png)

Supply noisy three-frame fragments in random order within each time. The inference graph includes all admissible forward links spanning one to seven missing frames. Attach a stop to each tail and a birth to each head. For link score $s_{ij}$, minimize generalized KL divergence to the positive reference $(\exp(s),1,1)$ subject to unit outgoing and incoming mass. The solution satisfies

$$
P_{ij}=a_i\exp(s_{ij})b_j,\qquad a_i+\sum_jP_{ij}=1,\qquad b_j+\sum_iP_{ij}=1.
$$

The two slack masses are probabilities of termination and birth. Alternating scaling and Newton refinement give residuals below $10^{-10}$ at inference. The expected number of tracks is the sum of birth masses. To sample one exclusive cover, lift $P$ to a doubly stochastic matrix with diagonal slack blocks and lower-right block $P^T$. Sample a Birkhoff decomposition and draw Brownian bridges between connected fragments. This specifies one joint sampler consistent with the marginals. It does not establish the true joint posterior over tracks. No factorial enumeration is required. The example shows two draws with 11 and 9 paths for eight injected sources.

### 3. Joint learning and transfer

![F1 across successive links, changes in association Brier by mouse, and transfer to native fragments](results/long_bridge/gap_transfer.png)

Learn the velocity and displacement penalties jointly with amplitude scores and circular phase likelihood ratios. The phase predictor trained on native chains stays fixed. Learn concentration from its confidence and deblending uncertainty. The interior cue uses a residual IQ sample near the midpoint, averaged spatially over four Brownian uncertainty offsets. Backpropagate through 32 scaling steps with either marginal Brier loss or marginal log loss on both ends. Select checkpoints on mouse 12. Decode exclusive assignments by minimizing outgoing classification error. F1 at three links compares endpoints after exactly three successive decisions.

**Controlled crossings.** Each of nine movies supplies 64 measured backgrounds over 48 frames, each used with four and eight injected sources. Sources enter and exit asynchronously. Visible fragments are separated by one to six missing frames. Phase increments come from separate first-half chains. We sum complex responses before jointly fitting the visible amplitudes. The faint condition retains 35% amplitude during gaps. Across 1,152 evaluations it supplies 34,598 fragments and 13,949 true three-link pairs. Counts and identities stay hidden from the estimator.

| Training and inputs | Brier ↓ | F1 at one link | F1 at three links | Track count MAE ↓ |
|---|---:|---:|---:|---:|
| Brier, motion | 0.2299 | 82.22% | 59.27% | 0.621 |
| Brier, motion and learned IQ | 0.2254 | 82.07% | 60.04% | 0.320 |
| Log loss, motion | 0.2284 | 82.18% | 59.13% | 0.604 |
| Log loss, last phase | 0.2250 | 82.28% | 60.18% | 0.330 |
| Log loss, learned phase | 0.2219 | 82.41% | 60.36% | 0.332 |
| Log loss, omit midpoint phase | 0.2214 | 82.45% | 60.57% | 0.337 |

With log loss the paired change in Brier versus motion is −0.0065, with a descriptive 95% interval of [−0.0299, +0.0245] over 10,000 mouse resamples. The error in the estimated number of active sources per frame falls from 0.456 to 0.442. Removing all signal from the hidden sources gives Brier 0.2110. Independently scrambling source phase raises it to 0.2594. The midpoint phase offers no additional gain here.

**Native masked continuity.** Within each spatial tile, split tracks selected by unambiguous nearest magnitude peaks into fragments and hide the intervening localizations. The IQ remains intact. On these 9,329 fragments with 5,660 proxy links, the frozen joint model scores 0.1893 versus 0.1770 for motion alone. In an exploratory follow-up, fit motion and acoustic scales and an intercept on masked chains from mouse 12 by Brier loss.

| Native proxy after recalibration | Brier ↓ | One-link F1 |
|---|---:|---:|
| Motion | 0.1704 | 87.47% |
| Motion and last phase | 0.1604 | 87.89% |
| Motion and learned phase | 0.1602 | 88.04% |

The joint model improves Brier over recalibrated motion on all eight mice (paired interval [−0.0135, −0.0065]). Its F1 difference includes zero. The same recalibration worsens Brier on faint injections to 0.3682. We retain both fits. The native reference selects already visible chains and shares observations with the model. These scores establish agreement with the original tracking rule, with no independent verification of physical identity.

### Run the multi-gap benchmark

[Results and learned weights](results/long_bridge/gap_transfer.json) · [Native phase law](src/sbulm/native_dynamics.py) · [Movies and masking](src/sbulm/fragment_movies.py) · [Transport and sampler](src/sbulm/open_transport.py) · [Runner](src/sbulm/gap_transfer.py)

Use the CPU environment below with h5py and hdf5plugin. The runner reuses the [ULMShare data, Rauby et al., CC BY 4.0](https://doi.org/10.1038/s41597-026-08523-2) cache from [Open-H-RF](https://huggingface.co/datasets/nvidia/Open-H-RF/tree/main/ulmshare).

```bash
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m sbulm.gap_transfer ../mouse-cache
```

## Does local phase memory help preserve identities?

**A small gain on controlled crossings survives comparison with a simple phase cue.** The local IQ bridge reduces identity Brier score from 0.2362 to 0.2329. Adding an unsupervised correction of the matching scores brings it back to 0.2386. On native signals a simple phase cue ranks predictable fragments more effectively than the learned model.

### 1. Infer a latent phase regime before a gap

![Brier scores on injections and subsequent phase agreement along native peak chains](results/long_bridge/local_memory.png)

Inject two or three moving sources into each of 128 measured background clips per movie. Each source independently keeps a linear phase trend with small jitter or redraws its phase at every frame. The regime lasts nine frames. Compare 25% and 75% persistence probabilities using paired geometry, backgrounds and random numbers. The four conditions give 4,608 scene evaluations over nine ULMShare movies, with repeated backgrounds. Use frames 1–48 for preprocessing and point response estimation and frames 69–88 for injections. Train on mice 10 and 11, validate on mouse 12 and test on mice 13–20, averaging the two movies of mouse 15 before averaging animals.

Deblend the IQ jointly at noisy fragment locations. The probability of persistence comes from a logistic model of the first three coefficients, their phase increments, amplitude variability and deblending uncertainty. An optional label-shift update estimates the mixture proportion by EM from the other spatial fold. In the injection experiment, binary Brier scores are 0.2500 at constant probability one half, 0.1895 for a single phase-step cue, 0.1724 for the learned model and 0.1663 after adaptation. The latter helps at 25% and hurts at 75%. Its paired 95% interval for change versus the learned model spans −0.0246 to +0.0183.

**Native check without injections.** Select 3,535 unambiguous chains of magnitude peaks lasting at least five frames in frames 49–96. Use the first three complex coefficients to extrapolate phase to frames four and five. Compare mean cosine agreement for the upper and lower confidence quartiles (filled and open markers). Their difference is 0.061 for learned confidence, 0.070 for amplitude, 0.085 for coherence magnitude and 0.185 for the real part of the mean unit phase increment. These are selected, visible chains with no independent identity labels.

### 2. Estimate chance reconnections within each acquisition

![Decoy calibration on two ULTRA-SR simulations, including choice score, link counts and long-range identity recovery](results/long_bridge/decoy_transfer.png)

Reuse the frozen fragment network and demo cutoffs below. Generate decoys by shifting free heads by ±37 frames within each block, retaining the nominal lag in the features. Learn the score map on the other three blocks of the same movie. No challenge labels enter adaptation. In half-logit bins estimate the true fraction from the excess of observed counts over normalized decoy counts, with two pseudo-observations at the original probability. Pool adjacent violations to impose monotonicity and run the same exclusive matching inference.

| ULTRA-SR, 2.84 / 7.24 MHz | Choice Brier ↓ | Expected links | Identity F1 at lag 32 |
|---|---:|---:|---:|
| Frozen | 0.231 / 0.116 | 537 / 22,066 | 14.30 / 20.54% |
| Estimate null fraction from low scores | 0.251 / 0.139 | 1,942 / 36,331 | 16.78 / 18.69% |
| Set null fraction to one | 0.230 / 0.089 | 1,324 / 19,870 | 16.34 / 18.98% |
| Average frozen and full-null logits | 0.213 / 0.098 | 880 / 20,419 | 15.50 / 19.95% |

The target counts are 1,131 / 4,261. The high-density movie remains badly overlinked. The second and third corrections were added after inspecting the first. Frequency, image conditions and density vary together. The previous neural cover still leads in the second movie at 31.60%.

### 3. Condition a joint Schrödinger bridge on the complex field

![Posterior position error and paired changes from the motion reference on injected crossings](results/long_bridge/field_transport.png)

Supply three frames of noisy positions on each side of a three-frame gap and retain complex observations throughout. Enumerate all two or six endpoint permutations. Use two equiprobable antithetic configurations per side and four antithetic Brownian path samples per configuration pair and permutation. The motion reference combines endpoint velocities, displacement and Brownian fluctuations. We sum complex responses before scoring the field. The forecast blends phase extrapolations from both sides using each left fragment's persistence probability. Moment match the coefficient uncertainty with a diagonal covariance $V$. Integrating it gives a spatial covariance $bI+AVA^*$ for the PSF matrix $A$ with background and deblending variance $b$.

Tilt the finite reference by a tempered complex Gaussian likelihood ratio. Let $K$ be its unnormalized mass summed over permutations and interior paths for each pair of configurations. The exact minimum-KL projection on **this sampled support** preserves conditional paths within each pair. Its two equal diagonal masses are

$$
\frac{1}{2}\,\mathrm{sigmoid}\!\left(\frac{1}{2}\log\frac{K_{00}K_{11}}{K_{01}K_{10}}\right).
$$

Each off-diagonal mass completes its row to one half. For the joint variant, use cross-fold shuffled heads, a known false fraction $1-1/K_{\rm src}$ for a complete assignment with $K_{\rm src}$ sources and a half correction on the edge logits. Validation on mouse 12 gives motion and field weights 1.182 and 0.070. With scalar uncertainty the chosen field weight is zero. Spatial covariance and the simple phase control are exploratory follow-ups.

| Bridge variant | Exact permutation accuracy | Marginal Brier ↓ | Joint log loss ↓ | Position RMSE (px) ↓ |
|---|---:|---:|---:|---:|
| Motion | 78.64% | 0.2362 | 0.5040 | 0.3975 |
| Constant memory | 78.83% | 0.2339 | 0.5000 | 0.3953 |
| Phase step | 78.77% | 0.2338 | 0.4995 | 0.3951 |
| Learned local memory | 78.93% | 0.2329 | 0.4982 | 0.3948 |
| + estimated memory prior | 79.03% | 0.2329 | 0.4982 | 0.3947 |
| + decoy correction (joint) | 78.61% | 0.2386 | 0.5283 | 0.3942 |
| Joint with rotated forecast | 78.10% | 0.2416 | 0.5334 | 0.3951 |
| Joint with eight new paths per pair and permutation | 78.61% | 0.2387 | 0.5299 | 0.3933 |

Across eight mice the local bridge improves Brier score versus constant memory in eight and versus the phase step in seven. The paired change versus motion is −0.00336 with a descriptive 95% mouse bootstrap interval of [−0.0053, −0.0014] over 10,000 resamples. All identities here are injected. The finite bridge assumes known cardinality, supplied fragments and a single gap. It has yet to establish an identity gain on native trajectories.

### Reproduction files

[Full results](results/long_bridge/memory_transfer.json) · [Local memory](src/sbulm/local_memory.py) · [Decoy calibration](src/sbulm/decoy_transfer.py) · [Joint bridge](src/sbulm/field_transport.py) · [Runner](src/sbulm/memory_transfer.py)

Use the CPU setup below with FFmpeg, h5py and hdf5plugin, the two extracted [ULTRA-SR Synthetic Data v1.0.0 archives, Lerendegui et al., CC BY 4.0](https://doi.org/10.5281/zenodo.7271766) and the [ULMShare, Rauby et al., CC BY 4.0](https://doi.org/10.1038/s41597-026-08523-2) cache via [Open-H-RF](https://huggingface.co/datasets/nvidia/Open-H-RF/tree/main/ulmshare).

```bash
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m sbulm.memory_transfer ../ultra-sr ../mouse-cache
```

## Can confidence tell us when to reconnect a track?

**At a fixed number of changed decisions, confidence beats shuffled choices in all eight ULTRA-SR blocks at a lag of 32 frames.** Each movie still has a stronger specialist. In a separate test on measured mouse IQ, learning near peaks improves prediction of injected coherent sources but gives inconsistent results on native echoes.

![Fragment choice Brier score and end-to-end identity F1 against lag on both movies](results/long_bridge/fragment_law.png)

### 1. A distribution over fragment assignments

Keep the velocity filter's adjacent matches and the previous list of candidate reconnections across 2–4 frames. Score open tails against free heads using velocity, acceleration where observed, amplitude and correlation of mean-centred 5 × 5 magnitude patches sampled one half-wavelength apart. The final feature group also includes two intensity summaries. ULTRA-SR supplies magnitude images here. We evaluate complex phase separately below.

Train three small networks on the two subsampled demonstrations pooled across movies (11 + 85 true candidate edges). Average their logits. The training loss averages row and column categorical log losses with a private stop option. At inference, give a partial matching $M$ mass proportional to $\exp(\sum_{e\in M}s_e)$ and impose exclusivity. Use 30 rounds of belief propagation for approximate marginals. Score every tail with a candidate, treating a missing true successor as a stop. This outcome includes detector failures and candidates excluded by the gate.

| Choice model | Brier ↓ at 2.84 / 7.24 MHz | Log loss in nats ↓ |
|---|---:|---:|
| Earlier logistic scores in the same graph | 0.244 / 0.178 | 0.470 / 0.416 |
| Motion | 0.238 / 0.232 | 0.475 / 0.504 |
| + amplitude | 0.232 / 0.212 | 0.466 / 0.468 |
| + acceleration | 0.229 / 0.194 | 0.462 / 0.439 |
| + patch and intensity features | 0.231 / 0.116 | 0.471 / 0.297 |

**Calibration remains a problem.** Among 6,821 / 130,568 tails the full model expects 537 / 22,066 links against 1,131 / 4,261 observed. On true links alone its log loss rises to 2.58 / 3.05 nats from 2.36 / 2.90 for logistic scores. Common stops dominate the aggregate score.

### 2. When can a neural proposal override the velocity filter?

First solve an exclusive assignment on open tails, maximizing the sum of either raw logits or marginal probabilities minus a cost per link. Fit both costs on demo gap F1 separately for each movie. The marginal cutoff is 0.32 / 0.43. Next compare this second solution with the earlier neural path cover, which can revise adjacent decisions. Split their disagreements into connected components of the bipartite matching graph. Switch a whole component if its total gain is positive. A neural proposal earns $2p-1$ with its approximate marginal $p$. Charge $1-p$ for displacing a filter-side link, with $p=0$ when the neural model stops. This is a conservative decision rule. A seeded control shuffles switches between components with equal numbers of differing source rows.

| End-to-end identity F1, including misses | Lag 32 (%) | Lag 64 (%) |
|---|---:|---:|
| Velocity filter | 11.51 / 17.35 | 3.39 / 9.77 |
| Earlier logistic reconnection | **15.70** / 21.52 | **5.82** / 13.42 |
| Neural path cover alone | 0.59 / **31.60** | 0.14 / **26.74** |
| Fixed logit cost | 14.63 / 20.59 | 5.14 / 12.65 |
| Marginals on open tails | 14.30 / 20.54 | 4.82 / 12.60 |
| Shuffled switches | 13.41 / 21.15 | 3.60 / 13.14 |
| Adaptive hybrid | 14.49 / 22.51 | 5.14 / 14.47 |

The hybrid revises 155 of 25,252 / 10,245 of 148,378 disagreements. The four blocks per movie share a simulation. Both movies informed development, including the decision to revisit adjacent links. The shuffle is a single matched-budget control.

**Does complex phase resolve a crossing?** Inject two moving sources on measured backgrounds, present noisy three-frame positions on either side of a three-frame gap, and jointly fit their complex amplitudes. A binary logistic model compares both permutations using differences in motion costs, amplitude mismatch and phase alignment. Fit on mice 10–11 and test 128 paired examples per movie on nine other acquisitions. With persistent phase, motion alone reaches 82.4% accuracy versus 82.2% with all features. The latter reaches 82.8% with a phase reset and 83.3% with independent phases. Raw unbounded features gave log losses above 3 nats. Clipping at three training standard deviations was an exploratory response to this failure. We find no reliable identity advantage from phase.

### 3. Learn the local innovation in measured IQ

![Changes in error for native peak regions and two injected phase controls by mouse](results/long_bridge/local_innovations.png)

Fit clutter modes, depth scales and a Gaussian background covariance on frames 1–48. Mask frame five of each ten-frame clip. Predict its residual from the Gaussian conditional mean using a complex ridge regression on leave-one-out innovations of four nearby frames and nine phase-aligned motion templates. Train on frames 49–68 and score frames 69–88. Apply every correction only within two pixels of peaks above four normalized units in both adjacent frames. Training uses either all pixels, a random subset of equal size to the local subset or these same peak neighbourhoods. Only visible observations determine the mask.

| Training support | Native peak NMSE ↓ | Coherent injection ↓ | Scrambled phase ↓ |
|---|---:|---:|---:|
| Background alone | 0.02451 | 0.1422 | 1.240 |
| All | **0.02304** | 0.1152 | 1.243 |
| Random | 0.02344 | 0.1191 | 1.249 |
| Local peaks | 0.02410 | **0.0965** | 1.319 |
| Local peaks without motion templates | 0.02400 | 0.0984 | 1.343 |

Native scores cover 51,263 peak pixels. Average the two acquisitions of mouse 15 first, then weight the eight mice equally. The probe scores compare the prediction change after adding a moving source with its known hidden field, normalized by source energy. Scrambling only the visible source phases removes temporal predictability. A zero incremental response would score 1. The local fit improves coherent probes in eight mice, native peak regions in two. The paired mouse bootstrap 95% interval for its native NMSE change is [−0.00194, +0.00075]. Native peaks have no independent identity labels.

### Reproduce these comparisons

[Block and mouse results](results/long_bridge/fragment_transfer.json) · [Fragment law](src/sbulm/fragment_law.py) · [Controlled IQ crossing](src/sbulm/phase_reconnection.py) · [Local innovations](src/sbulm/local_innovations.py)

Use the CPU environment below, FFmpeg and the same extracted [ULTRA-SR Synthetic Data v1.0.0, Lerendegui et al., CC BY 4.0](https://doi.org/10.5281/zenodo.7271766) and [ULMShare, Rauby et al., CC BY 4.0](https://doi.org/10.1038/s41597-026-08523-2) cache via [Open-H-RF](https://huggingface.co/datasets/nvidia/Open-H-RF/tree/main/ulmshare). The runner reads the preceding benchmark's frozen gates and reference metrics.

```bash
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m sbulm.fragment_transfer ../ultra-sr ../mouse-cache
```

## What carries over to long tracks and measured IQ?

**Learning to reconnect fragments improves end-to-end identity F1 at 32 frames in all eight temporal blocks of two ULTRA-SR simulations.** A fully learned model performs better in one movie and fragments most tracks in the other. On measured ULMShare IQ, a small average prediction gain disappears near bright peaks.

### 1. A conditional Schrödinger bridge with Brownian regularization

![Midpoint coverage and joint path log loss on the two ULTRA-SR movies](results/long_bridge/entropy_bridge.png)

We reuse the masked four-step experiment below. The original candidate graph supplies 3,780 / 19,115 correct pairs with labelled interior positions at 2.84 / 7.24 MHz. Only the development clips train the models (126 / 2,296 paths). Ten-millisecond demos are subsampled by two. Results condition on correctly paired endpoints. They do not measure association accuracy.

**Construction.** For each proposed pair let the reference be Brownian motion with diffusion standard deviation 0.48 in half-wavelength units per square root frame. Its three interior residuals after subtracting the line through the random endpoints are independent of the endpoint pair. Per coordinate their covariance is $P=0.48^2 G$ with $G_{ij}=\min(i,j)-ij/4$. Tilt the reference by the ratio of a learned Gaussian mixture density on those residuals to their Brownian density. The network sees the masked inputs, never the central image. The density ratio integrates to one conditional on every endpoint pair.

Minimize relative entropy to this *observation-dependent* reference subject to Gaussian endpoint laws with standard deviation 0.15. The chain rule preserves the tilted fluctuations and reduces the endpoint problem to the earlier Gaussian Schrödinger coupling. A single route index controls the three knot offsets and their dispersion. The path between knots retains Brownian fluctuations. This finite-dimensional change preserves absolute continuity. The implementation samples at arbitrary sub-frame times and includes endpoint covariance in the likelihood.

**Training.** Add to the six-dimensional negative log likelihood the KL divergence from the joint route and fluctuation law to independent uniform routes and Brownian residuals. This upper bounds the marginal fluctuation KL. For route weights $w_k$, offsets $m_k$ and variance ratios $v_k=s_k^2/0.48^2$, the penalty for $M$ routes is

$$
\sum_k w_k\left[\log(Mw_k)+\tfrac12\mathrm{tr}(m_k^\top P^{-1}m_k)+3(v_k-1-\log v_k)\right].
$$

| Interior law | Path log loss in nats ↓ | Coverage of nominal 90% disks |
|---|---:|---:|
| Brownian with uncertain endpoints | 5.07 / 6.84 | 83.0 / 85.6% |
| Three routes, no penalty | 20.80 / 6.77 | 58.6 / 63.2% |
| One route, penalty weight 1 | 5.66 / 7.08 | 73.8 / 80.4% |
| Three routes, penalty weight 1 | **4.45 / 3.28** | **78.7 / 87.3%** |

The regularized mixture beats its unregularized counterpart on log loss for all three initializations. The table uses seed 9514. Mean absolute coverage error across nine levels falls from 17.7 to 4.4 points and from 17.7 to 13.3 points. Only 0.08% / 0% of regularized pairs pass the previous projected two-peak test. Better density scores are consistent with a mixture of overlapping scales. Evidence for recovery of separate physical routes is weak. The earlier post-hoc Brownian blend below used fixed endpoints and remains a useful benchmark.

### 2. Learning trajectories, missed detections and termination

![End-to-end identity F1 across frame separations and calibration of missed detections](results/long_bridge/long_returns.png)

Keep the original peak detector. Split each 500-frame challenge simulation into 128, 128, 128 and 116 frames. Within each block a neural model scores links to up to four neighbours per lag, one to four frames ahead. A birth potential and five terminal scores represent track starts and zero to four further frames of undetected presence. A link across a gap implies missed detections inside it. A window boundary censors the track. A track start need not coincide with physical entry. The model cannot bridge more than three consecutive misses by one link.

Train on both interleaved demo sequences by conditional row and column likelihood, with a categorical loss on terminal lifetimes. Integrating terminal states gives a weighted partial matching. Maximum-weight assignment gives the most likely cover after that integration. Thirty iterations of approximate belief propagation estimate edge probabilities. A separate Gibbs routine can sample covers and terminal lifetimes. The table scores the assignment, including every proposed endpoint link and every reference pair with the same ID present at both times. Blocks share no links.

**Strong control.** Keep the demo-tuned constant-velocity filter's adjacent decisions fixed. At free endpoints use a logistic classifier trained on the demos to score reconnections across one to three missing detections from velocity agreement, gap length and amplitudes. Solve the remaining assignment with exclusion. This control was added after seeing the joint model's poor transfer.

| Method | F1 at 32 frames | F1 at 64 frames |
|---|---:|---:|
| Velocity filter | 11.51 / 17.35% | 3.39 / 9.77% |
| Filter + learned reconnection | **15.70** / 21.52% | **5.82** / 13.42% |
| Neural links, adjacent only | 0.58 / 21.97% | 0.14 / 15.33% |
| Neural links, gaps allowed | 0.59 / **31.61%** | 0.14 / **26.74%** |
| Joint lifetime and link learning | 0.63 / 31.50% | 0.14 / 26.35% |

At 32 frames the denominators contain 28,482 / 86,364 reference pairs. The gain from reconnection over the filter occurs in all four blocks per movie. The joint model has 90 / 17,615 correct endpoint links. Intermediate ID errors can occur even with correct endpoints. The JSON reports clean recall conditional on detected endpoints, individual block scores and the end-to-end metric under **all_f1**.

Given a correct starting detection, we also ask whether the bubble is present but has remained undetected through steps 1, 2 and 3. A monotone logistic recalibration fitted on the same demos reduces pooled Brier score from .314 / .168 to .143 / .116. Demo event frequencies by horizon still do better at .134 / .067. Correcting the missed-state probabilities does not change the assignment.

### 3. Self-supervised prediction of measured complex IQ

![Global and local masked IQ error with per-movie changes relative to the background model](results/long_bridge/masked_iq.png)

On nine ULMShare movies (eight mice), fit clutter modes, depth scales, covariance and the local point response on frames 1–48. In each nonoverlapping ten-frame clip, hide frame five before any feature or site selection. Fit corrections on frames 49–68 and freeze them for frames 69–88. Score two held-out frames per acquisition, 64 tiles per frame and the inner 15 × 15 pixels of each tile. This gives 28,800 complex targets per movie. No simulated bubbles are added. Acquisition 15b has JSON key 25.

Compare the dynamic Gaussian background with complex regression on temporal residuals, a phase-equivariant neural predictor and a frozen reconstruction from the earlier residual IQ bridge trained with injections. The regression also uses moving averages and phase extrapolation along nine velocities. The neural model predicts a proper complex Gaussian by minimizing log loss. The combined regression adds the frozen bridge residual with a complex coefficient fitted solely on the early masks. These experiments test acoustic prediction separately from the ULTRA-SR bridge. The data provide no native identity labels for this test.

| Movie-mean normalized squared error ↓ | All pixels | Near paired peaks |
|---|---:|---:|
| Temporal interpolation | .09577 | .02204 |
| Dynamic background | .08025 | **.02185** |
| Frozen bridge | .08308 | .02324 |
| Neural predictor | .08048 | .02555 |
| Linear residual correction | .07812 | .02307 |
| Correction with bridge | **.07807** | .02283 |

The peak mask requires a local magnitude maximum above four within two pixels in both neighbouring frames. It is an acoustic proxy. Averaging the two acquisitions of mouse 15 first and resampling eight animals 10,000 times gives a combined-minus-background difference of −.00246 [−.00665, +.00032]. Near peaks it rises to +.00110 [+.00003, +.00223]. The incremental global effect of adding the bridge is −.000065 [−.000282, +.000145]. The evidence does not establish a benefit for bubble identities. Independent phase rotations of the visible frames raise neural NMSE to 1.376, a destructive control that also breaks tissue coherence.

### Reproduction

[Full metrics and controls](results/long_bridge/bridge_transfer.json) · [Continuous sampler](src/sbulm/entropy_bridge.py) · [Sequence model](src/sbulm/long_returns.py) · [Complex IQ prediction](src/sbulm/masked_iq.py)

Use the CPU dependencies below with FFmpeg, g++, h5py and hdf5plugin. Extract both archives from [ULTRA-SR Synthetic Data v1.0.0, Lerendegui et al., CC BY 4.0](https://doi.org/10.5281/zenodo.7271766) under ../ultra-sr. The runner reuses earlier benchmark files and caches [ULMShare, Rauby et al., CC BY 4.0](https://doi.org/10.1038/s41597-026-08523-2) via [Open-H-RF](https://huggingface.co/datasets/nvidia/Open-H-RF/tree/main/ulmshare) outside the repository. Both ULTRA-SR simulations have informed model development. Frequencies identify different movies, so differences cannot be attributed to frequency alone.

```bash
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest discover -s tests
python -m sbulm.bridge_transfer ../ultra-sr ../mouse-cache
```

## Can masked images tell us which extra detections to keep?

**Weak peaks help in one of the two ULTRA-SR simulations.** On the 2.84 MHz movie, admitting weak peaks raises four-step link F1 from 33.52% to 37.68% with the same mixture classifier and threshold. Allowing extrapolated endpoints as well lowers it to 36.94%. On the 7.24 MHz movie, masked-frame tuning suppresses every extra link. A separately tuned classifier restricted to the original detector reaches 37.40% there.

![End-to-end link F1 before and after masked-frame tuning, with extra links split by origin](results/long_bridge/masked_gap.png)

### A joint decision over detections and links

We hide the central frame of each 80 ms interval. All methods see only frames 0, 1, 3 and 4. The candidate set includes the original detector peaks, weaker maxima down to one local standard deviation, and new endpoints extrapolated from reciprocal matches between frames 1 and 3. Projection requires a displacement below four half-wavelengths and an endpoint farther than 0.8 half-wavelength from any existing peak. Each original peak keeps its 12 nearest original candidates and may reach five additional ones. An added source can reach five candidates.

A logistic model combines endpoint evidence, intermediate amplitudes, motion, origin of the proposal and local support. For each link subtract a common penalty and an additional penalty if either endpoint is new. Maximize the sum under one-to-one constraints with a private null action. Only selected endpoints survive. This infers a variable number of linked pairs per interval. It does not model the lifetime of every isolated bubble across the movie.

### Can the bridge represent distinct routes?

A small neural network predicts a categorical distribution over three continuous Gaussian bridges from endpoint displacement, intensity patches in the two visible interior frames, endpoint features and the previous force field evaluated with the centre masked. For each component it predicts three two-dimensional offsets from linear motion and a scalar diffusion scale. Sample one component for the whole trajectory. Interpolate the offsets linearly with zero endpoint offsets and add a pinned Brownian fluctuation with covariance $s_k^2(\min(t,u)-tu/4)I$. Fit by joint six-dimensional negative log likelihood on development tracks. The one-component control uses the same inputs and hidden width. Each classifier uses intensities averaged over route means and a dispersion feature. The learned mixture defines a conditional generative bridge without a claim of global entropy optimality.

![Coverage of predicted midpoint disks and joint three-frame negative log likelihood](results/long_bridge/mixture_gap.png)

Position diagnostics condition on correct original endpoint pairs inside the neighbour graph with three labelled interior positions (3,780 and 19,115 pairs). Scores use half-wavelength units. Among pairs with a second true bubble within one half-wavelength at the hidden frame (106 and 1,798 cases), midpoint RMSE is 307 / 89 µm for linear interpolation, 293 / 83 µm for one Gaussian and 284 / 83 µm for the mixture. Proximity does not establish an identity crossing.

**Uncertainty.** For each disk centred on the predicted mean, integrate the mixture using the noncentral chi-square CDF. Nominal 90% disks cover only 62.1 / 62.3% for the learned mixture. A diagnostic 50:50 mixture with the earlier Brownian reference gives 81.4 / 86.3%. Joint path log loss falls from 19.54 / 11.84 to 4.10 / 4.36 nats. Blending the single Gaussian with Brownian motion gives 4.72 / 4.23. This fallback was examined after observing overconfidence and is excluded from the tracking scores. A projected density valley separates two components on 64.9 / 1.6% of conditional pairs. Separated modes alone do not validate posterior probabilities.

### Calibration by predicting the missing frame

Use only the 20-frame development demos for supervised fitting, subsampling by two. In each challenge movie take 24 consecutive intervals for unlabelled calibration, leave one as a guard, and freeze decisions for the remaining 99. No identity labels enter the target fit. Render the route means into a magnitude image with mixture weights, endpoint amplitudes and a Gaussian blur of 0.85 half-wavelength. Fit an intercept, a temporal interpolation coefficient and a nonnegative rendering coefficient. Select link penalties by four-fold blocked validation of mean squared error on the standardized hidden frame sampled every other pixel, excluding adjacent intervals. This calibrates a decision rule. It does not calibrate posterior coverage directly.

| Model or ablation | 2.84 MHz F1 | 7.24 MHz F1 |
|---|---:|---:|
| Fixed, original peaks | 33.32% | 37.11% |
| Fixed, expanded proposals without learned path features | 31.20% | 30.79% |
| Fixed, three-component bridge | 31.48% | 30.69% |
| Initial masked grid, three components | 36.17% | 36.16% |
| Wider grid, original peaks | 33.87% | **37.40%** |
| Wider grid, one component | 37.61% | 36.10% |
| Wider grid, three components | 36.94% | 36.16% |
| Same mixture score and penalties, original peaks only | 33.52% | 36.16% |
| Same mixture score and penalties, weak peaks allowed | **37.68%** | 36.16% |

The initial offsets span −2 to +2 in unit steps with extra penalties 0, 2, 5 or 12. Masked MSE changes from .3673 to .3629 and .7889 to .7815 relative to the fixed mixture. The first movie selected a boundary. We then extended offsets to −4 through +3 for all controls. The mixture selects (−4, 2) and (0, 12), again reaching boundaries. Panel C counts correct links among all added links under this expanded rule. The wider search and ablations are exploratory. These two movies have informed previous model choices.

**Scoring.** Match emitted endpoints to reference locations one-to-one within half a wavelength. Count every predicted link and every reference identity shared by both endpoints, including detector misses (13,903 / 49,328 reference links). This differs from earlier matched-peak metrics and from official challenge scoring. Repeating the exclusive assignment after enabling weak peaks alone adds 4.15 F1 points [3.40, 4.96] at 2.84 MHz. Adding extrapolation costs 0.74 points [0.52, 0.98]. Intervals use 5,000 paired resamples of 11 blocks of nine intervals. They describe within-movie variation. The videos contain simulated magnitudes with independent reference tracks. No complex IQ or experimental identity labels are available in this test.

[Interval counts, calibration and controls](results/long_bridge/masked_gap.json) · [Proposal generation](src/sbulm/joint_gap.py) · [Path distribution](src/sbulm/mixture_gap.py) · [Masked validation](src/sbulm/masked_gap.py)

Extract both archives from [ULTRA-SR Synthetic Data v1.0.0, Lerendegui et al., CC BY 4.0](https://doi.org/10.5281/zenodo.7271766) under ../ultra-sr. Use FFmpeg and the CPU setup below. The runner reuses detector and force coefficients in continuous_bridge.json and fits the remaining models from scratch.

```bash
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest discover -s tests
python -m sbulm.masked_gap ../ultra-sr
```

## Does a continuous bridge improve identity recovery?

**Guidance improves intermediate positions on nine ULMShare backgrounds. Identity recovery remains close to the five-path baseline.** In two independently labelled ULTRA-SR simulations, the gain depends on which detections are scored.

![Position error, change in identity recovery and false links by ULMShare movie](results/long_bridge/continuous_bridge.png)

### A conditional Schrödinger bridge for each possible return

Keep the previous eight-source assignment model, measured backgrounds and injected identities. For a proposed link of duration $T$ from $a$ to $b$, prescribe endpoint distributions with means $a,b$ and covariance $s^2 I$ ($s=0.15$ pixel). Use Brownian motion starting at the first marginal with diffusion standard deviation $\sigma=0.48$ pixel per square root frame. Tilt this reference by a factor proportional to $\exp(\sum_{0<h<T} f_h(Y)^\top X_h)$. The forces depend on observations and the proposed pair. They are fixed before sampling.

Minimizing path relative entropy under these two marginals preserves the tilted conditional path law given exact endpoints. Write $G(t,h)=\min(t,h)-th/T$. Gaussian tilting shifts the interpolated mean by $\sigma^2\sum_h G(t,h)f_h(Y)$ and leaves pinned covariance $\sigma^2 G$ per coordinate. Integrating the tilt contributes only separate endpoint terms and a constant to the log kernel. For fixed cross covariance a Gaussian maximizes entropy. The optimal isotropic cross covariance $cI$ solves $c/(s^4-c^2)=1/(T\sigma^2)$. The code adds the covariance of the random interpolant to the pinned covariance. It supports fresh draws at arbitrary times.

A ridge regression on 1,024 scenes from mouse 10 learns the force from differences across the straight line at offsets of 0.5 and 1.25 pixels. Inputs include magnitude and signed, anchor-referenced components of centered IQ and the residual after background and bright-return estimation. The frozen neural heads integrate edge evidence using 16 antithetic draws. A subset recursion enforces exclusive assignments. The continuous law is conditional on each return. Global association is still discrete and its edge scores use numerical integration. No global multi-particle Schrödinger optimum is assumed. Censored proposals follow velocity plus diffusion.

**A and B.** Use 256 paired scenes per movie. Given correct endpoint pairs, intermediate position RMSE falls from 0.6655 to 0.6541 pixel. Fitting guidance on centered features alone gives 0.6632, magnitudes alone 0.6596 and residual features alone 0.6542. The nominal 90% disks cover 92.0%. At a retrospectively matched 10% false-link rate among nonreturns, recovery among returns is 14.34% with the previous five paths, 14.13% with the continuous Brownian control and 13.96% with guidance. Mean Brier scores are 0.78527, 0.78465 and 0.78495. Treating the two acquisitions of mouse 15 as one animal, the guided minus five-path recovery difference is −0.53 percentage points (exploratory 95% interval −1.03 to +0.02, 10,000 animal resamples). The JSON also reports 64-draw checks on 19 and 20. These animals have been explored in earlier experiments.

**C.** Fit background parameters on frames 1–48. Adapt a link penalty using 256 scenes on frames 49–72, then evaluate on 256 new scenes on frames 73–96 with separate phase donors. Fit the penalty by bringing the fraction of model nonreturn mass assigned a link as close as possible to 10%. No target labels enter this step. Compare with a fixed penalty of 0.31 from labelled mouse 11 and the same unlabelled criterion pooled across other animals.

| Decision rule | False links | Mean absolute deviation from 10% | Correct returns |
|---|---:|---:|---:|
| Fixed | 7.57% | 2.55 pp | 11.63% |
| Other mice | 10.04% | 1.73 pp | 13.93% |
| Current movie | 9.97% | 1.24 pp | 13.96% |

The adaptive rates range from 6.74% to 11.85%. This targets model risk and gives no per-movie guarantee. Most of the recovery gain over the fixed rule is also available with a pooled threshold.

### Native ULTRA-SR videos with independent simulation tracks

![Conditional localization error, association F1 and end-to-end F1 for both ULTRA-SR movies](results/long_bridge/ultra_bridge.png)

The released videos provide grayscale magnitude. Refit the gradient force, detector, edge classifiers and penalties on the two 20-frame development clips, subsampled by two to match the challenge timing. Use the same Gaussian bridge in half-wavelength units. This tests the magnitude formulation. Complex IQ transfer remains open.

Each 500-frame simulation contributes 124 intervals of four steps (80 ms), sharing endpoints. No injections or synthetic deletions are added. For each peak consider the 12 nearest final detections. Integrate standardized intermediate intensity under each Gaussian marginal by convolution. Score distance, endpoint amplitudes and intermediate mean and minimum with logistic regression and solve an exclusive assignment with a private stop. The Brownian control also uses intermediate intensity. Each control has its own demo fit. The no-shift control retains the guided classifier and penalty.

**A.** Supply correctly matched detected endpoints only for the localization diagnostic. Guidance lowers RMSE from 251.2 to 227.9 µm and from 177.9 to 166.8 µm at 2.84 and 7.24 MHz. A cyclic 37-frame offset removes the gain. Nominal 90% coverage reaches only 81.7% and 75.0%.

**B and C.** Freeze associations before matching peaks to the supplied trajectories. Panel B scores links between true-positive peaks, with 4,744 and 37,316 eligible pairs. At 7.24 MHz, guided F1 gains 3.43 points over Brownian (95% interval 3.06 to 3.80). Panel C counts every predicted link and every reference pair present at both endpoints. The gain shrinks to 0.024 points (−0.25 to +0.30). At 2.84 MHz both intervals include zero. These exploratory intervals use 5,000 paired resamples of 31 blocks of four intervals within each movie. They do not measure variability across acquisitions. These are gap-specific metrics outside the official challenge ranking.

**Unlabelled transfer stress test.** The magnitude classifier has no calibrated nonreturn posterior. Separately tune a fixed penalty for end-to-end F1 on development videos. Estimate a change in candidate match prevalence by fitting a mixture of development score histograms to the first 24 unlabelled challenge intervals. Shift log odds, skip one interval, then score the last 99. Guided F1 falls from 31.72% to 22.75% and from 35.40% to 29.10%. This correction rejects too many true links. Keep the fixed rule as the default on these videos.

[Metrics, coefficients, uncertainty intervals and controls](results/long_bridge/continuous_bridge.json) · [Continuous paths and threshold fit](src/sbulm/continuous_bridge.py) · [ULTRA-SR evaluation](src/sbulm/ultra_bridge.py)

Use the CPU setup below with FFmpeg, g++, h5py and hdf5plugin. Extract test_data.zip and challenge_data.zip from [ULTRA-SR Synthetic Data v1.0.0, Lerendegui et al., CC BY 4.0](https://doi.org/10.5281/zenodo.7271766) into ../ultra-sr. The runner reuses the frozen weights and caches [ULMShare, Rauby et al., CC BY 4.0](https://doi.org/10.1038/s41597-026-08523-2) via [Open-H-RF](https://huggingface.co/datasets/nvidia/Open-H-RF/tree/main/ulmshare).

```bash
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest discover -s tests
python -m sbulm.continuous_bridge ../mouse-cache ../ultra-sr
```

## What can residual IQ tell us about identity?

**A bridge conditioned on residual IQ reduces association Brier score on nine of nine ULMShare movies.** Among returning sources, mean correct recovery increases from 12.06% to 14.34% at a retrospectively matched 10% false-link rate. The identities are simulated. We also withhold native IQ frames in a separate test.

![Model-based swap error and paired changes in association Brier and returned identities](results/long_bridge/residual_bridge.png)

**A. Ambiguity with known paths.** Consider two known paths diverging laterally from a common point over six frames, with all other contributions known. Either ordering of the two unit phase marks is equally likely. Use the previous complex Gaussian gain dynamics, scaling the first transition by anchor memory. Both orders have covariance $V=C+A K A^*$ after integrating the background and gains. Here $A$ renders the two paths, $K$ is the conditional gain covariance and $C$ is the background covariance. For conditional mean difference $u$, the optimal decision projects onto $V^{-1}u$. With proper complex noise the real projection has half the complex variance. Thus

$$
P_{\rm error}=\Phi\left(-\sqrt{u^*V^{-1}u/2}\right).
$$

Equal marks, coincident paths or zero memory give chance performance. Average over 256 relative phases and nuisance levels estimated from measured clips. At full initial memory, model error is 32.8% at two pixels and 20.9% at eight pixels. These numbers describe a binary experiment with known geometry. They cannot bound every tracking task.

**B and C. Eight-source tracking.** Bars show 95% intervals from 2,000 paired scene resamples per movie. Shading identifies two new mice, 19 and 20. Movies 15a and 15b are two acquisitions of mouse 15. We use 256 scenes per movie, with simulated sources, supplied anchors and candidate lists on measured backgrounds. Brier differences favor the joint bridge on each movie. Four of nine recovery intervals exclude zero. Giving each of the eight mice equal weight, resampling animals 10,000 times yields an exploratory gain of 2.35 percentage points [1.55, 3.31]. Prior experiments informed design on the first seven movies.

### A conditional distribution over complete assignments

We first integrate the dynamic background and independent circular complex gains of variance 25 at the bright events. For observed field $Y$, candidate responses $D$ and background precision $P$, the residual score is

$$
P\left[Y-D(D^* P D+I/25)^{-1} D^*P Y\right].
$$

We correlate this with the point response and normalize by the square root of the pre-elimination response information. A shared network reads centered IQ, anchor history, local scores and the residual along five possible paths per edge (one straight, four antithetic Brownian paths). It scores path nodes and predicts complex weak gains. Summing over nodes gives edge weights. Exact subset recursion normalizes the resulting law over exclusive covers. Draw a cover and then a node per active source. A frozen conditional duration law handles delayed exits. This is a finite path approximation. The bridge retains the existing prior on local trajectories and uses no test identities as inputs.

The reconstruction adds the fitted bright field to the posterior mean of the weak responses, summed coherently. The loss combines 0.4 times per-source cover log loss, marginal Brier, 0.6 times conditional identity log loss on links averaged over all sources, and 1.5 times per-scene normalized complex reconstruction error. The reconstruction gradient passes through the exact assignment marginals. We use 3,072 mouse-10 injections for training and 256 mouse-11 scenes for epoch selection and operating thresholds. Each movie supplies an unlabeled 48-frame prefix for covariance and PSF adaptation. Test injections use the next 48 frames.

### Which part improves tracking?

![Controlled ablations, calibration and held-out native IQ prediction](results/long_bridge/residual_controls.png)

| Model | Brier ↓ | Decision ECE ↓ | Recovery at 10% ↑ | Injected field NMSE ↓ |
|---|---:|---:|---:|---:|
| Earlier centered bridge | .8063 | .0413 | 12.06% | — |
| New network without residual input | .8064 | .0283 | 10.68% | .2011 |
| Reconstruction loss alone | .8420 | .0283 | 10.99% | .1776 |
| Residual bridge, detached decoder | .7831 | .0266 | 14.41% | .2021 |
| Residual bridge, joint training | .7853 | .0323 | 14.34% | .1790 |

The table averages nine movie scores at seed 9331. ECE compares confidence and correctness of the exclusive decisions in ten equal-count bins, including private outcomes. Detached training stops reconstruction gradients at the shared representation and path weights. Across seeds 9331–9333, the joint model consistently improves reconstruction relative to detached training. Their Brier ranking changes with seed. Residual features are the clearest source of the association gain.

**Threshold transfer.** At the matched rate, the two new mice average 12.67% recovery for the centered baseline and 14.86% for joint training. With penalties frozen on mouse 11, all nine movies average 12.25% versus 12.81% recovery at 10.24% versus 8.10% false links among nonreturning sources. The paired animal interval for the fixed-threshold recovery difference includes zero. Matched rates use test labels solely for evaluation.

**Measured IQ without injections.** Hide frame five of ten before selecting proxy peaks. Fill that input with adjacent-frame interpolation, estimate the bubble component and predict the missing background from the observed residuals. Score the central 15 by 15 pixels of 256 clips per movie. The bridge beats interpolation on all nine movies. The background alone has lower error on eight. These data cannot establish native identity recovery.

[Code and sampler](src/sbulm/residual_bridge.py) · [Metrics and uncertainty](results/long_bridge/residual_bridge.json) · [Fitted weights](results/long_bridge/residual_weights.json) · [Tests](tests/test_residual_bridge.py)

Use the CPU dependencies below with g++, h5py and hdf5plugin. The experiment reads public byte ranges for the first 96 frames of [ULMShare](https://doi.org/10.1038/s41597-026-08523-2) (Rauby et al., CC BY 4.0) via [Open-H-RF](https://huggingface.co/datasets/nvidia/Open-H-RF/tree/main/ulmshare), caches beamformed IQ outside the repository and reruns the ablations. The JSON identifier 25 denotes the second acquisition of mouse 15.

```bash
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m sbulm.residual_bridge ../mouse-cache
python -m unittest discover -s tests
```

## Can we separate moving bubbles from a changing background?

**A dynamic background reduces reconstruction error for injected microbubbles on all seven ULMShare movies. Correctly identifying a returning bubble remains harder.** At 10% false links, the joint model recovers more returns than geometry alone and fewer than the earlier centered bridge on every movie.

### Predicting measured IQ without injections

![Native IQ prediction with three models and the incremental error from allowing a bubble component](results/long_bridge/joint_native.png)

We hide frame five of ten before choosing any peaks. The optional model reduces normalized squared error by 3.4–20.9% relative to linear interpolation. The background alone beats interpolation on all seven movies, too. The optional component helps slightly on mice 13 and 16, with both paired intervals crossing zero. **There is no clear incremental gain from explicit bubbles on native IQ.** The background covariance can absorb naturally occurring bubble echoes.

| Mouse | Interpolation | Background only | Optional bubbles | Reduction vs interpolation |
|---|---:|---:|---:|---:|
| 13 | .221130 | .190513 | .190275 | 14.0% |
| 14 | .310510 | .267099 | .268037 | 13.7% |
| 15a | .001083 | .001027 | .001047 | 3.4% |
| 15b | .002405 | .002082 | .002153 | 10.5% |
| 16 | .407332 | .325697 | .323949 | 20.5% |
| 17 | .036762 | .028695 | .029094 | 20.9% |
| 18 | .109592 | .093441 | .096491 | 12.0% |

The shaded area marks three new animals. We use acquisition 1 throughout except 15b, the second acquisition of mouse 15. Panel B divides the paired error difference (optional minus background) by the observed interpolation error. Negative favors optional bubbles. The 95% intervals use 2,000 paired resamples of 64 spatial tiles, keeping four clips together. The optional model beats interpolation with intervals excluding zero in six movies (exception 15a). These are within-movie estimates, with no correction for multiple comparisons.

### How the joint model works

At each spatial Fourier frequency we add the coherent sum of moving point responses to a proper complex Gaussian background. We estimate a ten-frame covariance from overlapping windows on the first 48 frames of each movie. We shrink it 5% toward a temporally white spectrum and add a 0.1 noise floor. Two random complex coefficients add a constant level and a linear trend with relative variance 0.04 on normalized time from −1 to 1. We estimate their common scale from the observed outer three pixels of each tile relative to prefix power. The nearest power of two, minus one and clipped below at zero, defines the excess variance multiplier. These are fixed engineering choices.

We integrate the background and Gaussian bubble gains analytically for each sampled trajectory configuration. The estimated bubble image is the weighted mean of the coherent fields. To fill the missing frame, we condition the background on the residual after subtracting predicted bubble contributions from the five later frames. The four earlier frames supply background context and phase marks. Finally we add back the predicted bubble field at the hidden time. Estimating the background directly from the mixture would count part of the bubble signal twice.

On native IQ we use 512 draws, eight proxy peaks on each side and zero initial velocity. The optional model averages the forced eight-source model and background alone using an estimated likelihood ratio with equal prior odds. Peak locations and nuisance scale come from visible data. This weight is a diagnostic and has no validated interpretation as a probability of physical presence. Native identities are unknown.

### Separating a known signal and linking returns

![Reconstruction error for all injected frames and weak echoes, followed by identity recovery at a matched false-link rate](results/long_bridge/joint_separation.png)

For each movie we inject eight sources in 256 scenes using frames 49–96. Replaying the same random draws with zero point response recovers the background for scoring only. The analysis uses the central 15 by 15 pixels. A and B show squared error divided by injected energy on a log scale. Bars use 2,000 paired scene resamples. B isolates the first frame, before any bright return, using all six frames for inference. This is smoothing on observed data. The native test above withholds the target.

| Mouse | All frames, static → dynamic | Weak first frame, static → dynamic | Recovery, geometry / joint / centered |
|---|---:|---:|---:|
| 13 | .256 → .220 | .574 → .484 | 5.0 / 5.9 / 11.4% |
| 14 | .187 → .156 | .470 → .430 | 4.6 / 7.8 / 12.5% |
| 15a | 1.142 → .224 | 2.798 → .628 | 5.4 / 7.2 / 9.1% |
| 15b | .366 → .178 | 1.008 → .532 | 4.1 / 8.3 / 12.1% |
| 16 | .195 → .166 | .587 → .494 | 4.5 / 5.5 / 12.3% |
| 17 | .148 → .134 | .439 → .391 | 4.8 / 9.3 / 12.8% |
| 18 | .166 → .134 | .589 → .483 | 5.3 / 5.6 / 12.9% |

The static ablation removes an unknown constant with temporally white residuals. Both runs share proposals, innovations, point response and gain dynamics. Dynamic modeling lowers weak-frame error by 8.6–77.5%. The largest effect comes from mouse 15. Association requires additional information even when the summed complex field is accurate.

**Sampling and calibration.** The target uses the geometry prior with exclusive returns and a truncated geometric exit duration. Of 1,024 draws, half come from this prior and half from the local network guided by partial centering. Multiply the field likelihood by the prior divided by the mixture proposal, using exact assignment partitions. Median ESS ranges from 20 to 75, so residual sampling error matters. The hybrid mixes the resulting marginals with the local network using the previous frozen ESS gate. Its Brier score is worse than the centered bridge on six movies. All seven paired intervals for hybrid minus centered recovery include zero. The 10% false-link operating point among nonreturning sources is interpolated retrospectively. The recovery denominator is the number of returning sources. Anchors and candidate lists are supplied.

[Python experiment](src/sbulm/joint_background.py) · [Complex field decoder](src/sbulm/joint_background.cpp) · [Results and paired intervals](results/long_bridge/joint_background.json) · [Tests](tests/test_joint_background.py)

Use [ULMShare](https://doi.org/10.1038/s41597-026-08523-2) (Rauby et al., CC BY 4.0) via [Open-H-RF](https://huggingface.co/datasets/nvidia/Open-H-RF/tree/main/ulmshare). Follow the CPU setup below with g++, h5py and hdf5plugin. The first Python command can be skipped if iq10.npy is present. The second reads the required ranges for seven movies and regenerates both plots. Mouse 10 supplies the frozen motion and coherence model. The six evaluation animals each provide their own unlabeled prefix.

```bash
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m sbulm.mouse_iq ../mouse-cache
python -m sbulm.joint_background ../mouse-cache
python -m unittest discover -s tests
```

## Does a larger effective sample size improve tracking?

**The learned sampler reduces Monte Carlo variance across three new ULMShare mice. Association accuracy does not consistently improve.** On mouse 14 the sampler raises effective sample size (ESS) by 15.5% and worsens Brier score by 0.00332 (paired 95% interval 0.00082 to 0.00583).

![ESS, association Brier relative to the original half mixture, and held-out complex frame prediction](results/long_bridge/proposal_risk.png)

### How much weight should the field receive?

Condition on observed IQ and geometry. Let $p$ denote exact local marginals, $t$ the true conditional label probabilities and $Q$ the random self-normalized field estimate. Write $d=E[Q]-p$ and $V=E\|Q-E[Q]\|^2$, averaging squared norms over sources. Choose a single weight before drawing the bank, with sampling independent of labels conditional on observations. Expanding the squared loss gives the excess Brier risk of $p+w(Q-p)$ over $p$ and its minimizer when the denominator is positive.

$$
R(w)-R(0)=w^2(\|d\|^2+V)-2w\langle t-p,d\rangle,\qquad
w_* = \mathrm{clip}_{[0,1]}\frac{\langle t-p,d\rangle}{\|d\|^2+V}.
$$

If $E[Q]=t$, the numerator reduces to the squared displacement. Model error and finite-sample bias can change its sign. For a gate computed on the same bank, condition on that bank too and use $d=Q-p$ and $V=0$. The unknown $t$ still matters. For example, sample 16 Bernoulli events at probability 0.5 with weights 3 for success and 1 for failure. With local probability 0.5, exact enumeration gives identical ESS distributions (mean 12.88) and optimal pre-draw weights 0, 0.536 and 0.894 for true probabilities 0.35, 0.65 and 0.75.

### Learning and correcting the proposal

The frozen field target is proportional to $q_0\exp(L)$, where $q_0$ is the local joint law and $L$ the existing field correction. A shared 68–32–16–1 network scores 15 options per source from IQ and geometry. Sum bounded score increments to obtain $S$. Subset recursion gives the exact partition ratio $Z=E_{q_0}\exp(S)$ under assignment exclusivity. Train $q_\theta=q_0\exp(S)/Z$ on 2,048 mouse 10 scenes using field scores without identity labels. Minimize an empirical log second moment $\log Z+\log E_{q_0}\exp(2L-S)$ up to a constant, plus 0.025 times mean squared increments. Every fifth scene selects the epoch (11 of 16).

For 1,024 field evaluations, draw 256 configurations from the original proposal and 768 from the learned one. Keep the conditional motion law fixed. Multiply the field weights by $q_0/(0.25q_0+0.75q_\theta)$, bounded by four. Self-normalization retains finite-sample bias. This compares equal draw counts. The previous ESS gate stays frozen and reads each sampler's own corrected weights.

| Acquisition 1 | Mouse 13 | Mouse 14 | Mouse 15 |
|---|---:|---:|---:|
| Local Brier | .82548 | .80003 | .91837 |
| Original proposals, 50:50 | .81422 | .78659 | .94603 |
| Original proposals, ESS gate | .80837 | .78171 | .91647 |
| Learned proposals, ESS gate | .80999 | .78502 | .91610 |
| Mean ESS, original → learned | 148 → 171 | 265 → 306 | 180 → 182 |
| Effective assignments, original → learned | 144 → 166 | 253 → 289 | 175 → 177 |
| Native IQ error, interpolation | .22113 | .31051 | .00108 |
| Native IQ error, learned proposal and field | .25208 | .31441 | .03330 |

**Injected identities.** Each test uses 256 scenes with eight supplied anchors and candidate detections on measured backgrounds. Fit clutter modes, depth scales, PSF and spectrum on frames 1–48 and use frames 49–96 for injections. Figure B compares each gated fit to the original 50:50 mixture. Intervals use 2,000 paired scene bootstraps conditional on each movie. On mouse 14 changing only the draws with original gate values worsens Brier by 0.00290. The learned proposal reduces sampling variance in independent blocks of 32, 128 and 512 draws on all three movies. Effective assignment counts use inverse Simpson concentration after summing weights over durations and motion. The unweighted distinct counts fall slightly.

**Measured IQ only.** Hide frame five of each ten-frame clip before site selection, with four clips per tile and 64 tiles per movie. Use eight proxy peaks on each side, zero initial velocities and an interpolated placeholder for local features. Exclude the hidden frame from field scoring. Average conditional complex predictions over 512 weighted draws, including a static offset estimated on the five subsequent frames. Figure C reports total squared prediction error divided by target energy on the central 15 by 15 pixels. Interpolation beats both field predictors on every movie. These measurements provide no native identity labels.

### A second acquisition tests the background correction

![Power shift after filtering, change in Brier and change in identity recovery at matched false-link rates](results/long_bridge/iq_centering.png)

The residual IQ power ratio between halves reached 363 on mouse 15. We therefore tried subtracting the observed six-frame pixel mean before local scoring, including the injected signal. The field likelihood already removes a constant. With the original proposal and gate, Brier fell from .9165 to .8319. We repeated this procedure on acquisition 2 of the same mouse (shaded, 256 new scenes, power ratio 119). Brier fell from .8996 to .8142. The centered local model alone scored .8256 and .8243 respectively.

At 10% false links among sources without returns, correct identity recovery among returning sources rose from 4.18% to 9.11% and from 4.74% to 12.07%. The paired gains were 4.93 [2.61, 6.99] and 7.33 [4.39, 9.77] percentage points. Thresholds are interpolated retrospectively within each resample. Mouse 14 lost 2.91 points. These exploratory results motivate testing a background-dependent correction on new animals. The second movie shares the same animal.

[Code](src/sbulm/proposal_risk.py) · [Numerical results, learned parameters, risk and controls](results/long_bridge/proposal_risk.json) · [Tests](tests/test_proposal_risk.py)

Use [ULMShare](https://doi.org/10.1038/s41597-026-08523-2) (Rauby et al., CC BY 4.0), via [Open-H-RF](https://huggingface.co/datasets/nvidia/Open-H-RF/tree/main/ulmshare). The script beamforms the three angles closest to normal incidence using the first 96 frames. Use the CPU dependencies including PyTorch, h5py, hdf5plugin and g++ with the previous frozen hybrid and gate JSON files. Skip the first Python command when iq10.npy is cached. The experiment fetches byte ranges for the four new movies as needed.

```bash
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m sbulm.mouse_iq ../mouse-cache
python -m sbulm.proposal_risk ../mouse-cache
python -m unittest discover -s tests
```

## When should the bridge trust the shared IQ field?

**A weight learned separately for each scene improves association Brier scores over a 50:50 mixture on both ULMShare movies.** A model using only the effective sample size (ESS) of the field weights performs almost as well as a model with 18 inputs. Neither model solves calibration on every movie.

![Learned ESS response, paired Brier differences across four injection tests and identity recovery at a common false-link rate](results/long_bridge/scene_gate.png)

A shows the one-input model. B compares the 18-input model to a fixed 50:50 mixture. Negative changes favor adaptation. Bars are 95% paired scene bootstrap intervals. C uses the fresh chronological test. Results throughout give mouse 11 / mouse 12. The two movies supply measured IQ backgrounds. Injected identities, eight known anchors and supplied detection lists limit the scope of this test.

### A single weight for an entire set of trajectories

Keep both distributions from the previous experiment fixed. Given observed data $Y$, draw a complete configuration from the recalibrated local law $q_0$ or the field-corrected law $q_1$. The latter uses 1,024 importance draws. We use

$$
q(s\mid Y,\mathcal B) = (1-w)q_0(s\mid Y) + w\widehat q_1(s\mid Y,\mathcal B),
\qquad w=\sigma(\theta^T f(Y,\mathcal B)).
$$

Here $\mathcal B$ is the random proposal bank. The same coefficient applies to every source and preserves exclusive assignments. If the sampler selects the local law, it draws an independent configuration because the gate depends on the bank. For the other branch it resamples a whole configuration with its associated motion innovations.

We optimize the source-averaged Brier score over ten labels. Write $p$ for the local marginals, $d$ for the difference between field and local marginals and $z$ for the injected one-hot labels. The loss is $C-2Bw+Aw^2$, where $A$ averages squared norms of $d$ over sources and $B$ averages inner products of $d$ with $z-p$. The best constant clips the ratio of summed $B$ to summed $A$ to the unit interval. The optimum on mouse 10 is 0.377.

We train on 2,048 new mouse-10 scenes in eight equal blocks. Four use chronological preprocessing, two use the earlier whole-movie protocol and two perturb the rendering phase gradient and the assumed noise level. Leave-one-block-out validation selects the ridge penalty for logistic weights. Blocks share donors. All standardization and fitting use mouse 10. The full model uses local ambiguity, coherence, relative power, overlap and alignment of point responses, weight concentration and disagreement between experts. The one-input control learns from the log ESS fraction, where normalized importance weights $v_k$ give $\mathrm{ESS}=1/\sum_k v_k^2$. Its field weight crosses one half at about 22 effective draws out of 1,024. This is a fitted operating scale, not a universal cutoff.

### Fresh chronological test

Each mouse supplies 512 new simulations. The first 48 frames estimate filtering, response and noise statistics. The last 48 supply backgrounds, phase snippets and the separate rendering response. Earlier experiments already used these movies. No target identities train either gate. We report the proportion of true returns recovered at two retrospective rates of linking a non-return. These operating points require labels. ECE compares selected-label confidence with correctness at the default exclusive decision in ten equal-count bins.

| Model | Brier ↓ | Correct at 10% false links ↑ | Correct at 40% ↑ | ECE ↓ |
|---|---:|---:|---:|---:|
| Recalibrated local | .8095 / .8675 | 11.3 / 7.1% | 25.9 / 18.5% | 2.26 / 8.60% |
| Full field correction | .8021 / .8713 | 13.1 / 7.8% | 28.7 / 22.2% | 5.26 / 10.37% |
| Fixed 50:50 | .7968 / .8580 | 12.4 / 7.4% | 28.0 / 20.5% | 2.47 / 8.00% |
| Constant fitted on mouse 10 | .7983 / .8582 | 12.1 / 8.0% | 26.7 / 20.0% | 2.39 / 8.16% |
| ESS only | .7890 / .8454 | 13.7 / 9.0% | 29.5 / 21.9% | 3.19 / 7.27% |
| All 18 inputs | .7889 / .8454 | 13.8 / 9.1% | 29.5 / 21.9% | 3.45 / 7.36% |

The adaptive Brier change versus 50:50 is −.0079 [−.0107, −.0053] / −.0127 [−.0159, −.0094]. Versus ESS alone it is −.00013 [−.00038, +.00012] / −.00004 [−.00026, +.00018]. Removing all bank diagnostics gives .7949 / .8575. ECE worsens on mouse 11 relative to 50:50. Brier reflects both discrimination and calibration.

### Does the coefficient match the scene?

- **Permutation control.** The mean field weight is .904 / .886. Uniformly reassigning these weights to scenes gives expected Brier .8008 / .8690. We compute this exactly from the first two moments of the weights. Even the best constant selected retrospectively with test labels gives .7964 / .8579.
- **New random draws.** For the first 192 scenes per mouse we apply the ESS weight from the first bank to an independent bank of 4,096 draws. Brier changes by −.0097 [−.0145, −.0052] / −.0156 [−.0229, −.0078] versus 50:50 on that bank. Recomputing the weight on the larger bank gives changes of −.0101 / −.0208. The gain persists when the gate and the corrected distribution use different draws. ESS reflects both sampler concentration and features of the scene. Its success alone cannot establish that the acoustic model is correct.
- **Previous tests.** On the earlier chronological split and repeat, the 18-input model lowers Brier on both movies. On the whole-movie replay the change is −.0026 [−.0057, +.0001] / −.0117 [−.0163, −.0073]. Intervals condition on the movies, donors and generated banks. We resample scenes 2,000 times for comparisons and 3,000 times for the independent-bank check. Native identities and generalization to new acquisitions remain open.

[Gate and generative sampler](src/sbulm/scene_gate.py) · [Coefficients, scores, calibration bins and intervals](results/long_bridge/scene_gate.json) · [Numerical tests](tests/test_scene_gate.py)

Use the same IQ caches, frozen hybrid coefficients, PyTorch and C++17 compiler as below. The function `sample` returns the scene weight, source marginals, exclusive options and continuous paths. Select `method="ess"` for the one-input model.

```bash
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m sbulm.scene_gate ../mouse-cache
python -m unittest discover -s tests -p test_scene_gate.py
```

## Can a local bridge use the full complex field?

**The hybrid recovers more identities on two chronological injection tests. It can also be overconfident.** A 50:50 mixture of the calibrated local distribution and the field-corrected distribution lowers the association Brier score on both mice in these tests. The improvement does not consistently transfer to the earlier benchmark. All identity labels here come from simulations superimposed on measured ULMShare IQ.

![Changes from a recalibrated local bridge in identity recovery at a common false-link rate, association Brier score and calibration error](results/long_bridge/hybrid_bridge.png)

Changes are relative to the recalibrated local model on the same scenes. Positive values favor the hybrid in A, negative values in B and C. A holds the false-link rate at 40% retrospectively. Bars in A and B give 95% paired bootstrap intervals over 2,000 resamples of scenes, conditional on the movies, donor pools and sampled banks. C measures selected-label expected calibration error (ECE) in ten equal-count bins. The known point spread function (PSF) is an oracle control.

### A distribution over exclusive assignments and continuous paths

We fit four coefficients on 384 eight-source injections on mouse 10 using the negative log probability of the entire assignment. The new logits combine geometry, the original local logit minus geometry, a return indicator and a delayed-exit indicator. A subset recursion normalizes the law over all assignments without reused detections. Given a non-return, the local phase model supplies the positive duration law conditional on delayed exit. Immediate exit is a separate option.

We draw 1,024 independent covers per scene. Each linked trajectory is a Gaussian bridge with step scale 0.48 pixels, each unlinked path follows its estimated velocity until exit or censoring. We evaluate the complex field after summing all point responses and integrating the motion-dependent complex gains as in the continuous model below. Unclaimed detections remain independent bright arrivals. For each draw $s$, let $L(s)$ denote the log likelihood relative to a scene of bright arrivals alone and $W(s)$ the number of weak source-frames. The hybrid is a conditional distribution

$$
q_1(s\mid Y)\propto q_0(s\mid Y)\exp\{\beta L(s)+\gamma W(s)\},\qquad
q_\lambda=(1-\lambda)q_0+\lambda q_1 .
$$

Here $q_0$ includes the local assignment law and continuous motion prior. Both factors see the same IQ. The tilt is a learned correction, so the product has no independent-evidence interpretation. We fit the coefficients and mixture fraction by minimizing the marginal Brier score on the same mouse-10 simulations. The fit gives $\beta=0.854$, $\gamma=0.147$ and $\lambda=1$. The positive duration term partly offsets the penalty for extra emissions. The 50:50 variant is an exploratory check prompted by transfer errors. It mixes two joint laws, preserving assignment constraints. Self-normalized importance sampling incurs finite-bank bias.

### Replay on the original backgrounds

All entries give mouse 11 / mouse 12. Each movie supplies 512 of the earlier switching scenes, with known anchor counts and candidate lists. Correct links are divided by true returns, false links by true non-returns. To compare decisions we sweep a common link penalty before exclusive assignment and interpolate at a given false-link rate. These rates require labels and do not define a deployable threshold.

| Replay | Correct at 40% false links ↑ | Brier ↓ | ECE ↓ |
|---|---:|---:|---:|
| Original local | 26.7 / 24.5% | .8040 / .8227 | 1.03 / 4.01% |
| Recalibrated local | 27.0 / 24.4% | .8032 / .8179 | 1.52 / 2.75% |
| Direct likelihood multiplication | 27.0 / 24.4% | .8201 / .8754 | 9.33 / 15.06% |
| Hybrid with fixed mouse-10 parameters | 27.8 / 24.6% | .8070 / .8634 | 5.04 / 11.89% |
| Hybrid with exact injection PSF | 30.6 / 28.8% | .7957 / .8388 | 5.20 / 10.22% |
| Half mixture with fixed parameters | 27.8 / 25.6% | .7957 / .8209 | 2.27 / 5.39% |

The known PSF improves recovery relative to the recalibrated local law by 3.6 [2.0, 5.2] / 4.4 [2.9, 6.1] points. It still leaves substantial calibration error. With fixed parameters the median effective sample size is 169 / 85 out of 1,024. The tenth percentile on mouse 12 is only 9.

### Adaptation without target identity labels

Each movie supplies a calibration prefix of 48 frames. We fit the spatial clutter projection, depth normalization, median normalized response of tracked peaks and spatial noise spectrum on this prefix. We freeze the projection and normalization for the final 48 frames. Separately, we estimate a response for rendering and collect phase snippets from those final frames. Only the simulator uses these held-out templates and snippets. We inject 512 fresh scenes per movie. The inferred response moves closer to the rendering PSF on mouse 11 and farther away on mouse 12. On mouse 12 adapting the spectrum alone reduces Brier from .8898 to .8571, nearly matching joint adaptation. The preprocessing, donors and events differ from the replay. Only within-protocol comparisons isolate changes to inference.

| Chronological test | Correct at 40% false links ↑ | Brier ↓ | ECE ↓ |
|---|---:|---:|---:|
| Recalibrated local | 25.4 / 19.2% | .8206 / .8622 | 2.30 / 7.24% |
| Fixed hybrid | 28.4 / 22.8% | .8138 / .8898 | 5.18 / 13.74% |
| Adapted, separate source likelihoods | 27.8 / 21.9% | .8101 / .8553 | 4.51 / 7.81% |
| Adapted, shared field | 29.1 / 23.3% | .8032 / .8570 | 4.77 / 8.90% |
| Adapted, half mixture | 29.0 / 22.0% | .8040 / .8512 | 2.26 / 6.95% |

The shared field gains 3.7 [2.0, 5.4] / 4.2 [2.7, 5.6] points over the recalibrated local model. The isolated control adds single-source log likelihood ratios against the same bright background and has its own mouse-10 fit. With the shared field, median effective sample size rises to 205 / 340 after adaptation.

### Repeat with fresh injections and proposal draws

We keep the same movies and parameters, vary the simulation and sampling seeds, and add a stricter 10% false-link comparison. The isolated control now uses exactly the shared model's coefficients.

| Repeat, 512 scenes per movie | Correct at 10% false links ↑ | Correct at 40% ↑ | Brier ↓ |
|---|---:|---:|---:|
| Recalibrated local | 10.9 / 6.4% | 26.1 / 17.6% | .8123 / .8658 |
| Separate sources, same coefficients | 13.2 / 8.5% | 28.4 / 20.4% | .8218 / .8877 |
| Shared field | 14.8 / 8.9% | 31.3 / 20.4% | .7918 / .8717 |
| Half mixture | 13.3 / 7.9% | 30.3 / 19.5% | .7933 / .8570 |

At 10% false links the shared model gains 3.9 [1.4, 5.7] / 2.5 [0.7, 4.2] points over recalibrated local inference. Its advantage over the isolated control remains uncertain at this rate. The half mixture lowers Brier by .0191 [.0157, .0223] / .0088 [.0046, .0125] relative to local inference. ECE changes from 2.84 / 8.44% to 1.91 / 8.51%. Two movies and reused donors limit generalization. Native bubble identities remain unvalidated.

[Conditional sampler and experiments](src/sbulm/hybrid_bridge.py) · [Likelihood kernel](src/sbulm/hybrid_bridge.cpp) · [Fitted parameters, ablations, paired intervals and calibration bins](results/long_bridge/hybrid_bridge.json) · [Tests](tests/test_hybrid_bridge.py)

Use the three IQ caches described below, PyTorch, g++ and the existing local weights. The function `sample` returns the eight exclusive options, continuous paths and effective sample size for each scene.

```bash
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m sbulm.hybrid_bridge ../mouse-cache
python -m unittest discover -s tests -p test_hybrid_bridge.py
```

## What limits the eight-source continuous bridge?

**The previous local model recovers more identities at the same false-link rate.** Longer chains close part of the gap. A model of local energy accounts for most of the gain from conditioning the background. The learned proposals increase acceptance, with a small and uncertain reduction in marginal error at matched runtime.

![Eight-source identity recovery at a common false-link rate, association Brier scores under four background models and changes in total variation at matched time](results/long_bridge/moving_bridge.png)

A and B use distinct background protocols and the same first 128 simulated events per mouse. C uses 48 events per mouse. A uses the first protocol and reports a retrospective operating point. B and C favor lower values. C shows paired 95% scene bootstrap intervals. These quantify finite-scene variation conditional on the two movies, reference runs and measured times.

### 1. Continuous motion, uncertain return and exit

We replay the 512 switching scenes per mouse from the earlier eight-source benchmark. For each of eight known anchors there are eight possible timestamped detections and seven private options. A detection can be used once. A link spans one to five missed frames, with a bright return in frames 2–6. Unlinked sources can exit immediately, contribute weakly until exit, or remain through frame six. An unused event is a new arrival. The window ends for a linked source at its first return. Repeated gaps along one long track and unknown initial counts remain open.

Each source has six two-dimensional standard Gaussian increments, including auxiliary increments after exit. A linked path subtracts its linear endpoint error to hit the selected detection. An unlinked path follows its initial velocity with diffusion. We use a step scale of 0.48 pixels. A motion-dependent complex autoregression attenuates coherence using anchor history and a fitted persistence factor. The model sums the complex point responses, removes a static level per spatial frequency and integrates all gains jointly. A draw from the conditional gain distribution accompanies the final state. The sampler uses one-row moves, label swaps and Gaussian path moves with probabilities 0.6, 0.2 and 0.2. Each sweep visits all sources in random order.

The inference parameters come from mouse 10. ULMShare mice 11 and 12 provide measured backgrounds, phase snippets and point responses for the injections. These are **simulated identities**. The first protocol retains the earlier whole-movie preprocessing for comparability. Entries are mouse 11 / mouse 12. The exclusive decision maximizes the expected number of correct source labels. Brier scores sum over eight destinations plus delayed and immediate non-return.

| 512 scenes per movie | Correct among returns ↑ | Linked among non-returns ↓ | Brier ↓ |
|---|---:|---:|---:|
| Previous local latent bridge | 32.5 / 29.6% | 59.1 / 62.8% | .804 / .823 |
| Continuous, two chains of 32 warmup + 96 retained | 17.9 / 19.5% | 39.2 / 40.9% | .856 / .872 |
| Alternative selected by Brier on 96 mouse-10 scenes, no static level | 20.7 / 18.5% | 40.1 / 44.5% | .859 / .931 |

**Does a more conservative decision explain this gap?** On the first 128 scenes per mouse, we subtract a common penalty from the expected utility of each link before exclusive assignment and interpolate the resulting curves at 40% false links. This uses test labels for a descriptive comparison only. Local, short and long chains recover 25.3 / 25.6%, 19.5 / 19.8% and 21.4 / 22.7% of returns, respectively. Long chains use 192 warmup + 960 retained sweeps each. Mean between-chain total variation (TV) on the 15 options falls from .318 / .350 to .110 / .132. Longer sampling still leaves appreciable disagreement.

### 2. Can local motion predict the residual IQ?

Fit spatial clutter modes, normalization and covariance on frames 1–48 of each movie. For each 25 × 25 tile use the previous six frames to predict the covariance of the following six. The predictors are log power and the means and RMS values of two apparent displacement components from regularized Lucas–Kanade fits to log envelopes. The model averages training lag products using a Gaussian kernel with bandwidth set by the 32nd neighbor among 448 transitions. The resulting Toeplitz covariance is mixed equally with the pooled estimate. A negative control permutes motion across test prefixes offline while retaining energy. All fits allow an unknown static level.

| Background | Native missing-frame NMSE ↓ | Native next-frame NMSE ↓ | Injected association Brier ↓ |
|---|---:|---:|---:|
| Pooled covariance | .166649 / .020311 | .179689 / .030788 | .907 / .998 |
| Energy | .169140 / .020533 | .181789 / .032040 | .887 / .908 |
| Energy and motion | .166661 / .020242 | .178842 / .032337 | .887 / .908 |
| Shuffled motion | .166677 / .020217 | .178856 / .032339 | .890 / .913 |

The first two columns use 512 native clips per mouse from frames 49–96. We predict frame three from the other five or frame six from the preceding five. Adjacent clips and tiles may be dependent. The final column adds synthetic events to 128 distinct target clips with untouched prefixes and uses two chains of 24 + 72 sweeps. The Brier change from adding motion to energy is +.0009 [−.0130, .0153] / +.0002 [−.0172, .0166] in 2,000 paired scene bootstrap draws. The permutation control gives little evidence of a specific contribution from apparent motion. The measured residuals have no separate tissue and bubble labels.

### 3. Learned proposals with Metropolis correction

We return to the first likelihood to isolate the sampler. A shared MLP learns label logits and conditional innovation shifts from 1,024 mouse-10 simulations with 48 + 192 teacher sweeps. Inputs include geometry, anchor reliability, matched complex IQ and spatial differences sampled along straight candidate paths. The loss combines cross entropy with a squared error on innovations, weighted by empirical option probabilities. Availability is approximated during training. At inference each row samples from the exact free set. The reverse-to-forward probability ratio uses the old and new logits because the other rows stay fixed.

For a proposed label, write the physical innovations as $e=u+m$ with learned shift $m$. Gaussian updates preserve the reference law of $u$. The target log density relative to this reference includes $-m^T u-\|m\|^2/2$ for every row, including after a swap. This corrects the proposal under the assumed model. A dense independent calculation checks the likelihood, posterior gain means and change of measure.

We compare 32, 64 and 128 sweeps with 25% warmup and three paired seeds on 48 scenes per mouse. Time includes features, network evaluation and sampling, excluding common field preparation and training. We interpolate mean TV at the largest median 64-sweep time across methods (4.85 / 5.33 ms per scene on this CPU). The reference averages two separate 192 + 960 chains with mutual TV .109 / .121. It is an approximation.

| Proposal | Row acceptance at 64 sweeps ↑ | TV at matched time ↓ |
|---|---:|---:|
| Spatial prior | 67.6 / 64.1% | .317 / .345 |
| Learned labels only | 73.6 / 70.3% | .312 / .334 |
| Learned labels and shifts | 74.1 / 70.4% | .310 / .337 |

The joint change in TV is −.0069 [−.0144, +.0002] / −.0077 [−.0173, +.0008] over 4,000 paired scene bootstrap draws. Neither interval excludes zero. Higher acceptance alone is insufficient to establish a speedup.

[Experiment](src/sbulm/moving_bridge.py) · [C++ sampler](src/sbulm/moving_bridge.cpp) · [Scores, operating curves, weights and timings](results/long_bridge/moving_bridge.json) · [Numerical checks](tests/test_moving_bridge.py)

Use the three IQ caches described below, the existing latent bridge weights, PyTorch and a C++17 compiler (g++). Timings vary with hardware and load.

```bash
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m sbulm.moving_bridge ../mouse-cache
python -m unittest discover -s tests -p test_moving_bridge.py
```

## Does better IQ prediction improve tracking?

**Estimating a local background level helped predict missing IQ. The extra temporal covariance did not improve association probabilities in a controlled two-source pilot.** The field prediction test uses measured data throughout. The association test uses simulated trajectories with measured backgrounds and gain traces.

![Native frame prediction, prediction of complex gains at moving peaks and assignment Brier scores for two injected tracks](results/long_bridge/temporal_field.png)

A compares missing frames with linear interpolation and the next frame with persistence. B uses the observed displacement. C uses the longer runs of the bridge sampler. The dashed line marks equal assignment probabilities.

### A chronological test on ULMShare

Fit three spatial clutter modes, a depth normalization and a background covariance on the first 48 frames of each movie. Apply the fixed spatial projection to individual frames of the second half. Each of the 64 non-overlapping 25 × 25 tiles yields eight disjoint six-frame clips, for 512 clips per mouse. No peak selection enters this test. Tiles and adjacent clips can be dependent. The target is residual complex IQ after filtering, which can still contain bubbles.

We estimate a six-by-six complex temporal covariance for each spatial Fourier frequency. Biased lag products give a positive semidefinite Toeplitz estimate, regularized by .01 on the diagonal. Within each clip we allow a separate unknown constant complex level per frequency. Given observed covariance $K$ and cross-covariance row $c$ with the missing frame, the prediction weights are

$$
w=cK^{-1}+(1-cK^{-1}\mathbf{1})\frac{\mathbf{1}^* K^{-1}}{\mathbf{1}^* K^{-1}\mathbf{1}}.
$$

They sum to one. This restriction was introduced after seeing poor transfer of a zero-mean model. The two test movies have also appeared in earlier analyses. This is exploratory validation.

| Normalized squared error, mouse 11 / mouse 12 ↓ | Missing frame 3 | Missing frames 3 and 4 | Predict frame 6 |
|---|---:|---:|---:|
| Linear interpolation or last value | .1940 / .0220 | .2022 / .0418 | .2392 / .0322 |
| Mean of available frames | .1716 / .0340 | .1771 / .0405 | .1993 / .0911 |
| Covariance, zero mean | .2384 / .0447 | .2648 / .0447 | .5421 / .3253 |
| Common temporal kernel and unknown level | .1677 / .0213 | .1750 / .0395 | .1847 / .0348 |
| Frequency-specific covariance and unknown level | .1666 / .0203 | .1741 / .0391 | .1797 / .0308 |

Errors sum over pixels and clips before division by total target energy. On the single-frame test the last model improved over interpolation in 62 / 51 of 64 tiles. The reduction in total error was 14.1 / 7.8% relative to interpolation and 2.9 / 40.2% relative to averaging. Without acquisition-specific covariance fitting, a kernel transferred from mouse 10 with the same unknown-level treatment gave .1676 / .0259. Separate acquisition calibration matters.

### Motion-dependent continuous complex gains

We fit $a_t=\rho(\Delta x_t)a_{t-1}+\sqrt{1-|\rho|^2}\,\eta_t$ with unit circular complex Gaussian innovations. The modulus of $\rho$ decays exponentially with squared displacement, and its phase is affine in axial and lateral displacement. We fit the conditional mean by least squares on envelope-selected peak pairs from mouse 10. The innovation law is a modelling choice. This auxiliary diagnostic retains the previous full-movie filtering to reuse the native peak tracks.

On 229 / 601 moving peak pairs from mice 11 and 12, normalized one-step squared error fell from .173 / .253 for constant persistence to .161 / .220 with displacement. The next peak position is given here, so this measures conditional gain prediction. It does not establish prospective tracking performance.

### A corrected continuous bridge

To isolate association uncertainty we assume two sources survive six frames, with known starts, anchor phases and an unordered pair of endpoints. Each assignment has prior probability one half. Draw continuous Gaussian bridge residuals with step scale .48 pixels. We inject measured complex traces rescaled to their initial values with independent random anchor phases, scaled by 1.3 inside the gap and 5 at return. Their increments are independent of simulated motion. Each mouse supplies 192 distinct background clips and a pool of 100 / 296 overlapping seven-frame snippets sampled with replacement. Donors can overlap the backgrounds. The renderer uses the respective movie's point response, while inference uses the mouse-10 template.

The shared-field likelihood integrates out all complex gains by Gaussian elimination. For each frequency we eliminate the unknown background level by projecting the temporal precision off the constant mode. A preconditioned Crank–Nicolson proposal preserves the Gaussian path prior, with a Metropolis acceptance step using the integrated likelihood ratio. We update the endpoint permutation by its two exact conditional probabilities and draw continuous complex gains from their conditional Gaussian law. The Metropolis step corrects proposal bias under this model. Finite-chain error remains.

| Motion-dependent bridge, longer runs | Correct assignment ↑ | Brier ↓ | Interior position RMSE (pixels) ↓ | Gain NMSE ↓ |
|---|---:|---:|---:|---:|
| Unknown level, temporally independent noise | 77.6 / 81.8% | .152 / .136 | .869 / .837 | .278 / .334 |
| Unknown level, temporal covariance | 77.6 / 79.2% | .169 / .146 | .878 / .849 | .280 / .386 |

Both models retain spatial covariance. Two chains used 96 warmup and 224 retained steps each, four times the original budget. Mean absolute differences between chain probabilities were .038 / .057 without temporal correlation and .060 / .096 with it. For the latter minus the former, Brier differences were +.0166 [.0072, .0262] and +.0100 [−.0146, .0352] using 2,000 paired scene bootstrap draws conditional on the donor pools. The shorter runs also compare fixed persistence, zero-mean and temporally independent models. No comparison to the eight-source variable-return benchmark is implied. Exit times and native identities remain unvalidated.

[Model and sampler](src/sbulm/temporal_field.py) · [Parameters, tile errors, coverage, posterior diagnostics and controls](results/long_bridge/temporal_field.json)

Use the three IQ caches described below, PyTorch and the previous latent bridge weights.

```bash
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m sbulm.temporal_field ../mouse-cache
python -m unittest discover -s tests -p test_temporal_field.py
```

## What does coherent superposition change?

**A shared complex field reduced false links, with fewer recovered identities than the previous local bridge.** At the same false-link rate neither method led on both movies. On native clips a simple temporal interpolation predicted masked IQ much more accurately. The main unresolved issue is the temporal evolution of the measured field.

![Correct and false links, destructive interference and masked native IQ prediction](results/long_bridge/complex_field.png)

A and B average the two movies equally. C reports squared complex error divided by the energy of the observed frame in the evaluation region. A zero prediction scores one.

### A generative law for complex IQ

The previous simulator already added simultaneous echoes. The new inference model evaluates the superposition itself. For each frame stack all translated complex point responses in $H_t$, including the responses at unclaimed bright events. Given paths, durations and phase states, use independent proper complex Gaussian gains with mean $m_t$ and diagonal covariance $V_t$. Draw the complex field and integrate out the gains before scoring a configuration.

$$
Y_t=H_t a_t+\epsilon_t,\quad a_t\sim\mathcal{CN}(m_t,V_t),\quad
Y_t\mid X,D,C\sim\mathcal{CN}(H_t m_t,\Sigma+H_t V_t H_t^*).
$$

The residual energy includes the cross terms between overlapping echoes. The coherent state anchors the gain mean to the last observed phasor. The incoherent state has zero mean and the same second moment. We match the moments of the earlier amplitude ranges and empirical phase increments. The Gaussian approximation permits amplitude variation between frames. The first 64 frames of mouse 10 estimate a stationary spatial background spectrum with a 0.1 variance floor added at every frequency. The point response and phase snippets use that movie's full 96 frames. We assume independent background frames in the likelihood, periodic 25 × 25 patches and bilinear translation. This is a beamformed IQ model.

**Inference.** We retain the earlier motion prior, neural initial phase probabilities, transition matrix and exit hazard. A Gibbs update removes one source, projects its possible paths against all remaining emissions by rank-one covariance updates, and sums over phase histories and possible exit times. A bright event is present whether linked or newly born, so linking changes its gain law. We draw the assignment, motion path and duration jointly, then draw the phase history backwards. We average assignment probabilities over two chains of 15 warmup and 60 retained sweeps with five motion paths per edge. Every draw is exclusive. Finite conditional averages can slightly exceed unit column mass, so the final decision explicitly enforces exclusion.

### Eight sources, varying phase

We replay the same 512 switching scenes per movie used below. Trajectories, exits, variable gaps and identities are simulated on measured ULMShare backgrounds. The simulator uses continuous paths and each test movie's own point response. Inference uses only mouse 10 for fitted parameters. The candidate lists and source counts are supplied. Entries give mouse 11 / mouse 12. Correct links use true returns as denominator and false links use true non-returns. Brier scores sum over the ten possible source labels. The last column retrospectively retracts low-confidence links from the exclusive decision.

| Model | Correct links ↑ | False links ↓ | Brier ↓ | Correct at 10% false links ↑ |
|---|---:|---:|---:|---:|
| Previous local bridge | 32.5 / 29.6% | 59.1 / 62.8% | .804 / .823 | 11.7 / 10.5% |
| Direct IQ with pooled probes | 32.0 / 29.8% | 58.4 / 63.5% | .804 / .820 | 11.4 / 10.6% |
| Isolated field updates | 23.4 / 18.8% | 51.1 / 52.5% | 1.014 / 1.190 | — |
| Shared complex field | 28.8 / 26.1% | 43.1 / 46.7% | .833 / .943 | 13.4 / 9.1% |

**Controls.** The isolated update retains an incoherent bright background but ignores other weak tracks and their phase information. With a common noise multiplier of 0.7 selected by assignment Brier on 192 five-source scenes from mouse 10, shared inference gained 5.4 [3.7, 7.1] and 7.4 [5.7, 9.0] points over isolated updates. Intervals use 2,000 paired scene bootstrap draws conditional on the two movies. An exploratory separate calibration on 128 eight-source scenes from mouse 10 chose multipliers 3.5 for isolated updates and 1.0 for the shared field. Correct links then reached 27.5 / 27.9% and 29.2 / 27.4% respectively. The advantage depends on noise calibration.

**Sampling error.** Mean total variation between chain marginals was .165 / .211. Quadrupling the sweep count on the first 32 scenes changed the estimated marginals by .087 / .115 on average. These results do not establish convergence. The code checks the sampler on a two-source model against dense enumeration of all 14 assignments and their phase histories.

### What can interference hide?

With two known locations, matched amplitudes of 1.3 and opposite phases, a one-pixel lateral separation left only 6.1 / 5.7% of the sum of individual echo energies. For the four presence configurations on 2,048 balanced injections per condition, including the cross term reduced Brier from .633 / .677 to .511 / .559. At exact coincidence and opposite phase the pair cancels identically. The pair and the empty configuration then have the same observation law. This controlled test supplies the gains and positions and is distinct from tracking with unknown gains.

### Can we predict a missing IQ frame?

We withhold a full IQ frame from inference after preprocessing, retaining event times and positions. The residual predictor adds a scaled temporal interpolation of the neighboring fields after subtracting their fitted echoes. Its complex coefficient comes from mouse 10. This is a separate prediction diagnostic. It does not change the tracking likelihood.

| Normalized squared error ↓ | Injected scenes | Native tracklets |
|---|---:|---:|
| Shared field alone | .936 / .955 | .983 / .999 |
| Field with residual prediction | .895 / .739 | .413 / .325 |
| Linear interpolation of IQ | 1.169 / .869 | .111 / .007 |

Injected tests use frame three in 192 eight-source scenes per movie and a central 13 × 13 region. Native tests use frame two, a central 17 × 17 region and 11 / 38 overlapping windows with at least two nearby isolated envelope tracklets. Tracklet selection uses the full preprocessed acquisition, including the masked frame. Native echoes here are bright and temporally persistent. These data provide a conditional reconstruction check without independent identities or physical exit labels.

[Python model and diagnostics](src/sbulm/complex_field.py) · [C++ sampler](src/sbulm/complex_field.cpp) · [Metrics and calibration grids](results/long_bridge/complex_field.json)

Use the three IQ caches below, the existing latent coherence weights, PyTorch and a C++17 compiler. The model exposes `generate` for posterior-independent simulations given paths and states, `log_density` for complex Gaussian fields and `infer` for collapsed sampling.

```bash
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m sbulm.complex_field ../mouse-cache
python -m unittest discover -s tests -p test_complex_field.py
```

## Can a bridge infer motion, presence and changing phase coherence together?

**A changing phase state improves identity recovery over a fixed state. A direct IQ network trained on the same scenes still matches the bridge.** The bridge also generates joint samples of first returns, exit times, spatial paths and phase histories. Its largest remaining calibration error concerns sources that never return during the clip.

![First-return accuracy, coherence loss and recovery, and presence calibration](results/long_bridge/latent_coherence.png)

A and B average both movies equally. Dashed steps in B are the injected coherence states. C shows predicted versus observed presence among non-returning sources, before (dotted) and after (solid) a separate duration calibration. The diagonal marks ideal calibration.

### Conditional generative model

Start from the event lists in the variable-gap experiment below. Every source was last seen at frame zero. A source contributes through the first return, or until exit or the end of frame six if no return occurs. Let $D$ count these frames. We make no prediction about presence after a return. A source without a return can now disappear at any step, including immediately. During activity, the latent state $C_h$ indicates whether the phase follows an empirical trajectory relative to frame zero or is independent uniform noise.

For source $i$ and return option $j$, let $k$ index a candidate motion path and $q_{ijkh}$ denote its phase-referenced IQ probe. The unnormalized conditional weight for $D>0$ is

$$
w_{ij}(k,D,c)=\frac{p_j(D)}{K}\,\pi_i(c_1)
\prod_{h=2}^{D} T_{c_{h-1},c_h}
\exp\left(\sum_{h=1}^D f_\theta(q_{ijkh},c_h)\right).
$$

A neural network estimates the initial law from four prefix phasors. We learn the transition matrix, exit hazard and local IQ scores. Linked paths stop at the candidate time. Unlinked paths have a truncated geometric duration conditional on initial survival. Immediate exit has unit acoustic weight. The spatial prior sets initial odds. We integrate over discrete states with a forward recursion and over paths with nine nodes (the mean path and eight antithetic Gaussian draws). A subset recursion normalizes the exclusive assignment law using temperature-scaled log edge weights. We sample the cover, path and duration, then sample the phase chain backwards. This is a conditional model of latent trajectories given IQ. The image probes overlap and we do not claim a normalized likelihood for the RF field. Integration is exact for the finite state and path bank. Continuous path integration remains approximate.

### Eight sources on shared ULMShare backgrounds

Mouse 10 provided training backgrounds and phase snippets. We simulated 19,200 scenes with three to five sources. Direct networks use the same scenes and assignment objective. The bridge additionally receives simulated duration and phase supervision. The stronger direct control pools IQ statistics over the same nine paths. We fitted scalar temperatures on 512 separate scenes. Test results are for **mouse 11 / mouse 12**, 512 scenes each. All movies appeared in earlier project analyses. The controlled labels are injected. Neither the source count nor the candidate list is inferred.

In switching scenes, the phase regime flips with probability 0.10 after the prefix and 0.18 at each subsequent step. The learned per-frame probabilities of loss and recovery are .192 and .169. The fitted exit hazard is .214 against .20 simulated. True positions come from continuous bridges outside the integration bank. Weak signals, bright returns and unmatched events share a single measured IQ background.

| Switching scenes | Correct identity among returns ↑ | Joint assignment NLL per source ↓ | Selected-label ECE ↓ |
|---|---:|---:|---:|
| Frozen envelope | 18.5 / 19.6% | 1.766 / 1.756 | 0.019 / 0.025 |
| Frozen direct IQ | 29.8 / 28.1% | 1.642 / 1.678 | 0.025 / 0.044 |
| Fixed phase state | 28.8 / 27.6% | 1.649 / 1.706 | 0.026 / 0.048 |
| Independent states after frame one | 30.8 / 29.2% | 1.621 / 1.662 | 0.020 / 0.037 |
| Retrained direct IQ | 31.5 / 29.8% | 1.609 / 1.644 | 0.017 / 0.036 |
| Retrained direct IQ with pooled probes | 32.0 / 29.8% | 1.605 / 1.641 | 0.024 / 0.043 |
| Joint bridge | 32.5 / 29.6% | 1.611 / 1.657 | 0.010 / 0.040 |

The bridge gained 3.6 [2.4, 4.9] and 2.0 [0.7, 3.2] percentage points over freezing the learned state at its initial value. Relative to the direct IQ model with pooled probes the differences were +0.5 [−0.7, 1.6] and −0.2 [−1.3, 1.0] points. Intervals use 2,000 paired scene bootstrap draws conditional on the two movies. Joint log loss favored pooled IQ on both. The bridge falsely linked 59.1 / 62.8% of non-returning sources under the default decision maximizing correct source labels. None of the 1,024 switching scenes was fully resolved. ECE uses ten equal-count bins.

**Dynamics and stress tests.** Among active frames, coherence Brier scores were .183 / .187 versus .200 / .204 when the phase was redrawn independently after frame one. After a forced loss between frames two and three, inferred mean coherence still reached .33 / .35 at frame six. After recovery it reached only .52 / .53. On the previous benchmark with immediate loss after frame zero, identity recovery was 12.9 / 14.4% versus 19.3 / 20.3% for the frozen envelope model. On the original mixed benchmark the frozen direct IQ model also led 34.4 / 33.2% to 32.8 / 31.7%.

**Presence.** Conditional on no return, the Brier score over six frames was .169 / .194. A post hoc diagnostic fitted a geometric blend of posterior and empirical duration probabilities on 1,024 extra mouse-10 simulations. It preserved total return odds, with posterior exponent .716. Brier improved to .162 / .176, versus .168 / .166 for the fitted prior alone. ECE fell from .083 / .141 to .058 / .098. The default sampler retains the unadjusted law. Conditional presence remains unreliable under transfer.

**Spatial check.** Given the correct link, interior position RMSE in pixels was .669 / .668 for linear interpolation, .668 / .667 with nine nodes and .663 / .662 with 65 nodes. With identity uncertainty, the nine-node posterior mean conditional on activity had RMSE 1.665 / 1.701 over all active frames. On native isolated envelope tracklets, 231 / 620 masked interior coordinates gave .799 / .631 pixels for interpolation and .798 / .632 for 65 nodes. The nine-node open decision reproduced 99 / 119 and 226 / 275 envelope links. The windows overlap and the reference positions derive from the same echoes. These data provide no independent validation of physical exit or identity.

[Model and sampler](src/sbulm/latent_coherence.py) · [Weights, diagnostics and intervals](results/long_bridge/latent_coherence.json)

Use the three IQ caches described below. Keep the previous adaptive phase weights in place for the frozen controls.

```bash
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m sbulm.latent_coherence ../mouse-cache
python -m unittest discover -s tests -p test_latent_coherence.py
```

```python
from pathlib import Path
import numpy as np
from sbulm.latent_coherence import measured, phase_pool, simulate, posterior

rng = np.random.default_rng(9987)
movie = measured(Path("../mouse-cache"), 11)
obs, truth = simulate(movie, phase_pool(movie), 32, 8, "switch", rng)
marginals, generate = posterior(obs, adjusted=False)
assignment, duration, coherence, position = generate(rng)
```

## Which phase measurements help when several bubbles disappear?

**Learning how much to trust phase helped recover more returns than using the envelope alone.** With eight sources, the gain was 14.1 and 12.1 percentage points on two ULMShare backgrounds. The true identities and missed detections were simulated. Abrupt loss of coherence still hurt, and none of the 1,024 mixed eight-source scenes was recovered in full by the updated gate.

![Identity recovery against bubble count, phase changes and gap length. Curves average the two movies equally.](results/long_bridge/adaptive_phase.png)

### Joint first returns

Start with $N$ last detections at frame zero and $N$ unordered candidate events in frames 2 through 6. The candidate times are observed. Each source can link to one candidate, remain weak through the end of the clip, or exit immediately. Unclaimed candidates are new arrivals. Candidate indices are exclusive, while both no-return states can be reused. Summing a source's marginal probabilities over candidates at the same time gives its gap distribution, with an additional no-return bin.

A small network scores envelope samples along every proposed linear bridge and the extrapolated path. A second network scores the same paths with IQ referenced to the last observed phase. The first reliability model uses the previous four phasors including frame zero. The updated model also reads the disagreement between the two networks across plausible continuations and a summary over sources. It learns a separate weight $g_i$ per source using the simulated phase regime and the joint assignment loss. **At inference neither the regime nor the true return time is supplied.** With geometry score $d$, envelope score $u$, phase-aware score $a$ and fitted inverse temperature $s$, the law is

$$
P(y\mid X)\propto \mathbf{1}_{\rm exclusive}(y)
\exp\left[s\sum_i\left(d_{i,y_i}+u_{i,y_i}+g_i(a_{i,y_i}-u_{i,y_i})\right)\right].
$$

A subset recursion sums this distribution in $O(N^2 2^N)$ time. It provides exact marginals and joint draws for the learned scores. The decision maximizes the expected number of correct source labels under exclusion. For a sampled link, a Gaussian bridge provides a conditional path draw. IQ influences the link and duration, while the path residual uses its motion prior. Overlapping IQ probes make this a conditional model with shared evidence. These scores do not define a physical image likelihood.

### What changes at eight sources?

Each cell gives mouse 11 / mouse 12. Identity requires selecting the correct time-stamped event among true returns. Time uses the most probable missed-frame count among all bins, evaluated on true returns. Gap Brier sums squared errors over six bins on all sources. Joint negative log likelihood is in nats per source.

| Mixed phase regime | Identity ↑ | Time ↑ | Gap Brier ↓ | Joint NLL ↓ |
|---|---:|---:|---:|---:|
| Geometry | 14.4 / 16.1% | 35.5 / 33.4% | 0.733 / 0.734 | 1.772 / 1.756 |
| Envelope | 19.3 / 19.1% | 37.0 / 36.0% | 0.727 / 0.728 | 1.739 / 1.747 |
| Fixed IQ | 25.3 / 23.2% | 29.2 / 29.3% | 0.713 / 0.727 | 1.713 / 1.777 |
| Direct IQ | 33.6 / 32.1% | 46.8 / 44.3% | 0.656 / 0.678 | 1.514 / 1.586 |
| Direct IQ with extra training | 34.4 / 33.2% | 48.4 / 46.4% | 0.656 / 0.676 | 1.517 / 1.574 |
| History gate | 33.6 / 31.0% | 45.1 / 43.6% | 0.662 / 0.683 | 1.540 / 1.646 |
| Updated gate | 33.4 / 31.2% | 46.5 / 44.2% | 0.660 / 0.681 | 1.528 / 1.613 |
| Known phase regime | 37.1 / 34.7% | 50.3 / 47.4% | 0.638 / 0.667 | 1.452 / 1.588 |

The updated gate gained 14.1 [12.3, 15.8] and 12.1 [10.3, 13.9] points over envelope in 2,000 paired scene bootstrap resamples (95% intervals conditional on the empirical pools). With four sources, it scored 49.0 / 47.3% and with six, 39.3 / 38.3%. In the eight-source mixed condition the gate ranked the injected phase regimes with AUROC .912 / .897. The weights serve as interpolation coefficients. They need not be calibrated coherence probabilities.

**False links matter.** The updated gate linked 55.7 / 57.1% of non-returning sources to an event at the default decision. Requiring a marginal above 0.5 reduced that rate to 3.2 / 4.9%, with 219 / 203 correct links out of 319 / 340 accepted. This recovers only 7.4 / 6.8% of the 2,953 / 2,991 true returns. At this threshold, two accepted links cannot share a candidate.

**Abrupt phase loss.** With empirical phase histories followed by random phases for all sources, the history gate scored 12.7 / 12.7%. Updating from the field improved this to 15.0 / 16.7%, below envelope at 19.3 / 20.3%. The selected-label calibration error rose from .020 / .015 in mixed scenes to .106 / .105 (ten equal-count bins). With the same additional training scenes, direct IQ scored 13.0 / 13.8% after abrupt loss and 34.4 / 33.2% in the mixed condition. Relative to this control, explicit gating gained 2.1 / 2.8 points after abrupt loss but lost 1.0 / 2.0 points in the mixed condition. The main gain over envelope therefore cannot be attributed to explicit gating alone.

**Native check.** We hid interior coordinates on simultaneous isolated envelope tracklets, retaining all original IQ. With 41 / 55 overlapping windows and 119 / 275 source instances, the updated model linked 116 / 260 correctly, versus 117 / 264 for envelope. Each remaining decision was a no-return state. Given universal return, geometry alone reproduced every pairing. This easy proxy has no independent identity or absence labels.

### Reproduce the experiment

We reuse the [ULMShare](https://doi.org/10.1038/s41597-026-08523-2) IQ caches below. All sources contribute to a common 25 × 25 complex field for six frames. The simulator samples partial matches from the same spatial prior used in inference, adds weak moving point responses, and stops rendering each returning target at its bright endpoint. The four prefix phases are supplied separately. Empirical increments come from overlapping ten-frame snippets (50 / 39 / 144 for mice 10 / 11 / 12) independent of simulated motion. Mixed scenes assign each source an empirical or uniform phase process with equal probability and switch it with probability 0.1 after frame zero. Source count, last detections and candidate lists are given. Gaps of one to five frames are imposed by masking. No detector establishes invisibility.

Train on mouse 10 with three to five sources. Use 11,200 mixed scenes for envelope, history and direct IQ, and 11,200 empirical-phase scenes for fixed IQ. Train the updated gate and further train a copy of direct IQ on the same 15,360 additional scenes including common phase failures. Fit scalar temperatures on 512 mixed scenes from separate background frames. The phase pool and template use the full training clip. Test 512 paired simulations per condition and movie, sharing draws across phase interventions. The update was motivated by a pilot on these same movies with different simulation seeds. Results are exploratory and do not estimate generalization across animals.

[Code](src/sbulm/adaptive_phase.py) · [Weights, temperatures, diagnostics and paired intervals](results/long_bridge/adaptive_phase.json)

```bash
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m sbulm.adaptive_phase ../mouse-cache
python -m unittest discover -s tests -p test_adaptive_phase.py
```

## When can IQ resolve a missing identity?

**Calibrated acoustic observations can identify all four states' transition probabilities under explicit conditions.** In controlled two-source crossings, phase-referenced IQ improved identity recovery over envelope measurements on both held-out ULMShare backgrounds. The gain reversed when we randomized the injected phases. Natural identity labels remain unavailable.

![Weak and absent probe laws, matched identities under phase and amplitude changes, and presence calibration](results/long_bridge/acoustic_bridge.png)

### Two acoustic measurements identify the transition matrix

Assume the four-state model below, an absorbing exit, a known detection at time zero and correctly attributed first returns. Let the first four return probabilities be $d,a,b,b\rho$ with $b>0$. After $k$ consecutive misses let $w_k$ be the probability of continued presence. Suppose a probe $Z_k$ has calibrated conditional distributions $f_{Mk}$ and $f_{Ak}$ given that miss history and respectively presence or absence. They must include the same detection selection rule and nuisance distribution as the data.

$$
g_k=f_{Ak}+w_k(f_{Mk}-f_{Ak}), \qquad k=1,2.
$$

If the two laws differ on any measurable set, its observed frequency determines the unique mixture weight at that lag. Equivalently, for binned measurements with positive mass the information per probe is $\sum_z (f_{Mk}(z)-f_{Ak}(z))^2/g_k(z)$. No independence between the two probes is required for this marginal argument. Define $u=(1-d)w_1$ and $v=(1-d-a)w_2$. With positive denominators the unique matrix in state order D, M1, M2+, A is

$$
T=\begin{pmatrix}
d&u&0&1-d-u\\
a/u&0&v/u&1-(a+v)/u\\
b/v&0&\rho&1-\rho-b/v\\
0&0&0&1
\end{pmatrix}.
$$

Indeed $u$ and $v$ are the joint probabilities of one and two successive misses with continued presence. The unique first-return paths at steps two and three give the first column by division. The tail ratio gives the third diagonal entry. Survival is one minus the exit column and conditional detectability is the first column divided by survival. The constraints include $v\le u-a$, $u\le1-d$ and $b\le v(1-\rho)$. Equal emissions at one lag leave the corresponding mixture equation uninformative. Unknown emission laws or unresolved target permutations require additional assumptions. This is a sufficient condition for this renewal model, with no claim of general novelty.

**Measurement check.** We learned two ten-bin likelihoods on mouse 10 for the real component of IQ aligned to the last phase. Each local probe was restricted to magnitude below four depth medians. A paired weak injection used empirical phase increments, location jitter and amplitude 0.6–2 times the median. Absence means no added target. Native echoes remain in both cases. We fixed the timing law and used three observationally equivalent chains. For each mixture we drew 100 histograms of 1,000 probes from each test mouse's empirical emission laws. Maximum likelihood with the mouse 10 emissions gave mean absolute errors of 1.95 and 1.85 percentage points in the presence weights before any feasibility clipping. These are controlled mixtures. At boundary chains, ordered clipping to recover a valid matrix was frequent (71–97 of 100 replicates). The check assumes exact return probabilities and does not establish accurate natural lifetimes.

### Joint identity and path inference

Two sources bracket a three-frame gap with two candidate destinations. Each source can be absent, present but unlinked, or linked to one destination. Requiring distinct destinations leaves 14 joint configurations. For each one, sample both paths from Gaussian bridges with a free endpoint for an unlinked source. The discrete state stays fixed through the gap. This local bridge and the transition-matrix check above are separate experiments.

A shared neural network scores the three interior samples along each path. The envelope control interpolates magnitude directly. The IQ model adds real and imaginary samples relative to the source phase. An interaction term scores both sources jointly. We train a conditional log likelihood ratio by cross entropy over configurations and prior draws. Add the geometry log prior, divide only the learned score by a fitted temperature, then normalize over the entire bank. The sampler draws a joint assignment and both paths together. The score is a likelihood ratio estimate on path features. It does not specify a normalized density over raw RF images.

**Protocol.** Reuse the first 96 frames of [ULMShare](https://doi.org/10.1038/s41597-026-08523-2) from [Open-H-RF](https://huggingface.co/datasets/nvidia/Open-H-RF/tree/main/ulmshare) (Rauby et al., CC BY 4.0), subtract three temporal modes and normalize by depth. Train on mouse 10 only, using 33,280 simulated scenes per network with five joint draws per state and 1,024 separate calibration scenes. Background frames are disjoint between training and temperature fitting. The template and phase pool use the full training movie. Test on mice 11 and 12, previously explored elsewhere in this project. In each movie use 2,048 paired scenes per condition, with independent continuous true paths outside a bank of 32 draws per state. Simulated positions, exits and identities are known. The gap is imposed. No detector establishes invisibility. The simulator samples phase increments from envelope-selected tracklets independently of the new motion.

| Nominal condition, mouse 11 / 12 | Both identities correct ↑ | Correct link at 10% false-link rate ↑ | Presence Brier ↓ | Presence ECE ↓ | Joint log loss ↓ |
|---|---:|---:|---:|---:|---:|
| Positions | 65.9 / 66.2% | 7.6 / 8.7% | .213 / .208 | .009 / .015 | 2.484 / 2.478 |
| Envelope | 71.5 / 70.6% | 18.8 / 14.3% | .191 / .194 | .061 / .032 | 2.285 / 2.375 |
| IQ | 82.1 / 77.7% | 29.2 / 22.0% | .144 / .170 | .030 / .049 | 1.943 / 2.197 |
| IQ with rotated phase | 68.1 / 68.6% | 10.7 / 8.8% | .255 / .253 | .168 / .189 | 2.686 / 2.729 |
| Augmented IQ | 79.1 / 76.6% | 29.6 / 20.0% | .159 / .174 | .078 / .027 | 2.043 / 2.201 |

The first column restricts inference to the two permutations when both sources return (492 / 538 scenes). The IQ gain over envelope was 10.6 / 7.1 points. Paired 95% bootstrap intervals were [6.9, 14.4] and [3.3, 10.8] points (2,000 resamples conditional on the two empirical pools). The second column thresholds the most probable destination, interpolating the false-link rate among genuinely unlinked sources. Other columns use all configurations. ECE averages absolute differences across ten equal-count bins. The matched operating point is retrospective. The positional prior is known to the simulator, so its good calibration is expected. For IQ, nominal 90% central-position credible balls covered 88.3 / 86.4% of present targets.

**Stress tests and limits.** Replacing the average template with translated 9 × 9 complex crops gave 81.5 / 78.1% double-return accuracy for IQ versus 71.3 / 69.5% for envelope. At half amplitude IQ scored 72.6 / 69.5%. Independent random injected phases reversed the gain (62.6 / 61.3% versus 73.6 / 70.8%). Training with amplitude and coherence perturbations after observing the failure recovered 70.1 / 67.7%. Finally we masked three sets of interior coordinates on 61 / 279 overlapping pairs of native isolated tracklets. Positions alone reproduced every envelope-derived endpoint pairing. This saturated proxy cannot demonstrate an in-vivo gain.

[Weights, calibration bins, likelihoods, posterior diagnostics and stress tests](results/long_bridge/acoustic_bridge.json). Reuse the three ULMShare IQ caches described below.

```bash
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m sbulm.acoustic_bridge ../mouse-cache
python -m unittest discover -s tests -p test_acoustic_bridge.py
```

## Can a missed bubble be distinguished from an exit?

**Return times alone cannot identify physical presence in this model.** Two different latent chains below give the same distribution of every future detection sequence starting at a detection. On ULTRA-SR, learning a stronger motion score helps rank reappearances. Adding a hidden presence state gives no consistent advantage over directly learning the time to the next detection.

![Presence after consecutive misses, rank-one identity recovery and average precision on the two ULTRA-SR simulations](results/long_bridge/visibility.png)

### Four states and a test of identifiability

A reference bubble may be detected (D), missed once (M1), missed at least twice (M2+), or absent (A). From any present state, it stays in the reference set with probability s and is detected given presence with probability p. Its transition probabilities are sp to D, s(1−p) to the next miss state, and 1−s to A. We pool consecutive misses after the second. Absence is absorbing within a track. It means leaving the reference set and does not establish bubble destruction.

On each development movie, fit the two probabilities separately from annotated positions and peak matches on even and odd frames. Begin each risk set at a detection, censor at the sequence boundary, and smooth each Bernoulli count with a Beta(½,½) prior. The probability of detecting a still-present bubble after 0, 1 or ≥2 consecutive misses is .770, .432, .167 at 2.84 MHz and .914, .408, .282 at 7.24 MHz.

**Why timing is insufficient.** Write the first-return probabilities as

$$
q_1=d,\qquad q_2=a,\qquad q_g=b\rho^{g-3}\quad(g\ge3).
$$

For any feasible first-miss probability $m$ between $a+b/(1-\rho)$ and $1-d$, the following matrix in state order D, M1, M2+, A has this law.

$$
T(m)=\begin{pmatrix}
d&m&0&1-d-m\\
a/m&0&1-a/m&0\\
b/(m-a)&0&\rho&1-\rho-b/(m-a)\\
0&0&0&1
\end{pmatrix}.
$$

Multiplying successive transitions to the first return eliminates $m$. Every detection resets the chain to D. The two endpoints therefore agree on detection timing, including the probability of never returning. Yet the probability of presence after one miss is $m/(1-d)$. At 2.84 MHz it ranges from 79.2% to 100% in this family. The numerical check over 64 lags disagrees by less than 2e−16. This argument concerns binary detection histories under the stated assumptions. Reference positions provide extra information during fitting.

### Transfer to first returns

We evaluate 50 non-overlapping ten-frame clips per movie. Start at every correctly localized source with four future frames in its clip. A positive event is the first detection of the same ID after one to three consecutive misses. All peaks participate in tracking before scoring. Across 18,196 / 120,456 sources, there are 2,641 / 14,317 such events. In each cell, **2.84 MHz comes first and 7.24 MHz second**.

| Method | Correct first choice on true returns ↑ | Average precision ↑ | Identity Brier at 160 ms ↓ |
|---|---:|---:|---:|
| Fixed +6 | 41.0 / 20.8% | .101 / .019 | .418 / .514 |
| Adaptive | 42.7 / 22.1% | .104 / .016 | .559 / .428 |
| New motion score, at most one miss | 53.2 / 35.2% | .088 / .083 | .755 / .447 |
| Direct return hazard | 57.9 / 35.5% | .096 / .072 | .750 / .432 |
| Hidden presence | 59.0 / 35.2% | .092 / .071 | .753 / .433 |

The first choice is the highest-mass **gap** edge, ignoring adjacent links and the stop option. It must recover both the correct frame and the correct destination. Average precision ranks at most one gap proposal per source by its unconditional BP edge mass, counting adjacent returns and nonreturns as negatives. At a .5 threshold the hidden model makes zero gap calls at low frequency and 1,967 at high frequency, of which 659 are correct. A good ranking can still give poor decisions. The last column repeats the previous full-field metric, including clutter and no-match outcomes.

**Controls.** The new variants share a symmetric candidate graph (union of the ten nearest in each direction within 1.5 mm per step), capped at four steps. Fit a shared motion score by row and column conditional likelihood on the demos using displacement, brightness, intensity similarity, crowding and motion support outside each gap. Add log odds of the first-return lag against no detection through four steps, truncating available edges at clip boundaries. Direct fits the discrete first-return hazard on observed IDs. Hidden integrates the miss states. The one-miss control removes longer edges from Hidden without changing the others. The two older methods use their original scores and gates. Full-field predictions use 50 matching BP iterations and approximate path products.

**Sampled paths.** On the same 40 dense tiles with frozen trajectory proposals, four MH sweeps and learned controls, normalized identity error at lag ≥8 is .997 / .813 for Hidden, .997 / .817 for Direct and .847 / .881 for Adaptive. Dropping the dominant high-frequency tile leaves .948 for both Hidden and Direct. No consistent gain can be assigned to latent-state supervision.

### Where uncertainty breaks down

After eight consecutive misses the hidden model predicts 41.8 / 41.4% presence. Reference positions give 924 of 2,056 (44.9%) and 788 of 7,444 (10.6%). This diagnostic conditions on an uninterrupted run of misses, a different event from missing the endpoint alone in the preceding experiment.

The small-clip sampler can draw joint hidden positions between linked peaks using a Brownian bridge with spatial covariance estimated from 46 / 296 missed development positions. Given the correct endpoints, nominal 90% ellipses cover only 56.3 / 47.8% of single missed positions in the final movies. This conditional diagnostic excludes identity mistakes. Both simulations have been inspected before. Independent sequences and a separate observation of presence, such as a calibrated IQ measurement during a miss, would test whether the states can actually be distinguished.

[State counts, exact-law controls, per-block scores, sampled paths and spatial coverage](results/long_bridge/visibility.json). Reuse the [ULTRA-SR data](https://doi.org/10.5281/zenodo.7271766), previous results and CPU environment below.

```bash
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m sbulm.visibility ../ultra-sr
python -m unittest discover -s tests -p test_visibility.py
```

## Learning when to continue a track

**A learned continuation prior improves 160 ms identity prediction over the original model in both ULTRA-SR simulations.** The strong fixed +6 offset from the exploratory sweep below still wins at 2.84 MHz. At 7.24 MHz, the adaptive prior beats +6 on all ten temporal blocks. A single learned intercept captures most of the Brier score improvement there.

![Identity prediction, observed continuation by probability decile and false continuations at equal sensitivity](results/long_bridge/persistence.png)

### Full field, same detections

| Continuation rule | Identity Brier at 160 ms ↓ | False continuations at 50% sensitivity ↓ | Adjacent link F1 ↑ |
|---|---:|---:|---:|
| Original | .754 / .527 | 12.1 / 16.8% | 49.1 / 70.2% |
| Fixed +6 | .418 / .514 | 9.0 / 16.8% | 89.4 / 75.6% |
| Learned scalar | .582 / .432 | 9.7 / 15.1% | 85.4 / 75.4% |
| Adaptive | .559 / .428 | 11.6 / 14.2% | 67.9 / 74.5% |

Values are **2.84 / 7.24 MHz**. We partitioned each 500-frame simulation into 50 non-overlapping ten-frame clips. Every peak in each clip's first two frames is a query at lags 1, 4 and 8. The 160 ms evaluation includes 8,553 / 74,567 queries with 3,285 / 26,719 same-ID targets. We sum squared probability errors over all destination peaks and a no-counterpart outcome, then average over queries. A spurious source must predict no counterpart. Adjacent F1 follows the matched-endpoint rule below across 450 within-clip transitions. The reset, skipped-frame links and clip boundaries differ from the earlier 499-transition benchmark.

**Interpretation.** The prior models continuity of a detectable identity. A bubble can remain in the field while its detection disappears. For the continuation analysis we restrict to correctly localized sources and sum probabilities over all destinations. Of 2,739 / 13,452 sources without a detected counterpart at 160 ms, 2,071 / 5,479 still have a reference position. The adaptive model assigns mean continuation probabilities of .068 / .276 to those missed peaks and .013 / .184 to bubbles absent from the reference at that instant. The figure groups forecasts by decile. The right panel interpolates each ROC at the same sensitivity, a descriptive comparison with thresholds determined from the evaluation labels. At low frequency the adaptive prior is underconfident. Even among queries with a detected counterpart, its mean continuation probability is only .185.

**Fit.** On each 20-frame development movie, use even and odd frames as two interleaved sequences at 50 Hz. Keep the existing detector and motion score. Add a potential to each non-stop edge. The scalar offsets learned separately are +1.64 / +2.84. The seven-parameter version uses an intercept, a missed-frame indicator, and five averaged endpoint features (contrast, brightness, crowding, strength of the best adjacent link and candidate count). Optimize regularized multihorizon Brier loss through 16 matching BP iterations and path products. At evaluation use 50 iterations. Path products approximate joint connectivity. Neither final movie enters training. Both were inspected in the earlier experiments, so these results remain retrospective.

### Does the effect transfer to sampled paths?

On the original 40 dense tiles, keep the frozen trajectory network, four Metropolis–Hastings sweeps, learned controls and paired seeds. At lags ≥8, the earlier normalized squared error uses matched endpoints only and omits the null outcome. Lower is better.

| Prior | All tiles | Drop the largest positive count per movie |
|---|---:|---:|
| Original | .996 / .965 | .996 / .998 |
| Fixed +6 | .406 / .907 | .430 / 1.078 |
| Learned scalar | .884 / .893 | .895 / 1.006 |
| Adaptive | .847 / .881 | .844 / .994 |

High-frequency error approaches the always-zero score of 1 after removing one tile. For a separate stress test we generated 32 sets of random crossing curves with localization noise, clutter, finite lifetimes and 10% or 40% independent dropout. Both adaptive fits beat their original scores on every geometry at each dropout rate. Neither beats +6 on any geometry at 10% dropout. At 40% dropout they beat +6 on 18 / 4 of 32 geometries. This point simulation contains no RF or image formation. Independent ultrasound movies are still needed to test transfer.

[Weights, training traces, full-field and tile scores, calibration and paired simulations](results/long_bridge/persistence.json). Use the same extracted [ULTRA-SR data](https://doi.org/10.5281/zenodo.7271766), FFmpeg and CPU setup described below. Keep the previous results for paired comparisons.

```bash
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m sbulm.persistence ../ultra-sr
python -m unittest discover -s tests -p test_persistence.py
```

## Can the sampler recover known bubble identities on ULTRA-SR?

**The best association rule changes with the movie.** Constant velocity wins at 2.84 MHz. A four-frame score learned on the short examples beats velocity at 7.24 MHz, including on all ten successive blocks by link F1. The frozen mouse controls do not win. On longer paths, a much larger effect comes from the probability of continuing a track.

![Full-movie link metrics and sensitivity of long-range identity error to the continuation weight](results/long_bridge/ultra_sr.png)

### Two 500-frame simulations with a common detector

We independently implemented the evaluation in [Lerendegui et al., IEEE TMI 43 (2024), Eqs. 1–5](https://doi.org/10.1109/TMI.2024.3388048). The two columns in each cell refer to **2.84 / 7.24 MHz**. Scores pool counts or distances over 499 transitions per movie. Higher is better here.

| Tracker | Link precision (%) | Link recall (%) | Link F1 (%) | Distance score | ID recall at 160 ms (%) |
|---|---:|---:|---:|---:|---:|
| Distance assignment | 94.2 / 67.2 | 84.4 / 52.0 | 89.0 / 58.6 | +.198 / −.643 | 56.1 / 21.6 |
| Constant velocity | 95.7 / 73.2 | 92.0 / 57.7 | 93.8 / 64.6 | +.556 / −.541 | 60.9 / 33.0 |
| Learned score, MAP | 99.0 / 86.2 | 41.2 / 62.9 | 58.1 / 72.7 | −.576 / −.400 | 15.3 / 35.4 |
| Belief propagation (BP) | 99.1 / 89.9 | 40.4 / 58.3 | 57.4 / 70.7 | −.585 / −.455 | 14.8 / 31.1 |
| Transport | 99.0 / 89.9 | 38.7 / 57.9 | 55.7 / 70.4 | −.602 / −.460 | 12.2 / 30.5 |
| Fixed Rao–Blackwell | 99.1 / 89.9 | 40.4 / 58.3 | 57.4 / 70.7 | −.585 / −.455 | 14.9 / 31.0 |
| Learned controls | 98.0 / 87.5 | 38.6 / 57.5 | 55.4 / 69.4 | −.521 / −.450 | 1.8 / 26.6 |
| Six-frame extrapolation, exploratory | 97.1 / 84.4 | 86.3 / 68.2 | 91.4 / 75.4 | +.399 / −.159 | 49.8 / 35.7 |

**Data and scoring.** We decoded the magnitude videos, smoothed them and refined peaks by parabolic interpolation. On each 20-frame development movie, we selected smoothing and depth-normalized threshold by localization F1. We used the metadata grid, assumed 1540 m/s and matched one-to-one within half a wavelength by maximum cardinality then minimum distance. The detector matched 30,362 of 77,465 positions at low frequency (70.7% precision, 39.2% recall, 124.1 µm mean error) and 200,764 of 275,163 at high frequency (54.1%, 73.0%, 31.8 µm). Trackers saw every detection. Only pairs with two matched endpoints entered scoring, leaving 22,781 / 166,925 true links. The distance score uses detected coordinates for all link lengths. F1 and endpoint identity recall over eight uninterrupted assignment steps are supplemental. The latter counts correct final IDs even after an intermediate switch. The JSON also reports strict clean paths.

**External context.** The overall challenge winner EID22 is near 90% tracking precision, 88% recall and +0.12 distance score by visual reading of Fig. 9, with localization recall around 42%. Different detections can substantially change tracking difficulty. This is a retrospective reproduction without official scoring or a leaderboard rank. Each frequency also changes the network, bubble density and field of view. Temporal blocks describe consistency within a movie.

**Association model.** Develop on zero-based frames 0–19, using alternate frames to match the finals' 20 ms lag (frames 1–500). Tune the constant-velocity assignment gate by link F1. Learn symmetric row/column conditional odds for a partial matching from displacement, intensity and linear extrapolation residuals in the two flanking frames. The 1 mm candidate gate admits only 86.4% / 92.6% of eligible links. MAP, 50-iteration BP and transport use these same odds. Freeze the mouse-trained proposal and controls below, using 64 draws and four MH sweeps per transition. Fixed RB averages row and column conditional means. Decode marginals by maximum-weight matching with gain 2p − 1 and free stops. Clip signed controls only for decoding. The controls extrapolate from lag ≥8 to lag one, with 5,216 / 1,692,746 out-of-range estimates among 35,263 / 2,864,111 candidates. The AVI files provide no complex IQ. The six-frame diagnostic adds two outer frames and a wider 1.6 mm gate after inspecting results, so its gains cannot be attributed to context alone.

**Exact-position control.** Refit on development coordinates only and strip labels, order and amplitudes from the final inputs. Link F1 becomes 94.1 / 73.2% for velocity, 85.0 / 81.5% for MAP and 78.8 / 77.2% for learned controls. This changes the eligible population and the fitted models.

### What limits long-range identity estimates?

We ran the original path sampler on 40 tiles. For each of ten 48-frame windows per movie, take the two most populated grid cells (5 / 0.8 mm sides) and allow a single missed frame per edge. Use eight groups of 112 draws after four block sweeps, sharing paths across readouts. We switched to fixed work because some tiles exceeded 150 ms before the first estimate. Evaluate all pairs of matched detections at least eight frames apart. Divide total squared error by the number of same-ID pairs, so always predicting zero scores 1. Lower is better. These dense crops have 9,634 / 811 positive pairs. They do not represent whole movies.

| Readout | Original odds | Add 6 to each link log weight, exploratory |
|---|---:|---:|
| BP path products | .9966 / .9669 | .4097 / .8386 |
| Transport | .9960 / .9681 | .4062 / .9139 |
| Learned controls | .9959 / .9649 | .4057 / .9067 |

A path exists for 94.0% / 100% of positives when ignoring conflicts. Learned controls reduce repeat variance by 55% / 23%, yet true pairs receive mean scores of just .0021 / .0196. The post hoc continuation sweep changes the results far more. A +6 shift multiplies each edge's odds by about 403 and may also join unrelated tracks. BP wins at high frequency under this shift.

**Sensitivity to individual tiles.** The shifted control reduces squared error in 19 of 20 low-frequency tiles. At high frequency only six tiles have any positives and a single tile accounts for 692 of 811. Removing the tile with the most positives per movie gives .9962 → .4303 at low frequency but .9979 → 1.0780 at high frequency. The apparent benefit at high frequency reverses.

The next test should learn survival and missed-detection probabilities on separate simulations, lock them, then evaluate identity loss and false continuations on unseen networks.

[Per-movie scores, ten temporal blocks, detector sweep, long-range controls and sensitivity](results/long_bridge/ultra_sr.json). Obtain [ULTRA-SR Synthetic Data v1.0.0, Lerendegui et al. (CC BY 4.0)](https://doi.org/10.5281/zenodo.7271766). Extract both test_data.zip and challenge_data.zip into ../ultra-sr. Use the CPU requirements, FFmpeg (tested with 7.1.6) and g++.

```bash
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m unittest discover -s tests -p test_ultra_sr.py
python -m sbulm.ultra_sr ../ultra-sr
```

## Can learned controls pay for themselves within 150 ms?

**At the same CPU deadline, learned controls reduce repeat variance by 45.4% and long-range error by 25.0% relative to unadjusted transport with online averaging.** Both this comparison and the same-path comparison favor the controls on all 16 tiles. A fast deterministic baseline wins on nine tiles.

![Reference error, variance and estimated squared bias under a common time limit](results/long_bridge/budget_control.png)

| Readout | Last usable CPU (ms) | MSE | Variance | Estimated squared bias |
|---|---:|---:|---:|---:|
| Matching BP + path products | 2.05 | .004103 | .000000 | .003569 |
| Raw, full budget | 144.40 | .004370 | .002233 | .001603 |
| Paired, same paths as Control | 143.52 | .004697 | .002500 | .001664 |
| Control | 143.52 | .003279 | .001220 | .001526 |

**Joint fit.** Separate link and pair embeddings feed a shared hidden layer and three outputs for initial transport, block redraw and two signed Gibbs control coefficients. On eight mouse 10 tiles, combine the two coherent teacher losses below with .12 times the ratio of adjusted to raw repeat variance. Refresh eight groups of 48 draws after four correction sweeps every 120 training steps. Gradients flow through the shared network, with the simulated states held fixed. The controls compare sampled path indicators with conditional endpoint and internal-link updates. Their expected adjustment vanishes at stationarity. Finite chains can retain bias.

**Cost.** On mice 11 and 12 (Rauby et al., [ULMShare](https://doi.org/10.1038/s41597-026-08523-2), Open-H-RF, CC BY 4.0), run eight repeats per tile with 112 covers. Alternate run order. Average from sweep four onward, using the latest state for shorter runs. Charge setup, drawing, corrections and readout. Retain only outputs ready within 150 ms of single-thread process CPU. The measurement harness discards the next late readout. Graph construction, compilation, training and reference generation are outside the clock. Equal deadlines allow different completed workloads. Paired and Control share exactly the same run and averaging window. The paired variance reduction is 51.2%. Machine speed affects the number of sweeps.

**Limits.** Use the two 524,288-step reference chains and lag ≥8 error decomposition below. Signed controls give 4,559 of 1,112,872 estimates outside [0,1], retained in the score. The draws are feasible. The corrected estimates need not describe a single coherent distribution. Scores quantify agreement with the model on two unlabelled mice.

**Deterministic control.** Adapt [Williams and Lau](https://doi.org/10.1109/TAES.2014.120568) to the same bipartite graph and learned edge weights. After 50 belief propagation iterations, approximate long-range connectivity by summing path products of link marginals via the off-diagonal entries of (I − P)⁻¹. This extension ignores link dependence and supplies no complete draws. Excluding tile 79 of mouse 12 as a post hoc sensitivity check reverses the mean ordering (.002866 BP vs .003294 Control). The overall ranking is fragile.

[Joint weights, loss trace, times, out-of-range counts and tile scores](results/long_bridge/budget_control.json). Reuse g++ and the three mouse caches.

```bash
export PYTHONPATH=src
python -m unittest discover -s tests -p test_budget_control.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m sbulm.budget_control ../mouse-cache
```

## How fast does joint transport lose its initial bias?

**Sixteen correction sweeps reduce estimated squared bias by 79% and mean squared error by 24.6%.** Eight sweeps already reach .00828 error in 86 ms. Doubling the sweeps costs another 62 ms for a further 4.9% reduction. At short budgets the earlier frozen network remains competitive.

![Long-range association bias, repeat variance and reference error by median CPU time](results/long_bridge/joint_transport.png)

| Sweeps | Joint CPU (ms) | Joint squared bias | Joint variance | Joint MSE | Frozen CPU (ms) | Frozen MSE |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 22.48 | .003521 | .006380 | .010435 | 15.23 | .011128 |
| 1 | 30.01 | .002851 | .006402 | .009786 | 23.15 | .009417 |
| 2 | 37.55 | .002171 | .006256 | .008961 | 31.61 | .008910 |
| 3 | 45.73 | .002274 | .006538 | .009346 | 39.69 | .009289 |
| 4 | 54.37 | .001724 | .006627 | .008884 | 47.58 | .008546 |
| 8 | 85.93 | .001427 | .006319 | .008281 | 79.26 | .008677 |
| 16 | 147.45 | .000738 | .006602 | .007873 | 142.17 | .008345 |

**Training.** Distill the coherent teacher distributions from mouse 10 (eight tiles, four runs of 112 covers each). Two shared layers of 24 and 16 units feed two heads. Minimize the sum of teacher-weighted next-link cross-entropies for whole-cover generation and eight-source conditional redraws for 600 AdamW steps. The backward pass restarts within each block for the second head. Mask occupied exterior destinations exactly. Metropolis–Hastings uses both sequential normalizers, preserving the target at stationarity. Frozen reuses the earlier initializer for both tasks. Acceptance among changed proposals through sweep 16 rises from 65.6% to 81.2% with joint training.

**Audit.** Use eight repeats of 112 fresh covers on each of 16 unlabelled 48-frame tiles from mice 11 and 12 (Rauby et al., ULMShare, Open-H-RF, CC BY 4.0). Compare same-track probabilities at lags of at least eight frames. Two independent chains start at the MAP and singletons, each running 524,288 proposals with the first quarter discarded and thinning by 256. CPU includes feature and score setup, sampling and one marginal readout. Graph construction, diagnostics and training are excluded.

For repeat mean m, references r and s, n detections and summed sample variance V per detection, estimate squared bias by (m−r)·(m−s)/n − V/8. This assumes independent unbiased references. MSE against the reference average equals this estimate plus V plus ‖r−s‖²/(4n), averaging .000534 for the last term. Keep negative estimates (7/16 at sweep 16). Squared bias decreases on 15/16 tiles between endpoints, with most residual on mouse 12. The reference chains can share bias. These scores assess posterior approximation and do not establish true bubble identities.

[Weights, losses, timing repeats and per-tile decomposition](results/long_bridge/joint_transport.json). Reuse g++ and the three mouse caches.

```bash
export PYTHONPATH=src
python -m unittest discover -s tests -p test_joint_transport.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m sbulm.joint_transport ../mouse-cache
```

## Can a learned transport generate new tracks and correct its own bias?

**Generating covers from scratch and applying three Metropolis–Hastings sweeps reduces long-range error by 39.6% relative to the longer MCMC chain, at 12.2% higher median CPU cost.** Error falls on 13 of 16 held-out ULMShare tiles. The error of the six-run average remains higher, so finite-run bias is a concern.

![Error against reference chains, distinct long tracks absent from the raw sample, and total sampling and estimation CPU time.](results/long_bridge/discrete_redraw.png)

| Method | Error | Repeat variance | Error of average | New tracks | CPU (ms) |
|---|---:|---:|---:|---:|---:|
| Raw | .026625 | .024013 | .006614 | 0 | 26.95 |
| Long | .020669 | .018221 | .005485 | 125 | 40.19 |
| Proposal | .013988 | .006109 | .008897 | 251 | 20.15 |
| Global | .017234 | .015428 | .004377 | 92 | 41.47 |
| Plain8 | .020905 | .018676 | .005342 | 154 | 41.02 |
| Learned8 | .017106 | .014822 | .004754 | 176 | 42.27 |
| Cold1 | .012873 | .006301 | .007622 | 259 | 27.88 |
| Cold3 | .012490 | .006637 | .006959 | 258 | 45.10 |

**Supervision.** Use four chains of 112 covers on each of eight mouse 10 tiles. The coherent projection below gives the teacher probabilities. A backward pass estimates competition for future detections. A two-hidden-layer network learns a correction to each edge logit from that competition, edge scores, local probabilities and time gap. Minimize teacher-weighted next-link cross entropy on prefixes for 500 updates. At inference independent uniforms drive a sequence of categorical assignments. The sampler masks used destinations and always permits termination. Paths can combine links never sampled together.

**Correction.** Release a fixed block of outgoing assignments and redraw in detection order conditional on the outside cover. Evaluate both forward and reverse probabilities by replaying the respective prefixes, including every masked normalizer. Accept with probability min(1, exp(change in total link score) × reverse / forward). Each block preserves the target. A deterministic sweep preserves it as well. A finite number of sweeps from the learned proposal can retain initialization bias. Tests enumerate full-block detailed balance on a seven-state graph and check stationary sweeps.

**Comparison.** Raw and Long use 14,336 and 23,040 proposals, thinning every 128. Global applies one whole-cover correction to each Raw draw. Plain8 and Learned8 sweep blocks of eight sources using unadjusted and learned logits. Acceptance among changed proposals is 48.5% for Global, 38.4% for Plain8 and 65.9% for Learned8. Proposal generates 112 fresh covers. Cold1 and Cold3 apply one and three learned block sweeps to these. New tracks count distinct detection sequences spanning at least eight frames absent from the paired Raw sample, averaged per tile and repeat. This measures novelty relative to a finite sample. It cannot certify the identities.

**Test.** On mice 11 and 12 (Rauby et al., ULMShare, Open-H-RF, CC BY 4.0), use six repeats per tile and the two long reference chains below. Report summed squared pair error per detection for lags of at least eight frames. The error of the average removes five sixths of the repeat variance. Cold3 improves on Proposal here, while Global gives the lowest error of the average. Reference chains have Monte Carlo error. Timing excludes common graph construction, training and novelty accounting.

[Weights, training loss, proposal counts, novelty and tile scores](results/long_bridge/discrete_redraw.json). Reuse g++ and the three mouse caches.

```bash
export PYTHONPATH=src
python -m unittest discover -s tests -p test_discrete_redraw.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m sbulm.discrete_redraw ../mouse-cache
```

## Learning a distribution over complete tracks without projection

**A network that directly weights complete covers reduces long-range repeat variance by 33.1% and error by 22.0% relative to uniform weights. The previous projection remains more accurate.** We compare all three methods on exactly the same draws in this run.

![Long-range squared error per detection, repeat variance and median CPU time on native IQ.](results/long_bridge/cover_law.png)

| Law on 112 covers | Long-pair error | Repeat variance | Error of six-run average | CPU (ms) |
|---|---:|---:|---:|---:|
| Uniform | .026625 | .024013 | .006614 | 24.34 |
| Projected neural estimates | .017825 | .015233 | .005131 | 28.73 |
| Direct neural weights | .020775 | .016061 | .007391 | 27.67 |

**Distribution.** Every support point is a complete feasible path cover from the existing chain. Center its vector of pair indicators across draws. Compute four features by taking inner products with the two Gibbs controls below, separately for short and long lags. Four successive networks use these features, the current logit and a weighted sum of similarities between covers. Each has one hidden layer of 16 units. A softmax over covers defines the law. Relabelling the draws permutes the weights. Pair marginals follow by expectation, without fitting any weights at inference. The law cannot create a path outside the sampled support.

**Objective.** On eight mouse 10 tiles with ten repeat chains per tile, minimize the mean squared distance of each long-pair prediction to its repeat average plus twice the squared distance of that average to the two-chain reference. Normalize both losses by the mean single-cover squared error on variable coordinates. Add .001 times the mean squared deviation of 112 times each weight from one. Train with AdamW for 240 updates. The reference term discourages a low-variance biased solution.

**Transfer.** On mice 11 and 12 (Rauby et al., ULMShare, Open-H-RF, CC BY 4.0), reuse the 48-frame protocol below with 14,336 proposals and six repeats per tile. The code checks all 96 mixture identities and probability constraints. The median inverse sum of squared weights is 86.8. Direct weighting improves over uniform on 15/16 tiles, and over projection on 5/16. Its error falls from .03263 to .02148 on mouse 12 and from .02062 to .02008 on mouse 11. Error of the repeat average equals mean error minus 5/6 of sample variance. Its increase relative to uniform flags a possible systematic error. References are finite chains without labelled identities. Times include sampling and estimation. We retrained the upstream models and recomputed the baselines, so values differ slightly from the archived run below.

[Weights, training history, times and tile scores](results/long_bridge/cover_law.json). Reuse g++ and the three mouse caches below.

```bash
export PYTHONPATH=src
python -m unittest discover -s tests -p test_cover_law.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m sbulm.cover_law ../mouse-cache
```

## Can all identity probabilities come from one distribution over tracks?

**A shared distribution over sampled path covers removes every observed probability violation.** For pairs at least eight frames apart it reduces squared error by 13.3% and repeat variance by 16.3% versus a longer raw chain, at 5.5% higher median CPU cost. It wins on 13 of 16 tiles. The signed network remains more accurate but can assign impossible probabilities.

![Long-range squared error per detection, repeat variance and median process time on each held-out mouse.](results/long_bridge/coherent_control.png)

| Estimator | Proposals | Error | Variance | CPU (ms) | Outside [0,1] | Exclusivity failures |
|---|---:|---:|---:|---:|---:|---:|
| Raw | 14,336 | .026799 | .024129 | — | 0 | 0 |
| Full endpoints | 14,336 | .023708 | .021122 | 27.04 | 0 | 20 |
| Signed | 14,336 | .016150 | .013713 | 31.55 | 4,997 | 1,101 |
| Clipped | 14,336 | .016128 | .013691 | — | 0 | 837 |
| Coherent | 14,336 | .017952 | .015321 | 37.88 | 0 | 0 |
| Extended full | 20,480 | .019863 | .017636 | 35.20 | 0 | 19 |
| Long raw | 23,040 | .020708 | .018296 | 35.91 | 0 | 0 |

**Construction.** Freeze the signed neural control trained on mouse 10 below. For each of 112 retained covers, form a binary vector H of same-track indicators for every forward-time pair. Two detections share a track if their terminal detection is the same. Minimize the squared distance between the neural estimates and the weighted sum of these vectors over the probability simplex. Use 80 accelerated projected gradient steps on the Gram matrix, dropping constant coordinates. Every iterate after projection gives a valid distribution. The code checks the full mixture identity on each of 96 runs and saves the optimization gap. The median inverse sum of squared weights is 51.9 of 112, a concentration diagnostic that ignores chain dependence.

**Evaluation.** Use six repeats on each of 16 measured 48-frame ULMShare tiles from mice 11 and 12 (Rauby et al., Open-H-RF, CC BY 4.0). Compare with the mean of two 131,072-proposal references started from MAP and singletons, discarding the first quarter. Sum squared errors and across-repeat variances over long pairs per detection, then average tiles. Count failures over all lags and repeats with tolerance 1e−8. Exclusivity fails when a detection's probabilities for one other frame sum above one. Times include sampling and estimation after graph setup. The projection preserves 78% of the signed control's variance reduction relative to raw sampling. It can introduce bias and cannot recover absent paths. These acquisitions have no annotated identities.

[Per-tile errors, times, constraints and weight diagnostics](results/long_bridge/coherent_control.json). Reuse the mouse caches and g++ setup below.

```bash
export PYTHONPATH=src
python -m unittest discover -s tests -p test_coherent_control.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m sbulm.coherent_control ../mouse-cache
```

## Can a neural control variate reduce identity error at similar cost?

**On 16 measured ULMShare tiles from two mice, a signed neural estimator reduces long-range squared error by 27.9% relative to a longer chain with full endpoint averaging.** It also reduces repeat variance by 30.3%. Most of this gain survives when the network sees only the temporal lag. Some signed estimates leave the probability interval.

![Error against reference chains, variance over six runs and median CPU time. Lag uses only temporal separation.](results/long_bridge/neural_control.png)

| Estimator | Long-pair error ↓ | Repeat variance ↓ | Median CPU (ms) | Outside [0,1] |
|---|---:|---:|---:|---:|
| Full endpoints | .023708 | .021122 | 29.36 | 0 |
| Extended full | .022385 | .019678 | 32.52 | 0 |
| Global coefficients | .019874 | .017315 | 32.82 | 2,787 |
| Lag network | .016351 | .013917 | 33.18 | 6,448 |
| Bounded neural mixture | .023707 | .021121 | 34.43 | 0 |
| Signed network | .016150 | .013713 | 33.00 | 4,997 |
| Clipped network | .016128 | .013691 | 33.02 | 0 |

**Invariant controls.** Let H indicate that two detections share a path and let Kᵢ integrate the outgoing edge of detection i given all other outgoing edges. The first control is the previous two-sided endpoint estimate minus H. The second sums KᵢH − H across all sources and divides by the positive frame separation. Each term has zero expectation under the target. For every candidate link the compiled pass updates all affected pairs of ancestors and descendants. Exact enumeration checks each conditional difference and the stationary mean. The Markov chain is unchanged.

**Learning.** On eight measured mouse 10 tiles, minimize variance across ten repeat chains per tile. A 12-unit hidden layer maps lag, reciprocal lag and endpoint ambiguity features to two coefficients. These depend only on the observed graph. Signed coefficients can extrapolate. The bounded variant uses a convex combination of raw, endpoint and all-link estimates. In the all-link average at most one ancestor per frame can affect a given pair. Changing the link of any other source leaves the indicator unchanged. Finite chains initialized at MAP can still have transient bias.

**Evaluation.** Freeze all fits. Reuse 14,336 proposals and the two long references per tile from the previous experiment. Extended full uses 16,640 proposals. Median CPU includes graph-dependent features, sampling and estimation, excluding common preprocessing and training. These are measured times. The signed network beats extended full on all 16 tiles at lags of eight frames or more. Errors for mice 11 and 12 are .01285 and .01945. This tests sampler accuracy on two acquisitions without annotated identities.

**Probability limits.** Of 1,210,056 forward-time pair estimates across all lags and repeats, 4,997 (0.413%) exceed the bounds by more than 1e−8. Clipping is a separate biased diagnostic. It does not impose global path consistency. Use the bounded estimator when per-pair probability bounds are essential.

[Weights and tile results](results/long_bridge/neural_control.json). Use g++ and the three mouse caches below (Rauby et al., Open-H-RF, CC BY 4.0).

```bash
export PYTHONPATH=src
python -m unittest discover -s tests -p test_neural_control.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m sbulm.neural_control ../mouse-cache
```

## Where is path averaging worth the computation?

**Conditioning one third of the endpoints by local Gini impurity reduces long-range Monte Carlo error by 9.5% on the same samples. It also beats a longer raw chain on 14 of 16 native IQ tiles at similar median cost.** With a compiled traversal, averaging at every endpoint gives the smallest error.

![Squared same-path error for all pairs and long pairs, followed by median total CPU time per tile and run](results/long_bridge/sparse_identity.png)

| Estimator | All pairs ↓ | Long pairs ↓ | Median CPU (ms) |
|---|---:|---:|---:|
| Raw | .05489 | .02680 | 29.49 |
| Random third | .05128 | .02583 | 30.57 |
| Neural third | .04748 | .02449 | 32.94 |
| Gini third | .04687 | .02426 | 31.08 |
| Full averaging | **.04408** | **.02371** | 32.48 |
| Extended raw | .05150 | .02554 | 31.39 |

**Selection.** In each direction rank detections using only the observed graph. Gini uses one minus the sum of squared local softmax probabilities including stop, before imposing exclusivity. Neural uses the previous ambiguity network, applying it also to the reversed graph. Random fixes a separate mask for each tile. At selected endpoints integrate the link over its feasible conditional distribution and follow the sampled path. At remaining endpoints use the realized link. Average both directions. The masks are fixed across states, preserving the target expectation. Enumeration checks the mixed estimator on a small graph.

**Controls.** Reuse the two ULMShare acquisitions, reference seeds and native tiles below. Six neural chains per tile start at MAP and save every 128 proposals. All estimators share 14,336 proposals. Extended raw continues the same random prefix to 16,000. The C++17 kernel computes only pair probabilities, and all arms include this traversal, mask setup and sampling. Shared graph construction, compilation and training are excluded. Compare CPU times within this run. They are measured costs without hard deadlines.

**Result.** Gini reduces the estimation component from 4.19 ms for full averaging to 2.97 ms and retains 82% of its long-range error reduction. The neural selector costs 4.69 ms. Gini improves all 16 tiles over raw and gives long-range errors .01917 and .02935 for mice 11 and 12. The reference measures agreement with long chains on two animals. True identities remain unobserved.

[Per-repeat results](results/long_bridge/sparse_identity.json). Arrays contain sampling ms, estimation ms, all-pair error and long-pair error, in order. Use the same three mouse caches as below (Rauby et al., Open-H-RF, CC BY 4.0) and g++.

```bash
export PYTHONPATH=src
python -m unittest discover -s tests -p test_sparse_identity.py
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m sbulm.sparse_identity ../mouse-cache
```

## Do the same detections belong to one trajectory?

**On measured IQ from two mice, two-sided Rao–Blackwellization reduces long-range marginal error by 13.1% for identical chain states. Spending a similar CPU budget on a longer chain gives lower error.** These comparisons measure Monte Carlo accuracy under the tracking model. The acquisitions have no identity labels.

![Squared same-path error across all lags and long lags, then long-range repeat variance](results/long_bridge/path_identity.png)

| Data | Tails | Neural | Forward RB | Two-sided RB | Longer neural chain |
|---|---:|---:|---:|---:|---:|
| Mouse 11 | .02801 | .02808 | .02565 | .02407 | .02106 |
| Mouse 12 | .06088 | .04681 | .04309 | .04101 | .03253 |
| Native pooled | .04445 | .03745 | .03437 | .03254 | .02680 |
| Hybrid | .06773 | .03920 | .03699 | .03609 | .02644 |

**Path probabilities.** For each detection, condition on all other outgoing links. Normalize over stopping and every available successor, then follow each possible successor through its entire sampled suffix. Accumulate the probability of reaching every later detection and of ending at each terminal detection. Repeat with all edges reversed and average the two estimates of same-path probability. Terminal probabilities use the forward pass only. This preserves dependencies along a path. Exhaustive enumeration checks both expectations on a small graph.

**Measured IQ.** Use the first 96 frames of two independent Open-H-RF ULMShare acquisitions (Rauby et al., CC BY 4.0). Fit on mouse 10 simulations. Mice 11 and 12 previously supplied phase snippets. Here the frozen detector processes the measured IQ after rank-three temporal clutter removal. Split each movie into two halves. From each half take four interior 16 × 16 tiles ranked by envelope contrast (99.7th percentile divided by median). No bubbles are injected. The 16 tiles share two animals and favor strong signals.

**Metric.** Sum squared deviations from the reference over pairs separated by at least eight frames, divide by detection count and average tiles equally. Start the two 131,072-proposal references from MAP and singletons, discard one quarter and save every 256 proposals. Their mutual discrepancy is .01268 on native data. Repeat short chains six times from MAP with 8,192 proposals and stride 128. Two-sided RB improves all 16 native tile averages, reducing repeat variance from .03423 to .02937 and all-lag error from .07899 to .06160. Forward averaging reduces terminal error from .02609 to .02128.

**Cost and labels.** Median CPU time for the combined diagnostic (raw plus both conditional passes) is 40.7 ms versus 39.9 ms for 14,336 proposals and raw path counting. This is a throughput check with shared random prefixes, without a strict time limit. On 16 new 48-frame hybrid movies with nine simulated bubbles, the long-range Brier score against known labels changes only from .046263 to .046237. The longer chain reaches .045649.

[Per-tile errors, variance and CPU times](results/long_bridge/path_identity.json). Use the three mouse caches below.

```bash
export PYTHONPATH=src
python -m unittest discover -s tests -p test_path_identity.py
python -m sbulm.path_identity ../mouse-cache
```

## Can conditional averaging improve tail swaps?

**Combining neural selection with Rao–Blackwellization (RB) reduces squared successor error by 53.6% at a 30 ms CPU target. The reduction reaches 56.3% on 48 new movies at fixed work.** This measures agreement with long reference chains. The Brier improvement against simulated identities is smaller.

![Marginal error and repeat variance by bubble count, followed by marginal error on fresh movies at fixed work](results/long_bridge/rao_tails.png)

| Kernel and estimator | Timed error ↓ | Timed variance ↓ | Fresh error ↓ | Fresh Brier ↓ |
|---|---:|---:|---:|---:|
| Tail swaps | .003682 | .003024 | .002953 | .16979 |
| Neural selection | .002612 | .002322 | .002235 | .16904 |
| Tail swaps + RB | .002075 | .001695 | .001583 | .16830 |
| Neural selection + RB | **.001708** | **.001522** | **.001290** | **.16803** |

**Transition.** Use the ambiguity predictor below to weight single-source Gibbs updates. Multiply the previous pair selector by the geometric mean of the two source weights, retaining a 10% uniform mixture. Scores depend only on the observed graph, so tail swaps keep their usual Metropolis ratio. Use swaps on 45% of steps. On 12 training movies, compare three scan powers and four averaging intervals with three repeats. The search selects power 1 and one sample every 64 proposals.

**Estimator.** At each saved state, for every detection i, normalize exp(link score) over stopping, its current successor and destinations free of other incoming links. Average those conditional probabilities instead of counting the realized links. The chain itself is unchanged. For the same saved neural states, repeat variance drops from .002612 to .001522. The exhaustive test verifies the expectation and the single-draw variance inequality on a small graph. Correlation between samples and finite stopping still matter.

**Timing.** On the previous 48 semi-synthetic movies, average six repeats per arm. Unaveraged controls record states every 32 steps. Include proposal setup and estimation, excluding common graph construction. Median CPU times span 30.06–30.15 ms. There were 20 setup overruns returning MAP in 1,152 runs, maximum total 241.92 ms. On the 39 movies without fallback the combined error is .001353 versus .002753 for tails. Across all movies the paired difference is −.001974 (95% movie bootstrap −.002991 to −.001125). The difference versus RB alone includes zero (−.000960 to +.000192).

**Replication.** Freeze the selected policy. Generate 48 fresh movies with the same two ULMShare phase sources, reconstruct two new 204,800-step references per movie and run 10,240 proposals six times. Both estimators use identical states sampled every 64 steps per chain. The combined method beats tails on 48/48 movies and RB alone on 39/48. Differences are −.001664 (−.001987 to −.001357) and −.000293 (−.000404 to −.000183). Bootstrap paired movie means 10,000 times with NumPy seed 71. Shared phase sources limit generalization to independent acquisitions.

[Training search, timed runs and replication](results/long_bridge/rao_tails.json). Reuse the three phase caches below. CPU-based selection can vary by machine.

```bash
export PYTHONPATH=src
python -m unittest discover -s tests -p test_rao_tails.py
python -m sbulm.rao_tails ../mouse-cache
```

## Which detections deserve a set of feasible alternatives?

**Learning where to construct the proposal set cuts squared marginal error by 55.5% relative to uniform construction. Tail swaps retain the lowest mean error.** Under the learned policy, 63.2% of menu requests offer multiple alternatives. The previous bridge offers multiple endpoint pairs on 3.9% of requests. The new alternatives include single links and stops, so those fractions refer to different moves.

![Successor marginal error, timed steps and Brier scores for each distinct bubble count](results/long_bridge/feasible_sets.png)

| Kernel | Steps per run | Squared marginal error ↓ | Brier ↓ |
|---|---:|---:|---:|
| Tails | 13493 | **.002529** | **.16691** |
| Previous joint bridge | 11523 | .002909 | .16766 |
| Uniform feasible sets | 10983 | .006469 | .17289 |
| Learned scan, Gibbs only | 13059 | .003445 | .16731 |
| Learned feasible sets | 10269 | .002878 | .16732 |

**Learning.** On the 12 mouse-10 training movies, regress each detection's reference Gini impurity (one minus the sum of squared successor probabilities) on graph scores and local competition. Use a two-layer network. Minimize actual squared marginal error at 30 ms over 18 combinations of scan exponent, partner weighting and menu frequency with three repeats. The selected policy raises predicted impurity plus .015 to power 1.5, weights swap partners and constructs menus on 10% of steps. Remaining steps are Gibbs updates using the same learned scan. The uniform control removes both learned preferences.

**Feasibility and correction.** Fix the scanned source and enumerate free destinations, stopping and feasible swaps with an occupied destination. Require two real links for a swap. For log target increment d, assign weight min(1, exp(d)) times a symmetric partner factor. Recompute the menu after the proposed move and accept with min(1, old total weight / new total weight). The scan probability depends only on the fixed graph. An exhaustive small-graph test checks forward and reverse flux, ownership and stop moves. The kernel is reversible at each step. CPU stopping need not preserve exact stationarity.

**Evaluation.** Five fresh repeats per arm on each of 48 semi-synthetic movies using ULMShare phase sources 11 and 12. Reuse the two long references below. Include proposal setup and exclude shared preprocessing. Mean CPU times range from 30.12 to 30.52 ms with a 119.76 ms maximum and one MAP fallback for Bridge. Learned minus Uniform is −.003591 (paired 95% movie bootstrap −.004414 to −.002821). Learned minus Tails is +.000349 (−.000159 to +.000895). Average repeats first, then resample 48 movies 10,000 times with NumPy seed 70. Shared phase sources and approximate references limit inference.

[Policy search and 1,200 timed runs](results/long_bridge/feasible_sets.json). Use the three phase caches below.

```bash
export PYTHONPATH=src
python -m unittest discover -s tests -p test_feasible_sets.py
python -m sbulm.feasible_sets ../mouse-cache
```

## Does joint endpoint and route selection improve sampling?

**Learning which bridge to take raises acceptance from 7.2% to 12.5% when a route exists. Tail swaps still give the most accurate successor probabilities in the same nominal time.** Only 641 of 15,326 learned attempts offered a choice between different endpoint pairs.

![Accepted blocks, squared successor error and proposal count by bubble count](results/long_bridge/joint_paths.png)

| Kernel | Blocks accepted / attempted | Steps per run | Squared marginal error ↓ | Brier ↓ |
|---|---:|---:|---:|---:|
| Tails | — | 8430 | .004021 | .16916 |
| Previous bridge | 680 / 123551 | 7156 | .004863 | .17114 |
| Uniform joint draw | 259 / 15837 | 7318 | .004557 | .16956 |
| Learned joint draw | 430 / 15326 | 7088 | .004878 | .17029 |
| Frequent learned draw | 1615 / 72863 | 4211 | .006590 | .17274 |

**Proposal.** Draw eight candidate pairs with replacement from a fixed graph-based selector and deduplicate. Trace four links from each start. The current paths determine the exits. Normalize one log-linear distribution over every feasible pair and nontrivial endpoint-preserving route in the list. Features describe the best alternative, route count, signed gain and number of switches. On 3,693 nonempty lists from 12 mouse-10 training movies, optimize expected accepted switches by summing length × min(q forward, exp(score change) × q reverse) over 9,962 actions with a quadratic penalty. The learned objective rewards motion, which need not minimize marginal error.

**Correction.** Keep the auxiliary list fixed and rebuild all alternatives after the move. Accept with min(1, exp(score change) × q reverse / q forward), using the same pair and switch mask for the inverse. The list law cancels. Tests check detailed balance even when another pair loses alternatives. This guarantees invariance per step. Finite CPU stopping and initialization can still bias estimates.

**Comparison.** Repeat four times on each of the 48 semi-synthetic movies below. Use the same two long reference chains, ULMShare phase sources 11 and 12 and 45% pair updates. Reserve 2.5% of pair attempts for eight-draw lists, 20% for Previous and Frequent. Uniform has 3,598 feasible attempts and Joint has 3,431. Joint minus Uniform error is +.000321 (paired 95% movie bootstrap −.000086 to +.000730). Joint minus Tails is +.000857 (+.000140 to +.001633). Average repeats first, then resample 48 movies 10,000 times with NumPy seed 69. The shared phase sources limit independence. Use within-run comparisons because throughput differs across machines. The 30 ms CPU target includes pair setup and excludes common preprocessing. Check every 32 steps. Mean times are 30.48–31.76 ms, maximum 128.64 ms. Five of 960 runs exhausted the budget in setup and returned MAP.

[Weights and all timed outcomes](results/long_bridge/joint_paths.json). Use the three phase caches below.

```bash
export PYTHONPATH=src
python -m unittest discover -s tests -p test_joint_paths.py
python -m sbulm.joint_paths ../mouse-cache
```

## Can a learned bridge exchange paths with fixed endpoints?

**The bridge accepts more blocks, yet tail swaps remain more accurate at 30 ms.** Across 48 semi-synthetic movies, the learned bridge accepts 1,123 of 248,775 attempts. A uniform draw over feasible alternatives already accounts for much of the gain over a fixed double cut.

![Accepted blocks, squared successor error against reference chains and Brier score against simulated labels](results/long_bridge/endpoint_paths.png)

| Kernel | Accepted blocks per run | Acceptance per attempt | Squared marginal error ↓ | Brier ↓ |
|---|---:|---:|---:|---:|
| Tuned tails | — | — | .002165 | .16618 |
| Fixed cut | .55 | .040% | .002216 | .16613 |
| Uniform feasible bridge | 4.84 | .371% | .002418 | .16620 |
| Learned bridge | 5.85 | .451% | .002474 | .16634 |

**Conditional law.** Trace four links from each selected source. Require disjoint paths and two real exits. Reassign paired detections at three intermediate layers. Each feasible route switches tracks at an even subset of the four boundaries, preserving both endpoints. A log-linear model weights the two-edge score change at each boundary. Fit its four coefficients by conditional maximum likelihood with a quadratic penalty on 3,330 eligible pilot states from 12 mouse-10 movies. The fitted weights (1.10, 1.04, 1.05, 1.03) lie close to the exact unit weights for this additive target. This small bridge enumerates at most seven alternatives.

**Correction.** Draw a different route, excluding the current one from the normalizer. The reverse law excludes the proposed route instead. Accept with min(1, exp(score change) × reverse probability / forward probability). The two unordered vertices at each layer and the graph-based source selector are unchanged. Tests check flux balance, endpoint preservation and forbidden moves. Only 10,236 attempts had an alternative and only 3,938 had more than one. Conditional on availability the acceptance rate is 10.97%. The fixed cut exchanges all three internal nodes at once and permits one stopping exit.

**Evaluation.** Reuse the two long references and held-out movies from the interval experiment below. Use 45% pair proposals with 20% of those reserved for blocks except in the tails control. Four fresh repeats per arm include proposal setup. Mean CPU times range from 30.05 to 30.23 ms with a 52.20 ms maximum and no MAP fallback. Relative to tails, bridge squared error increases by 14.3% (absolute paired difference +.000309, 95% movie bootstrap interval +.000038 to +.000614, 10,000 resamples with NumPy seed 68). MCMC reference error and simulated identities limit interpretation.

[Training weights and per-run outcomes](results/long_bridge/endpoint_paths.json). Use the three ULMShare phase caches below.

```bash
export PYTHONPATH=src
python -m unittest discover -s tests -p test_endpoint_paths.py
python -m sbulm.endpoint_paths ../mouse-cache
```

## Do internal segment exchanges improve the timed sampler?

**The best point estimate still comes from simple tail exchanges.** Swapping an entire internal segment in one move requires two compatible cuts. Only 14 of 288,317 attempts succeeded. A reversible sweep makes several local swaps in one transition much more often, yet it gives no clear improvement over the previous kernel.

![Errors against the MCMC reference and the simulated labels, with proposal counts at a common CPU budget](results/long_bridge/interval_moves.png)

| Kernel | Squared marginal error | Brier | Mean CPU (ms) | Multi-swap transitions per run |
|---|---:|---:|---:|---:|
| Previous learned tails | .002431 | .16677 | 30.07 | 0 |
| Tuned tails | .002318 | .16638 | 30.07 | 0 |
| Double cut | .003136 | .16710 | 30.34 | .058 |
| Reversible sweep | .002620 | .16682 | 30.21 | 23.15 |

**Moves.** Keep the path-cover density below and single-source Gibbs updates. Choose competing sources with the previous neural policy. A double cut traces two disjoint strings in the current state and swaps both entrance and exit links. Repeating the move with the same starts and length restores the original links. One Metropolis test accounts for all four score changes. In a separate exploratory variant prompted by poor pilot acceptance, follow two fixed MAP paths and apply successive Metropolis tail swaps. Choose the forward or reverse order with equal probability. Each product is the adjoint of the other, making their mixture reversible. The sweep can accept only part of the block.

**Optimization.** Minimize mean squared successor error directly at 30 ms over 12 new mouse-10 training movies, two repeats and 16 schedules per family. Search pair rate (.15 or .45), neural score exponent (.55 or 1), block fraction (.2 or .6) and length (2 or 4). The double cut selects (.45, .55, .2, 4), the sweep (.45, 1, .6, 4). Tuned tails disable blocks in the sweep schedule. Negative lengths in the results encode sweeps. CPU timing includes proposal setup and excludes shared preprocessing. Check every 32 proposals and return MAP if setup exhausts the budget. Four of 960 runs used that fallback. Maximum time was 83.41 ms.

**Evaluation.** Five repeats per arm on 48 new semi-synthetic movies using ULMShare phase snippets from mice 11 and 12. The two 204,800-step references below disagree by .000665. The sweep changes error by +.000189 versus previous tails (paired movie bootstrap 95% interval −.000257 to +.000539, 10,000 resamples, NumPy seed 67). Selection varies with hardware and timing. Neither score measures complete identity recovery.

[Schedules, training losses and timed runs](results/long_bridge/interval_moves.json). Reuse the mouse caches below.

```bash
export PYTHONPATH=src
python -m unittest discover -s tests -p test_interval_moves.py
python -m sbulm.interval_moves ../mouse-cache
```

## Can reversible moves recover association probabilities faster?

**At a 30 ms CPU budget, learned exchanges reduce squared marginal error by 54% relative to uniform exchanges.** The gain holds on 45 of 48 semi-synthetic movies. The improvement in the Brier score against simulated successors is smaller (3.1%, 33 of 48 movies).

![Successor error against long chains, Brier score against simulated labels and accepted exchanges for 6, 9 and 12 bubbles](results/long_bridge/reversible_tracks.png)

| Kernel | Squared marginal error ↓ | Successor Brier ↓ | Accepted swaps | Mean CPU (ms) |
|---|---:|---:|---:|---:|
| Single-source Gibbs | .007338 | .14277 | 0 | 30.08 |
| Gibbs + uniform swaps | .005975 | .14126 | 36 | 30.64 |
| Gibbs + learned swaps | .002735 | .13692 | 1,072 | 30.09 |

**Target and correction.** Score each disjoint path cover by the sum of frozen event logits plus two per link, with zero for stopping. Sample from the exponential of this score. Random-scan Gibbs can split, merge or reconnect tracks. The mixed kernels spend half their proposals swapping the tails of two sources competing for a common top-four destination. An MLP trained on 128 nine-bubble movies predicts mean acceptance across eight pilot Gibbs states. Mix its normalized weights with 10% uniform exploration. The pair law depends only on the fixed graph, so the reverse pair has the same probability. Accept with min(1, exp(score change)), rejecting forbidden edges. Small enumerated cases test detailed balance and empirical marginals. Reversibility applies to each fixed-step kernel. Finite, timed chains can still be biased.

**Protocol.** Use ULMShare mouse 10 phase snippets for training and mice 11 and 12 for testing, with simulated motion and lifetimes. Run three repeats from the same MAP per movie. Charge pair construction, scoring and histogram updates every 32 steps. Exclude offline training and shared detection, graph, adjacency and MAP work. Time checks at block boundaries allow overruns (maximum 99.76 ms for uniform, 30.91 ms for learned). Timing depends on hardware. Compare each successor distribution including stop to the mean of two 204,800-step chains, uniform from MAP and learned from singletons, dropping the first quarter. Their mean squared discrepancy is .000705. This reference remains approximate. Brier uses the restricted candidate graph and cannot establish full-track accuracy.

[Per-movie references, timings and move counts](results/long_bridge/reversible_tracks.json). Reuse the three mouse caches below.

```bash
export PYTHONPATH=src
python -m unittest discover -s tests -p test_reversible_tracks.py
python -m sbulm.reversible_tracks ../mouse-cache
```

## Can a learned transport preserve alternative track sets?

**Five rounds of stochastic track merging improve successor probabilities relative to a short Gibbs chain.** On 288 semi-synthetic movies, mean categorical Brier score drops from .1658 to .1453, and two draws disagree on 7.47% of successors versus 5.02%. The mean sample IDF1 rises from .6510 to .6595. These comparisons use equal numbers of retained samples, with no compute matching or claim of converged Gibbs sampling.

![Local probability scores, successor diversity and global identity recovery](results/long_bridge/merge_transport.png)

| Bubbles | Gibbs / transport Brier ↓ | Top-choice calibration error ↓ | Pairwise disagreement | Sample IDF1 ↑ |
|---:|---:|---:|---:|---:|
| 6 | .097 / .084 | .047 / .039 | 3.3 / 4.7% | .757 / .770 |
| 9 | .173 / .153 | .078 / .062 | 5.1 / 7.6% | .636 / .642 |
| 12 | .227 / .199 | .096 / .071 | 6.7 / 10.1% | .560 / .566 |

**Learned transport.** Start with one track per detection. Reveal a random subset of true successor choices during training. Learn the conditional law of the remaining links, including termination, using the frozen event network below, displacement, partial-track velocities and competing links. At inference each source chooses in one of five randomly assigned rounds. Rank proposals by their Gumbel-perturbed margin over stopping, enforcing at most one predecessor and one successor. Positive time increments guarantee paths. Each accepted merge decreases cardinality by one. The transport can only merge existing detections and cannot undo a merge.

**Calibration and diversity.** Reuse the same 320 training and 48 validation movies. Validation Brier selected temperature 0.6 from 0.6, 1 and 1.4 using eight draws. Evaluate 16 independent transports and 16 retained states from 64 Gibbs sweeps per test movie. Score detection successors within the original candidate graph, counting missing feasible successors as stops. Average ten-bin top-choice calibration error per movie. Disagreement measures the fraction of different choices across distinct draw pairs. Dependence along a short chain can depress this measure. The untempered transport (Raw) gives better aggregate Brier (.1439) and calibration error (.0459) but more fragmentation and lower IDF1 (.6296). At nine bubbles it returns 12.61 tracks versus 10.96 after temperature selection.

**Scope.** Held-out phase snippets come from ULMShare mice 11 and 12. Lifetimes, motion and image formation are simulated. The method approximates a distribution over feasible track sets. Neither full posterior calibration nor in-vivo identity accuracy follows from local scores.

[Movie-level metrics and validation temperatures](results/long_bridge/merge_transport.json). Use the three mouse caches below.

```bash
export PYTHONPATH=src
python -m unittest discover -s tests -p test_merge_transport.py
python -m sbulm.merge_transport ../mouse-cache
```

## Can learned birth and death scores reduce fragmentation?

**On the same 288 movies and detections, the new tracker improves global IDF1 and endpoint agreement at all three densities.** At nine bubbles, the increase in IDF1 is 0.023 (95% paired movie bootstrap interval 0.008–0.037, 10,000 resamples, NumPy seed 64). The two measured phase sources recur across movies. This interval describes movie variation conditional on those sources.

![Identity F1, endpoint agreement and track counts for the two path models](results/long_bridge/life_bridge.png)

| Distinct bubbles | IDF1 previous → joint | Endpoints linked | Mean tracks | Joint birth / death F1 |
|---:|---:|---:|---:|---:|
| 6 | .741 → .782 | 41.7 → 50.3% | 7.56 → 6.82 | .750 / .614 |
| 9 | .624 → .646 | 24.1 → 29.1% | 11.22 → 9.96 | .566 / .508 |
| 12 | .552 → .570 | 13.3 → 19.6% | 15.11 → 12.84 | .518 / .456 |

**Model.** Keep the five-frame detector. A shared network embeds seven-frame envelope patches around peaks and predicts birth and death logits. A second head scores continuations using these embeddings, displacement and IQ features. Train on the 320 nine-bubble movies below using incoming and outgoing categorical losses with a no-link option plus binary endpoint losses. Endpoints are defined on detectable tracks under the five-frame link limit. The method is offline and sees neither the population size nor encounter times.

**Sampling.** For a link from i to j the score is its continuation logit minus the death logit at i and birth logit at j, plus a bonus of 2 chosen on 48 validation movies. A path cover has mass proportional to the exponential of its summed scores. Report maximum-weight solutions above. Gibbs updates resample one successor among free destinations and termination. Each chain starts empty and retains six states from 24 random-order sweeps. Their mean IDF1 is .755, .635 and .555. These short runs establish neither mixing nor calibrated identity probabilities.

**Interpretation.** Removing the bonus gives .643 IDF1 but 12.09 tracks at nine bubbles. Endpoint recovery allows intermediate identity mistakes. The comparison changes both context and event modeling. The measured phase snippets come from ULMShare while trajectories, lifetimes and images remain synthetic.

[Movie-level metrics and validation sweep](results/long_bridge/life_bridge.json). Use the same three mouse caches and committed open_iq.json.

```bash
export PYTHONPATH=src
python -m unittest discover -s tests -p test_life_bridge.py
python -m sbulm.life_bridge ../mouse-cache
```

## Can a tracker recover identities without scheduled encounters?

**Fragmentation remains the main error.** With nine distinct bubbles over 48 frames the detector reaches F1 0.872. The global IQ solution returns 11.22 tracks on average and links the first and last visible detections of 24.1% of all bubbles. Relative phase improves IDF1 by 0.009 over an envelope control.

![Identity, event and endpoint scores as the population changes](results/long_bridge/open_iq.png)

| Distinct bubbles | Mean peak alive | Detection F1 | IDF1 envelope / IQ | IQ birth / death F1 | IQ endpoint link | Predicted tracks |
|---:|---:|---:|---:|---:|---:|---:|
| 6 | 4.51 | .926 | .735 / .741 | .631 / .519 | 41.7% | 7.56 |
| 9 | 6.31 | .872 | .615 / .624 | .463 / .443 | 24.1% | 11.22 |
| 12 | 8.08 | .836 | .540 / .552 | .432 / .355 | 13.3% | 15.11 |

**Semi-synthetic movies.** Each trajectory starts independently between frames −9 and 32, lasts 13–29 frames and leaves permanently. Direction, offset and curvature vary independently. Overlaps emerge from motion. The network receives neither the event schedule nor the population size. Train on 320 nine-bubble movies with ULMShare mouse 10 phase snippets. Use 48 separate movies from the same phase source for validation. For each count test on 48 new movies each from phase sources 11 and 12. Geometry, visibility and PSFs are simulated. No separate temporary dropout process is imposed.

**Stochastic bridge.** A five-frame convolutional detector produces subpixel peaks. Train a classifier for the next matched peak within five frames using distance, lag, confidence and amplitude, with or without relative phase. A single assignment solves a forward path cover. Every peak can terminate its path and every unclaimed peak starts a new one. After observing fragmentation we explored link bonuses 0–4. Validation IDF1 selected 4 for both models, at the edge of the search. The table uses deterministic solutions. Eight alternative solutions per movie perturb edge logits by logistic noise of scale 0.35. Their mean IDF1 is .736, .620 and .549. This approximate sampler has no posterior calibration guarantee.

**Metrics.** Match detections within 1.5 pixels, then maximize identity overlap globally. Birth and death F1 allow one frame of timing error on matched tracks and omit events clipped at the relevant movie boundary. Endpoint agreement allows intermediate mistakes. Per-frame absolute count errors average 0.33, 0.82 and 1.34. The exploratory results do not measure in-vivo tracking accuracy.

[Per-movie scores including unadjusted links](results/long_bridge/open_iq.json). Use the three mouse caches below.

```bash
export PYTHONPATH=src
python -m unittest discover -s tests -p test_open_iq.py
python -m sbulm.open_iq ../mouse-cache
```

## Can a bridge infer the number of bubbles and the paths?

**From IQ alone the network gets the count right in 634 of 640 matched movies. Tracking identity through all three encounters is harder.** The final F1 falls from .934 at two bubbles to .360 at six. We supply the four stage boundaries, withhold counts and coordinates, and allow each stage to rotate independently.

![Count, localization and endpoint identities across five counts and three imaging conditions](results/long_bridge/blind_iq.png)

| Bubbles | Count accuracy | Final F1 | Random phase F1 | True paths F1 | Wider PSF F1 |
|---|---:|---:|---:|---:|---:|
| 2 | 100% | .934 | .621 | .945 | .898 |
| 3 | 100% | .729 | .341 | .750 | .712 |
| 4 | 99.2% | .607 | .260 | .652 | .556 |
| 5 | 96.9% | .482 | .201 | .514 | .410 |
| 6 | 99.2% | .360 | .167 | .388 | .296 |

**Estimator.** A classifier predicts a distribution over counts 2–6 from the strongest envelope peaks per stage. At its mode, a shared patch network predicts eight 2D coordinates per peak. Complex samples along these inferred paths give transition scores. Normalize with 22 Sinkhorn iterations and repair missing mass. Decompose each balanced matrix into at most n² weighted bijections and sample independent transitions to form entire identity paths. This preserves first-order transition probabilities up to numerical tolerance. The approximate joint law depends on the decomposition. No permutation enumeration is required. The endpoint decision maximizes expected correct assignments by linear assignment.

**Evaluation.** Train on 320 movies per count using resampled ULMShare phase from mouse 10. Test on 64 per count each from sources 11 and 12. Each movie has 32 frames with one random bubble hidden for 2–6 frames at each encounter. Match inferred tracklets to truth by spatial RMSE only for scoring, accepting at most 1.5 pixels. Endpoint F1 is twice the correctly linked count divided by predicted plus true count. A missing or poorly localized endpoint cannot score. The oracle supplies paths and count to the same association head. Frame phase rotation preserves envelopes. This metric and training count range differ from the earlier experiment.

**Limits.** A wider PSF lowers count accuracy to 91.3% and mean final F1 from .622 to .574. In a separate equal-strength control F1 is .605, reducing the contribution of stable amplitude cues. The radial simulator randomizes orientations, drift, radius and curvature. Encounter timing, the count range and the assumption of a constant underlying population remain fixed. These tests use measured phase snippets with simulated motion.

[Movie-level metrics and training history](results/long_bridge/blind_iq.json). Use the three mouse caches below.

```bash
export PYTHONPATH=src
python -m unittest discover -s tests -p test_blind_iq.py
python -m sbulm.blind_iq ../mouse-cache
```

## How long does IQ preserve identity through repeated overlaps?

**After three encounters, four-bubble accuracy falls from 80.4% per encounter to 56.3% end to end.** The same network also handles five and six bubbles, unseen during training. At six its probability estimates become overconfident.

![Local and final identity accuracy and final Brier. Shading indicates unseen counts.](results/long_bridge/set_iq_bridge.png)

| Bubbles | One encounter | End to end | Random phase, end to end | All absent, end to end | Final Brier / uniform |
|---|---:|---:|---:|---:|---:|
| 2 | 94.4% | 86.3% | 46.5% | 72.7% | .182 / .500 |
| 3 | 88.7% | 73.0% | 33.7% | 59.6% | .331 / .667 |
| 4 | 80.4% | 56.3% | 23.9% | 46.3% | .523 / .750 |
| 5 | 66.7% | 42.1% | 19.1% | 37.3% | .677 / .800 |
| 6 | 51.5% | 27.2% | 16.3% | 29.4% | .824 / .833 |

**Bridge.** Render 32 coherent IQ frames with jittered radial paths, shared drift and a fresh random permutation at each encounter. A temporal convolution estimates coordinates and visibility from nine matched filters per arm. A shared network scores incoming and outgoing arms using complex products across the encounter. Normalize the sum of pair scores over all permutations. Draw entire identity paths by sampling and composing the three bijections. Exact marginalization within this factorization gives final probabilities by matrix multiplication. Training includes permutation likelihood, final Brier, visibility and localization losses. Enumeration costs grow factorially.

**Protocol.** Train on 480 simulated movies per count from two through four, using phase snippets from mouse 10. Test on 128 new movies each from phase sources 11 and 12 per count, with matched geometry and noise across conditions. One random bubble disappears for 2, 4 or 6 frames at each encounter. This can reveal identity through the pattern of missing echoes. We therefore also remove every bubble for the central two frames or keep all visible. At four bubbles final accuracy without gaps is 50.5%. Independent random frame rotations preserve envelopes. Scores use initial arm identity and multiclass Brier summed across alternatives. The binary score in the earlier pair experiment uses a different convention.

**Limits.** With six bubbles mean maximum probability is 37.8% versus 27.2% accuracy. The 95% movie bootstrap interval for Brier is [.806, .842] (10,000 resamples, seed 61), spanning uniform. Visible and hidden coordinate RMSEs rise from .223 and .301 pixels at two bubbles to .409 and .481 at six. Count, nominal arm geometry and event timing are supplied. These are controlled simulations with resampled ULMShare phase, without in-vivo identity truth.

[Per-movie scores and training history](results/long_bridge/set_iq_bridge.json). Use the three mouse caches described below.

```bash
export PYTHONPATH=src
python -m unittest discover -s tests -p test_set_iq_bridge.py
python -m sbulm.set_iq_bridge ../mouse-cache
```

## Which bubble exits on the right when the echoes overlap?

**Phase helps identify the outgoing bubble. Localization at the crossing barely changes.** We learn positions, coordinate uncertainties and a binary identity distribution from twelve 16 × 16 images. A trajectory draw samples one permutation for the entire second half and Gaussian coordinate errors. A temporal network localizes on envelopes. Its predicted spots sample the complex field differentiably for the association head.

![Yellow crosses show true centers and cyan circles show estimates above the held-out scores](results/long_bridge/overlap_posterior.png)

| Imaging conditions | Input | Correct ID | Binary Brier | Overlap RMSE (px) | Final ID-aware RMSE (px) |
|---|---|---:|---:|---:|---:|
| Matched | Envelope | 50.4% | .250 | .265 | 5.23 |
| Matched | IQ | 87.2% | .087 | .268 | 2.73 |
| Matched | Random frame phase | 49.0% | .339 | .268 | 5.24 |
| Wider PSF and more noise | Envelope | 52.8% | .251 | .745 | 5.61 |
| Wider PSF and more noise | IQ | 85.0% | .113 | .865 | 3.40 |
| Wider PSF and more noise | Random frame phase | 50.9% | .356 | .865 | 5.89 |

**Controlled ambiguity.** We coherently add two equal-strength Gaussian spots before adding complex noise. Crossing and turning have identical unordered geometry. Identity is balanced and the midpoint is fixed. Train on 3,072 simulated encounters using resampled phase increments from ULMShare mouse 10 as below. Test on 512 encounters each with increments from mice 11 and 12, repeating the same scenes under imaging shift. The negative control rotates each IQ frame independently without changing its envelope. Scores average the two source-specific metrics. Overlap uses frames 6 and 7 in lateral order. Final errors use the most probable association.

**Limits.** Nominal 80% IQ coordinate coverage falls from 84.0% to 53.6% under shift. These selected phase snippets are independent of simulated motion. The test assumes two visible bubbles throughout and provides no in-vivo identity labels. The longer multi-bubble benchmark below remains separate.

[Probabilities, labels and training histories](results/long_bridge/overlap_posterior.json). Use the three mouse caches described below.

```bash
export PYTHONPATH=src
python -m unittest discover -s tests -p test_overlap_posterior.py
python -m sbulm.overlap_posterior ../mouse-cache
```

## Can measured IQ phase help after repeated crossings and gaps?

**With sixteen bubbles, initial identity accuracy rises from 34.0% to 46.1% on 618 returns after repeated events.** We combine measured phase increments with simulated trajectories. These scores describe a semi-synthetic test.

![Whole-trajectory first-frame Brier by gap and initial identity accuracy after repeated events](results/long_bridge/coherent_paths.png)

| Bubbles | Evidence | Brier ↓ | Top-1 | Repeated-event Brier ↓ | Repeated-event top-1 |
|---|---|---:|---:|---:|---:|
| 8 | Positions | 0.474 | 70.7% | 0.693 | 55.0% |
| 8 | Positions + phase | 0.431 | 75.2% | 0.647 | 62.2% |
| 8 | Shuffled phase | 0.898 | 36.9% | 1.030 | 25.2% |
| 16 | Positions | 0.732 | 42.4% | 0.824 | 34.0% |
| 16 | Positions + phase | 0.668 | 54.9% | 0.789 | 46.1% |
| 16 | Shuffled phase | 1.024 | 20.5% | 1.067 | 13.3% |

**Phase model.** Extract envelope-linked snippets from 96 beamformed frames per mouse in [Open-H-RF ULMShare](https://huggingface.co/datasets/nvidia/Open-H-RF/tree/main/ulmshare) (Rauby et al., CC BY 4.0). Join snippets by rotating their first phase to the preceding endpoint and add 0.22 rad Gaussian noise. Learn von Mises transition factors at lags 1–4 from resampled snippets of mouse 10 (205 tracklets). At inference add the phase log likelihood to the learned Gaussian path model. Invisible positions remain analytically marginalized. IQ phase links the last and first visible detections across a gap.

**Evaluation.** Reuse the same 20 simulated 128-frame movies, alternating phase sources 11 and 12 (179 and 563 tracklets). Initial phase is random. The link model receives visible observations only. Shuffle phases within each frame as a negative control. Use identical budgets across arms, six chains with 600 warm-up sweeps and 200 draws spaced two sweeps apart. This budget differs from the longer run below. The first two metrics cover all 420 and 840 returns. The last two cover 222 and 618 returns with at least two disappearances including the current gap and two earlier near crossings. Count a reversal of lateral order between jointly visible detections within 0.18 simulation units at either endpoint, spacing events at least three frames apart.

**Limits.** Phase improves first-frame Brier in six of ten movies at eight bubbles and eight of ten at sixteen. For the latter, the mean difference is −0.064, with a paired movie bootstrap interval of −0.123 to +0.009 (10,000 resamples, seed 59). Phase snippets are selected for trackability and assigned independently of the simulated motion. Overlapping acoustic signals and true in-vivo identity are untested. The shuffled result shows the cost of an unreliable phase model.

[Transition parameters and per-return scores](results/long_bridge/coherent_paths.json). Requires g++ with C++17 and the experimental dependencies. Cache the three beamformed files before running.

```bash
export PYTHONPATH=src
mkdir -p ../mouse-cache
python -m sbulm.mouse_iq ../mouse-cache
python -c 'from pathlib import Path; import numpy as np; from sbulm.mouse_iq import SIZES, read; SIZES[12]=178547026909; p=Path("../mouse-cache"); np.save(p/"iq12.npy",read(12,p))'
python -m unittest discover -s tests -p test_coherent_paths.py
python -m sbulm.coherent_paths ../mouse-cache
```

## Do joint draws preserve identity across repeated gaps?

**On 16-bubble movies, first-frame identity Brier falls from 0.814 with local bridges to 0.734 with whole paths. Independently recombining segments of the same draws gives 0.731.** This control leaves little evidence for a specific benefit of retaining dependence across gap boundaries at this density.

![Brier against initial labels by successive disappearance on the same movies](results/long_bridge/sequence_bridge.png)

| Bubbles | Interpolation ↓ | Local bridge ↓ | Recombined ↓ | Joint ↓ | Joint top-1 |
|---|---:|---:|---:|---:|---:|
| 8 | 0.466 | 0.605 | 0.477 | 0.465 | 69.0% |
| 16 | 0.919 | 0.814 | 0.731 | 0.734 | 41.3% |

**Global model.** Learn an initial conditional step and a second-order Gaussian transition from 64 labelled simulations. Marginalize invisible coordinates analytically and retain a common assignment over all 128 frames. Each blocked Gibbs update chooses two tracks and samples their entire set of switches by forward filtering and backward sampling. For a gap, sum over eight incoming switch configurations for each outgoing switch. This allows assignments on both sides to change together. The earlier conditional Gaussian sampler can reconstruct the interior of a missing path given its flanks.

**Paired comparison.** Replay all 20 test movies from the local benchmark below (21 gaps each, 1,260 returns). Labels select return sites for scoring only. Joint Brier improves over the local bridge on nine of ten movies at each size. The recombined control multiplies marginal transitions between successive returns from the same chain, removing cross-segment dependence. At eight bubbles the joint advantage over interpolation is only 0.0015. At sixteen, final-gap top-1 falls to 10%. The local return Brier against the most recent complete frame is 0.016 and 0.092.

**Limits and checks.** Fixed population and known 1–3-frame gaps. Visible tracklets within a gap use nearest assignment. Ten chains each use 1,200 warm-up sweeps and 400 retained draws spaced three sweeps apart. Mean total variation between chain halves is 0.020 and 0.071 on returning detections. Finite-chain error remains. Mean wall time excluding compilation is 1.85 and 3.94 s per movie on this CPU. A two-bubble unit test compares the full joint law against dense Gaussian integration and enumeration across two gaps.

[Parameters, timings and per-return distributions](results/long_bridge/sequence_bridge.json). Requires g++ with C++17 and the previous benchmark JSON.

```bash
PYTHONPATH=src python -m unittest discover -s tests -p test_sequence_bridge.py
PYTHONPATH=src python -m sbulm.sequence_bridge
```

## Can a learned bridge reconnect tracks after a disappearance?

**At 16 bubbles the bridge identifies 90.4% of returning detections locally, up from 76.8% with interpolation.** Local Brier improves on all ten new movies at that density. First-frame identity is harder to preserve. At eight bubbles it gets worse on seven of ten movies despite better local performance on average.

![Brier and accuracy at each gap, with the separate Brier score against first-frame labels](results/long_bridge/missing_bridge.png)

| Bubbles | Method | Local Brier ↓ | Top-1 ↑ | First-frame Brier ↓ |
|---|---|---:|---:|---:|
| 8 | Previous interpolation | 0.101 | 93.6% | 0.466 |
| 8 | Random walk | 0.186 | 85.2% | 0.745 |
| 8 | Learned bridge | 0.045 | 97.6% | 0.605 |
| 16 | Previous interpolation | 0.386 | 76.8% | 0.919 |
| 16 | Random walk | 0.408 | 67.4% | 0.894 |
| 16 | Learned bridge | 0.157 | 90.4% | 0.814 |

**Learning and integration.** Fit a second-order Gaussian transition on 64 labelled synthetic movies. Each coordinate has conditional mean 1.767 times the last position minus 0.786 times the penultimate position and innovation SD 0.0666. The block likelihood for a missing track integrates out every intermediate coordinate analytically. The code also exposes the conditional Gaussian bridge and a path sampler. A random walk uses the same marginalization with zero velocity persistence.

**Identity uncertainty.** Given two frames on either side, assign incoming detections jointly to visible intermediate tracklets or absent slots and to outgoing detections. Short tracklets and the flank pairings use minimum-distance matching. Eight chains resample disjoint pairs over the four local permutation choices, retaining 128 draws after 240 warm-up sweeps per chain. Mean split-chain TV is 0.006 at eight bubbles and 0.023 at sixteen. These marginals are approximate. We use future observations, a fixed bubble count and known gap windows.

**Evaluation.** Ten new 128-frame simulations per size yield 420 and 840 returns. One quarter of bubbles disappear together for 1–3 frames every six frames. Local identity refers to the last complete frame before the gap. Ground truth selects the returning detections for scoring only. The previous method uses the frozen 12-draw, 24-sweep setting below. For first-frame identity, compose bridge marginals with the previous sampler's empirical transitions between complete frames outside gaps. This approximation can lose dependence across blocks. The old completed-data sampler still contributes to that global diagnostic. No measured IQ is used.

[Per-return probability vectors and scores](results/long_bridge/missing_bridge.json). The rows field contains the new test movies. The previous field separately replays the ten earlier movies. Requires the checked-in crowd transport weights and g++.

```bash
PYTHONPATH=src python -m unittest discover -s tests -p test_missing_bridge.py
PYTHONPATH=src python -m sbulm.missing_bridge
```

## Can a cheaper transport survive missed detections?

**A smaller draw budget saves 30% of inference time on average. Identity recovery after gaps remains difficult.** We freeze the equivariant weights below and select the draw count, number of correction sweeps and proposal temperature by minimizing visible marginal TV plus 0.005 times CPU milliseconds per movie. This penalty is a user-adjustable computational trade-off. All 18 settings are compared on eight fresh, complete 32-frame validation movies. The selected setting uses 12 draws, 24 paired sweeps and temperature 0.65. With zero cost penalty the winner uses 32 draws, 24 sweeps and temperature 1.15.

![128-frame paired tests with and without gaps, comparing visible marginal errors, CPU time and ground-truth Brier scores](results/long_bridge/gap_budget.png)

| 128-frame method | TV to MCMC ↓ | ms/movie ↓ | TV + cost ↓ | Return Brier, 8 ↓ | Return Brier, 16 ↓ |
|---|---:|---:|---:|---:|---:|
| Gibbs 16 | 0.340 | 91.3 | 0.797 | 0.630 | 0.896 |
| Previous shared + 8 | 0.275 | 84.3 | 0.697 | 0.625 | 0.942 |
| Selected shared + 24 | 0.264 | 59.0 | 0.559 | 0.621 | 0.957 |
| Gibbs 64 | 0.162 | 210.6 | 1.215 | 0.570 | 0.881 |

**Paired stress test.** Replay five independent movies each at 8 and 16 bubbles both intact and with gaps. Hide a random quarter of bubbles for 1–3 frames every six frames. Infer unmatched endpoints with minimum squared-distance assignment and interpolate before inference. All methods use the same completion. No hidden coordinates or identities are used to impute. This is a fixed-count model with deterministic imputation. It does not integrate over possible missing paths or model births and deaths.

**Two references.** TV compares initial-identity marginals at visible detections against six chains on the completed data (1,600 burn-in, 192 retained every 14 sweeps per chain). Split-chain TV averages 0.091 on 16-bubble movies with gaps. The multiclass Brier score instead uses the simulated identities. The last two columns evaluate only the first visible frame after each gap (210 and 420 returns). At 16 bubbles with gaps the selected schedule reaches TV 0.383 versus 0.382 for the previous shared method and raises visible Brier from 0.876 to 0.881. The average cost gain does not solve re-identification.

[Validation grid, selected schedules and per-movie results](results/long_bridge/gap_budget.json). Recorded timings include completion and marginal estimation. Selection can change across machines. The benchmark reads the previous checked-in weights and compiles the paired sampler with g++.

```bash
PYTHONPATH=src python -m unittest discover -s tests -p test_gap_budget.py
PYTHONPATH=src python -m sbulm.gap_budget
```

## Can one transport handle different bubble counts?

**Sharing the network computation across draws is useful at low cost.** On 16 bubbles the shared proposal plus eight paired Gibbs sweeps reaches identity TV 0.261 at 23.8 ms per movie. Sixteen Gibbs sweeps from displacement draws reach 0.404 at 23.6 ms. With more computation, 64 sweeps achieve 0.128. The reference itself has appreciable uncertainty.

![Identity and link total variation, split-chain discrepancies and CPU costs](results/long_bridge/crowd_transport.png)

| Mean identity TV ↓ | 8 bubbles | 12, unseen size | 16 bubbles |
|---|---:|---:|---:|
| Initial draws | 0.450 | 0.544 | 0.604 |
| Gibbs 16 | 0.092 | 0.254 | 0.404 |
| Four-step flow | 0.145 | 0.171 | 0.296 |
| Flow + 8 sweeps | 0.063 | 0.105 | 0.211 |
| Shared proposal + 8 sweeps | 0.069 | 0.125 | 0.261 |
| Gibbs 64 | 0.038 | 0.061 | 0.128 |
| Disagreement between reference halves | 0.009 | 0.014 | 0.037 |

**Teacher.** Keep the displacement and acceleration penalties of the small exact benchmark. At each sweep randomly pair paths and resample each pair's entire switch sequence by two-state forward filtering and backward sampling, conditional on the two detections at each frame. The update preserves this posterior. Fit on 22 synthetic movies each at 8 and 16 bubbles, with four chains per movie (300 burn-in sweeps, 128 draws every five sweeps per chain).

**Student.** A shared edge network uses displacement, row/column scaling, velocity changes from both soft and current assignments, the current link and interpolation time. Train with row and column cross entropy on links interpolated between noisy distance assignments and teacher samples. The four parallel steps perturb edge scores with Gumbel noise and solve a linear assignment at each boundary, replacing a whole link with probability 1/(4−j). This is an approximate proposal. The shared variant performs three deterministic refinements and branches at the last assignment. The score network is equivariant to independent detection permutations at each frame. Perturbed assignment is equivariant in distribution.

**Evaluation.** Compare 32 paths with eight reference chains (3,000 burn-in, 384 retained every 20 sweeps per chain) on ten fresh 24-frame movies per size. TV averages half the L1 distance between identity marginals over frames and bubbles. Reference sampling takes 0.73–1.52 CPU seconds per movie. The maximum four-chain versus four-chain TV is 0.142 at 16 bubbles. Agreement does not guarantee mixing. All detections are visible and synthetic. No measured IQ is used here.

Shared + 8 beats Gibbs 16 in 28/30 movies. Mean CPU times for the two methods are 10.4/9.6, 22.0/15.6 and 23.8/23.6 ms at 8, 12 and 16 bubbles. These are recorded timings, not enforced deadlines. Training targets and fitting cost another 2.42 and 4.23 CPU seconds offline.

[Weights, per-movie timings and diagnostics](results/long_bridge/crowd_transport.json). The paired sampler requires g++ with C++17.

```bash
PYTHONPATH=src python -m unittest discover -s tests -p test_crowd_transport.py
PYTHONPATH=src python -m sbulm.crowd_transport
```

## Can a learned transport amortize trajectory sampling?

**The student learns local associations well. It is still slower than direct sampling on this small problem.** A synthetic sequence has four fully visible bubbles and 24 possible bijections at every boundary. Composing these permutations yields entire paths. The target penalizes displacement and changes in displacement with Gaussian scales 0.16 and 0.096. We can therefore draw exactly from this particular posterior by forward filtering and backward sampling.

![Identity and adjacent-link total variation with CPU costs on 32 frames](results/long_bridge/transport_teacher.png)

| 32 paths per movie | Identity TV ↓ | Adjacent-link TV ↓ | CPU ms/movie |
|---|---:|---:|---:|
| Independent displacement links | 0.2210 | 0.10981 | 0.03 |
| Two Gibbs sweeps | 0.0168 | 0.01296 | 3.17 |
| Two rounds of local messages | 0.0327 | 0.00966 | 2.30 |
| One learned step | 0.0461 | 0.01292 | 8.03 |
| Four learned steps | 0.0270 | 0.00875 | 18.71 |
| Four steps + one Gibbs sweep | 0.0183 | 0.00727 | 16.87 |
| Direct posterior draws | 0.0139 | 0.00714 | 2.02 |

**Training.** Generate 256 teacher paths per training movie (192 movies of 32 frames). At time t, independently switch each whole link from a displacement draw to the teacher with probability t. Train a shared classifier to recover teacher endpoints from two rounds of local messages, current links, neighbour conditionals and time. At step j = 0,…,3 sample new endpoints in parallel and replace links with probability 1/(4−j). An optional even/odd Gibbs sweep preserves the target distribution. One sweep cannot guarantee convergence from an approximate draw.

**Audit.** Compare empirical marginals with 4,096 independent reference paths per held-out movie (64 movies). Total variation (TV) averages half the L1 distance over identities and frames or adjacent permutation pairs. Repeat reference identity TV is 0.00188. CPU times exclude common factor construction and vary across runs. Reference generation takes 113 ms/movie, training data 1.34 s and fitting 4.32 s. The cheaper 32-draw exact control rules out a speed advantage here.

On 16 fresh 128-frame movies with frozen weights and 2,048 reference paths, identity TV goes from 0.4346 to 0.0970 and then 0.0497 after correction. Two Gibbs sweeps reach 0.0508 and direct draws 0.0502. This tests length transfer only. Missing observations, measured IQ and larger bubble counts remain separate benchmarks.

[Weights, training loss and scores](results/long_bridge/transport_teacher.json)

```bash
PYTHONPATH=src python -m unittest discover -s tests -p test_transport_teacher.py
PYTHONPATH=src python -m sbulm.transport_teacher
```

## Can each movie choose its own correction schedule?

**Keep the six-path, five-sweep rule.** A sequence policy reduces a proxy for computation, yet gives higher Brier error and takes longer in a separate grouped execution. Shuffling its assignments across movies gives almost the same mean error.

![Counts of selected actions, Brier per IQ source and policy minus fixed errors by movie](results/long_bridge/sequence_policy.png)

| Schedule | Visible identity Brier ↓ | Accuracy | Final frame Brier ↓ | Work proxy ↓ |
|---|---:|---:|---:|---:|
| Previous, six paths and five sweeps | 0.3344 | 77.3% | 0.5420 | 36.0 |
| Fixed choice on training data, eight paths and four sweeps | 0.3439 | 76.1% | 0.5473 | 40.0 |
| Sequence policy | 0.3560 | 75.4% | 0.5573 | 30.4 |

**Training.** Retain 24 forward particles. Estimate the excess Brier risk of each of 20 actions by ridge regression on 18 semi-synthetic movies from measured IQ phase sources 10–12. Features are the proportion of nearby detections, the missing fraction, the ambiguity of consecutive nearest links and the resampling frequency. Choose 4, 6 or 8 backward particles, 2 or 4 quartets at each boundary, and a stopping count from 3 up to 7, 5 or 4 sweeps respectively. Stopping is planned once per movie after filtering. The objective adds 0.0007 times m[1+n(0.5+q/8)] for m paths, n sweeps and q quartets. The proxy splits per-sweep effort equally between state recursion and updating all four blocks.

**Correction.** In focused mode, choose the two disjoint quartets with the largest summed affinities under the previous partition model. The score is invariant to relabelling prefix rows. Draw the within-quartet assignments from their conditional distribution and leave other columns untouched. Retain the previous 0.60, 0.25, 0.15 marginal weights. The policy changes computational allocation. Finite-run marginals still depend on initialization.

**Held-out action table.** Score 36 movies from phase sources 14–19 with 16 bubbles over 128 frames. The policy uses four backward paths on 21 movies and eight on 15. Seven use focused corrections. It beats the previous rule on 12 of 36 movies. Reassigning the same actions at random across movies 2,000 times gives mean Brier 0.3568 with standard deviation 0.0064. The learned assignment gives little evidence of better targeting. The work proxy omits batching and ranking overhead.

**Execution check.** With fresh sampling seeds, execute only the chosen actions, grouping identical decisions within each six-movie batch. The previous rule gives 0.3471 and the policy 0.3511. Measured CPU times average 12.14 and 14.99 seconds per batch after filtering. Timing includes grouping, generation and pooling on one thread per process. Other experiments ran concurrently. These absolute times are machine dependent and separate from the earlier deadline experiment.

[Code](src/sbulm/sequence_policy.py) · [Tests](tests/test_sequence_policy.py) · [Fitted policy, action outcomes and grouped runs](results/long_bridge/sequence_policy.json)

Reuse the same bridge and measured phase caches. Intermediate action tables are written to the cache.

```bash
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m sbulm.sequence_policy ../mouse-cache
python -m unittest discover -s tests -p test_sequence_policy.py
```

## How should we spend the time after particle filtering?

**Six backward trajectories with more correction sweeps and learned pooling reduce the six-second Brier score from 0.4487 to 0.3424 on this run.** The filter still uses 24 particles. At two sweeps the wider backward sample retains an advantage.

![Training risk, held-out Brier by deadline and paired Brier changes at six seconds](results/long_bridge/timed_risk.png)

| Backward estimator | Brier at 4 s | 5 s | 6 s | Accuracy at 6 s |
|---|---:|---:|---:|---:|
| 24 paths, latest | 0.6939 | 0.4550 | 0.4487 | 70.3% |
| 6 paths, latest | 0.3596 | 0.3510 | 0.3633 | 75.9% |
| 6 paths, learned pooling | 0.3422 | 0.3366 | 0.3424 | 77.2% |

**Learning.** Freeze the bridge and quartet update. On 18 semi-synthetic movies with measured ULMShare phase sources 10–12, minimize the mean visible identity Brier score over three CPU deadlines, excluding the initial anchor. Search 6, 12 and 24 backward paths and simplex weights in 0.05 steps for the three latest marginal estimates. Repeat the earliest available estimate if needed. The residual Gram matrix gives the exact quadratic loss for each candidate on the observed checkpoints. The selected weights are 0.60, 0.25 and 0.15 from newest to oldest. The learned quantity is the sampling schedule and estimator. The transition law stays fixed.

**Evaluation.** Use 36 held-out movies from sources 14–19, each with 16 bubbles over 128 frames. One thread serves each batch of six movies. Count backward drawing, completed reverse sweeps and marginal accumulation after the shared filter. Apply scoring and the final three-term combination offline. At six seconds, 24 paths complete 1, 0, 1, 1, 1 and 2 sweeps, versus 5, 6, 6, 7, 6 and 7 for six paths. The learned estimator improves 27/36 movies against 24 paths and 30/36 against the latest six-path estimate. At the final frame alone, Brier falls from 0.668 to 0.550.

**Timing sensitivity.** One baseline batch misses the first sweep. The archived six-second baseline was 0.3721 in an earlier run. To separate timing from estimation, a second pass fixes the number of sweeps using the same seeds. Two sweeps give 0.3514 with 24 paths (6.56 s on average) and 0.3693 with six (2.01 s). Five sweeps with six paths give 0.3477 before pooling and 0.3344 after pooling (4.14 s). Hardware and runtime affect the deadline scores and can change the fitted policy. The labels here are simulated. The Brier loss measures association prediction against those labels, without an exact posterior on the long sequences.

[Code](src/sbulm/timed_risk.py) · [Tests](tests/test_timed_risk.py) · [Training grid, timings and movie scores](results/long_bridge/timed_risk.json)

Reuse the same bridge weights, motion model and measured phase caches.

```bash
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m sbulm.timed_risk ../mouse-cache
python -m unittest discover -s tests -p test_timed_risk.py
```

## Do learned changes of identity pay off at a CPU deadline?

**Learning the backward transition increases the number of changed visible labels by 32% after Metropolis correction. Direct backward sampling still gives the best identity score at the deadline.** The extra changes have little impact after one common reverse sweep.

![Visible label changes and identity Brier scores at a fixed sweep count and a six-second CPU deadline](results/long_bridge/learned_backward.png)

| Backward rule | Changed labels per boundary | Exact-case TV | Brier after one sweep | Brier at deadline | Accuracy at deadline |
|---|---:|---:|---:|---:|---:|
| Direct conditional draw | 0.318 | 0.197 | 0.4015 | 0.3721 | 73.2% |
| Learned proposal alone | 0.810 | 0.488 | 0.4028 | 0.4028 | 69.7% |
| Learned + MH | 0.420 | 0.193 | 0.4021 | 0.3927 | 71.6% |

**Learning.** Freeze the previous 24-particle filter. For each selected suffix, let p be its backward categorical distribution over prefixes with matching noise. Starting from the stored parent i, propose j with logit β log p(j) + a 1[d>0] + b log(1+d), where d counts disagreements on visible labels between i and j at the preceding frame. On 18 simulated movies from phase sources 10–12, maximize the expected number of accepted label changes under p with a small quadratic penalty. Compute the expectation using all pairwise flows min(p(i)q(j|i), p(j)q(i|j)). The learned coefficients are about 1.20, 1.95 and 1.47.

**Correction.** Use the exact forward and reverse proposal probabilities in the Metropolis–Hastings ratio. This leaves each finite-cloud conditional invariant. One transition from the stored parent need not produce an independent conditional draw. On 256 runs of the enumerated two-bubble crossing, the corrected rule covers 96.2% of exact mass on average. Total variation (TV) is measured before the quartet sweep. The small difference from direct simulation is descriptive.

**Budget.** Repeat on the same 36 semi-synthetic 16-bubble movies with 128 frames and ULMShare phase sources 14–19. Dots show means for six movies per source. Bars average the sources. Allow six CPU seconds per group on one thread after construction of the shared cloud. Include backward sampling and take the last complete reverse sweep before the deadline. Record the first late completion but exclude it from the score. Rotate method order across groups. Direct, uncorrected and corrected runs completed a second sweep in 4, 0 and 1 of 6 groups. Hardware and timing jitter affect this discrete comparison. The one-sweep column removes that effect.

[Code](src/sbulm/learned_backward.py) · [Tests](tests/test_learned_backward.py) · [Weights, exact check, scene scores and completion times](results/long_bridge/learned_backward.json)

Reuse the same bridge weights, motion fit, measured phase caches and frozen block rule.

```bash
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m sbulm.learned_backward ../mouse-cache
python -m unittest discover -s tests -p test_learned_backward.py
```

## Can backward simulation recover lost histories?

**Backward simulation reduces the mean identity Brier score from 0.4286 to 0.4015 after a common reverse sweep.** It improves 31 of 36 scenes. Relaxing the resampling threshold when few recent ancestors survive reduces the number of resampling events but hurts accuracy.

![Distinct particle indices and visible assignments before the sweep, and identity scores before and after the sweep](results/long_bridge/backward_cloud.png)

| Method | Resamplings | Indices at 64 | Brier before / after | Accuracy after | CPU s |
|---|---:|---:|---:|---:|---:|
| Trace | 81.1 | 1.00 | 0.8593 / 0.4286 | 69.1% | 4.99 |
| Backward | 81.1 | 5.64 | 0.8336 / 0.4015 | 71.5% | 6.68 |
| Adaptive | 61.3 | 1.00 | 0.9238 / 0.4563 | 67.4% | 4.79 |
| Both | 61.3 | 4.78 | 0.8996 / 0.4369 | 68.1% | 6.35 |

**Controlled comparison.** Freeze the previous bridge and reproduce the same 36 simulated 16-bubble sequences over 128 frames with ULMShare phase sources 14–19. The baseline already resamples systematically when effective sample size drops below 12 of 24. Adaptive lowers this threshold to six when fewer than six ancestors remain across the last four transitions. Count intermediate resamplings per movie. All methods use a final systematic draw before scoring, then one identical reverse quartet sweep. Times include filtering and the sweep for six movies on one CPU thread. The backward pass adds about 34% total CPU cost at the original threshold.

**Backward law.** Trace follows stored parents. Backward samples a new prefix at each boundary with probability proportional to its filtering weight times the likelihood of the selected suffix. Require the same localization noise draw. Integrate the forward prediction and reverse oscillator posterior divided by the stationary density, retaining prefix normalization terms. Include visibility and the phase likelihood across gaps. The test compares these odds to direct suffix refiltering. This is smoothing on the finite particle support.

**Diversity.** At frame 64 the number of distinct selected particle indices increases from 1.00 to 5.64, but the effective number of visible permutations rises only to 1.30. Several prefixes explain the same detections. Thin lines show source means and thick lines the overall score. On the separate enumerated crossing, mean total variation over 256 runs goes from 0.186 to 0.197 before the sweep. Both cover about 96.2% of exact mass. More particle indices do not guarantee better mode coverage.

[Code](src/sbulm/backward_cloud.py) · [Tests](tests/test_backward_cloud.py) · [Per-scene scores, genealogy and exact check](results/long_bridge/backward_cloud.json)

Reuse the bridge weights below, phase caches, motion fit and frozen block rule.

```bash
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m sbulm.backward_cloud ../mouse-cache
python -m unittest discover -s tests -p test_backward_cloud.py
```

## Can a global bridge preserve competing trajectories?

**Sequential Monte Carlo (SMC) followed by a reverse sweep reduces the visible identity Brier score from 0.6383 to 0.4286 compared with applying the same sweep to unweighted bridge samples.** This improves 34 of 36 scenes. SMC alone loses nearly all diversity in early assignments.

![Brier score by quarter, effective permutations and weighted disagreement for five samplers](results/long_bridge/trajectory_smc.png)

| Method, 24 particles | Brier | Top identity accuracy | Effective permutations at frames 32 / 128 | Disagreement |
|---|---:|---:|---:|---:|
| Filter, forward SMC | 0.9377 | 53.0% | 1.00 / 2.59 | 0.003 |
| Bridge, unweighted | 0.7736 | 34.3% | 24.00 / 24.00 | 0.793 |
| Bridge + SMC | 0.8592 | 56.9% | 1.00 / 2.25 | 0.003 |
| RawSweep, bridge + sweep | 0.6383 | 53.1% | 23.68 / 24.00 | 0.739 |
| Move, bridge + SMC + sweep | 0.4286 | 69.1% | 7.26 / 21.57 | 0.272 |

**Global proposal.** Anchor identities at the first frame and factor the joint distribution of the remaining 127 permutations autoregressively. A backward pass links candidate velocities through the future observations. A network with 16 hidden units combines them with forward motion, gap and IQ phase evidence. Train by teacher-forced sequence likelihood on 36 simulated scenes with measured ULMShare phase increments from sources 10–12. Normalize the assignment matrix alternately across rows and columns, then sample identities without replacement, including exchangeable missed slots. The proposal has an evaluable probability for every trajectory. This is a conditional association bridge with a free final assignment.

**Correction.** Stratify the three localization noise hypotheses equally. Accumulate the log motion, visibility and phase likelihood minus the exact log proposal probability. Systematically resample below 12 effective particles. For Move, resample complete paths and refresh the common noise and quartet assignments with one frozen reverse sweep. Mean CPU times for six scenes were 5.81 s for RawSweep and 6.51 s for Move. Training time is excluded.

**Diversity.** Test on 36 new 16-bubble simulations using phase sources 14–19. The Brier score compares per-detection identity probabilities with simulated truth after the anchor. At each checkpoint, merge identical visible permutations and invert the sum of squared masses. Disagreement measures how often two weighted draws assign different identities to a visible detection. These are sample diagnostics. Distinct permutations can belong to the same posterior mode.

**Exact check.** Enumerate 128 histories and marginalize the three noise levels on one synthetic two-bubble crossing over eight frames. The exact inverse collision probability is 3.16. Across 256 runs, the raw bridge yields 8.44 effective histories and mean total variation 0.483. With SMC these become 2.91 and 0.177, with 97.4% of exact mass on sampled histories. Forward SMC reaches 0.171. The small example gives no clear advantage over forward sampling. The full 16-bubble posterior remains unenumerated.

[Code](src/sbulm/trajectory_smc.py) · [Tests](tests/test_trajectory_smc.py) · [Learned weights, exact crossing, timings and scene metrics](results/long_bridge/trajectory_smc.json)

Reuse the measured phase caches, motion fit and frozen block rule below.

```bash
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m sbulm.trajectory_smc ../mouse-cache
python -m unittest discover -s tests -p test_trajectory_smc.py
```

## Can training on whole sequences improve identity marginals?

**A learned three-cut exchange barely changes the expected Brier score of the starting chains. A reverse quartet sweep remains stronger.** This test optimizes identity probabilities across the complete sequence, including all visible frames after the initial anchor.

![Visible identity errors over time and one-step changes in expected and conditional mean Brier scores by phase source](results/long_bridge/path_cycles.png)

| Transition | Expected Brier after one draw per chain | Brier of conditional probabilities | Brier after three sampled rounds |
|---|---:|---:|---:|
| Pair Gibbs | 0.67525 | 0.67436 | 0.67257 |
| Fixed stay weight 0.1 | 0.67521 | 0.67448 | 0.67170 |
| Learned | 0.67533 | 0.67449 | 0.67283 |

**Compatible cycles.** At each round, randomly pair the 16 identities. For each of eight disjoint pairs, select three distinct boundaries by randomized proximity of the unordered observations. Each of the next three segments can be swapped independently. This gives eight paths per pair including returns and suffix switches. The common noise draw is refreshed before evaluating all eight whole-track likelihoods. A single exchange cycle is a transposition. The construction allows several pairs to move simultaneously.

**Invariance.** The pair clock is unchanged by any within-pair swaps. A 12-unit hidden layer scores the relative three-bit mask, number of switches, duration and orbit concentration. The last feature is invariant under reindexing. The resulting proposal weight is symmetric since the relative mask is the bitwise difference modulo two. Apply the same Metropolis correction as for quartets using the eight exact conditional masses. Tests check detailed balance, clock invariance and marginal risk by enumeration.

**Direct training.** On 36 simulated scenes from phase sources 10–12, differentiate the expected visible-identity Brier score of 12 updated chains. Conditional on the starting chains, cut selection and noise, this equals the score of the mean probabilities plus the trace of the sampling covariance. For a swap probability u, each independent chain contributes 2u(1−u)/12² to that trace. The simulated labels enter only the training loss and evaluation. Exact full posterior probabilities are unavailable.

**Transfer.** On 72 new 128-frame simulations using measured ULMShare phase increments from sources 14–19, the starting score is 0.67549. Learned minus Gibbs expected Brier is +0.000077 and changes sign across sources. The learned law assigns 7.00% probability to moving a pair and 4.39% to changing at least two boundaries. A complete reverse quartet sweep scores 0.65129 in 4.53 CPU seconds per 12 scenes. Three sampled learned rounds cost 4.15 s on average. These are observed runtimes on one machine. The full sweep visits all 127 boundaries.

[Code](src/sbulm/path_cycles.py) · [Tests](tests/test_path_cycles.py) · [Weights, scene scores and timings](results/long_bridge/path_cycles.json)

Reuse the same motion and initialization files, measured phase caches and frozen block rule.

```bash
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m sbulm.path_cycles ../mouse-cache
python -m unittest discover -s tests -p test_path_cycles.py
```

## Can a learned law over compatible cycles improve mixing?

**At 200 updates the learned kernel reduces marginal error by 8.8% relative to quartet Gibbs. A simple penalty on staying still captures most of the gain.** One full tracking sweep gives essentially the same visible identity score as Gibbs.

![Exact marginal error for 200 draws and a CPU budget on logarithmic axes, then visible Brier versus sweep time](results/long_bridge/cycle_law.png)

| Kernel | First update moves | 16 updates | 400 CPU ms | 200 updates, new seeds |
|---|---:|---:|---:|---:|
| Independent requests + correction | 7.6% | 0.09707 | 0.08486 | — |
| Quartet Gibbs | 24.3% | 0.02718 | 0.00461 | 0.003626 |
| Fixed stay weight 0.1 | 28.3% | 0.02458 | 0.00394 | 0.003352 |
| Matched stay weight | — | — | — | 0.003358 |
| Learned cycles | **28.4%** | **0.02457** | **0.00349** | **0.003305** |

**Joint proposals.** Partition the 16 columns into four disjoint quartets with the previous row-invariant affinity rule. Each quartet samples a single permutation, so simultaneous cycles cannot request the same identity. Learn five positive weights for identity, one swap, a triple, two swaps and a four-cycle. The fitted weights are 0.052, 0.976, 0.985, 0.986 and 0.929. The support includes up to eight disjoint swaps across quartets. A single cycle cannot span more than four tracks.

**Invariant law.** Let p be the exact conditional probabilities of the 24 arrangements and w the symmetric matrix of relative cycle weights. Propose j from i with mass proportional to p(j) w(i,j). Write Z = w p. After Metropolis correction the off-diagonal probability is p(j) w(i,j) / max(Z(i), Z(j)). Return unused mass to i. Multiplying by p(i) makes the flow symmetric. Tests enumerate every pair of quartet arrangements. Optimize expected stationary Hamming movement by differentiating this corrected flow on 2,196 ambiguous quartets from sources 10–12. Training movement rises from 0.219 to 0.284 identities per quartet.

**Controls.** Compare squared marginal error per column with exact probabilities on 384 held-out cuts from phase sources 14–19. The timed comparison uses three seeds and batches of 64. Here all quartet methods cache the invariant graph within each batch. The additional 200-update comparison uses ten fresh seeds on the same cuts. Matched replaces every nonidentity weight by their mean. Almost all the difference between Matched and Learned comes from source 14. Relative to the simple fixed penalty, Learned wins on three of six sources. The data support coordinated moves more strongly than cycle-specific weighting.

**Tracking.** On 72 new synthetic 128-frame scenes with measured ULMShare phase increments, run 12 chains per scene and a reverse sweep from a common warm start. Visible identity Brier scores are 0.65821 for independent requests, 0.65137 for Gibbs, 0.65195 for Fixed and 0.65216 for Learned. Corresponding CPU times per batch of 12 scenes are 5.28, 2.74, 2.85 and 2.88 seconds. Timings are machine dependent. Full trajectories use simulated labels as reference.

[Code](src/sbulm/cycle_law.py) · [Tests](tests/test_cycle_law.py) · [Weights, controls and scores](results/long_bridge/cycle_law.json)

Reuse the previous motion, IQ and initialization caches, block rule and parallel model weights.

```bash
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m sbulm.cycle_law ../mouse-cache
python -m unittest discover -s tests -p test_cycle_law.py
```

## Can all 16 tracks propose assignments at once?

**One parallel round gives 3.1 times as many updates as the serial flow in 400 CPU ms. Its marginal error is 90% higher.** The next bottleneck is coordination. Independent requests rarely form complete cycles, even when each request is individually plausible.

![Marginal errors after 16 updates and at fixed time, with trajectory scores versus sweep cost](results/long_bridge/parallel_flow.png)

| Kernel | Mean updates in 400 ms | Squared error at 16 updates | Error at 400 ms | First update moves at least two tracks |
|---|---:|---:|---:|---:|
| Block | 130.6 | 0.02653 | **0.00575** | 24.0% |
| Serial, 15 steps | 24.7 | 0.04894 | 0.04286 | 20.5% |
| Raw parallel | 120.7 | 0.10317 | 0.11110 | 9.0% |
| One corrected round | 76.1 | 0.09702 | 0.08147 | 7.0% |
| Two corrected rounds | 38.9 | 0.09974 | 0.09053 | 6.3% |

**Cycle paths.** Draw 48 exact target permutations for each of 192 training cuts from phase sources 10–12. Start at the current assignment in identity coordinates. Reveal each target cycle independently with probability one half at the midpoint. Train a shared 12-unit hidden layer on the direct transition and both half steps by categorical cross-entropy. Each column j requests the identity currently at f(j). Keep all directed cycles and leave every other column unchanged. Four parallel squarings identify the cyclic vertices as the image of the sixteenth iterate of f.

**Exact correction.** Reverse every cycle, keeping discarded arrows pointed at the same columns. This transformation of the state and requests is an involution. Use the Metropolis ratio π(y) q(reverse requests | y) / [π(x) q(requests | x)], including all discarded requests. Apply the correction separately at each clock. Tests check all 24 states and 256 request maps for four tracks. The raw variant is diagnostic.

**Evaluation.** Average squared error per column against exact marginals on 384 held-out cuts from sources 14–19, with three seeds and batches of 64. Only 0.26% of first corrected parallel draws change at least three tracks. On 72 synthetic 128-frame scenes with measured ULMShare phase increments, run 12 chains per scene and a single reverse sweep from a common warm start. Visible identity Brier scores are 0.66880 for parallel, 0.65909 for serial and 0.66252 for Block. Mean CPU times per 12 scenes are 3.84, 4.45 and 2.05 seconds. These compare with simulated identities. Exact posterior errors are available only for individual cuts. Timings depend on hardware.

[Code](src/sbulm/parallel_flow.py) · [Tests](tests/test_parallel_flow.py) · [Weights, cut errors and trajectory scores](results/long_bridge/parallel_flow.json)

Reuse the previous IQ, motion and initialization caches plus the serial weights and block rule in this repository.

```bash
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m sbulm.parallel_flow ../mouse-cache
python -m unittest discover -s tests -p test_parallel_flow.py
```

## Can a discrete flow transport the initial assignment to the posterior?

**Correction reduces the learned proposal's marginal error by 60% at 16 updates. Block sampling still wins at fixed CPU time.** We learn the conditional transport at each temporal cut and compose these kernels in a tracking sweep. The exact teacher covers a single cut of 16 tracks. The full 128-frame posterior remains intractable here.

![Squared error versus exact cut marginals and Brier versus CPU time for full trajectories](results/long_bridge/discrete_flow.png)

| Kernel | One update | 16 updates | 400 ms | Mean updates in 400 ms |
|---|---:|---:|---:|---:|
| Balanced scores + MH | 0.13119 | 0.13065 | 0.12968 | 77.9 |
| Learned flow, raw | 0.20159 | 0.12178 | 0.10593 | 46.0 |
| Learned flow + MH | 0.11003 | 0.04833 | 0.04045 | 26.3 |
| Block | **0.10913** | **0.02926** | **0.00808** | 123.4 |

**Discrete flow matching.** Each source permutation is the current assignment, represented as identity in its own row coordinates. Draw 48 target permutations per training cut by sampling backwards through the exact log-permanent recurrence. A random reveal order defines a discrete path. At each tick swap the target row into the next column, then lock it. Fifteen steps suffice for 16 columns. A 16-unit hidden layer learns the conditional categorical transition by cross-entropy on these paths. It adjusts balanced log scores using swap gain, displaced score, current occupancy and time. Training uses 192 ambiguous cuts from phase sources 10–12.

**Correction.** For fixed order, a destination determines the unique sequence of swaps, including self transitions. Evaluate its log probability in both directions by replaying the same reveal order with endpoints exchanged. Use the Metropolis–Hastings ratio from the full cut score and both path probabilities. The order is independent of the current assignment. Tests enumerate all 24 × 24 endpoint pairs for four tracks, verify normalization and detailed balance and compare teacher draws with exact marginals.

**Exact cut evaluation.** Average squared marginal error per column over 384 held-out cuts from sources 14–19 and three random seeds. Each point averages one phase source. A pilot 120 ms limit could expire before a single update, so we used 400 CPU ms per batch of 64 for all methods. Timings include proposal setup and accumulation. Uncorrected draws are a diagnostic only.

**Full trajectories.** On 72 new synthetic 128-frame scenes with measured ULMShare phase increments and 12 chains per scene, one corrected reverse sweep gives visible Brier 0.65756 in 5.93 CPU seconds per 12-scene batch versus 0.65990 in 2.53 s for Block. Final-frame Brier is 0.91234 versus 0.90727. An additional control repeats Block from the same warm start and averages a reverse and a forward sweep. It scores 0.63519 in 3.77 s. The two-pass timing comes from a separate replay with identical first-pass scores. Timings vary with hardware. Full-scene scores compare to simulated identities.

[Code](src/sbulm/discrete_flow.py) · [Tests](tests/test_discrete_flow.py) · [Weights, exact-cut errors and movie scores](results/long_bridge/discrete_flow.json)

Reuse the IQ, motion and initialization caches from the 16-track experiments. Missing exact cut caches are computed on demand.

```bash
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m sbulm.discrete_flow ../mouse-cache
python -m unittest discover -s tests -p test_discrete_flow.py
```

## Can a learned selector spend fewer updates on unambiguous groups?

**The selector moves more identities together, but yields less accurate probabilities than the existing block sampler.** It loses to Block on each of six held-out phase sources and to random selection on five.

![Brier scores and how often accepted quartet paths move several identities](results/long_bridge/sparse_movie.png)

| Update | Passes | Visible Brier ↓ | Last frame ↓ | Visible accuracy |
|---|---:|---:|---:|---:|
| Random | 4–7 | 0.6553 | 0.8752 | 49.72% |
| Close | 4–7 | 0.6553 | 0.8756 | 49.61% |
| Learned | 4–6 | 0.6565 | 0.8786 | 49.71% |
| Dense | 2–4 | 0.6505 | 0.8729 | 50.14% |
| Block | 1–2 | **0.6305** | **0.8543** | **52.69%** |

**Training.** On simulated true paths with ULMShare phase sources 10–12, two-sided messages give conditional probabilities for exchanging two suffixes. A 12-unit hidden layer predicts these soft targets from log squared separation with an offset and the cosine of the phase difference. The 400,763 visible pair examples have mean target 0.000743. On the same training sources we selected two disjoint quartets, logit scale 0.65 and eight-cut blocks by visible Brier under a 2.1 s CPU budget per three-scene batch.

**Sparse update.** Sample a frame uniformly among the first 127. Draw a seed pair using its learned score, then two neighbours by their combined affinity to the pair. Repeat without replacement. Only eight of 16 tracks enter the expensive path proposal. Selection uses observed slots before any switches. For a fixed draw, switches within a quartet preserve the unordered set of labels at that frame. Sorting the labels recovers the same group in reverse. The selection probability thus cancels, leaving the full forward and reverse path correction described below. Tests check this even with gaps and changes before the selected frame.

**Comparison.** Random and Close use the same path kernel with uniform and proximity scores. Dense updates all four quartets with the previous one-switch rule. Block uses the previous alternating sweeps. We average completed passes within five CPU seconds per 12-scene batch, including selection and marginal counting, excluding the common warm start and scoring. Hardware affects pass counts. Points are source means on 72 new synthetic 128-frame scenes with 12 chains and phase sources 14–19. The Brier scores use simulated identity labels. Panel C counts accepted changes across the trajectory per selected group. Learned changes at least three identities in 13.45% of groups versus 11.03% for Random, yet the overall accepted change rate is 29.19% versus 29.43%. Learning local ambiguity alone did not improve finite-budget accuracy.

[Code](src/sbulm/sparse_movie.py) · [Tests](tests/test_sparse_movie.py) · [Network weights and per-pass results](results/long_bridge/sparse_movie.json)

Reuse the same IQ, motion, initialization and fitted rule caches as the group benchmark below.

```bash
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m sbulm.sparse_movie ../mouse-cache
python -m unittest discover -s tests -p test_sparse_movie.py
```

## Do larger trajectory proposals pay for their cost?

**Eight-way groups can reassign several identities in one accepted update. The earlier block sweep still has the lowest average Brier score under the same CPU limit.**

![Visible and last-frame Brier scores and fractions of accepted changes by group size](results/long_bridge/group_movie.png)

| Update | Visible Brier ↓ | Last frame ↓ | Visible accuracy | Mean retained CPU (s) |
|---|---:|---:|---:|---:|
| Pair | 0.6621 | 0.8971 | 48.80% | 4.30 |
| Four | 0.6493 | 0.8748 | 50.61% | 4.54 |
| Eight | 0.6647 | 0.9025 | 48.58% | 3.88 |
| Bridge | 0.6332 | 0.8694 | 51.30% | 3.54 |
| Block | 0.6324 | 0.8680 | 51.73% | 3.70 |

**Proposal.** Randomly partition 16 tracks into groups of four or eight. Conditional on noise, score all pairs at 127 cuts using two-sided motion, phase and visibility messages. In each temporal block draw no change (zero logit) or one pair and cut with logit β times the single-cut log odds. Freeze the scores throughout the draw. Compose the switches over the entire 128-frame sequence.

**Correction.** Switches sharing a label need not commute. With the new-to-old permutation P(t) = S(t) P(t−1) starting from identity, the reverse switch at the same cut is P(t−1)⁻¹ S(t) P(t−1). Recompute all scores on the proposed paths. Accept each group with the joint conditional target ratio times the reverse/forward probability of the entire draw, including all block normalizers, capped at one. Small-state tests check inversion, balance and single-cut scores.

**Selection and test.** Minimize visible Brier over (β, block width) = (0.65, 8), (1, 32), (0.8, 127) per size on three scenes per phase source 10–12 with a 2.2 s CPU budget per batch. Four selected (0.8, 127), allowing only one switch per quartet. Eight selected (0.65, 8). Test 72 synthetic scenes using measured ULMShare phase sources 14–19, with 12 chains and a common warm start. Count completed passes including marginal accumulation within 5 CPU seconds per 12-scene batch, excluding setup and evaluation. Timings and selection may vary by hardware. Points in A and B average scenes within a source. Scores use simulated identities as labels and do not measure error against exact posterior marginals.

Eight changed 19.18% of groups, with at least three identities touched in 18.00% and at least four in 16.98% of all groups across the accepted sequence. It completed just 1–2 passes against 3–5 for Four. The improvement over Pair with Four therefore supports searching a larger set of candidate pairs. It gives no evidence that multiple switches per group improve the estimate.

[Implementation](src/sbulm/group_movie.py) · [Tests](tests/test_group_movie.py) · [Selection and per-pass metrics](results/long_bridge/group_movie.json)

Reuse the IQ and initialization caches and earlier fitted rules below.

```bash
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m sbulm.group_movie ../mouse-cache
python -m unittest discover -s tests -p test_group_movie.py
```

## Can a proposal redraw identities over a whole movie?

**Competing switches increase the fraction of pairs that actually change from 6.83% to 9.97%.** The fitted proposal slightly improves on independent switches, but alternating bridge sweeps still give better visible identity estimates under a five-second CPU budget.

![Visible and last-frame scores and fractions of pairs proposed and accepted](results/long_bridge/movie_mh.png)

| Kernel | Visible Brier ↓ | Last-frame Brier ↓ | Visible accuracy |
|---|---:|---:|---:|
| Four-way block sweep | 0.62393 | 0.84975 | 53.39% |
| Bridge sweep | 0.61888 | 0.85153 | 53.61% |
| Independent switches (Unit) | 0.66538 | 0.90530 | 48.92% |
| Fitted whole-movie proposal | 0.66224 | 0.89541 | 49.58% |

**Proposal.** Draw the noise level conditional on the movie. Randomly partition 16 labels into eight disjoint pairs. For each pair compute all 127 single-cut log odds g using two-sided Kalman messages, visibility and phase coherence. In each non-overlapping group of eight cuts, sample either no switch (logit zero) or one switch (logit 0.65 g). The cumulative parity specifies both complete tracks, with frame zero anchored. Many intervals can change in one draw. Unit uses independent Bernoulli switches with logits g.

**Correction.** Applying the same switch set S twice restores the input. Conditional on noise and pairing, accept each pair with probability min(1, π(new) q(S | new) / [π(old) q(S | old)]). Recompute all odds and normalizers on the proposed movie. The target uses the full pair likelihood including gaps and forced endpoint visibility. This correction preserves the specified target. It does not imply mixing within the budget.

**Selection and test.** A first affine-logit pilot selected unit scaling and zero offset, retained in the JSON. We then added competition between nearby switches and changed the simulation seeds. Select among five policies by visible Brier after 2.5 CPU seconds per training batch on phase sources 10–12. Freeze the winner for 72 new 128-frame simulations using ULMShare phase sources 14–19. Each 12-scene batch uses 12 chains per scene and a common forward warm start. Recycle all updates completed by five CPU seconds including marginal accumulation, excluding initialization and scoring. Points denote source means. Times and the number of completed draws depend on hardware.

**Sensitivity.** Fitted improves visible Brier on five of six sources and terminal Brier on six. For exactly two updates the visible scores are 0.66719 versus 0.66807 for Unit. Only 2.37% of all fitted pairs accept multiple switches. Brier is measured against simulated identities, not an exact joint posterior. Each move keeps the unordered detections of each pair fixed, limiting corrections that require a third identity.

[Sampler and selection](src/sbulm/movie_mh.py) · [Enumeration and balance tests](tests/test_movie_mh.py) · [Pilot, search and per-scene results](results/long_bridge/movie_mh.json)

Use the IQ and fitted motion caches described below. Run the pilot first to regenerate both stages.

```bash
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m sbulm.movie_mh ../mouse-cache --pilot
python -m sbulm.movie_mh ../mouse-cache
python -m unittest discover -s tests -p test_movie_mh.py
```

## Can conditional averaging improve whole trajectories?

**Recomputing conditional probabilities on completed paths gives a small gain at equal sweep count.** The extra pass roughly doubles the cost. Recycling more completed paths is more effective at similar CPU time.

![Visible and endpoint Brier scores during four sweeps and by frame interval](results/long_bridge/path_average.png)

| Estimate after four sweeps | Visible Brier ↓ | Final Brier ↓ |
|---|---:|---:|
| Last sampled ensemble | 0.62533 | 0.87232 |
| Recycle completed sweeps | 0.61063 | 0.84187 |
| Intermediate sampled paths | 0.61450 | 0.84139 |
| Within-sweep conditional average | 0.61421 | 0.84123 |
| Conditional average on completed paths | **0.60958** | **0.84106** |

**From a cut to a movie.** We freeze the previously fitted four-way partition rule. For frame r, each cut between frame zero and r yields a distribution over the identity linking that observation to its anchor. Within a group we integrate all 24 permutations exactly. Other groups and the rest of the trajectory remain conditioned on the chain. For a forward sweep the original suffix supplies the detection indices. For a reverse sweep we undo the final anchor relabeling and use the transpose mapping. Cumulative sums average all r eligible cuts. Each marginal is doubly stochastic. We never multiply conditional matrices as if cuts were independent.

**Paired comparison.** On 72 new simulations of 16 bubbles over 128 frames with ULMShare phase sources 14–19, 12 chains start from a common forward sweep. Four further sweeps alternate directions starting in reverse. Intermediate averages the sampled paths at eligible cuts. Conditional replaces each sampled assignment by its conditional probabilities. After seeing that this lagged recycling, we added Post, which freezes each completed movie and recomputes probabilities at every cut with a fresh noise draw. It leaves the chain unchanged. Estimates other than Final average over completed sweeps.

**Cost and scope.** Post minus Recycle has a paired 95% bootstrap interval over six source means of [−0.00114, −0.00095] on visible detections and [−0.00092, −0.00072] at the endpoint. The recorded block sweep takes 1.77 CPU s per batch on average and Post adds 2.02 s. Two Post sweeps cost 7.56 s and give visible Brier 0.62638 versus 7.10 s and 0.61063 for four recycled sweeps. This approximate budget comparison excludes scoring. The evaluation uses simulated identities and measured phase increments. Brier against labels does not measure error against exact full-path marginals.

[Path estimators](src/sbulm/path_average.py) · [Explicit path and anchor checks](tests/test_path_average.py) · [Scene scores and CPU times](results/long_bridge/path_average.json)

Use the same IQ, motion and mixture caches as below. The partition parameters come from the committed block experiment.

```bash
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m sbulm.path_average ../mouse-cache
python -m unittest discover -s tests -p test_path_average.py
```

## Do learned groups improve marginal accuracy at a fixed cost?

**Four-way Gibbs updates with conditional averaging reduce local marginal error by 27% relative to the trained pair rule.** On full movies the two reverse sweeps produce similar identity scores.

![Conditional marginal error under a fixed CPU budget and fixed update count](results/long_bridge/block_risk.png)

| Method | 60 ms per 64 cuts ↓ | Mean steps | 32 steps ↓ |
|---|---:|---:|---:|
| Trained pair rule | 0.01381 | 67.6 | 0.01859 |
| Uniform groups with averaging | 0.01325 | 95.1 | 0.02708 |
| Learned groups, sampled assignments | 0.01143 | 58.2 | 0.01653 |
| Learned groups with averaging | **0.01008** | 55.0 | **0.01434** |

**Collective transition.** At a temporal cut, each suffix has a distribution over candidate prefixes. We compare these distributions by their Bhattacharyya overlap after alternating row and column normalization. A random pivot and three neighbors sampled without replacement form a group. We repeat until all 16 suffixes belong to four groups. Permuting prefix rows leaves the partition law unchanged. Conditional on the set of prefix labels in each group, the assignment posterior factorizes. We draw independently from all 24 permutations per group using the original log scores. This Gibbs transition preserves the conditional posterior. Rao–Blackwell averaging accumulates the probabilities within each group while the chain advances by actual draws.

**Learning.** We select among 13 partition rules by minimizing squared error against exact 16-way conditional marginals within 60 ms of single-thread CPU per 64 cuts, including affinity computation. Training uses 192 cuts and three repetitions on phase sources 10–12. The fit selects log-score scale 0.15, four normalization rounds and overlap weight 6. The test reuses 384 held-out cuts from sources 14–19 and rotates method order over eight repetitions. Time and fitted choices can vary by machine. Dynamic programming and cut extraction are excluded. The paired 95% bootstrap interval over six source means for Learned minus Pair is [−0.00782, −0.00032]. Against uniform groups with averaging it is [−0.00638, +0.00013].

**Full-trajectory check.** In 72 fresh 128-frame simulations with ULMShare phase increments and 12 chains, we start from the same forward sweep. One reverse block sweep gives visible Brier 0.65617 and final Brier 0.89163 in 1.59 s per batch. The previous mobility sweep gives 0.65683 and 0.89101 in 1.51 s. Here both methods use sampled paths. The local conditional improvement does not establish faster full-posterior convergence.

[Training and transfer](src/sbulm/block_risk.py) · [Exact and invariance checks](tests/test_block_risk.py) · [Search, timings and scores](results/long_bridge/block_risk.json)

Use the same IQ, motion and mixture caches as the pair marginal benchmark. Missing exact marginal caches are generated on demand.

```bash
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m sbulm.block_risk ../mouse-cache
python -m unittest discover -s tests -p test_block_risk.py
```

## Which pair should exchange identities, and over what interval?

**Learning the pair and timing together nearly doubles multi-cut changes relative to learning timing alone.** The extra changes give little evidence of better final identities. A full mobility sweep still wins at similar cost.

![Group changes and Brier reductions on held-out simulated tracks](results/long_bridge/joint_windows.png)

| Additional update | Multiple cuts | Visible Brier ↓ | Final Brier ↓ | CPU s per batch |
|---|---:|---:|---:|---:|
| Common start | — | 0.67754 | 0.91265 | — |
| Uniform | 2.15% | 0.67661 | 0.91209 | 2.05 |
| Timing only | 6.05% | 0.67591 | 0.91083 | 2.26 |
| Joint, corrected | 11.59% | 0.67430 | 0.91181 | 2.51 |
| Reverse mobility sweep | — | **0.65139** | **0.87682** | 2.36 |

**Candidate selection.** Randomly partition 16 identities into groups of four. For each group sample 24 windows with replacement, independently of the current assignment. Each has three cuts at t, t+d and t+2d with d in {1, 2, 4} frames. A classifier scores all six pairs against this same list using separation, phase agreement and visibility before and after the cuts. We train on reciprocal switches in simulations using phase increments from ULMShare mice 10–12 (13,971 positives among 1,327,104 sampled windows). Timing normalizes scores within each pair and selects the pair uniformly. Joint normalizes across all 144 candidates. Each learned policy keeps a 10% uniform component.

**Why correct the proposal?** Conditional on a common noise draw and fixed candidate lists, groups factorize. For a chosen pair and window j, draw from the exact eight-state conditional over the two finite intervals and the suffix. This draw is reversible on that orbit by construction. The pair's own features stay fixed, but reassigning it can change the scores of other pairs. Recompute the full selection probability on the same list and accept x → y with probability min(1, q(j|y)/q(j|x)). This makes the selected flow symmetric for each index j. Averaging over independent lists and partitions preserves the model posterior. The correction rejected 7 of 2,286 proposed changes. Invariance does not imply a finite run has converged.

**Evaluation.** We use 72 new 128-frame simulations with phase increments from mice 14–19, 12 chains each, and a shared initial forward sweep. The table compares four rounds to one additional reverse sweep. Times exclude setup and scoring. Multi-cut changes include hidden slots. Paired 95% bootstrap intervals over six source means for Joint minus Timing are [−0.00334, +0.00011] on visible detections and [−0.00269, +0.00423] at the endpoint. Joint minus Uniform on visible detections is [−0.00418, −0.00011]. These scores measure agreement with simulated labels.

[Sampler](src/sbulm/joint_windows.py) · [Detailed balance and permutation checks](tests/test_joint_windows.py) · [Weights, scores and timings](results/long_bridge/joint_windows.json)

With the IQ, motion and mixture caches below, run

```bash
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m sbulm.joint_windows ../mouse-cache
python -m unittest discover -s tests -p test_joint_windows.py
```

## Can we correct several crossings in a single draw?

**Learning the update time raises the fraction of proposals changing multiple cuts from 1.66% to 7.53%.** This gives a small improvement in visible identity scores over uniform timing. The earlier full sweep remains considerably more effective at similar CPU cost.

![Joint exchange frequencies and improvement in Brier score over a common starting point](results/long_bridge/multi_time.png)

| Additional update | Multiple cuts | Visible Brier ↓ | Endpoint Brier ↓ | CPU s per batch |
|---|---:|---:|---:|---:|
| Common start | — | 0.65795 | 0.90557 | — |
| Uniform | 1.66% | 0.65793 | 0.90455 | 2.01 |
| Proximity | 4.58% | 0.65646 | 0.90460 | 1.77 |
| Learned | 7.53% | 0.65508 | 0.90256 | 1.70 |
| Additional mobility sweep | — | **0.62926** | **0.87635** | 1.87 |

**Transition.** Each chain randomly partitions 16 identities into eight pairs. For each pair we choose a frame t from 1 to 123 and jointly resample the identity assignment on frames t and t+1, the next two frames and the entire remaining suffix. The eight distinct patterns include the identity. We integrate motion with a full Kalman recursion and include visibility transitions and phase increments across gaps. Conditional on the common localization noise draw, the eight disjoint pairs factorize. The clock uses only unordered within-pair separation, phase agreement and visible count in six consecutive frames. These are invariant under every candidate swap, so the clock probability cancels in the conditional update.

**Training.** A 24-unit hidden layer uses balanced batches to recognize reciprocal identity switches at any of the three cuts. We obtain 13,564 positive windows among 1,275,264 overlapping examples from simulated paths initialized with measured phase increments from ULMShare mice 10–12. Learned and proximity policies reserve 10% probability for uniform timing. The score selects the window. The model likelihood determines which pattern is drawn.

**Test.** On 72 new 128-frame simulations with phase increments from mice 14–19, each scene starts with 12 chains after mixture initialization and one forward mobility sweep. We compare three joint rounds against one additional reverse mobility sweep. CPU times exclude setup and scoring. Budgets are measured, without exact time matching. The paired 95% bootstrap interval over six mouse-level means for learned minus uniform is [−0.00463, −0.00113] on visible detections and [−0.00732, +0.00313] at the endpoint. Multi-cut changes include hidden slots. More changes alone do not ensure correct long-range identity.

[Sampler and training](src/sbulm/multi_time.py) · [Orbit symmetry and two-filter checks](tests/test_multi_time.py) · [Weights, scene scores and timings](results/long_bridge/multi_time.json)

Use the same IQ, motion and mixture caches as below.

```bash
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m sbulm.multi_time ../mouse-cache
python -m unittest discover -s tests -p test_multi_time.py
```

## Do better cut marginals improve entire tracks?

**Reusing samples helps more consistently than changing exchange rates.** With the mobility rule, averaging four sweeps reduces final-frame Brier from 0.866 to 0.838. The marginal rule selected at one cut shows no consistent advantage over the mobility rule on long paths.

![Brier scores over time and the effect of using all passes](results/long_bridge/path_marginals.png)

| Exchange rates | Visible, pass 4 | Visible, mean 1–4 | Endpoint, pass 4 | Endpoint, mean 1–4 | Visible, 5 s mean |
|---|---:|---:|---:|---:|---:|
| Original | 0.6332 | 0.6222 | 0.8696 | 0.8392 | **0.6429** |
| Mobility | **0.6272** | **0.6180** | 0.8658 | **0.8384** | 0.6437 |
| Marginal | 0.6305 | 0.6207 | **0.8631** | 0.8385 | 0.6482 |

**Held-out paths.** We freeze all three rate vectors and apply three corrected exchanges at each cut in alternating forward and backward sweeps. We use 72 new simulated scenes of 16 bubbles over 128 frames, with gaps and measured ULMShare phase increments from mice 14–19. The same 12 initial paths per scene and random seeds are shared across policies. Each scene contributes its mean multiclass Brier score over visible detections in frames 1–127, excluding the known initial identities. We also evaluate frame 127 alone. Initialization scores 0.7412 and 0.9709 respectively.

**Estimator.** Compare 12 final paths with the mean of the empirical probabilities after every complete sweep. The latter uses correlated draws including early transients. For mobility, the paired 95% bootstrap interval for the four-pass mean minus the last pass is [−0.0130, −0.0051] on visible detections and [−0.0325, −0.0221] at the endpoint. Visible accuracy improves from 52.6% to 54.5%. Error still grows from 0.342 in frames 1–31 to 0.814 in frames 96–127. Scores against simulated truth measure predictive quality and cannot certify posterior convergence.

**Compute.** Five single-thread CPU seconds per 12-scene batch cover two or three complete passes here. We rotate method order, time sampling alone and store per-pass counts separately. Initialization, accumulation and scoring are excluded. At this budget, mean endpoint scores are 0.8631, 0.8677 and 0.8694 respectively. The paired intervals resample six phase sources, so small differences deserve caution.

[Replay](src/sbulm/path_marginals.py) · [Permutation and masking checks](tests/test_path_marginals.py) · [Scene scores, intervals and clocks](results/long_bridge/path_marginals.json)

Use the IQ, motion and mixture caches below. The rate vectors come from the committed benchmark results.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=src
python -m sbulm.path_marginals ../mouse-cache
python -m unittest discover -s tests -p test_path_marginals.py
```

## Can we learn transitions for accurate marginals under a CPU budget?

**Optimizing local marginal error gives a 20% reduction relative to the original pair rates.** Against the more recent mobility fit the difference is inconclusive. The selected rule is simple, a Barker rate multiplied by exp(3) relative to a unit self-loop.

![Marginal errors at fixed time and fixed transition count](results/long_bridge/marginal_time.png)

| Rate rule | 60 ms per 64 cuts | Steps per cut | 128 steps |
|---|---:|---:|---:|
| Previous pair rates | 0.02317 | 46.0 | 0.01596 |
| Mobility fit | 0.01923 | 45.5 | **0.01168** |
| Unit Barker | 0.02180 | 45.8 | 0.01375 |
| Marginal fit | **0.01847** | 46.0 | 0.01208 |

**Target.** At one temporal cut with fixed prefix and suffix tracks the posterior over permutations is proportional to the exponential of the sum of assigned log scores. A subset recursion computes the log permanent, then a backward pass gives all 256 assignment probabilities. Exhaustive checks cover 3, 5 and 7 tracks. The loss is the sum of squared probability errors per suffix, averaged over suffixes and cuts. This measures a conditional distribution at one cut. The earlier endpoint Brier scores concern complete trajectories.

**Learning.** We sample 64 cuts per phase source from a forward sweep after mixture initialization, requiring a best pair gain above −4. The trajectories are simulated with 16 tracks, 128 frames and measured ULMShare phase increments. On mice 10–12, two rounds of derivative-free search compare 22 rate vectors using the finite-time occupancy loss directly. All candidates use the same Metropolis correction as the reversible pair benchmark. The rate multiplier is an even function of the exchange gain.

**Test.** On 384 new cuts from mice 14–19, we rotate method order across eight repeats at 60 ms of single-thread CPU per batch. The paired 95% bootstrap interval over six mouse-level means for marginal minus mobility fit is [−0.00192, +0.00103]. At 128 transitions averaged over three repeats the ranking reverses. Exact evaluation alone averages 0.98 s per test batch, excluded along with cut construction. Timings and fitted parameters vary with hardware and load.

**Timing sensitivity.** An initial sequential run gave the marginal fit 56 steps versus 80 for mobility, and errors 0.01776 versus 0.01494. We interleaved timing after observing this imbalance and kept the [pilot](results/long_bridge/marginal_time_pilot.json). The comparison does not establish a general speed advantage.

[Implementation](src/sbulm/marginal_time.py) · [Enumeration and sampler checks](tests/test_marginal_time.py) · [Search and test results](results/long_bridge/marginal_time.json)

Use the IQ and mixture caches below. A fresh fit needs a cache without marginal_fit.json or marginals*.pt from an earlier run.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=src
python -m sbulm.marginal_time ../mouse-cache
python -m unittest discover -s tests -p test_marginal_time.py
```

## Can a sampler learn which pairs to exchange and when?

**Refitting the pair probabilities increases the number of moves, with no clear improvement in endpoint identity.** Selectively skipping cuts costs accuracy relative to visiting every cut. A changed cut measures mobility, not effective sample size.

![Active cuts, changes per second and endpoint Brier at fixed passes and CPU time](results/long_bridge/when_pair.png)

| Method | Active cuts | Changed cuts | Brier at 3 passes | Brier at 5 s |
|---|---:|---:|---:|---:|
| Previous triple | 100% | 85,807 | 0.8672 | 0.8733 |
| Refit pairs | 100% | 91,283 | 0.8685 | 0.8737 |
| Refit + random timing | 54.92% | 56,225 | 0.8906 | 0.8925 |
| Refit + learned timing | 56.01% | 58,307 | 0.8943 | 0.8943 |
| Repeated MAP | 100% | 55,256 | 0.8152 | 0.8126 |

**Training.** On 54,864 cuts from 36 simulated scenes with ULMShare phase increments from mice 10–12, we optimize the probability of an accepted exchange over 120 candidate pairs with a bounded bonus for improving the log score. A ridge regression predicts the number of changed identities after three steps from seven ambiguity features. Above the training median we attempt all three exchanges. Otherwise we attempt them with probability 0.1. The random control activates with probability 0.55.

**Invariance.** The rate is a Barker factor times an even function of the score change. Metropolis correction accounts for forward and reverse normalizers. The timing rule depends only on the unordered prefix rows at a cut. Mixing the identity and the three-step kernel with this probability preserves the conditional distribution. On 64 enumerated four-track examples, detailed balance and one-step stationarity errors are below 1e-12. This is a local check. Full-path convergence remains open.

**Test.** We use 72 fresh synthetic scenes with gaps, 16 tracks, 128 frames, localization SD 0.13, phase increments from mice 14–19 and the same 12-chain mixture initialization for all methods. Counts refer to 329,184 cut opportunities over three passes. The second budget counts complete passes within five single-thread CPU seconds per batch of 12 scenes after initialization. At that budget, the paired 95% scene bootstrap interval for learned timing minus Triple Brier is [+0.0073, +0.0341], versus [−0.0111, +0.0153] against random timing. Timings depend on hardware. Repeated MAP is an optimization reference without a sampling guarantee.

[Implementation](src/sbulm/when_pair.py) · [Enumeration test](tests/test_when_pair.py) · [Fitted parameters, per-scene scores and CPU times](results/long_bridge/when_pair.json)

After preparing the IQ, motion and mixture caches below, use a fresh directory for the new when.json and clock*.pt outputs or remove only those cached outputs before a new timing run.

```bash
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m sbulm.when_pair ../mouse-cache
python -m unittest discover -s tests -p test_when_pair.py
```

## Do intermediate distributions help reassociate tracks?

**A three-step path changes four or more identities 9,839 times, versus 234 for the previous global proposal in the same 329,184 cuts.** Three ordinary exchanges achieve 9,872 such changes. At equal pass count their Brier scores are almost identical. With a five-second budget the simpler three-exchange control wins among the samplers.

![Learned temperature schedule, accepted changes and endpoint Brier scores](results/long_bridge/tempered_cut.png)

| Cut update | Changed cuts, 3 passes | Brier, 3 passes | Brier, 5 s | Accuracy, 5 s |
|---|---:|---:|---:|---:|
| Pair | 25.063% | 0.8817 | 0.8619 | 27.95% |
| Triple | 25.848% | 0.8735 | 0.8577 | 26.91% |
| Tempered path | 25.685% | 0.8735 | 0.8759 | 27.00% |
| Whole permutation | 0.110% | 0.9601 | 0.9609 | 13.45% |
| Repeated MAP | 16.363% | 0.8193 | 0.7946 | 36.37% |

**What the path learns.** At a temporal cut, the pair kernel visits inverse temperatures (1 + β)/2, β, (1 + β)/2. For each accepted pair step at inverse temperature b, accumulate (1 − b) times the change in the original log score. Accept the whole path with probability min(1, exp(sum)). This is the forward/reverse correction for a palindrome of reversible kernels, including stays. Each of four bins of mean column ambiguity uses a schedule chosen on 54,864 training cuts from 36 simulations with ULMShare phase increments from mice 10–12. The bin statistic is invariant to prefix permutation. We maximize estimated accepted squared Hamming distance over five choices from 0.15 to 0.95. All bins select 0.95, the least heating available. Triple holds β at one.

**Exact check.** On 64 random four-track matrices we enumerate all 24 states and every three-step path. Starting at the exact target, one uncorrected update at β = 0.35 shifts the law by 0.1820 in mean total variation. At 0.95 the drift is 0.0103. Correction reduces both below 10⁻¹². Starting instead at the mode, five corrected paths at 0.95 still leave 0.0133 mean total variation. The check concerns a single cut, with no convergence claim for entire tracks.

**Evaluation.** We simulate 72 new scenes of 16 tracks over 128 frames with gaps, localization SD 0.13 and measured phase increments from mice 14–19. Twelve chains per scene share the earlier mixture initialization. The five-second allowance applies to each batch of 12 scenes, on one CPU thread after initialization, counting complete passes. Hardware affects the pass count. MAP is an optimization control. Its frequencies across starts have no posterior guarantee.

**Uncertainty.** The shared initial Brier score is 0.9611. A paired bootstrap over scenes gives a 95% interval of [−0.0110, +0.0109] for tempered minus Triple at three passes and [+0.0044, +0.0315] at five seconds. The intervals condition on the measured phase sources and observed runtime. Tempering accepts 98.50% of proposed nonidentity paths at three passes. A large net reassignment need not correspond to a distinct mode.

[Path and training](src/sbulm/tempered_cut.py) · [Exact enumeration](src/sbulm/exact_temper.py) · [Timings and per-scene scores](results/long_bridge/tempered_cut.json)

Prepare the IQ caches, motion fit and mixture weights as below, then run

```bash
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m sbulm.tempered_cut ../mouse-cache
python -m sbulm.temper_report ../mouse-cache
```

## Can one move change many identities?

**A learned proposal reassigns up to 12 of 16 tracks at a single cut, but moves too rarely to compete with pair exchanges.** Starting from identical draws (Brier 0.9577), the pair sampler reaches 0.8552 after four more passes. The global sampler reaches 0.9555.

![Identity error, accepted moves by size and cost for four passes](results/long_bridge/global_cut.png)

| Update | Endpoint Brier | Correct identity | Changed cuts | CPU s / batch |
|---|---:|---:|---:|---:|
| Pair exchanges | 0.8552 | 29.17% | 22.694% | 3.04 |
| Balanced permutation | 0.9528 | 15.10% | 0.202% | 4.69 |
| Learned permutation | 0.9555 | 15.02% | 0.104% | 4.55 |
| Learned after MAP warmup (Post) | 0.9553 | 15.02% | 0.119% | 4.85 |
| Repeated local MAP | 0.7873 | 37.41% | 12.973% | 3.33 |

**Proposal.** Visit suffixes in a uniform random order and sample a distinct prefix for each. Logits combine row log probabilities and their values after one and five rounds of column and row normalization. Balanced uses the last feature alone. Learn the three coefficients by penalized likelihood on 1,536 ambiguous eight-track cuts, drawing once per cut from all 40,320 assignments. Training uses phase increments from mice 10–12. Post repeats training with two local MAP passes before collecting cuts, an exploratory response to low mobility. Each sampler uses the same test initialization.

**Correction.** For a fixed visit order, the proposal depends on the two sets of track segments. Relabeling the prefixes permutes its logits. Evaluate the old and proposed assignment probabilities with the same order and include their ratio in the Metropolis test. A four-track enumeration checks detailed balance. Optimization is a decision control whose frequencies do not establish posterior sampling.

**Transfer.** We use 72 new simulated scenes with 16 tracks, 128 frames, intermittent visibility, localization SD 0.13 and phase increments from ULMShare mice 14–19. Each batch of 12 scenes uses 12 chains per scene and excludes the shared two-pass initialization from timing. Of 438,912 cuts, 285 learned updates change at least four tracks, versus 192 balanced and 316 Post. The paired scene bootstrap 95% interval for learned minus pair Brier is [+0.0850, +0.1157], conditional on the six phase sources. A large accepted move need not indicate a distinct posterior mode.

[Proposal](src/sbulm/global_cut.py) · [Report](src/sbulm/cut_report.py) · [Per-scene scores and move counts](results/long_bridge/global_cut.json)

After preparing the mixture weights below, use the same environment and run

```bash
python -m sbulm.global_cut ../mouse-cache
python -m sbulm.global_cut ../mouse-cache --post
python -m sbulm.cut_report ../mouse-cache
```

## Can a mixture of assignments improve the starting distribution?

**The sampling correction helps, but learned weights provide little extra benefit at six seconds.** After two initialization passes the learned mixture scores 0.953. Two more sampling passes reduce Brier to 0.871. Repeated local optimization remains strongest for endpoint decisions.

![Identity Brier score, accuracy and number of identities sampled for each detection](results/long_bridge/mode_start.png)

| Initialization and update | Brier after 2 passes | After 4 | After 6 CPU s | Accuracy at 6 s | ECE at 6 s |
|---|---:|---:|---:|---:|---:|
| Local MAP then swaps | 0.9527 | 0.8785 | 0.8314 | 32.47% | 0.0710 |
| Uniform mixture then swaps | 0.9473 | 0.8790 | 0.8348 | 31.25% | 0.0635 |
| Learned mixture then swaps | 0.9527 | 0.8710 | 0.8288 | 31.34% | 0.0601 |
| Repeated local MAP | 0.9527 | 0.8271 | 0.7812 | 38.89% | 0.0650 |

**Training.** Each chain starts from the same randomized lookahead procedure as the 16-track benchmark below. Two Hungarian sweeps use a chain-specific multiplier on IQ phase concentration and additive Gumbel noise on the assignment scores. The four (multiplier, noise scale) settings are (0.35, 0.20), (1, 0), (1, 0.45) and (2, 0.20). On 36 training scenes with ULMShare phase increments from mice 10–12, we minimize endpoint Brier loss plus 0.01 times squared distance to uniform weights. The fitted probabilities are 19.9%, 23.2%, 25.5% and 31.4%. These are global weights over initialization policies. Some draws can end at the same assignment.

**Test.** On 72 fresh synthetic scenes with measured phase increments from mice 14–19, we draw 12 stratified chains per scene and restore the original phase model and Metropolis-corrected learned swaps after pass two. Each scene has 16 tracks, 128 frames, gaps and localization SD 0.13. Six batches of 12 scenes each use one CPU thread. Only complete passes count, excluding shared lookahead initialization. CPU timings depend on hardware. Repeated local maximization provides a decision benchmark. Its frequencies across starts have no posterior guarantee.

**Uncertainty.** At four passes the paired scene bootstrap 95% interval for learned minus uniform Brier is [−0.0144, −0.0016]. At six CPU seconds it spans [−0.0193, +0.0079] against uniform and [−0.0197, +0.0148] against MAP followed by swaps. The change from initialization is [−0.1404, −0.1075]. These intervals condition on the six phase sources. More samples may still be needed for posterior convergence.

[Sampler](src/sbulm/mode_start.py) · [Timings and per-scene scores](results/long_bridge/mode_start.json)

With the IQ caches, motion fit and saved transition weights described below, run

```bash
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m sbulm.mode_start ../mouse-cache
for m in 14 15 16 17 18 19; do python -m sbulm.mode_start ../mouse-cache "$m"; done
python -m sbulm.mode_report ../mouse-cache
```

## Can collective moves keep up with 16 tracks?

**Two assignment sweeps before sampling help more than proposing three-track moves.** With six CPU seconds per batch, the final identity Brier score drops from 0.937 to 0.876 after this initialization. Repeated local optimization scores even better, though it cannot supply posterior draws.

![Final identity probabilities, distance to an independent bank and completed passes as CPU time increases](results/long_bridge/budget16.png)

| Six seconds, 16 tracks | Accuracy | Brier ↓ | ECE ↓ | Sweeps |
|---|---:|---:|---:|---:|
| Learned pairs | 15.54% | 0.9374 | 0.1037 | 5 |
| All pairs and cycles | 10.85% | 0.9760 | 0.1180 | 2–3 |
| Random blocks | 15.80% | 0.9478 | 0.0930 | 5 |
| Learned blocks | 11.89% | 0.9742 | 0.1084 | 4 |
| Local MAP then pairs | 26.74% | 0.8759 | 0.0590 | 5–6 |
| Local MAP then random blocks | 23.61% | 0.8883 | 0.0775 | 5–6 |
| Repeated local MAP | 34.38% | 0.8169 | 0.0654 | 5–6 |

**Transition design.** We transfer the learned rates below. Splitting into two groups of eight cuts the candidate count from 1,240 to 280. Ridge regression learns to rank suffixes by association uncertainty from 4,096 exact eight-track conditionals (mice 10–12). The ranking features are invariant to row permutations. We add Gumbel noise before partitioning. Even random blocks outperform this learned grouping on Brier score.

**Protocol.** Six batches of 12 simulated scenes use 128 frames, gaps, localization SD 0.13 and measured ULMShare IQ phase increments (mice 14–19). Each scene starts with 12 randomized one-frame lookahead chains. This changes initialization relative to the eight-track test. We count complete directional sweeps on one CPU thread, including any Hungarian assignment sweeps and excluding the common initialization. Counts depend on hardware.

**Exploratory control.** Two conditional maximization sweeps followed by learned pairs change Brier by −0.062 (paired scene bootstrap 95% interval −0.080 to −0.044). Repeated maximization preserves variation from random starts. Its frequencies lack a posterior interpretation. Endpoint total variation to a separate 12-chain, 16-sweep pair bank remains above 0.52 throughout the six-second comparison. The finite bank cannot certify convergence.

[Transition code](src/sbulm/budget16.py) · [Initialization](src/sbulm/warm16.py) · [Timings and scene scores](results/long_bridge/budget16.json)

Use the existing motion fit, IQ caches for mice 10–12 and 14–19, and saved bridge and cycle coefficients.

```bash
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m sbulm.budget16 ../mouse-cache
for m in 14 15 16 17 18 19; do
  python -m sbulm.budget16 ../mouse-cache "$m"
  python -m sbulm.warm16 ../mouse-cache "$m"
done
python -m sbulm.budget_report ../mouse-cache
```

## Do three-track moves improve association probabilities?

**After one forward and backward sweep, the final Brier score falls from 0.404 to 0.375 when the learned sampler can exchange three suffixes at once.** This costs about 18% more time per batch. Lower Brier means better probability forecasts. It does not guarantee better calibration in every setting.

![Brier score, calibration error and runtime for one or two sweep pairs](results/long_bridge/cycles.png)

| One pair, localization SD 0.13 | Final accuracy | Brier ↓ | ECE ↓ | Seconds per batch |
|---|---:|---:|---:|---:|
| Pair swaps ×16 | 74.0% | 0.414 | 0.176 | 2.24 |
| Swaps and cycles ×16 | 75.7% | 0.402 | 0.184 | 2.30 |
| Learned swaps | 72.4% | 0.404 | 0.150 | 2.26 |
| Learned swaps and cycles | 76.6% | 0.375 | 0.157 | 2.67 |

**Training.** A third bubble can now change identity in the same proposal. The 28 swaps and 112 directed three-cycles have separate learned rate functions by order. Each function multiplies the Barker rate by an even factor, with the same factor for the inverse move. Metropolis correction accounts for both normalizers. Tests check detailed balance for all 140 moves on random cut matrices.

We supervise one-step assignment probabilities on 4,096 informative cuts from 36 simulated scenes with ULMShare phases from mice 10–12. Enumerating all 40,320 assignments gives exact local conditional marginals. Training minimizes squared marginal error plus 0.2 times absolute error. The pair-only ablation uses the same cuts and objective. Enumeration is confined to training.

**Evaluation.** Each noise level uses 72 scenes, eight simulated tracks with gaps, 128 frames and measured phase increments (mice 14–16 or 17–19). Each timed batch runs 24 scenes with 24 chains each, excluding initialization. Concurrent CPU timings are indicative. This smaller batch changes random draws relative to the previous 48-chain run. The eight-pair comparison bank remains separate and finite. The paired scene bootstrap 95% interval for the one-pair Brier change versus learned swaps is [−0.043, −0.014]. At SD 0.16 Brier falls from 0.554 to 0.523. After two pairs at SD 0.13, ECE falls from 0.113 to 0.093. These tests do not establish convergence at equal wall time or accuracy on real bubble identities.

[Transition code](src/sbulm/collective.py) · [Scores and intervals](results/long_bridge/cycles.json)

Use the earlier motion fit, IQ caches and distillation banks described below.

```bash
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m sbulm.collective ../mouse-cache
for m in 14 15 16 17 18 19
do
    python -m sbulm.collective ../mouse-cache "$m"
done
python -m sbulm.collective_report ../mouse-cache
```

## Can a learned transition explore more associations?

**A learned proposal accepts 21.7 exchanges per chain in one forward–backward pair, up from 13.1.** On 72 simulated scenes at localization SD 0.13, final accuracy rises from 70.7% to 75.5%. Simply multiplying the original exchange rates by 16 already reaches 73.6%.

![Accepted exchanges, distance to a separate bank and final Brier](results/long_bridge/kernel.png)

| One pair | Accuracy | Brier ↓ | Final TV ↓ | Calibration error ↓ |
|---|---:|---:|---:|---:|
| Original Barker | 70.7% | 0.441 | 0.289 | 0.177 |
| Fixed ×16 | 73.6% | 0.403 | 0.248 | 0.164 |
| Learned | 75.5% | 0.399 | 0.239 | 0.182 |

**Learning the move.** At each cut, 28 candidate swaps compete with a unit stay rate. We multiply each Barker rate by the exponential of a learned quadratic in log(1 + absolute log odds), clipping its log value to [−5, 6]. This even factor leaves the forward/reverse ratio unchanged. We retain the Metropolis correction for the change in total rate. Tests enumerate all 24 four-target states and check detailed balance. We fit three coefficients on 41,627 nontrivial cuts from 36 separate simulations using ULMShare phase blocks from mice 10–12. The objective rewards expected accepted moves and positive log probability gains. It uses no test labels.

**What improves?** We replay the following distillation benchmark and reproduce its original chains exactly. With eight targets and 128 frames, each direction visits all 127 cuts. Total variation (TV) compares final marginals from 24 chains with a separate 24-chain bank after eight pairs. The paired scene bootstrap 95% interval for the Brier change is [−0.062, −0.021] against Barker and [−0.016, +0.008] against fixed ×16. Calibration does not improve. More accepted moves do not establish convergence or a runtime speedup.

At SD 0.16 with phases from mice 17–19, one learned pair reduces Brier from 0.612 to 0.561. At two pairs the fixed control scores 0.502 compared with 0.513 for the learned rule. Positions, gaps and identities remain simulated. Only phase marks derive from measured IQ. The historical reweighting experiment below is separate.

[Transition code](src/sbulm/transition_learning.py) · [Coefficients, both noise levels and bootstrap intervals](results/long_bridge/kernel.json)

First generate the motion fit and distillation banks below. Then run from the project root.

```bash
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m sbulm.transition_learning ../mouse-cache
for m in 14 15 16 17 18 19
do
    python -m sbulm.transition_learning ../mouse-cache "$m"
done
python -m sbulm.transition_report ../mouse-cache
```

## Can one learned pass approximate a longer sampler?

**Reweighting complete histories after one forward–backward pair almost matched two pairs on final Brier score.** Eight pairs still recovered more identities. Two independent banks of 24 chains still disagreed after eight pairs, so we use a finite reference and make no convergence claim.

![Distance to a separate bank, Brier score and calibration error after one to eight pairs](results/long_bridge/distill.png)

| Method | Final accuracy | Brier ↓ | Endpoint TV ↓ | Calibration error ↓ |
|---|---:|---:|---:|---:|
| One pair | 70.7% | 0.441 | 0.289 | 0.177 |
| One pair with learned weights | 73.1% | 0.382 | 0.227 | 0.092 |
| Two pairs | 75.2% | 0.380 | 0.214 | 0.148 |
| Four pairs | 76.4% | 0.337 | 0.162 | 0.085 |
| Eight pairs | 78.6% | 0.302 | 0.143 | 0.074 |

**Training.** The teacher estimates marginals with 24 separate chains after eight pairs. A shared 3–12–1 network scores 24 one-pair histories using motion and phase evidence at fixed SD 0.13, average agreement at eight checkpoints and agreement at the endpoint. Softmax weights over entire permutations preserve one-to-one assignments. The loss matches the teacher on visible detections every 16 frames and separately at the endpoint, with equal weight. It uses no true identity labels. Reweighting can bias the target and cannot recover missing hypotheses. Mean effective bank size was 16.1 of 24. We count sweeps, without claiming a wall-clock speedup.

**Evaluation.** Each split contains 72 new simulated scenes of eight targets over 128 frames with gaps. Only phase increments come from real [ULMShare](https://huggingface.co/datasets/nvidia/Open-H-RF/tree/main/ulmshare) IQ (Rauby et al., CC BY 4.0). Mice 10–12 supply training phases, 14–16 test phases at localization SD 0.13. Total variation (TV) compares each detection's identity probabilities to the separate teacher. Calibration uses ten equal-width confidence bins. The paired scene bootstrap 95% interval for the Brier change versus one pair is [−0.073, −0.045].

**Stress test.** With phases from new mice 17–19 and SD 0.16, outside the noise grid, learned weights reduce Brier from 0.612 to 0.558. The accuracy change from 55.9% to 57.5% remains uncertain (95% interval −1.0 to +4.2 points). Eight pairs reach 69.4%. Both noise level and phase source change. These simulations do not establish calibration on real trajectories.

[Training and scoring](src/sbulm/distill_eval.py) · [Weights and metrics](results/long_bridge/distill.json) · [Stress test](results/long_bridge/distill_stress.json)

Use the acquisition dependencies and cache for mice 10–12 and 14–16 described below. Run from the repository root.

```bash
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m sbulm.stress_iq ../mouse-cache
python -m sbulm.association_bridge ../mouse-cache 10
for m in 10 11 12 14 15 16 17 18 19
do
    python -m sbulm.distill ../mouse-cache "$m"
done
python -m sbulm.distill_eval ../mouse-cache
```

## Can a probabilistic bridge tolerate localization errors?

**With twice the localization noise, four forward–backward pairs recovered 82.2% of final identities.** The previous Kalman correction reached 48.4%, or 52.7% when supplied with the true noise variance. The new sampler starts from the original Kalman histories. Its final probabilities still depend on how long the chains run.

![Final identification, Brier score and noise sensitivity of the association bridge](results/long_bridge/association_bridge.png)

| Noise SD | Original Kalman | Fixed bridge, 1 pair | Adaptive, 1 pair | Adaptive, 2 pairs | Brier, Kalman → adaptive 2 |
|---|---:|---:|---:|---:|---:|
| 0.065 | 93.2% | 94.7% | 95.6% | 95.8% | 0.143 → 0.094 |
| 0.0975 | 77.0% | 85.4% | 87.5% | 89.2% | 0.411 → 0.209 |
| 0.130 | 48.4% | 64.8% | 72.8% | 79.3% | 0.685 → 0.381 |

**Protocol.** Each row replays 96 scenes with eight simulated bubbles, 128 frames, temporary absences and 48 joint histories per scene. Phase increments come from ULMShare mice 14–16. Coordinates, identities and noise are simulated. The three noise levels are in simulator units. We fit a stationary damped rotation by marginal likelihood on 96 separate 40-frame simulations with mouse 10 phase blocks. The phase model uses a von Mises concentration estimated on mouse 10 and divided by gap length.

**Sampling.** At each cut, forward and reverse Gaussian messages give the relative probability of stitching track segments. We include phase and detection persistence. For log odds d of exchanging two suffixes we propose with rate sigmoid(d), plus a unit stay rate. Accepting with min(1, Z_before / Z_after) corrects the change in total rate Z. Adaptive runs also draw a shared noise variance per history from its three-point conditional distribution before each sweep. One pair visits every cut in both directions. Each update preserves the specified model distribution. Tests compare all six permutations at each cut in a three-track example against the full joint and verify detailed balance.

**Limits.** At SD 0.130, four pairs reduce endpoint Brier to 0.317 but mean confidence is only 64.3% for 82.2% accuracy. On 48 separate scenes at SD 0.160, outside the noise grid, four pairs reach 66.9% versus 33.3% for retuned Kalman. Invariance cannot establish convergence, and the assumed model differs from the simulator. The experiment does not validate real bubble identities.

[Sampler](src/sbulm/association_bridge.py) · [Paired controls](src/sbulm/bridge_checks.py) · [Per-source scores and scene bootstrap intervals](results/long_bridge/association_bridge.json)

Populate the cache with mouse 10 and mice 14–16 as described below, then run from the project root.

```bash
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m unittest discover -s tests -p test_association_bridge.py
python -m sbulm.association_bridge ../mouse-cache 10
for mouse in 14 15 16; do
  python -m sbulm.association_bridge ../mouse-cache "$mouse"
  python -m sbulm.bridge_checks ../mouse-cache "$mouse"
done
python -m sbulm.bridge_checks ../mouse-cache
```

## Can a learned correction recover identities after 128 frames?

**The new two-sided tracker recovered 93.7% of final identities, up from 55.6% with the earlier correction.** A matched Kalman model with fixed coefficients already reached 93.1%. Most of the gain comes from estimating motion on both sides of a crossing. Fitting the coefficients gave only a small additional change.

![Endpoint accuracy, Brier score and probability of linking a return for six phase sources](results/long_bridge/learned_sweep.png)

| Correction of the same 48 histories | Final accuracy | Final Brier ↓ | Correct link mass on return |
|---|---:|---:|---:|
| Forward generator alone | 26.8% | 0.831 | 83.4% |
| Earlier two sweeps (Fixed) | 55.6% | 0.562 | 93.8% |
| Kalman with fixed weights (Gaussian) | 93.1% | 0.142 | 92.3% |
| Learned motion terms alone in correction | 75.9% | 0.384 | 89.9% |
| Learned motion and IQ, best move | 93.7% | 0.142 | 92.4% |
| Learned motion and IQ, sampled move | 93.6% | 0.175 | 92.1% |

Each row averages six source-specific scores for ULMShare mice 11–16. Each source supplies measured phase increments for 32 simulated scenes with eight bubbles, temporary absences and 128 frames. The dotted line separates the three additional sources. Positions and identities are simulated. Return mass measures the fraction of histories that link a reappearing bubble to its last detection. Better endpoint decisions did not improve that local metric over the earlier correction.

**Training.** At each cut, two Kalman filters predict positions and velocities from opposite sides. A conditional softmax compares keeping the tracks with 28 possible pairwise suffix exchanges. We fit five coefficients on 256 separate 40-frame simulations with phase blocks from mouse 10. Features describe normalized position and velocity errors, uncertainty, phase mismatch and elapsed time. Both sweeps preserve bijections. The motion control removes phase and log-gap features only from the correction. The forward generator still uses IQ.

**Stress test.** On sources 14–16, doubling localization noise without retuning the filter reduced learned accuracy from 94.5% to 48.8%. The Gaussian control reached 48.4% and the earlier correction 17.1% under the same perturbation.

**Probabilities across whole paths.** In a separate experiment we weight each complete corrected history by exp(β × mean agreement with all draws at visible detections). Selecting β = 32 by endpoint Brier loss on 32 new mouse-10 simulations preserves one-to-one constraints across time. Across 96 fresh scenes using sources 14–16, mean endpoint Brier fell from 0.130 to 0.108, visible-detection Brier from 0.068 to 0.054 and accuracy increased from 93.8% to 94.1%. Mean confidence rose from 84.2% to 95.3%. Two of the three source-specific bootstrap intervals for the Brier change include zero. The weights retain about 32 effective histories out of 48 and do not guarantee an exact posterior.

[Algorithm](src/sbulm/learned_sweep.py) · [Paired scores and intervals](results/long_bridge/learned_sweep.json) · [Noise control](results/long_bridge/sweep_control.json) · [History weights](results/long_bridge/history_weights.json)

Use the acquisition dependencies below. The first three commands populate the local cache of 96 beamformed frames per source from NVIDIA Open-H-RF, ULMShare acquisition 1.

```bash
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m sbulm.gap_bridge ../mouse-cache
python -m sbulm.heldout_phase ../mouse-cache
python -m sbulm.extra_iq ../mouse-cache
python -m unittest discover -s tests -p test_learned_sweep.py
python -m sbulm.learned_sweep ../mouse-cache
python -m sbulm.sweep_control ../mouse-cache
python -m sbulm.history_weights ../mouse-cache
```

## Can later observations repair identity swaps?

**Two passes through each sampled history roughly doubled final identity accuracy at 128 frames.** A separate phase source from mouse 13 reproduced the improvement. The test uses measured phase increments and simulated trajectories with temporary gaps.

![Accuracy, Brier score and corrected versus newly incorrect identities](results/long_bridge/retrospective.png)

| Phase source | Frames | Forward | One sweep | Both sweeps | Fixed / lost |
|---|---:|---:|---:|---:|---:|
| Mouse 11 | 64 | 53.1% | 68.8% | 71.1% | 56 / 10 |
| Mouse 12 | 64 | 48.4% | 73.0% | 73.4% | 80 / 16 |
| Mouse 11 | 128 | 27.7% | 50.4% | 53.1% | 86 / 21 |
| Mouse 12 | 128 | 24.6% | 50.8% | 51.6% | 93 / 24 |
| Mouse 13, additional check | 128 | 27.3% | 57.0% | 59.4% | 92 / 10 |

Each row scores the most probable starting identity of 256 final detections across 32 scenes. Fixed and lost count individual errors corrected and correct labels overturned relative to the original sampler. At 128 frames the paired 95% bootstrap intervals for improvement were [18.3, 32.4], [17.6, 36.7] and [24.2, 39.5] percentage points, resampling whole scenes within each mouse. Final Brier scores fell from 0.834 to 0.619, 0.843 to 0.584 and 0.825 to 0.530.

**How it works.** The previous generator supplies 48 full histories per scene. At each cut, we compare track segments from both sides using extrapolated midpoint positions, velocity consistency and phase difference scaled by elapsed time. We exchange the best pair of suffixes when the cost drops by more than two units. A reverse pass revisits each cut. We restore the initial labels before scoring. The first pass already uses future observations and accounts for most of the gain.

This is a deterministic correction of stochastic histories. Its sample frequencies have no exact posterior guarantee. The eight targets have simulated positions, gaps and identities. Measured increments are resampled in blocks from the first 96 frames of ULMShare acquisition 1 per mouse. Mouse 13 supplied 837 measured links in 240 segments. A 128-frame trial is a hybrid simulation.

[Method](src/sbulm/retrospective.py) · [Paired scores](results/long_bridge/retrospective.json) · [Additional mouse](results/long_bridge/heldout13.json)

```bash
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
# Install the dependencies described below and populate the local cache
python -m sbulm.gap_bridge ../mouse-cache
python -m unittest discover -s tests -p test_retrospective.py
python -m sbulm.retrospective ../mouse-cache
python -m sbulm.heldout_phase ../mouse-cache
```

## Can eight tracks keep their identities through repeated gaps?

**The phase signal helps reconnect detections. Earlier swaps still accumulate.** After a missed detection, 82–84% of sampled paths reconnected the correct pair on 128-frame sequences. Only 25–28% of final detections retained the correct starting identity.

![Local reconnection, identity on return and final identity for eight targets](results/long_bridge/returns.png)

| Phase source | Frames | Returns | Position only | Causal IQ | IQ with lookahead |
|---|---:|---:|---:|---:|---:|
| Mouse 11 | 64 | 1,057 | 21.9% | 52.3% | 53.1% |
| Mouse 12 | 64 | 1,098 | 16.0% | 46.5% | 48.4% |
| Mouse 11 | 128 | 2,192 | 12.1% | 19.5% | 27.7% |
| Mouse 12 | 128 | 2,274 | 10.2% | 18.4% | 24.6% |

The last three columns report final identity accuracy from marginal modes. Uniform guessing gives 12.5%. At 128 frames, the paired 95% bootstrap intervals for the gain over causal IQ were [+3.1, +12.9] and [−0.4, +12.9] percentage points, resampling whole scenes. These intervals describe simulation variability with each fixed phase source.

**Experiment.** Eight persistent targets move through noisy crossings. Each visible target has an 8% chance of dropping out, and each missing one a 45% chance of returning per frame. Endpoints are visible. Roughly 15% of detections are missing. We trained on 128 synthetic 40-frame sequences with phase increments from mouse 10. Each test cell uses 32 fresh scenes and 48 sampled association histories per scene. ULMShare supplies blocks of phase increments from 96 measured frames per mouse. Positions, gaps and identities are synthetic.

**Model.** A new conditional sampler maintains eight track states. It learns association scores from teacher-forced histories, including elapsed time, motion, phase change and distance to a plausible next observation. Four rounds of row and column normalization balance competition for detections. Dummy rows allow missed observations. Sampling without replacement enforces unique assignments. The causal control drops lookahead. The position control retains lookahead and omits phase. This approximate bridge has no exact posterior correction. It handles temporary gaps with a fixed population. Births, permanent exits and clutter remain open.

[Scores and paired intervals](results/long_bridge/returns.json) · [Code](src/sbulm/long_crowd.py)

```bash
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m unittest discover -s tests -p test_long_crowd.py
# Use the ULMShare cache and dependencies described below
python -m sbulm.gap_bridge ../mouse-cache
python -m sbulm.long_crowd ../mouse-cache
```

## Can a bridge trained on five targets handle eight?

**A learned proposal kept 71–75 effective paths out of 128 at eight targets.** The same sampler with fixed normalization kept about 32. We also checked the exit probabilities against an exact calculation.

![Exit probability error and effective sample size by target count](results/long_bridge/crowd.png)

The experiment isolates one crossing in three frames. The middle phase is hidden. Each candidate connects a starting detection to a middle and an exit detection. Its score combines velocity, acceleration and the phase change between endpoints. A draw must use every detection exactly once.

| Phase source, 8 targets | Proposal | Median ESS | Mean total variation | Identity Brier |
|---|---|---:|---:|---:|
| Mouse 11 | Local | 5.5 | 0.232 | 0.599 |
| Mouse 11 | Fixed balancing | 32.3 | 0.072 | 0.438 |
| Mouse 11 | Learned | **70.6** | **0.060** | **0.428** |
| Mouse 12 | Local | 7.4 | 0.216 | 0.550 |
| Mouse 12 | Fixed balancing | 32.1 | 0.069 | 0.453 |
| Mouse 12 | Learned | **75.4** | **0.064** | **0.442** |

Solid lines use mouse 11 and dashed lines use mouse 12. Lower total variation means better agreement with exact marginal probabilities. Exact Brier scores at eight targets were 0.424 and 0.439.

We trained 16 shared parameters on 2,048 simulated crossings with 2–5 targets and measured phase increments from mouse 10. Five rounds of normalization estimate competition for middle and exit detections. The learned temperature and update sizes minimize cross-entropy against exact first-link pair probabilities. The sampler repeats the model on the remaining detections, then corrects each path by importance weighting. It uses a cubic score tensor at each step. Only the teacher and evaluation use the exponential subset recursion.

Each test cell contains 48 simulated scenes. ULMShare supplies phase increments, while geometry and identities remain synthetic. The longer sequences below test a separate three-target model. Combining large crowds and long gaps is still open.

Use the environment and ULMShare cache described below. [Results and fitted parameters](results/long_bridge/crowd.json) · [Code](src/sbulm/crowd_bridge.py)

```bash
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m unittest discover -s tests -p test_crowd_bridge.py
# Run gap_bridge first if the cache lacks the three IQ arrays.
python -m sbulm.gap_bridge ../mouse-cache
python -m sbulm.crowd_bridge ../mouse-cache
```

## Can we sample long tracks without losing most of the particles?

**Anticipating the next visible phase mark kept about 468 of 512 effective samples at 128 frames.** Applying the phase correction only at the end left fewer than three. Both methods target the same distribution over paths.

![Effective sample size, error against exact probabilities and identity score](results/long_bridge/gap.png)

Solid lines use mouse 11 and dashed lines use mouse 12. The reference sums over all permutations. The exact sampler uses its backward messages. The adapted sampler combines learned local messages with a backward recursion over the previous link and the cumulative permutation since the last visible mark. We correct the remaining approximation by importance weighting.

| Phase source | Frames | Median effective samples, terminal → adapted | Mean total variation, terminal → adapted |
|---|---:|---:|---:|
| Mouse 11 | 64 | 16.4 → 492.7 | 0.167 → 0.026 |
| Mouse 12 | 64 | 13.7 → 489.0 | 0.201 → 0.025 |
| Mouse 11 | 128 | 2.9 → 467.4 | 0.381 → 0.026 |
| Mouse 12 | 128 | 2.4 → 468.2 | 0.414 → 0.027 |

**The remaining ambiguity is substantial.** At 128 frames the exact exit-identity Brier scores were 0.662 and 0.663, close to the uniform prediction of 0.667. More reliable sampling alone cannot recover lost identity information.

We trained on 768 synthetic 24-frame scenes with increments from mouse 10. For each test animal and length we generated 128 independent scenes with three targets. Positions and identities are simulated. Phase increments are resampled in blocks from 96 measured frames per animal, so a 128-frame trial is a hybrid simulation. Mouse 12 contributed 2,292 links across 563 segments (resultant length 0.939). The three-target recursion is tractable enough to check against an exact filter. Scalability to crowded images remains open.

Use the dependencies and [ULMShare attribution](https://huggingface.co/datasets/nvidia/Open-H-RF/tree/main/ulmshare) below. This script caches acquisition 1 of mice 10–12 locally using ranged reads. [All scores](results/long_bridge/gap.json).

```bash
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m unittest discover -s tests -p test_gap_bridge.py
python -m sbulm.gap_bridge ../mouse-cache
```

## Can phase link tracks across an unresolved crossing?

**Measured echoes, simulated identity labels.** We beamformed 96 frames from each of two ULMShare mouse acquisitions. After removing three singular modes, the mean resultant length of the phase increments was 0.935 (902 links, mouse 10) and 0.948 (756 links, mouse 11). The estimate depends on detection and filtering. Removing six modes changed these numbers to 0.608 and 0.935. Residual tissue and selection of persistent peaks may contribute.

![Phase concentration, approximation error and exit identity](results/long_bridge/hybrid.png)

A network learned backward messages on 768 three-target sequences of 24 frames using phase increments from mouse 10. We evaluated 256 new scenes at each length using blocks of increments from mouse 11. All positions, initial phases and identities are synthetic. We hide all phase marks when any two detections are within 0.4 simulation units. **Comparing phases on opposite sides of each gap recovered information lost by using only adjacent frames.**

| Frames | Path KL, local / one step / learned (nats) | Exit Brier, masked / gap / shuffled gap | Gap accuracy |
|---|---|---|---:|
| 24 | 0.857 / 0.033 / 0.013 | 0.645 / 0.499 / 0.781 | 60.7% |
| 64 | 2.465 / 0.088 / 0.030 | 0.666 / 0.631 / 0.667 | 42.4% |

KL compares the full masked path law to each proposal before adding the gap factor. Exit scores use exact summation under the model. Chance gives a three-class Brier score of 2/3 and accuracy of 1/3. Starting from the learned law instead gave gap Brier scores of 0.498 and 0.631. Reweighting 512 learned samples gave 0.507 and 0.712, with median effective sample sizes of 188 and 17. Distinguishing inference error from missing information matters more as sequences grow.

<details>
<summary>Model, source and reproduction</summary>

This benchmark uses a second-order motion model with six relative permutations per step. A small network compresses future transition scores into a backward message, trained by conditional cross-entropy against exact backward recursion. Across each masked interval of length d we use a von Mises factor whose first moment is the fitted one-step mean cosine raised to d. We sum over the additional permutation since the previous visible frame. The gap test is exploratory. Its persistence assumption and the identity scores need validation on labelled crossings. No speed advantage is implied.

Data from [ULMShare, Rauby et al., Provost Ultrasound Lab](https://arxiv.org/abs/2606.07851), [Open-H-RF conversion and full credits](https://huggingface.co/datasets/nvidia/Open-H-RF/tree/main/ulmshare), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We use acquisition 1, frames 0–95, the three angles nearest normal incidence, delay-and-sum with carrier removal, envelope maxima and unambiguous proximity links of at least three frames. The repository contains derived statistics and original analysis code. Raw IQ stays in a local cache.

```bash
python -m pip install torch==2.16.0+cpu --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-cpu.txt h5py==3.16.0 hdf5plugin==7.1.0
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m unittest discover -s tests -p test_long_bridge.py
python -m sbulm.mouse_iq ../mouse-cache
python -m sbulm.long_bridge ../mouse-cache
```

[Beamforming](src/sbulm/mouse_iq.py) · [Bridge and gap inference](src/sbulm/long_bridge.py) · [All metrics](results/long_bridge/metrics.json)

</details>

## Can we learn the backward probabilities at a crossing?

A small neural network learns how much two future frames change each assignment probability. **The proposal improved in all four tests.** After importance correction with 128 draws, the differences were small. Computing the joint two-frame lookahead still gave the closest proposal on this five-frame task.

![Exact and sampled association errors, plus uncertainty in echo persistence](results/learn_bridge/learned.png)

| Crossing | Linear with exact tail | Learned | Joint two-frame | Weighted linear / learned |
|---|---:|---:|---:|---:|
| Offset, SD 0.12 | 0.0634 | 0.0414 | 0.0022 | 0.0758 / 0.0747 |
| Simultaneous, SD 0.12 | 0.0493 | 0.0289 | 0.0009 | 0.0853 / 0.0841 |
| Simultaneous, SD 0.24 | 0.0965 | 0.0654 | 0.0272 | 0.2355 / 0.2342 |
| Simultaneous, SD 0.36 | 0.0791 | 0.0520 | 0.0328 | 0.4204 / 0.4186 |

All entries are mean total variation to the enumerated path posterior. The first three columns compare probability laws before sampling. The last column measures empirical error. The test at SD 0.36 exceeds both training noise levels. No runtime advantage has been established.

**What if echo persistence is unknown?** In a separate two-bubble IQ experiment we averaged over four possible correlations with posterior weights. At true correlation 0.70, omitted from the model grid, the exit Brier score fell from 0.290 (assuming 0.98) to 0.194 (averaging), close to 0.189 with the true parameter. For independent amplitudes the average scored 0.252, close to the uninformative 0.250. The long-sequence experiment above measures phase increments on candidate tracks. Intrinsic bubble coherence remains uncertain.

<details>
<summary>Training, controls and reproduction</summary>

We distilled exact probabilities from 768 offset crossings, half at each of SD 0.12 and 0.24, then used 128 new scenes per row. The same small network scores each child from Kalman evidence, alignment of innovations, frame and noise level, and the mean across competing permutations. It adds a residual to the linear logits, minimizing conditional cross-entropy weighted by the teacher's prefix mass. Both main comparators use an exact last two transitions. The code includes a sampler that visits only sampled histories, checked against enumeration. The learned approximation is specific to three bubbles and five frames.

For IQ, seven correlation settings reuse 384 new path indices with independent noise. We give 0, 0.5, 0.85 and 0.98 equal prior weight, retaining the covariance determinant in the joint likelihood. The path and amplitude tests isolate different questions. Neither uses measured identity labels.

```bash
python -m pip install torch==2.16.0+cpu --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-cpu.txt
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1
python -m sbulm.learn_bridge
python -m unittest discover -s tests -p test_learn_bridge.py
```

[Implementation](src/sbulm/learn_bridge.py) · [Path errors, paired bootstrap intervals and IQ scores](results/learn_bridge/metrics.json)
</details>

## Can complex echoes preserve identity through an overlap?

In this synthetic test two bubbles occupy the same point in the middle frame. Swapping the outgoing tracks leaves the unordered positions unchanged. At amplitude correlation 0.98 the matched IQ model chose the correct exit in **92.8%** of trials. At zero correlation the two choices receive equal probability. Assuming strong persistence when the true correlation is 0.5 raised the Brier score from 0.231 to 0.367, worse than assigning equal probabilities (0.250).

![One simulated overlap with posterior paths, Brier score and position error](results/iq_crossing/crossing.png)

| True amplitude correlation | Matched accuracy | Matched Brier score | Brier if fitted at 0.98 | Matched path RMSE (px) |
|---|---:|---:|---:|---:|
| 0 | 50.0% | 0.250 | 0.343 | 2.03 |
| 0.50 | 59.4% | 0.231 | 0.367 | 1.95 |
| 0.85 | 77.3% | 0.139 | 0.192 | 1.51 |
| 0.98 | 92.8% | 0.044 | 0.044 | 0.87 |

The first panel projects IQ magnitude over depth and overlays 50 samples of one bubble's path for the first 0.98 case. The horizontal baseline in the probability panel fits independent amplitudes. Establishing how long real echoes preserve identity is the next experimental question.

## How much future information does a discrete bridge need?

We used a finite bridge over growing assignment histories. With two future frames the mean total variation between the proposal and the exact law fell from 0.522 to **0.00083** on simultaneous crossings. At twice the noise it fell from 0.443 to 0.0285. With 512 draws and importance correction, the noisy case still had 0.126 mean empirical error, close to the exact sampler's 0.126. A more accurate proposal alone cannot eliminate sampling variability.

![Bridge horizon, finite draws and independent endpoint stress test on ULMShare](results/bridge/bridge.png)

The endpoint replay on four mice remained easy. All three disagreements after a three-frame gap were among the 53 of 153 pairs initially closer than 75 µm. Across six missing frames there were two strict disagreements and one tie. The 11-frame windows allow up to six hidden frames after a four-frame prefix while retaining at least one later observation.

<details>
<summary>Bridge definition, IQ likelihood and reproduction</summary>

**Prefix bridge.** A state stores the entire association history. The start fixes the first labels, and the reference chooses each of six permutations uniformly at each subsequent frame. The terminal state is the full path. The endpoint constraint therefore specifies a unique law on this tree. Multiply the next Kalman likelihood by the sum of likelihood products over future continuations and normalize across children (Doob transform). Depth zero uses only the present observation. Depth three recovers the enumerated posterior algebraically. It is an oracle for testing approximate samplers and still has exponential cost. All settings enumerate 1,296 paths for scoring. We use 128 synthetic scenes per regime and 512 draws per scene. Importance weights use the full likelihood divided by the proposal. Missing mass is the total probability of paths never drawn. The algorithm is discrete, with no neural training.

**ULMShare.** We re-use the 11-frame windows and disjoint pair selection of the [earlier replay](src/sbulm/identity.py) on mice 7–10. Match by minimum total squared endpoint distance across 3, 5 or 6 missing frames. The close subset uses only the left endpoint pair distance. Released track identities and continuity selection limit interpretation. These data do not test the discrete bridge itself.

**IQ experiment.** All 50 hypotheses have equal prior mass, two link choices and five possible bends on each side. Both bubbles coincide at frame zero. The same unordered positions occur for the two links. Each bubble has an independent proper complex Gaussian amplitude process with AR(1) correlation, a known Gaussian PSF and additive complex noise of RMS 0.5. We integrate amplitudes out by the matrix determinant lemma and sample from the exact discrete path posterior. We reuse 512 path indices across conditions with fresh amplitude and noise draws. Brier score concerns which exit the first bubble takes. Position RMSE scores posterior means over both labelled paths. A tie gets half credit. This model assumes two known survivors, no tissue, known PSF and a closed family of paths.

Install the CPU dependencies from the repository root. ULMShare credits and terms are in the [data notes](docs/resources.md).

```bash
python -m pip install torch==2.16.0+cpu --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-experimental.txt
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1
python -m sbulm.prefix_bridge ../ulm-cache
python -m sbulm.iq_crossing
python -m unittest discover -s tests -p test_crossings.py
```

[Bridge and mouse metrics](results/bridge/bridge.json) · [IQ metrics](results/iq_crossing/metrics.json)
</details>

## Can a continuous approximation preserve tracking probabilities?

On 128 simulated crossings at each noise level, we compared 1,024 path draws with all 1,296 possible assignments. Passing a soft mixture of permutations into the next motion update reduced total variation from **0.573 to 0.563** at localization noise 0.12. At twice the noise, it increased from 0.470 to 0.479. Both causal proposals remain far from the full posterior.

![Total variation across two noise levels and disagreements by mouse on blinded ULMShare pairs](results/identity/identity.png)

We also hid the links between two simultaneous ULMShare tracks across a three-frame gap. Position alone recovered **150 of 153** released pairings on four held-out mice. Extrapolating endpoint velocities recovered 148. A fitted mixture tied the position rule. These are agreements with released tracks selected for continuity. They cannot establish true biological identity.

<details>
<summary>Protocol, controls and reproduction</summary>

The synthetic test uses three bubbles and five frames with fixed initial labels, seeds 472100–472227, and matched Kalman motion and observation models. Shared Gumbel perturbations select one of six permutations per frame. The hard sampler updates the state with that choice. The continuous relaxation updates it with the softmax-weighted combination at temperature 0.3 or 1. Both record the hard choice for scoring. No importance correction or future observations enter these proposals. Independent draws from the exact posterior quantify finite-sample error (0.030 and 0.091 TV). The 95% paired bootstrap intervals for soft 0.3 minus hard are [−0.0146, −0.0073] and [+0.0058, +0.0122].

The measured replay reads complete records from the same 2 MiB compressed prefixes credited below. Each track supplies at most one 11-frame window. Within one buffer and start frame we greedily pair disjoint tracks within 150 µm at the fourth observation. We hide the next three frames and randomly swap the two remaining four-frame segments. A position rule compares endpoint distances. A symmetric velocity rule extrapolates least-squares slopes across the gap. Mice 1–4 select the velocity weight (0.06), 5–6 calibrate logistic scales, and 7–10 test agreement. This benchmark uses two known survivors per pair and omits births, deaths and clutter.

```bash
python -m pip install torch==2.16.0+cpu --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-experimental.txt
PYTHONPATH=src python -m sbulm.identity ../ulm-cache
PYTHONPATH=src python -m unittest discover -s tests -p test_identity.py
```

[Code](src/sbulm/identity.py) · [Exact reference and missing mass](results/identity/synthetic.json) · [Per-mouse results](results/identity/tracks.json)

</details>

## Can a model fill gaps in real microbubble tracks?

We hid three positions on each of 8,000 tracks from four held-out mice. A network that predicts a mixture of two possible motion distributions reduced position error by **7.7%** relative to linear interpolation. Its improvement over a point network was small. The selected tracks already have identities, so this experiment tests motion prediction. The synthetic crossing benchmarks below remain the reference for identity uncertainty.

![Errors, coverage by mouse and 60 possible paths across a three-frame gap](results/ulmshare/tracks.png)

| Predictor | Test RMSE (µm) | Coverage at 90% | Mean radius (µm) | Constant-velocity control RMSE (µm) |
|---|---:|---:|---:|---:|
| Linear | 20.84 | 91.2% | 33.1 | 8.83 |
| Matérn kriging | 19.75 | 91.1% | 31.0 | 11.22 |
| Point network | 19.42 | 91.1% | 30.5 | 12.82 |
| Gaussian mixture | 19.23 | 90.7% | 26.1 | 12.22 |

[Experiment](src/sbulm/ulmshare.py) · [Per-mouse results and motion statistics](results/ulmshare/metrics.json)

<details>
<summary>Data, selection and reproduction</summary>

We used [ULMShare example reconstructions](https://github.com/provostultrasoundlab/ulmshare/tree/81ba7484c309212c05a48dceff030a7d01d55056), Rauby et al. ([data descriptor](https://arxiv.org/abs/2606.07851), [dataset](https://doi.org/10.20383/103.01550)). After installing the CPU environment below, run from the repository root.

~~~bash
python -m pip install -r requirements-experimental.txt
PYTHONPATH=src python -m sbulm.ulmshare ../ulm-cache
~~~

We read the first 2 MiB of each compressed acquisition 1 track file and take the first 2,000 tracks per mouse starting with 11 consecutive localizations at 1 kHz. Mice 1–4 train both networks and select the kernel. Mice 5–6 calibrate a 90th percentile of per-position error, scaled by predicted spread for the mixture. Mice 7–10 test those choices. Points in the plot represent mice, bars show their mean and the table pools squared Euclidean errors. Coverage is marginal across positions. Tracks within a mouse can be correlated.

The control adds independent 5 µm noise per coordinate to constant-velocity tracks. The simpler rule wins there. The JSON also reports apparent speed, acceleration, three-frame-secant curvature and full selected track span quantiles. Localization noise affects these estimates and selection favours uninterrupted tracks. No raw IQ or tracks are redistributed.

</details>

## A crossing with two plausible answers

![Two bubbles travel along perpendicular paths. The two leading explanations swap the dots nearest the crossing.](results/crossing_example.png)

On the left, the lines show the simulated paths and the dots show the noisy measurements. In the middle, each tracking method picks one answer. On the right, the solid and dashed lines show the two most likely answers.

**The two answers differ only in frame five.** At the crossing, they swap which dot belongs to which bubble. The model gives the two assignments probabilities of **52% and 48%**. Picking the more likely one would hide how close the call was.

## How well does it work?

We simulated the same nine-frame crossing 32 times, adding fresh measurement noise each time. The first frame gives each bubble a label. For the remaining eight frames, we counted how often each detection kept the correct label.

| How the tracker connects detections | Correctly labelled detections |
|---|---:|
| Match by position alone | 46.9% |
| Predict the next position assuming constant velocity | 89.8% |
| Pick the most likely assignment across all nine frames | **95.3%** |

How often did we keep the correct track for the **entire sequence**? We ranked the possible assignments and kept enough to reach 95% of the total probability. This shortlist averaged just over two assignments and included the correct one in **all 32 simulations**.

[Crossing results](docs/initial_results.md) · [Summary data](results/crossing_summary.json)

> [!IMPORTANT]
> **Research software under active development.** All results here come from simulations. Performance on real recordings and larger, crowded scenes remains an open question. This software has not been clinically validated.

## Can a tracker learn to look ahead?

On 512 new simulated crossings, a [learned proposal](docs/learned_proposal.md) reduced the average distance to the exact path distribution from **0.054 to 0.026** in total variation compared with looking one frame ahead. It combines evidence from the next three frames with four fitted weights. Jointly evaluating all three future frames scored 0.025 and was more robust when localization noise doubled.

[Train and sample on CPU](docs/learned_proposal.md#reproduce-on-cpu) · [Code](src/sbulm/learned_proposal.py) · [Results](results/learned_proposal/metrics.json)

## Does learning save time with three bubbles?

We can enumerate all **1,296 paths** for three bubbles observed over five frames. On 256 fresh scenes at training noise, a learned proposal reduced mean total variation from 0.156 (one frame ahead) to 0.074. At a similar CPU budget, the simpler local proposal could draw four times as many paths. Its importance-weighted frame probabilities were more accurate.

![Path probability error, importance efficiency and CPU cost at two noise levels](results/three_bubbles/three.png)

<details>
<summary>Training, cost comparison and reproduction</summary>

Fit three weights on 256 simulated scenes by minimizing forward KL from the exact Kalman posterior. Each step scores six permutations and uses the next two unordered frames separately. Test at localization SD 0.12 and 0.24 with known noise. The central separation parameter is 0.12. This fixed-count test uses no clutter or WP8 observations.

For a separate timing test, 64 independent pilot scenes select the draw count closest to 0.5 ms from eight options. Timings include sampling, importance weighting and per-frame marginalization. Each error averages over four frames, 256 scenes and five sampling seeds. Draw counts and CPU times depend on hardware.

| Proposal at SD 0.12 | Draws | CPU ms / scene | Mean frame TV |
|---|---:|---:|---:|
| Local | 128 | 0.541 | 0.035 |
| One future frame | 48 | 0.524 | 0.041 |
| Two, equal weighting | 32 | 0.444 | 0.046 |
| Two, learned weights | 32 | 0.472 | 0.047 |

From the repository root after installation, run

```bash
export OPENBLAS_NUM_THREADS=1
python -m unittest discover -s tests -p test_three_bubbles.py
python -m sbulm.three_bubbles
```

[Source](src/sbulm/three_bubbles.py) · [All metrics](results/three_bubbles/metrics.json)
</details>

## When should a particle filter look ahead?

At 64 particles, selective lookahead reduced the mean error in frame assignment probabilities by **19.6%** relative to the local filter. It inspected the next frame for **31.5%** of eligible distinct histories. At twice the noise, it needed 75.0%. The runtime advantage over always looking ahead disappeared.

![Assignment errors for five proposals at two noise levels](results/adaptive_smc/smc.png)

<details>
<summary>How the decision works and how to reproduce it</summary>

A 5–8–1 network learns a weight for the next-frame log likelihood from local entropy, the top-two probability gap, closest detection spacing, predicted uncertainty and time. We fit it against the enumerated posterior on 256 simulated crossings. On 96 validation scenes we minimize error subject to expanding at most half the eligible histories, thresholding entropy times the learned weight. All particles sharing a prefix reuse its scores. Importance weights correct for each proposal, with systematic resampling below half the particle count before the final frame.

Mean total variation (TV) compares four frame marginals to the exact 1,296-path model. We average eight runs per scene over the same 256 fresh scene seeds at each noise level. The intervals in the JSON resample scenes in pairs across methods.

| Localization SD | Local TV | Entropy TV | Always neural TV | Adaptive TV | Local / adaptive CPU ms per scene |
|---|---:|---:|---:|---:|---:|
| 0.12 | 0.0566 | 0.0469 | 0.0450 | 0.0455 | 0.240 / 0.238 |
| 0.24 | 0.1138 | 0.1005 | 0.0955 | 0.0967 | 0.309 / 0.526 |

The table fixes 64 particles. Orange bars use particle counts chosen on 96 independent pilot scenes to approximate the adaptive CPU budget. Timings vary with hardware and load. Realized costs differ substantially at higher noise. These fixed-count simulations assume every bubble is detected.

After installing the package, run

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m unittest discover -s tests -p test_adaptive_smc.py
python -m sbulm.adaptive_smc
```

[Source](src/sbulm/adaptive_smc.py) · [Metrics and intervals](results/adaptive_smc/metrics.json)
</details>

## Which crossings deserve a second frame?

With enough budget to inspect **8 of 32 crossings**, a learned ranking reduced the proposal error by 27% relative to entropy on three-bubble simulations. In a separate replay with 64 importance samples, their final errors were almost identical. This distinction matters when choosing what to optimize.

![Proposal error against the number of crossings expanded in each group](results/allocation/budget.png)

<details>
<summary>Fixed budget, missing detections and CPU reproduction</summary>

This experiment isolates the allocation decision in a two-frame model. We simulate independent clusters of tracks with known predicted positions and velocities. Gaussian innovations persist from the current to the next frame with a known coefficient drawn between 0.05 and 0.95. All tracks appear in the second frame. The first can contain a miss or a miss plus a Gaussian clutter detection. We condition on event counts and marginalize the unknown identities. Each expansion enumerates 36 assignment pairs for three bubbles, 576 for four, 36 with one miss and 108 with a miss plus clutter.

```mermaid
flowchart LR
  A[Local assignments] --> B[Six features]
  B --> C[MLP 24 then 16 units]
  C --> D[Rank predicted TV gain]
  D --> E[Top k use both frames]
  D --> F[Others use local proposal]
```

The PyTorch network predicts how much the assignment distribution will change in total variation (TV). It sees entropy, the probability gap, squared probability mass, persistence, the spread of predicted positions and noise level. No future observations enter the ranking. The oracle uses the actual gain and is only a reference. Five initializations (103–107) share 4,096 training crossings with three bubbles. Each test uses 1,024 fresh crossings in groups of 32.

| Case at 8 expansions | Random TV | Entropy TV | Learned TV | Oracle TV | Corrected TV, entropy / learned |
|---|---:|---:|---:|---:|---:|
| Three bubbles | 0.0845 | 0.0532 | 0.0390 | 0.0296 | 0.0401 / 0.0402 |
| Four bubbles | 0.1232 | 0.0882 | 0.0692 | 0.0569 | 0.0751 / 0.0750 |
| One miss | 0.0973 | 0.0722 | 0.0568 | 0.0438 | 0.0492 / 0.0491 |
| One miss and one false detection | 0.1223 | 0.1041 | 0.0809 | 0.0676 | 0.0755 / 0.0752 |

The last column uses a separate offline replay with 64 draws. Exact marginal probabilities supply the importance correction. The budget governs proposal construction only. Equal expansion counts can have different runtimes. At eight expansions for three bubbles, batched proposal time was 10.2 µs per crossing for entropy and 13.7 µs for the network. Process peak memory for the full run was 490 MiB on Linux. Paired 95% bootstrap intervals in the JSON resample groups after averaging seeds.

Use Python 3.12 on Linux. From the repository root, run

```bash
python -m pip install torch==2.16.0+cpu --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-cpu.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH=src
python -m unittest discover -s tests -p test_allocation.py
python -m sbulm.allocation
```

[CPU demo](demo.ipynb) · [Source](src/sbulm/allocation.py) · [All metrics](results/allocation/metrics.json)
</details>

## Try it yourself

The demo runs on a CPU with Python 3.10 or later. These commands use Bash on macOS or Linux.

```bash
git clone https://github.com/hacheleroy/SB-ULM-tracking.git
cd SB-ULM-tracking
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
python -m sbulm.experiment --output-dir results/demo
```

Open `results/demo/crossing_example.png` to see the crossing above. The file `results/demo/crossing_summary.json` summarizes the 32 simulations.

<details>
<summary>Run the core tests</summary>

```bash
python -m pytest tests/test_simulation.py tests/test_inference.py \
  tests/test_calibration.py tests/test_localization.py tests/test_smc.py
```

[Source code](src/sbulm/) · [Tests](tests/)

</details>

## Beyond the demo

<details>
<summary>How do we estimate probabilities when there are more possibilities?</summary>

With two detections in each frame, there are two ways to assign them to two bubbles. Once the first frame fixes the labels, eight frames remain. The demo can score all 2⁸ = 256 assignments using a model of motion and measurement error. The resulting probabilities form the *posterior distribution*.

As the number of possibilities grows, we use sequential Monte Carlo (SMC) to sample from this distribution. We check the sampler against exact probabilities on small problems. It passed all nine primary runs. In [196 additional cases](docs/smc_matern_calibration.md), the assignments it found accounted for more than 98.8% of the exact probability in every case.

**SB** stands for *Schrödinger bridge*. This is a separate research direction. The demo and the SMC sampler run without training a neural network. See the [Smooth-SB integration](docs/smooth_sb_integration.md) and [bridge experiments and limitations](docs/tsbm_wp2_integration.md). The TSBM experiments use the optional `tsbm` dependencies.

</details>

<details>
<summary>What happens when positions are noisy or scenes get crowded?</summary>

**Noisy positions.** Across 3,136 paired simulations, treating measured positions as exact put the correct assignment in the model’s 95% credible set only 35.5% of the time. Accounting for measurement error raised that figure to 99.0%. The model was conservative on this simulator. [Localization study](docs/wp2_localization_likelihood.md)

**Crowded scenes.** Bubbles can [appear or disappear](docs/wp4_birth_death_slots.md), and some detections are false alarms. Letting the sampler revise a bubble’s entire track at once improved agreement with the reference in all 12 paired comparisons across three scenes. This test measures probabilities for counts of bubbles and false alarms. It cannot establish the accuracy of individual tracks. This comparison kept the [WP8 validation set](docs/wp8_generalization.md) closed.

[Results and figures](docs/tracking_results.md) · [Evaluation protocol](docs/wp11aq_bound_cohort_comparison.md) · [All 24 runs](results/wp11aq_bound_cohort_runs/) · [Decision criteria](results/wp11aq_bound_cohort_comparison.md)

</details>

[Research roadmap](docs/roadmap.md) · [Research log](docs/research_log.md) · [All results](results/)

## Data and licence

The original code is available under the [MIT licence](LICENSE). Third-party datasets and software retain their own [licences and usage conditions](docs/resources.md).
